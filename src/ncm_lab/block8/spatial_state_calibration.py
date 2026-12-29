"""Actual original-versus-zero projection and independent nonzero read checks."""

from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from .curriculum_data import parts
from .curriculum_training import model_fingerprint
from .interface_training import setup
from .latent_weight_recovery import fingerprint_tree
from .separation_geometry import observed as geometry_observed
from .short_goal_calibration import batch
from .spatial_input_plan import bounded_input
from .spatial_state_plan import ARMS
from .spatial_state_reference import StateReference
from .spatial_state_work import observed
from .structured_eval.runtime import reference
from ncm_lab.runtime.io import canonical_hash
from ncm_lab.training.checkpoints import restore_rng, rng_state


@contextmanager
def original_model(model):
    module = model.spatial_state
    if module is None or module.projection.count_nonzero():
        raise ValueError("the original calibration requires the exact zero-projection common start")
    model.spatial_state = None
    try:
        yield
    finally:
        model.spatial_state = module


def probe_batch(run, context, draws, reference_state):
    model,module = context.model,context.model.spatial_state
    model.eval()
    measured,pending,hooks = [],{},[]

    def delta(_module,_args,value):
        pending["delta"] = value

    def projected(_module,_args,output):
        residual,predictions = output
        for prediction in predictions:
            expected = reference_state.read(prediction.graph)
            if prediction.graph is not None:
                if (not np.array_equal(prediction.states.cpu().numpy(),expected["states"])
                        or not np.array_equal(prediction.first_hits.cpu().numpy(),expected["hits"])
                        or not np.array_equal(prediction.history.cpu().numpy(),expected["history"])):
                    raise ValueError("actual hard states, first hits or synchronous rounds differ from independent FP64")
            for name in ("spatial","interpolation","attention","locations"):
                value,original = getattr(prediction,name),expected[name]
                if value is None or original is None:
                    if value is not None or original is not None:
                        raise ValueError("the independent read changed its applicable fields")
                    continue
                error = float(np.max(np.abs(value.cpu().double().numpy()-original)))
                if not np.isfinite(error) or error>2e-5:
                    raise ValueError("the FP32 state read exceeds its independent FP64 absolute tolerance")
        reads = torch.stack([prediction.used_read for prediction in predictions])
        run.reserve("scalar_reductions",reads.shape[0]*8*7*384)
        expected_projection = (reads.reshape(-1,7) @ module.projection.t()).reshape_as(residual)
        if not torch.equal(residual,expected_projection):
            raise ValueError("the actual FP32 projection differs before the native cast")
        pending["projection"] = expected_projection

    def residual_check(level,slots,hidden,compact,residual,bridge,gate):
        if level==31:
            expected = gate*pending["delta"]+pending["projection"].to(pending["delta"])
            run.reserve("scalar_reductions",expected.numel()*model.backbone.config.hidden_size)
            expected_bridge = F.linear(expected,model.refinements[-1].up.weight)
            if not torch.equal(residual,expected) or not torch.equal(bridge,expected_bridge):
                raise ValueError("the actual final native residual or existing up projection differs")
            pending["residual"],pending["bridge"] = expected,expected_bridge
        previous_diagnostic(level,slots,hidden,compact,residual,bridge,gate)

    def geometry_check(level,before,coarse,after,compact_before,compact_after,bridge):
        if level==31 and (not torch.equal(compact_after,compact_before+pending["residual"])
                          or not torch.equal(after,coarse+pending["bridge"])):
            raise ValueError("the final state contribution must update both native residual paths exactly")
        previous_geometry(level,before,coarse,after,compact_before,compact_after,bridge)

    with torch.inference_mode(),geometry_observed(model,run) as geometry, observed(
            run,context,expected_views=len(draws),backward=False) as work:
        previous_diagnostic = model.diagnostic_observer
        previous_geometry = model.geometry_observer
        model.diagnostic_observer = residual_check
        model.geometry_observer = geometry_check
        hooks = [model.refinements[-1].network.register_forward_hook(delta),module.register_forward_hook(projected)]
        try:
            for draw in draws:
                row = context.records[draw["id"]]
                [(_,prefix,_answer)] = parts(row,draw,8)
                run.reserve("calibration_native_calls",1)
                run.charge(source=len(prefix)+8,canvas=8,steps=1)
                ids = torch.tensor([prefix],device=next(model.parameters()).device)
                pending.clear()
                output = model(ids,torch.ones_like(ids,dtype=torch.bool),return_aux=True)
                if len(output.cumulative_codes)!=16 or len(output.trace)!=36:
                    raise ValueError("the nonzero calibration omitted a code tap or original layer")
                measured.append(dict(id=row["id"],start=draw["start"],length=draw["length"],
                    active=output.spatial_states[0].graph is not None,
                    answer_state_fingerprint=canonical_hash(fingerprint_tree(output.answer_states,run.meter.check)),
                    code_fingerprint=canonical_hash(fingerprint_tree(output.cumulative_codes,run.meter.check)),
                    projected_sha256=canonical_hash(fingerprint_tree(pending["projection"],run.meter.check)),
                    residual_sha256=canonical_hash(fingerprint_tree(pending["residual"],run.meter.check))))
        finally:
            for hook in hooks:
                hook.remove()
            model.diagnostic_observer = previous_diagnostic
            model.geometry_observer = previous_geometry
    return dict(views=measured,geometry=geometry,native_work=dict(work["actual"]),
                state_work=work["spatial_state"],FP64_absolute_tolerance=2e-5)


def execute(run, plan):
    run.reserve("calibration_model_loads",1)
    run.reserve("asset_read_bytes",128*1024**3)
    context = setup(run,plan,"interpolation",staging_copies=0)
    model,module = context.model,context.model.spatial_state
    before = model_fingerprint(model,run.meter.check)
    buffers_before = canonical_hash(fingerprint_tree(dict(model.named_buffers()),run.meter.check))
    added_before = canonical_hash(fingerprint_tree(dict(module.named_parameters()),run.meter.check))
    targets = bounded_input(plan["spatial_state"]["targets"])
    batches = plan["spatial_state"]["calibration_batches"]
    shared_names = sorted(name for name in context.optimizer.parameters if not name.startswith("spatial_state."))
    initial_rng = rng_state(context.sampler)
    evidence = []
    baselines = []
    projection_gradient_norm = 0.

    def charge_reference(**work):
        for key,count in work.items():
            run.reserve(key,count)

    reference_state = StateReference(module.specification()["coefficients"],charge_reference)
    compared = ("views","geometry","original_layer_execution","code_fingerprints","answer_state_fingerprints", "gradients_before_clipping",
                "gradient_fingerprint_names","shared_gradient_norm","rng")
    try:
        with original_model(model):
            if model_fingerprint(model,run.meter.check) != plan["expected_initial_fingerprint"]:
                raise ValueError("the actual original baseline differs from P")
        for index,draws in enumerate(batches):
            state = rng_state(context.sampler)
            with original_model(model):
                baseline = batch(run,context,draws,targets,causal=False,instrumented=True,
                    native_role="interpolation",expected_names=shared_names,comparison_names=shared_names)
            baselines.append(baseline)
            for arm in ARMS:
                module.read_kind,context.arm = arm,arm
                restore_rng(state,context.sampler)
                candidate = batch(run,context,draws,targets,causal=False,instrumented=True,
                    native_role=arm,comparison_names=shared_names)
                if any(baseline[key]!=candidate[key] for key in compared):
                    raise ValueError("the zero projection changed original states, losses, geometry, shared gradients or RNG")
                projection_gradient_norm += candidate["projection_gradient_norm"]
                path = run.path/f"zero-parity-{index}-{arm}.json"
                run.save(path,dict(status="passed",baseline=baseline,candidate=candidate))
                evidence.append(reference(path))
        if projection_gradient_norm<=0:
            raise ValueError("active actual calibration material did not produce a nonzero projection gradient")
        row = torch.arange(384,device=module.projection.device)[:,None]
        column = torch.arange(7,device=module.projection.device)[None,:]
        with torch.no_grad():
            module.projection.copy_(.01*(((row+3*column)%7)-3))
        for arm in ARMS:
            module.read_kind,context.arm = arm,arm
            for index,draws in enumerate(batches):
                proof = probe_batch(run,context,draws,reference_state)
                baseline = baselines[index]
                for position,view in enumerate(proof["views"]):
                    if not view["active"] and (
                            view["answer_state_fingerprint"] != baseline["answer_state_fingerprints"][position]
                            or view["code_fingerprint"] != baseline["code_fingerprints"][position]):
                        raise ValueError("the nonzero projection changed an inactive original computation")
                path = run.path/f"nonzero-probe-{index}-{arm}.json"
                run.save(path,dict(status="passed",proof=proof,quality_claim=False))
                evidence.append(reference(path))
    finally:
        with torch.no_grad():
            module.projection.zero_()
        module.read_kind = "interpolation"
        model.zero_grad(set_to_none=True)
        restore_rng(initial_rng,context.sampler)
    if (model_fingerprint(model,run.meter.check)!=before
            or canonical_hash(fingerprint_tree(dict(model.named_buffers()),run.meter.check))!=buffers_before
            or canonical_hash(fingerprint_tree(dict(module.named_parameters()),run.meter.check))!=added_before
            or context.optimizer.state or context.optimizer.rounding_draws):
        raise ValueError("zero-update calibration changed a model tensor or the untouched optimizer")
    return dict(status="passed",actual_views=32,zero_projection_read_paths=list(ARMS),
                independent_nonzero_read_paths=list(ARMS),optimizer_updates=0,
                initial_fingerprint=before,final_fingerprint=before,artifacts=evidence)
