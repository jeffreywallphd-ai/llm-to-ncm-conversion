"""Prospective full-size BF16 warm-control qualification with zero updates."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ncm_lab.embedded.early_separation import EarlySeparation
from . import panel_evaluation as panels
from .commitment_inference import backbone_calls
from .config import Training
from .curriculum_data import parts
from .curriculum_training import model_fingerprint
from .interface_supervision import select_parameters
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .pilot import warm_model
from .prefix_training import backbone_observation
from .separation_geometry import observed as geometry_observed
from .separation_storage import cold_load_admission
from .separation_work import observed, reserve
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import checked, reference
from .training import example_loss
from ncm_lab.training.losses import chunked_ce


@contextmanager
def geometry(model, mode):
    """Borrow geometry in this zero-update qualification, restoring it on errors."""
    original, architecture = model.answer_separation, model.architecture
    if original is not None and original.diagnostic_active:
        raise ValueError("calibration geometry cannot nest with an intervention")
    module = None if mode is None else EarlySeparation(mode).train(model.training)
    model.answer_separation, model.architecture = module, replace(architecture, answer_separation=mode)
    try:
        yield module
    finally:
        model.answer_separation, model.architecture = original, architecture


def gradient_sums(original, selected, check, tile_elements=1_048_576):
    """Reduce named preclip vectors in FP64 without a full FP32 host copy."""
    totals = {name: dict(dot=0.0, original_square=0.0, candidate_square=0.0, difference_square=0.0,
                         maximum_absolute=0.0) for name in ("backbone", "hierarchy")}
    if original.keys() != selected.keys():
        raise ValueError("the contiguous selected-gradient named order changed")
    for name, parameter in selected.items():
        prior = original[name].reshape(-1)
        if parameter.grad is None or parameter.grad.shape != original[name].shape:
            raise ValueError("a selected preclip gradient is missing or has different geometry")
        current = parameter.grad.detach().reshape(-1)
        group = totals["backbone" if name.startswith("backbone.") else "hierarchy"]
        for start in range(0, prior.numel(), tile_elements):
            check()
            left = prior[start:start + tile_elements].to(dtype=torch.float64)
            right = current[start:start + tile_elements].to(device="cpu", dtype=torch.float64)
            if not bool(left.isfinite().all() and right.isfinite().all()):
                raise ValueError("a nonfinite full-size preclip gradient blocks admission")
            difference = right - left
            group["dot"] += float(torch.dot(left, right))
            group["original_square"] += float(torch.dot(left, left))
            group["candidate_square"] += float(torch.dot(right, right))
            group["difference_square"] += float(torch.dot(difference, difference))
            group["maximum_absolute"] = max(group["maximum_absolute"], float(difference.abs().max()))
    return totals


def gradient_summary(batches):
    result = {}
    for name in ("backbone", "hierarchy"):
        values = {key: sum(batch[name][key] for batch in batches)
                  for key in ("dot", "original_square", "candidate_square", "difference_square")}
        left, right = math.sqrt(values["original_square"]), math.sqrt(values["candidate_square"])
        if min(left, right) <= 0 or not all(math.isfinite(value) for value in values.values()):
            raise ValueError("nonzero finite gradients in both selected groups are required")
        cosine, ratio = values["dot"] / (left * right), right / left
        result[name] = dict(original_norm=left, tied_norm=right, cosine=cosine, norm_ratio=ratio,
                            relative_l2=math.sqrt(values["difference_square"]) / left,
                            maximum_absolute=max(batch[name]["maximum_absolute"] for batch in batches),
                            passed=cosine >= .90 and .75 <= ratio <= 4 / 3)
    return result


def tensor_difference(left, right, check):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("the P and tied calibration outputs have different tensor geometry")
    original_square = candidate_square = difference_square = dot = maximum = 0.0
    for start in range(0, left.numel(), 1_048_576):
        check()
        a = left.reshape(-1)[start:start + 1_048_576].double()
        b = right.reshape(-1)[start:start + 1_048_576].double()
        if not bool(a.isfinite().all() and b.isfinite().all()):
            raise ValueError("a nonfinite actual calibration output blocks admission")
        delta = b - a
        original_square += float(a.square().sum())
        candidate_square += float(b.square().sum())
        difference_square += float(delta.square().sum())
        dot += float((a * b).sum())
        maximum = max(maximum, float(delta.abs().max()))
    return dict(shape=list(left.shape), dtype=str(left.dtype), maximum_absolute=maximum,
                relative_l2=math.sqrt(difference_square / original_square) if original_square else None,
                cosine=dot / math.sqrt(original_square * candidate_square) if original_square * candidate_square else None)


def training_batch(run, model, batch, records, labels, options, mode):
    device = next(model.parameters()).device
    views, count = [], sum(draw["length"] for draw in batch)
    model.train()
    model.zero_grad(set_to_none=True)
    context = SimpleNamespace(model=model)
    with geometry(model, mode) as module, observed(model, run), backbone_observation(
            run, context) as execution, geometry_observed(model, run) as witnesses:
        for draw in batch:
            context.prefix_execution_phase = "forward"
            row = records[draw["id"]]
            [(start, prefix, answer)] = parts(row, draw, 8)
            target = checked(labels["targets"][row["id"]])
            run.reserve("asset_read_bytes", 2 * Path(target["tensor"]["manifest"]).stat().st_size)
            fine = torch.load(panels.checked(target["tensor"]), map_location="cpu", weights_only=True)["fine"]
            padded = torch.zeros((1, 8, fine.shape[-1]), device=device, dtype=next(model.parameters()).dtype)
            padded[0, :len(answer)] = fine[start:start + len(answer)].to(padded)
            run.reserve("calibration_native_calls", 1)
            run.reserve("calibration_anchor_calls", 1)
            run.reserve("calibration_backward_calls", 1)
            run.reserve("diagnostic_head_applications", 1)
            run.charge(source=len(prefix) + 8, answer=len(answer), canvas=8, steps=1)
            run.charge(source=len(prefix) + len(answer) - 1, answer=len(answer), steps=1)
            if module is None:
                reserve(run, 1, len(prefix), None, True)
            record, pairs = {}, []

            def criterion(head, states, truth, valid):
                loss = chunked_ce(head, states, truth, valid, options.head_chunk)
                with torch.no_grad():
                    logits = head(states.detach()).float()
                    record.update(predictions=logits.argmax(-1)[0, :len(answer)].tolist(),
                                  hidden_rms=float(states.float().square().mean().sqrt()),
                                  logit_rms=float(logits.square().mean().sqrt()),
                                  _tensors=dict(states=states.detach().cpu().clone(), logits=logits.cpu()))
                return loss, loss.new_zeros(()), {}

            scope = nullcontext() if module is None else module.observation(pairs.append)
            summaries = []

            def capture(_model, _inputs, output):
                summaries.append(dict(trace=output.trace,
                                      compact_rms=[float(code.detach().float().square().mean().sqrt())
                                                   for code in output.cumulative_codes],
                                      _codes=[code.detach().cpu().clone() for code in output.cumulative_codes]))

            hook = model.register_forward_hook(capture)
            try:
                with scope, physical_updates(model) as updates:
                    loss, components, counts = example_loss(model, prefix, answer, padded, labels["scales"], options,
                                                             native_criterion=criterion)
            finally:
                hook.remove()
            if len(updates) != 32 or len(counts) != 16 or not bool(loss.isfinite()):
                raise ValueError("the actual calibration objective skipped hierarchy levels or became nonfinite")
            if len(summaries) != 1:
                raise ValueError("calibration requires one actual native output per view")
            record["_tensors"]["codes"] = summaries[0].pop("_codes")
            if module is not None and (len(pairs) != 1 or not torch.equal(
                    pairs[0]["before"][:, 0], pairs[0]["before"][:, 1])):
                raise ValueError("the full-size tied children diverged before update thirty")
            run.charge(steps=1)
            context.prefix_execution_phase = "backward"
            (loss * (len(answer) / count)).backward()
            views.append(dict(id=row["id"], start=start, valid=len(answer), objective=float(loss.detach()),
                              losses={key: float(value.detach()) for key, value in components.items()},
                              cumulative_code_valid_counts=counts, geometry=witnesses[-1], **summaries[0], **record))
    return views, execution


def inference_view(run, model, prefix, blocked, mode, condition):
    model.requires_grad_(False).eval()
    pairs = []
    run.reserve("calibration_native_calls", 1)
    run.charge(source=len(prefix) + 8, canvas=8, answer=8, steps=1)
    ids = torch.tensor([prefix], device=next(model.parameters()).device)
    with torch.inference_mode(), geometry(model, mode) as module, sdpa_kernel(SDPBackend.MATH), observed(
            model, run), geometry_observed(model, run) as witnesses:
        if module is None:
            reserve(run, 1, len(prefix), None, False)
        scope = nullcontext() if module is None else module.diagnostic(condition, pairs.append)
        with scope, physical_updates(model) as updates, backbone_calls(model) as calls:
            output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
            logits = model.backbone.lm_head(output.answer_states)[0]
            logits[:, blocked] = -torch.inf
            predictions = logits.argmax(-1).cpu().tolist()
        if len(updates) != 32 or len(output.cumulative_codes) != 16 or calls["calls"] != 1:
            raise ValueError("calibration inference skipped actual original or hierarchy work")
        difference = 0.0 if module is None else float((pairs[0]["before"][:, 0].float()
                                                      - pairs[0]["before"][:, 1].float()).norm())
        return dict(predictions=predictions, child_difference_norm=difference, trace=output.trace,
                    geometry=witnesses[0],
                    compact_rms=[float(code.float().square().mean().sqrt()) for code in output.cumulative_codes])


def execute(run, plan, labels):
    run.reserve("calibration_model_loads", 1)
    run.reserve("asset_read_bytes", 128 * 1024**3)
    settings = bounded_input(plan["inputs"]["settings"])
    model, tokenizer = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings,
                                  load_admission=partial(cold_load_admission, run, plan))
    stamp = parameter_stamp(model)
    if model_fingerprint(model, run.meter.check) != plan["expected_initial_fingerprint"]:
        raise ValueError("zero-update calibration must begin with exact P bytes")
    selected = select_parameters(model, "joint_copy")
    if sorted(selected) != plan["inventory"]["joint_names"] or sum(value.numel() for value in selected.values()) != 814_839_840:
        raise ValueError("calibration requires exactly 251 selected original tensors")
    records = {row["id"]: row for row in bounded_input(plan["corpus"])["records"]}
    options = Training(**plan["optimization"])
    spec = plan["early_separation"]
    batches = (spec["mixed_gate"], spec["stress_gate"])
    all_training, gradients = [], []
    for batch in batches:
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        original, original_execution = training_batch(run, model, batch, records, labels, options, None)
        if any(value.grad is None for value in selected.values()):
            raise ValueError("every selected calibration tensor requires a preclip gradient")
        prior = {name: value.grad.detach().cpu().clone() for name, value in selected.items()}
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        tied, tied_execution = training_batch(run, model, batch, records, labels, options, "tied_v1")
        if original_execution != tied_execution:
            raise ValueError("the actual calibration backbone/replay traversal counts differ")
        gradients.append(gradient_sums(prior, selected, run.meter.check))
        del prior
        model.zero_grad(set_to_none=True)
        for left, right in zip(original, tied, strict=True):
            a, b = left.pop("_tensors"), right.pop("_tensors")
            comparison = {key: tensor_difference(a[key], b[key], run.meter.check) for key in ("states", "logits")}
            comparison["codes"] = [tensor_difference(x, y, run.meter.check) for x, y in zip(a["codes"], b["codes"], strict=True)]
            all_training.append(dict(original=left, tied=right, tensor_comparison=comparison))
            del a, b
        run.save(run.path / f"gradient-batch-{len(gradients)}.json", gradients[-1])
    valid = sum(value["original"]["valid"] for value in all_training)
    matches = sum(sum(a == b for a, b in zip(value["original"]["predictions"], value["tied"]["predictions"], strict=True))
                  for value in all_training)
    ce_difference = abs(sum((value["tied"]["losses"]["text_ce"] - value["original"]["losses"]["text_ce"])
                            * value["original"]["valid"] for value in all_training) / valid)
    group_summary = gradient_summary(gradients)
    blocked = sorted((set(tokenizer.all_special_ids) | set(range(len(tokenizer), model.backbone.config.vocab_size)))
                     - set(plan["eos_ids"]))
    inference, inference_matches, inference_valid = [], 0, 0
    for batch in batches:
        for draw in batch:
            [(start, prefix, answer)] = parts(records[draw["id"]], draw, 8)
            conditions = (("original", None, "intact"), ("tied", "tied_v1", "intact"),
                          ("early", "early_v1", "intact"), ("tied_sham", "tied_v1", "sham"),
                          ("early_sham", "early_v1", "sham"))
            measured = {name: inference_view(run, model, prefix, blocked, mode, condition)
                        for name, mode, condition in conditions}
            for name in ("tied", "early"):
                if measured[name] != measured[name + "_sham"]:
                    raise ValueError("the actual same-shape full-size sham changed inference")
            inference_matches += sum(a == b for a, b in zip(measured["original"]["predictions"][:len(answer)],
                                                          measured["tied"]["predictions"][:len(answer)], strict=True))
            inference_valid += len(answer)
            inference.append(dict(id=draw["id"], start=start, valid=len(answer), conditions=measured))
    passed = (matches / valid >= .95 and ce_difference <= .10 and all(row["passed"] for row in group_summary.values())
              and inference_matches / inference_valid >= .95
              and all(row["conditions"]["tied"]["child_difference_norm"] == 0 for row in inference)
              and any(row["conditions"]["early"]["child_difference_norm"] > 0 for row in inference))
    if parameter_stamp(model) != stamp or model_fingerprint(model, run.meter.check) != plan["expected_initial_fingerprint"]:
        raise ValueError("zero-update calibration changed a model parameter or buffer")
    result = dict(status="passed" if passed else "failed", optimizer_updates=0,
                  training_valid=valid, training_matches=matches, native_ce_absolute_difference=ce_difference,
                  gradients=group_summary, training=all_training, inference=inference,
                  inference_valid=inference_valid, inference_matches=inference_matches,
                  selected_tensors=len(selected), new_parameters=0,
                  peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    run.save(run.path / "calibration.json", result)
    if not passed:
        raise ValueError("the registered full-size BF16 control calibration gates failed")
    return dict(calibration=reference(run.path / "calibration.json"), status="passed", optimizer_updates=0,
                artifacts=[reference(run.path / "calibration.json")])
