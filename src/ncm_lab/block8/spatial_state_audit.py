"""Closed CPU audit of state-use endpoints, recovery, raw panels and interventions."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import resource
import signal
from types import FunctionType

from . import short_goal_audit as previous
from .interface_retention import verify_retirement
from .prefix_diagnostics import condition_record
from .short_goal_audit_statistics import VerifiedBootstrap, operation_recount, require
from .spatial_state_comparison import CAPS, POLICY, comparison
from .spatial_state_evaluation import assemble, evaluation_inputs
from .spatial_state_plan import ARMS, DIAGNOSTICS, EVALUATIONS, JOBS, SCOPES, SEED, limits
from .structured_eval.runtime import Phase, canonical, checked, reference, source_identity, write


GIB,MIB = 1024**3,1024**2


def fitted_exports(root, run, plan, stages, old, source):
    import torch
    from ncm_lab.training.checkpoints import CheckpointReader, INFERENCE

    parent = checked(plan["checkpoint"],run)
    parent_tree,_,_ = old.shard_layout(checked(parent["weights"],run),"native_inference_v1")
    layout = {name:(value["shape"],value["dtype"]) for name,value in parent_tree["model"].items()}
    slot_study = "slot_queries" in plan
    arms = tuple(plan["slot_queries"]["models"]) if slot_study else ARMS
    parent_tensors, parent_values = (581, 8250603173) if slot_study else (578, 8250600480)
    tensors, values, raw_export, selected_tensors, raw_selected = (
        (582, 8250619557, 16501277268, 205, 3115462464) if slot_study
        else (581, 8250603173, 16501211732, 252, 8148430656))
    require(len(layout)==parent_tensors and sum(math.prod(shape) for shape,_ in layout.values())==parent_values,
            "the complete 578-tensor original P inventory differs")
    if slot_study:
        layout["slot_queries.offsets"] = ([4,4096], "float32")
    else:
        layout.update({"spatial_state.transition":([3],"float32"),"spatial_state.address":([2],"float32"),
                       "spatial_state.projection":([384,7],"float32")})
    results = {}
    for arm in arms:
        fitted = stages["train_"+arm]
        export_ref = fitted["export"]
        expected = root/"attempts"/("train_"+arm)/fitted["attempt"]/"exports/step-000001280/manifest.json"
        require(Path(export_ref["manifest"])==expected==expected.resolve()
            and fitted["completed_steps"]==1280 and fitted["selection"]=="fixed endpoint"
            and fitted["training_arm"]==arm,"the exact complete owned fixed endpoint is required")
        export = checked(export_ref,run)
        metadata = export["metadata"]
        if slot_study:
            require(metadata["slot_queries"]==plan["slot_queries"]["models"][arm],
                    "the exported child placement differs from its prospective contract")
        require(metadata["training_arm"]==arm and metadata["initial"]==plan["checkpoint"]
            and metadata["implementation_sha256"]==source and metadata["interface_plan"]==run.plan_ref
            and metadata["architecture"]==parent["metadata"]["architecture"]
            and metadata["spatial_state"]==plan["spatial_state"]["models"][arm]
            and metadata["selected_step"]==export["selected_step"]==1280
            and export["identity"]==canonical(metadata) and not export["teacher_codec_or_verifier_required"],
            "the full export changed its architecture, frozen coefficients, source or selection")
        manifest = checked(export["weights"],run)
        tree,size,wire = old.shard_layout(manifest,"native_inference_v1")
        require(size==raw_export and tree["metadata"]==metadata
            and {name:(value["shape"],value["dtype"]) for name,value in tree["model"].items()}==layout,
            "the complete 581-tensor mixed-precision export inventory differs")
        run.charge(asset_read_bytes=wire+2*(64*MIB+1),files=len(manifest["files"])+2)
        reader = CheckpointReader(export["weights"]["manifest"],expected_kind=INFERENCE,check=run.check)
        nodes = {key["value"]:value for key,value in reader.field("model")["items"]}
        scalars = torch.cat([reader.materialize(nodes["spatial_state."+name]) for name in ("transition","address")])
        require(scalars.dtype==torch.float32 and scalars.tolist()==metadata["spatial_state"]["coefficients"],
                "the actual stored five FP32 coefficients differ from the independently reconstructed read")
        del reader,nodes,scalars
        payloads = {Path(export["weights"]["manifest"]).parent/name:value for name,value in manifest["files"].items()}
        for name,digest in export["tokenizer_files"].items():
            path = expected.parent/"tokenizer"/name
            require(path==path.resolve() and Path(name).name==name,"an exported tokenizer file is redirected")
            payloads[path] = dict(bytes=path.stat().st_size,sha256=digest)
        run.charge(asset_read_bytes=sum(value["bytes"]+1 for value in payloads.values()),files=len(payloads))
        names = set(plan["inventory"]["joint_names"])
        fingerprint,frozen = old.stream_weights(run,tree["model"],payloads,export["weights"],names)
        require(len(names)==selected_tensors and fingerprint==fitted["weights_sha256"],"the complete selected layout or final fingerprint differs")
        reloaded = stages["reload_"+arm]
        require(reloaded["normal_loader_verified"] and reloaded["export"]==export_ref
            and reloaded["weights_sha256"]==fingerprint and reloaded["parameter_tensors"]==tensors
            and reloaded["model_parameters"]==values
            and reloaded["spatial_state"]==metadata["spatial_state"]
            and reloaded["all_deployed_parameters_frozen"] and not reloaded["teacher_codec_or_verifier_required"],
            "the independently owned normal deployment loader did not verify the same complete model")
        warm,cold = stages["gate_"+arm],stages["restore_"+arm]
        require(not warm["exact_continuation"] and cold["exact_continuation"]
            and warm["before"]==cold["before"] and warm["continuation"]==cold["continuation"]
            and warm["checkpoint"]==cold["checkpoint"]
            and all(value["optimizer_parameters"]==selected_tensors and value["gate_geometry"]==2329
                and 0<value["peak_allocated"]<=value["peak_reserved"]<=56*GIB for value in (warm,cold)),
            "the actual full-size warm versus independent continuation differs")
        for kind in ("gate","train"):
            owner = stages[kind+"_"+arm]
            checkpoint = owner["checkpoint" if kind=="gate" else "recovery"]
            selected,raw_bytes,_ = old.shard_layout(checked(checkpoint,run),"native_recovery_v1")
            meta = selected["metadata"]
            require(meta["arm"]==arm and meta["plan"]==run.plan_ref and meta["draws"]==plan["draws"]
                and meta["corpus"]==plan["corpus"] and meta["gate"]==(kind=="gate")
                and meta["spatial_state"]==metadata["spatial_state"]
                and meta["selected_state"]["frozen_fingerprint"]==frozen
                and meta["selected_state"]["base_fingerprint"]==plan["expected_initial_fingerprint"]
                and set(selected["model"])==set(selected["optimizer"]["state"])==names
                and raw_selected<=raw_bytes<=raw_selected+128*MIB,
                "the complete selected moments, frozen state or continuation inventory differs")
            verify_retirement(root,run,stages,kind,arm)
            if slot_study:
                require(meta["slot_queries"]==metadata["slot_queries"]==reloaded["slot_queries"],
                        "recovery, normal deployment and the export disagree about child placement")
            if "predictive_state" in plan:
                require(meta["predictive_state"] == dict(cache=stages["teacher_cache"]["cache"],
                    witness=stages["teacher_witness"]["verification"], teacher=plan["checkpoint"]),
                    "the selected recovery changed its exact predictive cache, cold witness or teacher")
        proof = checked(fitted["closed_serialization"],run)
        require(proof["schema"]=="native_closed_shard_serialization_v1"
            and proof["source"]==parent["weights"] and proof["export"]==export_ref
            and proof["qualification"]==plan["spatial_state"]["storage"]["serializer_qualification"]
            and proof["layout"]==plan["spatial_state"]["storage"]["layout"]
            and proof["closed_source_authority"]==plan["spatial_state"]["predecessor_audit"]
            and proof["true_byte_equality_verified"]
            and proof["max_new_bytes"]==plan["spatial_state"]["storage"]["max_export_new_bytes"]
            and proof["new_bytes"]<=proof["max_new_bytes"]
            and len(proof["records"])==len(manifest["files"]),"the conditional closed-shard serialization proof differs")
        for item in proof["records"]:
            require({key:item[key] for key in ("bytes","sha256")}==manifest["files"][item["name"]],
                    "a conditional serialization record differs from its committed complete export")
            if item["shared"]:
                target = Path(export["weights"]["manifest"]).parent/item["name"]
                original = Path(parent["weights"]["manifest"]).parent/item["name"]
                require(Path(item["source"])==original==original.resolve() and target==target.resolve()
                    and target.samefile(original),"a verified byte-identical closed shard has a different source inode")
        require(sum(item["bytes"] for item in proof["records"] if item["shared"])==proof["shared_bytes"]
            and sum(item["bytes"] for item in proof["records"] if not item["shared"])==proof["new_bytes"],
            "the physical shared and new byte totals differ")
        results[arm] = dict(export=export_ref,weights=export["weights"],fingerprint=fingerprint,
            frozen_fingerprint=frozen,raw_bytes=size,wire_bytes=wire,closed_serialization=fitted["closed_serialization"])
    require(results[arms[0]]["frozen_fingerprint"]==results[arms[1]]["frozen_fingerprint"],
            "both matched read arms must preserve identical complete frozen tensors")
    return results


def diagnostics(root, run, plan, stages, context, old, tokenizer, attempts, *,
                pass_counts=DIAGNOSTICS, physical=previous.physical_native, native_extra=None):
    from .spatial_state_diagnostics import body_as_ordinary
    from .spatial_state_evaluation import profiles
    from .structured_eval.execution import validate_generation

    measured = {}
    for job,count in pass_counts.items():
        arm,condition = job.removeprefix("diagnostics_").rsplit("_",1)
        selected = profiles(plan,arm,stages["train_"+arm],run)[0]
        roster = checked(plan["spatial_state"]["interventions"][condition],run)
        result = stages[job]
        require(len(result["cases"])==result["raw_passes"]==len(roster["requests"])==count,
                "a tagged diagnostic condition omitted a registered recipient")
        totals = Counter()
        for request,ref in zip(roster["requests"],result["cases"],strict=True):
            contract = canonical([run.plan_ref,selected,condition,request,roster["source_rosters"]])
            body = condition_record(ref,run,contract=contract)
            case = context.all_cases[request["recipient"]]
            variant, = case["variants"].values()
            owner = body["execution_owner"]
            require(body["profile"]==selected["id"] and body["weights_sha256"]==selected["fingerprint"]
                and body["record_id"]==case["id"] and body["root_id"]==case["root_id"]
                and body["condition"]==condition and body["donor_id"]==request["donor"] and body["cap"]==request["cap"]
                and owner["stage"]==job and owner["plan"]==run.plan_ref
                and owner["attempt"] in attempts and attempts[owner["attempt"]]["job"]==job
                and owner["resource_receipt"]==reference(root/"attempts"/job/owner["attempt"]/"resource-policy.json",run),
                "a tagged diagnostic changed its checkpoint, request, interrupted owner or resource provenance")
            generation = body["generation"]
            validate_generation(generation,selected,plan,request["cap"],False)
            observed,processed = old.physical_work(len(variant["prompt_ids"]),generation["backbone_calls"],True)
            require(body["work"]==observed and generation["actual_first_layer_query_positions"]==observed["source_positions"]
                and generation["processed_input_positions"]==processed
                and generation["original_native_work"]==physical(len(variant["prompt_ids"]),generation["backbone_calls"])
                and old.valid_ids(generation["token_ids"],tokenizer)
                and body["text"]==tokenizer.inner.decode(generation["token_ids"],skip_special_tokens=True),
                "diagnostic token suppression, physical work or decoded text differs")
            if native_extra is not None:
                native_extra(body, case, selected)
            if condition=="intact":
                require(body["first_canvas_only"] and body["score"] is None,
                        "a first-canvas repeat cannot claim a solved outcome")
            else:
                old.free_case(body_as_ordinary(body,case),case,variant,selected,plan,tokenizer)
            totals.update(passes=1,calls=generation["backbone_calls"],source=observed["source_positions"],
                          answer=8*generation["backbone_calls"],canvas=8*generation["backbone_calls"])
        measured[job] = dict(totals)
    return measured


def verify(output):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","the independent audit must be explicitly CPU-only")
    root = Path(output).resolve()
    plan_ref,guard = previous.closure(root,jobs=JOBS)
    resource.setrlimit(resource.RLIMIT_AS,(16*GIB,)*2)
    resource.setrlimit(resource.RLIMIT_CPU,(3550,3570))
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*MIB,)*2)
    def deadline(*_):
        raise TimeoutError("the finite independent raw audit duration is exhausted")
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(3600)
    with Phase(root,"evaluation_audit",canonical([plan_ref,guard,POLICY]),POLICY).open() as meter:
        import torch
        from .structured_eval.acceptance import validate
        from .structured_eval.profiles import RealTokenizer
        from ncm_lab.runtime.io import implementation_hash

        torch.set_num_threads(1)
        plan = checked(plan_ref,meter)
        binding_ref = reference(root/"audit-binding.json",meter)
        binding = checked(binding_ref,meter)
        source = implementation_hash()
        require(plan["limits"]==limits() and binding["plan"]==plan_ref
            and binding["source_sha256"]==source==checked(plan["initial_executor"],meter)["sha256"],
            "the independent audit requires its exact qualified scientific source and complete registration")
        for ref in binding["dependencies"]:
            require(reference(ref["manifest"],meter)==ref,"a preregistered audit dependency changed")
        validate(checked(binding["software_acceptance"],meter),source_identity())
        old,dependencies = previous.helpers(plan,meter)
        require(all(ref in binding["dependencies"] for ref in dependencies),"the independent closed raw helpers were not registered")
        old.ROOT,old.CAPS = root,CAPS
        run = old.Audit(meter,plan_ref)
        run.bootstrap_seed = SEED
        run.resampling = VerifiedBootstrap(run,seed=SEED)
        run.paired_statistics = lambda left,right,metadata,**options:run.resampling.paired(
            left,right,metadata,**dict(options,seed=SEED,resamples=5000))
        stages,attempts,services = previous.owners(root,run,plan,source,jobs=JOBS,scopes=SCOPES)
        run.id = stages["compare"]["attempt"]
        owners,consumed = previous.counters(root,run,plan,attempts,cold_files=4096,cold_bytes=96*GIB)
        exports = fitted_exports(root,run,plan,stages,old,source)
        training = previous.training_recount(root,run,plan,stages,arms=ARMS,
            trace_key="spatial_state_training",learning_rates=(2e-6,2e-5,.003))
        for arm,value in training.items():
            actual = Counter()
            for attempt in attempts.values():
                if attempt["job"]=="train_"+arm:
                    actual.update(attempt["work"])
            residual = {key:actual[key]-value["executed_work"][key] for key in actual}
            ceilings = dict(steps=24,source_tokens=40000,answer_positions=128,canvas_positions=64)
            require(all(0<=number<=ceilings[key] for key,number in residual.items()),
                    "charged fitting work exceeds retained updates and one interrupted update")
            value["interrupted_update_residual"] = residual
        calibration = stages["calibrate"]
        require(calibration["status"]=="passed" and calibration["actual_views"]==32
            and calibration["zero_projection_read_paths"]==list(ARMS)
            and calibration["independent_nonzero_read_paths"]==list(ARMS)
            and calibration["optimizer_updates"]==0
            and calibration["initial_fingerprint"]==calibration["final_fingerprint"],
            "the actual zero-update and nonzero-projection numerical qualifications differ")
        run.charge(asset_read_bytes=128*MIB,files=128)
        tokenizer = RealTokenizer(dict(asset_root=plan["asset_root"],settings=plan["inputs"]["settings"]))
        require(tokenizer.identity()==plan["tokenizer"],"the pinned tokenizer identity differs")
        tokenizer.vocab = len(tokenizer.inner)
        tokenizer.blocked = set(tokenizer.inner.all_special_ids)-set(tokenizer.eos_ids)
        fresh,ordinary = previous.raw_outcomes(root,run,plan,stages,old,tokenizer,attempts,
            pass_counts=EVALUATIONS,inputs=evaluation_inputs,extra_replay_fields=("spatial_state",))
        context = assemble(run,plan,run)
        tagged = diagnostics(root,run,plan,stages,context,old,tokenizer,attempts)
        def readonly_save(path,value,replace=False):
            require(Path(path).exists() and checked(reference(path,run),run)==json.loads(json.dumps(value,allow_nan=False)),
                    "read-only independent report regeneration differs")
        run.save = readonly_save
        recount = FunctionType(comparison.__code__,dict(comparison.__globals__,assemble=lambda *_:context),comparison.__name__)
        regenerated = recount(run,plan,run)
        require(regenerated=={key:value for key,value in stages["compare"].items() if key!="attempt"},
                "the complete independently regenerated comparison publication differs")
        report = checked(stages["compare"]["report"],run)
        operation_checks = {name:operation_recount(context.rows[name],context.operation,
            previous.read_result(ref,run),plan["eos_ids"]) for key,ref in report["summaries"].items()
            if key.startswith("operations/") for name in (key.removeprefix("operations/"),)}
        require(report["base_qwen"]["reused_passes"]==1642 and report["base_qwen"]["fresh_passes"]==0
            and report["new_passes"]==len(fresh)==9852 and report["diagnostic_passes"]==sum(DIAGNOSTICS.values())==5418
            and report["raw_passes"]==58186 and not report["architecture_attribution"]
            and not report["independent_confirmation"] and not report["decisions"]["scaling_authorized"]
            and not torch.cuda.is_initialized() and previous.closure(root,run,jobs=JOBS)==(plan_ref,guard),
            "the closed census, base control, inference scope or scaling status differs")
        result = write(root/"evaluation-audit.json",dict(status="passed",plan=plan_ref,report=stages["compare"]["report"],
            guard=guard,binding=binding_ref,source_sha256=source,helper_dependencies=dependencies,
            owners=attempts,services=services,counter_owners={key:dict(value) for key,value in owners.items()},
            counters=consumed,exports=exports,training=training,fresh_measurements=ordinary,diagnostic_measurements=tagged,
            independent_operation_recounts=operation_checks,base_qwen=report["base_qwen"],new_passes=9852,
            diagnostic_passes=5418,model_calls=0,generated_code_executions=0,independent_confirmation=False,
            actual=dict(meter.used)),budget=run)
        meter.record["result"] = result
        meter.durable()
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--execute",action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.output) if args.execute else dict(status="planned",model_work=False,policy=POLICY)))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
