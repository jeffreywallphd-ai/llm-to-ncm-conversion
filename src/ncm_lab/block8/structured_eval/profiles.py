"""Closed-owner checkpoint selection and lazy, measured inference adapters."""

from pathlib import Path
import os
import re
import time

from .runtime import InferenceLease, admit_cpu, canonical, checked, read, reference

PIN = "b968826d9c46dd6066d109eabc6255188de91218"
POLICY = "native_and_causal_uncached_math_sdpa_v1"


def publication(root, job, required_step, budget=None, require_study_completed=True):
    root = Path(root).resolve()
    if require_study_completed and read(root / "status.json", budget).get("status") != "completed":
        raise FileNotFoundError("required study is not completed: " + str(root))
    plan = read(root / "plan.json", budget)
    plan_ref = reference(root / "plan.json", budget)
    wrapper = read(root / f"results-{job}.json", budget)
    value = wrapper["result"]
    if wrapper["plan_identity"] != plan["identity"] or canonical(value) != wrapper["sha256"]:
        raise ValueError("closed publication integrity changed")
    owner = value["attempt"]
    if Path(owner).name != owner or Path(job).name != job:
        raise ValueError("invalid closed owner")
    receipt_ref = reference(root / "attempts" / job / owner / "receipt.json", budget)
    receipt = checked(receipt_ref, budget)
    if (receipt.get("status") != "completed" or receipt.get("plan") != plan_ref
            or receipt.get("result") != reference(root / f"results-{job}.json", budget)):
        raise ValueError("publication lacks matching completed owner")
    if value.get("completed_steps") != required_step or value.get("selection") != "fixed endpoint":
        raise ValueError("only registered fixed completed endpoints are accepted")
    export = checked(value["export"], budget)
    export_path = Path(value["export"]["manifest"]).resolve()
    if not export_path.is_relative_to(root / "attempts" / job / owner):
        raise ValueError("export is not owned by the completed attempt")
    if (export.get("schema") != "hierarchical_block8_generator_export_v1"
            or export.get("selected_step") != required_step
            or canonical(export["metadata"]) != export["identity"]):
        raise ValueError("fixed hierarchical export metadata required")
    evaluation = checked(value["evaluations"][-1], budget)
    if evaluation.get("step") != required_step:
        raise ValueError("final evaluation and fixed endpoint differ")
    if export["metadata"].get("initial") != plan.get("checkpoint"):
        raise ValueError("endpoint common-start provenance differs")
    return dict(export=value["export"], fingerprint=evaluation["weights_sha256"],
                owner=receipt_ref, publication=reference(root / f"results-{job}.json", budget),
                plan=plan_ref, selected_step=required_step,
                continuity=dict(evaluation=value["evaluations"][-1], summaries=evaluation["summaries"],
                                scope="Historical task-specific dev/retention; not broad language equivalence"))


def resolve(config, budget=None):
    settings = checked(config["settings"], budget)
    spec = settings["model"]
    if (spec.get("fixture") or spec.get("model_id") != "Qwen/Qwen3-8B"
            or spec.get("revision") != PIN or spec.get("tokenizer_revision") != PIN or spec.get("thinking")):
        raise ValueError("original pinned non-thinking Qwen3-8B required")
    profiles, pending, tokenizers = [], [], []
    for choice in config["models"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", choice["name"]):
            raise ValueError("safe profile name required")
        if choice["kind"] == "original":
            if choice["modes"] != ["causal"]:
                raise ValueError("original model has only causal AR mode")
            profile = dict(name=choice["name"], kind="original", model_spec=spec,
                           settings=config["settings"], continuity=None)
        elif choice["kind"] == "adapted":
            try:
                selected = publication(choice["root"], choice["job"], choice["required_step"], budget)
            except FileNotFoundError as exc:
                pending.append(dict(model=choice["name"], reason=str(exc)))
                continue
            if choice.get("expected_fingerprint") and choice["expected_fingerprint"] != selected["fingerprint"]:
                raise ValueError("required starting fingerprint differs")
            export = checked(selected["export"], budget)
            meta = export["metadata"]
            training = choice.get("required_training")
            if training is not None and choice.get("role") != "task_adapted":
                raise ValueError("training binding requires explicit task-adapted role")
            if choice.get("role", "reference") == "task_adapted":
                if training is None or meta.get("structured_training") != training:
                    raise ValueError("task-adaptation claim lacks exact training publication binding")
                training_data = checked(training, budget)
                if (training_data.get("schema") != "ncm_structured_training_data_v1"
                        or training_data.get("fixture") is not False
                        or not training_data.get("records")
                        or any(r["split"] != "train" for r in training_data["records"])):
                    raise ValueError("task adaptation must bind real training-only roots")
            if meta["model_spec"] != spec:
                raise ValueError("adapted/original backbone identity differs")
            arch = meta["architecture"]
            if arch.get("canvas") != 8 or len(arch.get("resolutions", [])) != 32:
                raise ValueError("adapter supports physical8/all32 only; larger canvases need validated adapters")
            if choice["modes"] != ["native", "causal"]:
                raise ValueError("both native and same-weights causal modes are required")
            tokenizers.append(export["tokenizer_files"])
            profile = dict(name=choice["name"], kind="adapted", settings=config["settings"],
                           task_adaptation_proven=training is not None, training_dataset=training,
                           architecture=arch, **selected)
        else:
            raise ValueError("unknown model profile kind")
        for mode in choice["modes"]:
            profiles.append(dict(profile, id=choice["name"] + "-" + mode, mode=mode,
                                 physical_canvas=8 if mode == "native" else 0,
                                 commit_tokens=8 if mode == "native" else 1))
    if tokenizers and any(v != tokenizers[0] for v in tokenizers):
        raise ValueError("adapted tokenizers differ across required models")
    if len({p["id"] for p in profiles}) != len(profiles):
        raise ValueError("duplicate profile IDs")
    return profiles, pending


class RealTokenizer:
    """Tokenizer-only execution is explicit; plan-only never imports transformers."""
    fixture = False

    def __init__(self, config):
        admit_cpu(required_bytes=512 * 1024**2)
        # The source checkout and the pinned asset checkout are different on
        # this host. Resolve cached relative model paths against the declared
        # asset root, as the actual model executor does, before loading tokens.
        os.environ["NCM_REPO_ROOT"] = config["asset_root"]
        from ncm_lab.teacher.model import load_tokenizer

        self.inner = load_tokenizer(checked(config["settings"])["model"])
        self.eos_ids = checked(config["settings"])["model"]["eos_ids"]

    def prompt(self, text):
        from ncm_lab.data.tokenization import prompt_tokens

        return prompt_tokens(self.inner, text)

    def answer(self, text):
        return self.inner.encode(text, add_special_tokens=False) + [self.eos_ids[0]]

    def identity(self):
        return dict(kind="pinned_Qwen_tokenizer", revision=PIN,
                    template_sha256=canonical(self.inner.chat_template), eos_ids=self.eos_ids,
                    vocab_sha256=canonical(self.inner.get_vocab()), non_thinking=True)


class RealBackend:
    """One frozen model at a time. generate receives only prompt IDs and a cap."""
    fixture = False

    def __init__(self, profile, plan, budget, *, tensor_fixture=False):
        self.fixture = tensor_fixture
        if tensor_fixture:
            if plan.get("fixture") is not True:
                raise ValueError("tiny tensor fixtures cannot enter a real plan")
        else:
            admit_cpu(required_bytes=32 * 1024**3, reserve_bytes=4 * 1024**3)
        import torch
        from ncm_lab.block8.curriculum_training import model_fingerprint
        from ncm_lab.block8.training import load_export
        from ncm_lab.teacher.model import load_original, load_tokenizer

        self.torch, self.profile, self.plan, self.budget = torch, profile, plan, budget
        settings = checked(profile["settings"], budget)
        if bool(settings["model"].get("fixture")) != tensor_fixture:
            raise ValueError("real/tiny tensor model source scope differs")
        if not tensor_fixture and (settings["dtype"] != "bfloat16" or settings["device"] != "cuda"):
            raise ValueError("validated BF16 CUDA correctness cohort required")
        # Conservative declared bound includes asset verification/loading passes;
        # the sharded loader independently verifies every actual payload hash.
        budget.charge(asset_read_bytes=128 * 1024**3 if not tensor_fixture else 16 * 1024**2)
        self.started = time.monotonic()
        if not tensor_fixture and not torch.cuda.is_available():
            raise ValueError("real evaluation requires CUDA; no CPU fallback")
        if not tensor_fixture:
            torch.cuda.reset_peak_memory_stats()
        device, dtype = ("cpu", torch.float32) if tensor_fixture else ("cuda", torch.bfloat16)
        load_admission = None
        if "short_goal" in plan and not tensor_fixture:
            from functools import partial
            from ncm_lab.block8.short_goal_storage import cold_load_admission

            load_admission = partial(cold_load_admission, budget.run, plan)
        if "spatial_state" in plan and not tensor_fixture:
            from functools import partial
            from ncm_lab.block8.spatial_state_storage import cold_load_admission

            load_admission = partial(cold_load_admission, budget.run, plan)
        if profile["kind"] == "original":
            load_options = {} if load_admission is None else dict(load_admission=load_admission)
            self.model = load_original(profile["model_spec"], device, dtype, frozen=True, **load_options)
            self.tokenizer = load_tokenizer(profile["model_spec"])
        else:
            if "early_separation" in plan and not tensor_fixture:
                from functools import partial
                from ncm_lab.block8.separation_storage import cold_load_admission

                load_admission = partial(cold_load_admission, budget.run, plan)
            load_options = {} if load_admission is None else dict(load_admission=load_admission)
            self.model, self.tokenizer, _ = load_export(profile["export"]["manifest"], device, check=budget.check,
                                                        **load_options)
            if self.model.architecture.to_dict() != profile["architecture"]:
                raise ValueError("loaded physical hierarchy differs from planned profile")
        self.model.requires_grad_(False).eval()
        module = getattr(self.model, "relations", None)
        if module is not None and module.specification() != profile.get("relation_module"):
            raise ValueError("the learned-relation endpoint requires its explicit versioned profile contract")
        module = getattr(self.model, "prefix_scan", None)
        if (module is not None) != (profile.get("prefix_scan") is not None) or (
                module is not None and module.specification() != profile["prefix_scan"]):
            raise ValueError("the affine-prefix endpoint requires its exact explicit route contract")
        module = getattr(self.model, "answer_separation", None)
        if (module is not None) != (profile.get("answer_separation") is not None) or (
                module is not None and module.specification() != profile["answer_separation"]):
            raise ValueError("the answer geometry requires its exact versioned inference contract")
        module = getattr(self.model, "spatial_state", None)
        if (module is not None) != (profile.get("spatial_state") is not None) or (
                module is not None and module.specification() != profile["spatial_state"]):
            raise ValueError("the spatial-state endpoint requires its exact explicit inference contract")
        module = getattr(self.model, "slot_queries", None)
        if (module is not None) != (profile.get("slot_queries") is not None) or (
                module is not None and module.specification() != profile["slot_queries"]):
            raise ValueError("the slot-query endpoint requires its exact versioned inference contract")
        actual = model_fingerprint(self.model, budget.check)
        if profile.get("fingerprint") and actual != profile["fingerprint"]:
            raise ValueError("loaded fixed endpoint fingerprint differs")
        self.fingerprint = actual
        budget.durable()
        self.load_seconds = time.monotonic() - self.started
        inner = self.model.backbone if hasattr(self.model, "backbone") else self.model
        self.eos = plan["tokenizer"]["eos_ids"]
        self.blocked = sorted((set(self.tokenizer.all_special_ids)
                              | set(range(len(self.tokenizer), inner.config.vocab_size))) - set(self.eos))
        if canonical(self.tokenizer.chat_template) != plan["tokenizer"]["template_sha256"]:
            raise ValueError("loaded tokenizer template differs from sealed tokenization")
        if canonical(self.tokenizer.get_vocab()) != plan["tokenizer"]["vocab_sha256"]:
            raise ValueError("loaded tokenizer vocabulary differs")

    def generate(self, prompt_ids, cap):
        from ncm_lab.block8.relation_work import observed as relation_observed
        from ncm_lab.block8.prefix_work import evaluation_observed as prefix_observed
        from ncm_lab.block8.separation_work import evaluation_observed as separation_observed
        from ncm_lab.block8.short_goal_work import evaluation_observed as original_observed
        from ncm_lab.block8.commitment_inference import backbone_calls
        from ncm_lab.block8.coverage_scaling_inference import causal_generate, generate_committing
        from ncm_lab.block8.mechanism import parameter_stamp
        from ncm_lab.block8.transfer_evaluation import hierarchy

        torch = self.torch
        lease = InferenceLease(self.budget, len(prompt_ids), cap,
                               8 if self.profile["mode"] == "native" else 1)
        before = parameter_stamp(self.model)
        if not self.fixture:
            torch.cuda.synchronize()
        started = time.monotonic()

        def charge(source=0, answer=0, canvas=0, steps=0):
            lease.charge(source=source, answer=answer, canvas=canvas, steps=steps)

        with torch.inference_mode(), original_observed(self) as original_work, separation_observed(self) as separation_work, prefix_observed(self) as prefix_work, backbone_calls(self.model) as counted, relation_observed(
                self, prompt_ids, cap // 8 if self.profile["mode"] == "native" else cap) as operation_work:
            if self.profile["mode"] == "native":
                with hierarchy(self.model) as observed:
                    generated = generate_committing(self.model, prompt_ids,
                        dict(max_new_tokens=cap, max_blocks=cap//8), self.eos,
                        commit_tokens=8, max_context_tokens=self.plan["max_context_tokens"],
                        suppressed_ids=self.blocked, charge=charge)
                if observed != list(enumerate(self.model.architecture.resolutions)) * generated["blocks"]:
                    raise ValueError("every proposal must run the actual32 hierarchy updates")
            else:
                inner = self.model.backbone if hasattr(self.model, "backbone") else self.model
                generated = causal_generate(inner, prompt_ids, cap, self.eos, self.blocked,
                                            self.plan["max_context_tokens"], charge)
        if not self.fixture:
            torch.cuda.synchronize()
        if generated["backbone_calls"] != counted["calls"] or parameter_stamp(self.model) != before:
            raise ValueError("actual traversal count/frozen-state invariant failed")
        if generated["generation_policy"] != POLICY:
            raise ValueError("unregistered inference policy")
        if getattr(self.model, "prefix_scan", None) is not None and self.profile["mode"] == "native":
            generated["prefix_scan_work"] = dict(prefix_work)
        if getattr(self.model, "answer_separation", None) is not None and self.profile["mode"] == "native":
            generated["answer_separation_work"] = dict(separation_work)
        if original_work is not None:
            generated["original_native_work"] = dict(original_work["actual"])
            if "spatial_state" in original_work:
                generated["spatial_state_work"] = original_work["spatial_state"]
            if "slot_queries" in original_work:
                generated["slot_query_work"] = original_work["slot_queries"]
        generated.update(elapsed_seconds=time.monotonic()-started,
                         actual_first_layer_query_positions=counted["first_layer_query_positions"],
                         profile_peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if not self.fixture else 0,
                         profile_peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if not self.fixture else 0,
                         tensor_fixture=self.fixture)
        if getattr(self.model, "relations", None) is not None:
            generated["relation_work"] = dict(operation_work)
        return generated

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def close(self):
        self.model = None
        if not self.fixture:
            self.torch.cuda.empty_cache()
