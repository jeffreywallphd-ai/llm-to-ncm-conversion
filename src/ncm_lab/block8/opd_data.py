"""Sealed matched views, bounded native rollouts and frozen full-distribution targets."""

import os
from pathlib import Path
import random
import uuid

import torch

from ncm_lab.block8.data import BlockDataset
from ncm_lab.block8.model import generate
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.pilot_data import PilotData
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.targets import TARGETS, TensorStore
from ncm_lab.block8.training import load_codec
from ncm_lab.runtime.io import canonical_hash, read, reference
from ncm_lab.stage1.io import account
from ncm_lab.teacher.model import load_original, prediction_states
from ncm_lab.training.checkpoints import CheckpointReader


def open_data(plan, settings):
    base = BlockDataset(checked(plan["dataset"]), settings)
    targets = TensorStore(checked(plan["targets"]), settings, base, TARGETS)
    try:
        data = PilotData(Path(checked(plan["pool_plan"])).parent, "control", base, targets)
        if reference(data.path) != plan["pool_data"]:
            raise ValueError("OPD reference pool changed")
        prepared = read(checked(plan["prepared"]))
        if data.manifest["pairs"] != prepared["pairs"] or len(data.ids["train"]) != plan["pool_examples"]:
            raise ValueError("OPD reference pool is incomplete")
        return base, targets, data
    except BaseException:
        targets.close()
        base.close()
        raise


def rollout_blocks(policy, step):
    index = 0 if step <= policy.curriculum_first else 1 if step <= policy.curriculum_second else 2
    return policy.rollout_blocks[index]


def make_views(data, policy):
    """Draws are sealed before execution; no observed outcomes influence selection."""
    parents = {key: data.parent(key) for key in data.ids["train"]}
    keys = list(parents)
    order = sorted(keys, key=lambda k: canonical_hash([policy.seed, k]))
    terminal_count = policy.overfit_views // 2
    if len(order) < policy.overfit_views:
        raise ValueError("insufficient distinct overfit conversations")
    first = [key for key in order if len(parents[key].answer_ids) > 8][:terminal_count]
    terminals = [key for key in order if key not in first][:terminal_count]
    if len(first) != terminal_count or len(terminals) != terminal_count:
        raise ValueError("insufficient distinct complete first/terminal overfit views")
    views = [
        dict(parent=key, start=(len(parents[key].answer_ids) - 1) // 8 * 8, role="terminal")
        for key in terminals
    ]
    views += [dict(parent=key, start=0, role="first") for key in first]
    rng = random.Random(policy.seed)
    draws = []
    for step in range(1, policy.steps + 1):
        blocks = rollout_blocks(policy, step)
        for micro in range(policy.accumulation):
            role = (
                "terminal_anchor" if micro % 4 == 0 else "reference_anchor" if micro % 4 == 1 else "distill"
            )
            eligible = [
                k
                for k in keys
                if role == "terminal_anchor"
                or (len(parents[k].answer_ids) - 1) // 8 >= (blocks if role == "distill" else 1)
            ]
            if not eligible:
                raise ValueError("no parent supports the sealed rollout curriculum")
            key = eligible[rng.randrange(len(eligible))]
            nonterminal = (len(parents[key].answer_ids) - 1) // 8
            quantile = rng.random()
            start = (
                (len(parents[key].answer_ids) - 1) // 8 * 8
                if role == "terminal_anchor"
                else int(quantile * (nonterminal - blocks + 1)) * 8
                if role == "distill"
                else int(quantile * nonterminal) * 8
            )
            draws.append(
                dict(
                    id=len(draws),
                    step=step,
                    micro=micro,
                    role=role,
                    parent=key,
                    start=start,
                    relative_offset=quantile,
                    rollout_blocks=blocks if role == "distill" else 0,
                    parent_sha256=parents[key].identity,
                )
            )
    return views, draws


def scheduled(plan, start, end):
    return [row for row in plan["draws"] if start < row["step"] <= end]


def trajectory_path(root, arm, end):
    return Path(root) / "cache" / arm / f"chunk-{end:06d}" / "trajectories.json"


def final_rollout_block(context, result):
    """Keep the real final partial block and never invent tokens after EOS."""
    produced = result["token_ids"]
    if not 1 <= len(produced) <= 32:
        raise ValueError("bounded nonempty student rollout required")
    cut = (len(produced) - 1) // 8 * 8
    return context + produced[:cut], produced[cut:]


def collect(run, plan, settings, policy, arm, start, end):
    destination = trajectory_path(run.root, arm, end)
    source = (
        plan["pool_data"]
        if arm == "offline"
        else plan["checkpoint"]
        if start == 0
        else read(run.root / f"recovery-{arm}.json")["checkpoint"]
    )
    if destination.exists():
        saved = read(destination)
        if saved["plan"] != run.plan_ref or saved["chunk_start"] != start:
            raise ValueError("trajectory chunk contract changed")
        return dict(trajectories=reference(destination))
    model = None
    if arm == "onpolicy":
        model, tokenizer = warm_model(plan, settings)
        if start:
            reader = CheckpointReader(checked(source), check=run.meter.check)
            metadata = reader.materialize(reader.field("metadata"))
            if metadata["plan"] != run.plan_ref or metadata["arm"] != arm:
                raise ValueError("rollout recovery belongs to another experiment or arm")
            state = reader.materialize(reader.field("training"))
            if state["step"] != start:
                raise ValueError("rollout source is not the current completed student")
            reader.load_model(model)
        model.eval()
        suppressed = sorted(
            (set(tokenizer.all_special_ids) | set(range(len(tokenizer), model.backbone.config.vocab_size)))
            - set(plan["eos_ids"])
        )
    rows = []
    base, targets, data = open_data(plan, settings)
    try:
        for draw in scheduled(plan, start, end):
            if draw["role"] != "distill":
                continue
            parent = data.parent(draw["parent"])
            context = parent.prompt_ids + parent.answer_ids[: draw["start"]]
            record_path = destination.parent / f"query-{draw['id']:06d}.json"
            contract = canonical_hash([run.plan_ref, arm, source, draw])
            if record_path.exists():
                value = read(record_path)
                if value["contract"] != contract:
                    raise ValueError("committed rollout contract changed")
            else:
                if arm == "offline":
                    offset = draw["start"] + 8 * (draw["rollout_blocks"] - 1)
                    context, tokens = data.view(draw["parent"], offset)
                    actual = draw["rollout_blocks"]
                    result = None
                else:
                    result = generate(
                        model,
                        context,
                        dict(
                            max_new_tokens=8 * draw["rollout_blocks"],
                            max_blocks=draw["rollout_blocks"],
                            max_evaluation_examples=1,
                        ),
                        plan["eos_ids"],
                        max_context_tokens=len(context) + 8 * draw["rollout_blocks"],
                        suppressed_ids=suppressed,
                        charge=run.meter.charge,
                    )
                    context, tokens = final_rollout_block(context, result)
                    actual = result["blocks"]
                value = dict(
                    contract=contract,
                    draw=draw,
                    context=context,
                    tokens=tokens,
                    source=source,
                    source_step=start if arm == "onpolicy" else None,
                    requested_blocks=draw["rollout_blocks"],
                    actual_blocks=actual,
                    eos=bool(tokens and tokens[-1] in plan["eos_ids"]),
                    rollout=result,
                    scope="reference trajectory"
                    if arm == "offline"
                    else "greedy native student trajectory; no teacher repair",
                )
                run.save_json(record_path, value)
            if not value["context"] or not 1 <= len(value["tokens"]) <= 8:
                raise ValueError("invalid bounded teacher query")
            rows.append(reference(record_path))
            run.event(
                "rollout_query",
                arm=arm,
                completed=len(rows),
                total=(end - start) * policy.accumulation // 2,
                source_step=start,
                target_step=end,
            )
    finally:
        targets.close()
        base.close()
    run.save_json(
        destination,
        dict(
            plan=run.plan_ref,
            arm=arm,
            source=source,
            chunk_start=start,
            source_step=start if arm == "onpolicy" else None,
            end=end,
            queries=rows,
            maximum_policy_lag=policy.refresh_steps,
            teacher_or_verifier_used_in_rollout=False,
        ),
    )
    return dict(trajectories=reference(destination))


def save_tensor(run, path, value):
    size = sum(v.numel() * v.element_size() for v in value.values()) + 65536
    run.meter.check_disk(size)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.rename(run.path / (path.name + ".unpublished-" + uuid.uuid4().hex))
    with account(run.meter, temporary, size):
        with temporary.open("xb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def label(run, plan, settings, policy, arm, start, end):
    trajectories = read(trajectory_path(run.root, arm, end))
    if trajectories["plan"] != run.plan_ref or trajectories["chunk_start"] != start:
        raise ValueError("teacher-label source chunk changed")
    destination = trajectory_path(run.root, arm, end).with_name("labels.json")
    if destination.exists():
        value = read(destination)
        if value["trajectories"] != reference(trajectory_path(run.root, arm, end)):
            raise ValueError("teacher label manifest changed")
        for item in value["labels"]:
            checked(item["label"])
        return dict(labels=reference(destination))
    base, targets, data = open_data(plan, settings)
    try:
        codec, receipt = load_codec(
            checked(plan["codec"]), settings, base, settings["device"], run.meter.check
        )
        teacher = load_original(
            settings["model"],
            settings["device"],
            getattr(torch, settings["features"]["teacher_dtype"]),
            frozen=True,
        )
        if any(p.requires_grad for p in teacher.parameters()) or any(
            p.requires_grad for p in codec.parameters()
        ):
            raise ValueError("OPD teacher and codec must remain frozen")
        rows = []
        for query_ref in trajectories["queries"]:
            query = read(checked(query_ref))
            key = canonical_hash([settings["model"], plan["codec"], query["context"], query["tokens"]])
            path = run.root / "cache" / arm / "labels" / f"{key}.json"
            contract = dict(
                context_sha256=canonical_hash(query["context"]),
                tokens_sha256=canonical_hash(query["tokens"]),
                teacher=plan["teacher"],
                codec=plan["codec"],
                alignment="P_minus_one_plus_token_index",
                precision="float32_full_vocabulary_log_probabilities_and_raw_codec_codes",
            )
            if path.exists():
                value = read(path)
                if value["contract"] != contract:
                    raise ValueError("cached teacher target contract changed")
                checked(value["tensors"])
            else:
                run.meter.charge(
                    source=len(query["context"]) + len(query["tokens"]) - 1,
                    answer=len(query["tokens"]),
                    canvas=len(query["tokens"]),
                    steps=1,
                )
                with torch.no_grad():
                    states = prediction_states(teacher, query["context"], query["tokens"])
                    log_probs = teacher.lm_head(states).float().log_softmax(-1).detach().cpu()
                    fine = codec.fine_codes(states.float()).detach().float().cpu()
                if not bool(log_probs.isfinite().all()) or not bool(fine.isfinite().all()):
                    raise ValueError("nonfinite frozen teacher target")
                tensor_path = path.with_suffix(".pt")
                save_tensor(run, tensor_path, dict(log_probs=log_probs, fine=fine))
                run.save_json(
                    path,
                    dict(
                        contract=contract,
                        tensors=reference(tensor_path),
                        length=len(query["tokens"]),
                        vocab=log_probs.shape[-1],
                        width=fine.shape[-1],
                        teacher_frozen=True,
                        codec_frozen=True,
                        scales=receipt["scales"],
                        teacher_entropy=float(-(log_probs.exp() * log_probs).sum(-1).mean()),
                    ),
                )
            rows.append(dict(query=query_ref, label=reference(path)))
            run.event(
                "teacher_target",
                arm=arm,
                completed=len(rows),
                total=len(trajectories["queries"]),
                target_step=end,
            )
        run.save_json(
            destination,
            dict(
                plan=run.plan_ref,
                trajectories=reference(trajectory_path(run.root, arm, end)),
                labels=rows,
                teacher_frozen=True,
                codec_frozen=True,
            ),
        )
        return dict(labels=reference(destination))
    finally:
        targets.close()
        base.close()


def load_labels(root, arm, end, plan_ref):
    path = trajectory_path(root, arm, end).with_name("labels.json")
    manifest = read(path)
    if manifest["plan"] != plan_ref:
        raise ValueError("teacher label plan differs")
    result = {}
    for row in manifest["labels"]:
        query = read(checked(row["query"]))
        target = read(checked(row["label"]))
        if target["contract"]["context_sha256"] != canonical_hash(query["context"]) or target["contract"][
            "tokens_sha256"
        ] != canonical_hash(query["tokens"]):
            raise ValueError("teacher target attached to another trajectory")
        result[query["draw"]["id"]] = (query, target)
    return result, reference(path)


def target_tensors(target, device):
    values = torch.load(checked(target["tensors"]), map_location="cpu", weights_only=True, mmap=True)
    if set(values) != {"log_probs", "fine"}:
        raise ValueError("invalid OPD teacher bundle")
    for name, shape in [
        ("log_probs", (target["length"], target["vocab"])),
        ("fine", (target["length"], target["width"])),
    ]:
        value = values[name]
        if (
            value.requires_grad
            or value.dtype != torch.float32
            or tuple(value.shape) != shape
            or not bool(value.isfinite().all())
        ):
            raise ValueError("invalid detached full-precision OPD targets")
    if not torch.allclose(values["log_probs"].logsumexp(-1), torch.zeros(target["length"]), atol=2e-5):
        raise ValueError("teacher probabilities are not normalized")
    return {k: v.to(device) for k, v in values.items()}
