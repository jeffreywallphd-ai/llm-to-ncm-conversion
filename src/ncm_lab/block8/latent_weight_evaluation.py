"""Fresh paired confirmation, causal retention and all-block development oracles."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_inference import backbone_calls
from ncm_lab.block8.coverage_evaluation import (
    confirmation_guard,
    panel_rows,
    outcome,
    summary,
    checked_case,
    suppression,
    read_cases,
    paired_effect,
    evaluate,
)
from ncm_lab.block8.coverage_scaling_inference import POLICY, causal_generate
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.runtime.io import canonical_hash, read, reference


def load(run, plan, policy, label):
    from ncm_lab.block8.latent_weight_study import result

    confirmation_guard(run.root, plan, policy)
    selected = result(run.root, label, plan) if label != "initial" else None
    checkpoint = selected["export"] if selected else plan["checkpoint"]
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    with torch.inference_mode(False):
        model, tokenizer = warm_model(dict(checkpoint=checkpoint, dataset=plan["original_dataset"]), settings)
    model.requires_grad_(False).eval()
    fingerprint = model_fingerprint(model, run.meter.check)
    expected = (
        read(runtime.checked(selected["evaluations"][-1]))["weights_sha256"]
        if selected
        else plan["expected_initial_fingerprint"]
    )
    if fingerprint != expected:
        raise ValueError("fixed latent endpoint fingerprint changed")
    return model, tokenizer, settings, checkpoint, fingerprint


@torch.inference_mode()
def native(run, plan, policy, label):
    model, tokenizer, _, checkpoint, _ = load(run, plan, policy, label)
    ref = evaluate(
        run,
        model,
        tokenizer,
        plan,
        policy,
        "confirm_" + label,
        0 if label == "initial" else policy.steps,
        panels=("confirm", "confirm_retention"),
    )
    return dict(evaluation=ref, checkpoint=checkpoint, optimizer_updates=0, artifacts=[ref])


@torch.inference_mode()
def causal(run, plan, policy, label):
    model, tokenizer, settings, checkpoint, fingerprint = load(run, plan, policy, label)
    stamp = parameter_stamp(model)
    blocked = suppression(model, tokenizer, plan["eos_ids"])
    refs = []
    summaries = {}
    for panel in ("confirm", "confirm_retention"):
        values = []
        rows = panel_rows(plan, panel)
        for index, row in enumerate(rows, 1):
            path = run.root / "cases" / ("causal_" + label) / (row["id"] + ".json")
            contract = canonical_hash(
                [run.plan_ref, checkpoint, POLICY, "causal", row, policy.generation_cap]
            )
            if path.exists():
                value = checked_case(path, contract)
            else:
                with backbone_calls(model.backbone) as observed:
                    generated = causal_generate(
                        model.backbone,
                        row["prompt_ids"],
                        policy.generation_cap,
                        plan["eos_ids"],
                        blocked,
                        settings["data"]["max_context_tokens"],
                        run.charge,
                    )
                if observed["calls"] != generated["backbone_calls"]:
                    raise ValueError("actual causal calls differ")
                value = outcome(row, generated, tokenizer, plan, run, 1, 0)
                run.save(path, dict(contract=contract, row=value, sha256=canonical_hash(value)))
            values.append(value)
            refs.append(reference(path))
            run.event("evaluation_case", panel=panel, completed=index, total=len(rows), model_label=label)
        summaries[panel] = {"1": summary(values)}
    if parameter_stamp(model) != stamp or any(
        p.requires_grad or p.grad is not None for p in model.parameters()
    ):
        raise ValueError("causal evaluation changed frozen state")
    path = run.path / "evaluation.json"
    run.save(
        path,
        dict(
            plan=run.plan_ref,
            cases=refs,
            summaries=summaries,
            weights_sha256=fingerprint,
            inference_policy=POLICY,
        ),
    )
    return dict(
        evaluation=reference(path), checkpoint=checkpoint, optimizer_updates=0, artifacts=[reference(path)]
    )


@torch.inference_mode()
def oracle(run, plan, policy, label):
    model, tokenizer, _, checkpoint, fingerprint = load(run, plan, policy, label)
    stamp = parameter_stamp(model)
    blocked = suppression(model, tokenizer, plan["eos_ids"])
    records = {r["id"]: r for r in read(runtime.checked(plan["corpus"]))["records"]}
    refs = []
    for index, key in enumerate(plan["oracle_ids"], 1):
        row = records[key]
        if row["split"] != "dev":
            raise ValueError("all-block oracle is confined to fixed reused development")
        contract = canonical_hash([run.plan_ref, checkpoint, "all_block_oracle", row])
        path = run.root / "oracles" / label / (key + ".json")
        if path.exists():
            checked_case(path, contract)
        else:
            views = []
            for start in range(0, len(row["answer_ids"]), 8):
                answer = row["answer_ids"][start : start + 8]
                ids = torch.tensor(
                    [row["prompt_ids"] + row["answer_ids"][:start]], device=next(model.parameters()).device
                )
                run.charge(source=ids.shape[1] + 8, answer=len(answer), canvas=8, steps=1)
                with sdpa_kernel(SDPBackend.MATH), physical_updates(model), backbone_calls(model) as observed:
                    output = model(ids, torch.ones_like(ids, dtype=torch.bool))
                if observed["calls"] != 1 or output.answer_states.shape[:2] != (1, 8):
                    raise ValueError("one traversal/all32/physical8 oracle required")
                logits = model.backbone.lm_head(output.answer_states[0, : len(answer)]).float()
                truth = torch.tensor(answer, device=ids.device)
                ce = F.cross_entropy(logits, truth, reduction="none")
                if not bool(logits.isfinite().all()):
                    raise ValueError("finite oracle logits required")
                raw_predictions = logits.argmax(-1).tolist()
                logits[:, blocked] = -torch.inf
                predictions = logits.argmax(-1).tolist()
                views.append(
                    dict(
                        start=start,
                        true_length=len(answer),
                        terminal=start + len(answer) == len(row["answer_ids"]),
                        middle=start > 0 and start + len(answer) < len(row["answer_ids"]),
                        slots=[
                            dict(
                                slot=i + 1,
                                label=t,
                                prediction=p,
                                raw_prediction=q,
                                correct=p == t,
                                token_ce=float(c),
                                is_eos=t in plan["eos_ids"],
                            )
                            for i, (t, p, q, c) in enumerate(
                                zip(answer, predictions, raw_predictions, ce, strict=True)
                            )
                        ],
                    )
                )
            value = dict(
                id=key,
                group_id=row["group_id"],
                family=row["family"],
                views=views,
                weights_sha256=fingerprint,
                scope="Gold-prefix oracle only; labels/future lengths external; no generation repair or fresh-test feedback",
            )
            run.save(path, dict(contract=contract, row=value, sha256=canonical_hash(value)))
        refs.append(reference(path))
        run.event("oracle_case", completed=index, total=len(plan["oracle_ids"]), model_label=label)
    if parameter_stamp(model) != stamp:
        raise ValueError("oracle changed frozen parameters")
    path = run.path / "oracle.json"
    run.save(path, dict(plan=run.plan_ref, cases=refs, weights_sha256=fingerprint))
    return dict(oracle=reference(path), artifacts=[reference(path)], optimizer_updates=0)


def compare(run, plan, policy):
    from ncm_lab.block8.latent_weight_study import result, ARMS

    confirmation_guard(run.root, plan, policy)
    labels = ("initial", *ARMS)
    native_values = {a: result(run.root, "confirm_" + a, plan) for a in labels}
    causal_values = {a: result(run.root, "causal_" + a, plan) for a in labels}
    if not all(native_values.values()) or not all(causal_values.values()):
        raise ValueError("all fixed native/causal panels required")
    n = {
        a: {p: read_cases(native_values[a]["evaluation"], p, 8) for p in ("confirm", "confirm_retention")}
        for a in labels
    }
    c = {
        a: {p: read_cases(causal_values[a]["evaluation"], p, 1) for p in ("confirm", "confirm_retention")}
        for a in labels
    }

    def effect(left, right, panel):
        return paired_effect(left, right, panel_rows(plan, panel), policy, run.charge)

    primary = effect(n["expanded"]["confirm"], n["replay"]["confirm"], "confirm")
    changes = {}
    for a in ARMS:
        changes[a] = {
            mode: {
                panel: effect(values[a][panel], values["initial"][panel], panel)
                for panel in ("confirm", "confirm_retention")
            }
            for mode, values in (("native", n), ("causal", c))
        }
    gaps = {a: effect(n[a]["confirm"], c[a]["confirm"], "confirm") for a in labels}
    fresh_rows = [r for r in panel_rows(plan, "confirm_retention") if r["origin"] == "fresh_parameters"]
    if len(fresh_rows) != 15 * policy.retention_per_family:
        raise ValueError("exact fresh-only fifteen-family retention subset required")
    fresh_ids = {r["id"] for r in fresh_rows}
    fresh_changes, fresh_summaries = {}, {}
    for a in labels:
        fresh_summaries[a] = {}
        if a in ARMS:
            fresh_changes[a] = {}
        for mode, values in (("native", n), ("causal", c)):
            selected = {k: v for k, v in values[a]["confirm_retention"].items() if k in fresh_ids}
            fresh_summaries[a][mode] = summary(list(selected.values()))
            if a in ARMS:
                initial = {k: v for k, v in values["initial"]["confirm_retention"].items() if k in fresh_ids}
                fresh_changes[a][mode] = paired_effect(selected, initial, fresh_rows, policy, run.charge)
    promising = (
        primary["difference"] >= 0.05
        and primary["interval"][0] > 0
        and changes["expanded"]["native"]["confirm_retention"]["interval"][0] >= -0.05
        and all(
            changes["expanded"]["causal"][p]["interval"][0] >= -0.05 for p in ("confirm", "confirm_retention")
        )
        and all(fresh_changes["expanded"][mode]["interval"][0] >= -0.05 for mode in ("native", "causal"))
    )
    summaries = {
        a: dict(
            native=read(runtime.checked(native_values[a]["evaluation"]))["summaries"],
            causal=read(runtime.checked(causal_values[a]["evaluation"]))["summaries"],
        )
        for a in labels
    }
    value = dict(
        **{plan.get("design", {}).get("primary_result_key", "primary_low_minus_current"): primary},
        changes_from_common_initial=changes,
        fresh_short_changes_from_common_initial=fresh_changes,
        fresh_short_summaries=fresh_summaries,
        retention_composition=dict(
            total=16 * policy.retention_per_family,
            fresh=15 * policy.retention_per_family,
            reused_code_add=policy.retention_per_family,
        ),
        native_minus_same_backbone_causal=gaps,
        promising_for_seed_replication=promising,
        automatic_winner=None,
        summaries=summaries,
        optimizer_steps_each=policy.steps,
        paired_exposure=plan["draw_audit"],
        scope="One seed/arm; paired family-stratified conversation intervals exclude training-seed variance. Short retention mixes15 fresh families and explicitly reused code_add holdouts; fresh-only results are separate. Synthetic shared families; no broad quality/novelty/speed claim.",
    )
    path = run.path / "report.md"
    lines = [
        "# " + plan.get("design", {}).get("report_title", "Full-hierarchy latent-weight pilot"),
        "",
        "| Panel / metric | Common initial | "
        + plan.get("design", {}).get("arm_labels", {}).get("replay", "Current0.1")
        + " | " + plan.get("design", {}).get("arm_labels", {}).get("expanded", "Low0.01") + " |",
        "| --- | ---: | ---: | ---: |",
    ]
    for panel in ("confirm", "confirm_retention"):
        for mode, width in (("native", "8"), ("causal", "1")):
            samples = [summaries[a][mode][panel][width] for a in labels]
            lines.append(
                f"| {panel}/{mode} | "
                + " | ".join(f"{s['complete_correct']}/{s['examples']}" for s in samples)
                + " |"
            )
    for mode in ("native", "causal"):
        samples = [fresh_summaries[a][mode] for a in labels]
        lines.append(
            "| fresh_short/"
            + mode
            + " | "
            + " | ".join(f"{s['complete_correct']}/{s['examples']}" for s in samples)
            + " |"
        )
    lines.extend(
        [
            "",
            f"Primary:{primary['difference'] * 100:.2f}pp;95% case interval[{primary['interval'][0] * 100:.2f},{primary['interval'][1] * 100:.2f}]pp.",
            "",
            value["scope"],
            "",
        ]
    )
    run.markdown(path, "\n".join(lines))
    value.update(report=reference(path), artifacts=[reference(path)])
    return value


def execute(run, plan, policy, name):
    if name == "compare":
        return compare(run, plan, policy)
    kind, label = name.split("_", 1)
    if label not in ("initial", "replay", "expanded"):
        raise ValueError("fixed latent endpoint required")
    return {"confirm": native, "causal": causal, "oracle": oracle}[kind](run, plan, policy, label)
