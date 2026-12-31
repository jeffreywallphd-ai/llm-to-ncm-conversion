"""Owned trace reductions, shared resampling and complete free-outcome cells."""

from collections import Counter, defaultdict
import json
from hashlib import sha256
import statistics

from .interface_evaluation import EvaluationMeter
from .short_goal_bootstrap import FamilyBootstrap
from .short_goal_graph import SEED
from .structured_eval.runtime import canonical, checked, raw, reference


class AnalysisMeter:
    def __init__(self, run, budget, *, seed=SEED):
        self.run, self.budget = EvaluationMeter(run), budget
        self.bootstrap_seed = seed
        self.resampling = FamilyBootstrap(self,seed=seed)

    def check(self):
        self.budget.check()
        self.run.check()

    def charge(self, **work):
        self.budget.charge(**work)
        for key, count in work.items():
            if key in ("solver_nodes", "bootstrap_draws", "scalar_reductions"):
                self.run.run.reserve(key, count)
            else:
                self.run.charge(**{key: count})

    def paired_statistics(self, left, right, metadata, **options):
        # New reductions use the registered draw count even when an inherited
        # scorer supplies its historical default.
        options["resamples"] = self.resampling.draws
        return self.resampling.paired(left, right, metadata, **options)


def task_cells(rows, cases):
    """Use explicit applicability denominators for each scored quantity."""
    groups = defaultdict(list)
    for body in rows:
        if body["kind"] != "free":
            continue
        case = cases[body["record_id"]]
        encoding = body["encoding"]
        representation = case.get("spatial_input", {}).get("representation",
            "table" if "operation" in case else encoding)
        operation = case.get("operation", {})
        key = (case["suite"], case["role"], representation, case["difficulty"], operation.get("role", "legacy"))
        groups[key].append((body, case))
    result = []
    for key, entries in sorted(groups.items()):
        fields = defaultdict(list)
        by_root = defaultdict(list)
        errors, caps, stops = Counter(), Counter(), Counter()
        for body, case in entries:
            score, generation = body["score"], body["generation"]
            semantic = score.get("semantic", score.get("task_correct"))
            target = case["variants"][body["encoding"]]["answer_ids"]
            values = dict(syntax=score.get("syntax"), admitted=score.get("admitted"),
                semantic=semantic, complete=score.get("complete"), exact=score.get("exact"),
                genuine_eos=generation["eos_genuine"], censored=generation["censored"],
                token_exact=generation["token_ids"] == target,
                admitted_but_wrong=(bool(score["admitted"] and not score["complete"])
                                    if "admitted" in score else None))
            if case["suite"] == "maze":
                from .goal_state_statistics import individual_goal

                values["optimal"] = individual_goal(body, case)["optimal"]
            for field, value in values.items():
                fields[field].append(value)
            by_root[case["root_id"]].append(values)
            errors.update(score.get("errors", []))
            caps[str(case["cap"])] += 1
            stops[generation["stop_reason"]] += 1
        quantities = {field: dict(positive=sum(bool(value) for value in values if value is not None),
            supported=sum(value is not None for value in values),
            inapplicable=sum(value is None for value in values)) for field, values in sorted(fields.items())}
        root_counts = {}
        for field in quantities:
            supported = [values for values in by_root.values() if all(row.get(field) is not None for row in values)]
            root_counts[field] = dict(positive=sum(all(row[field] for row in values) for values in supported),
                                      supported=len(supported), inapplicable=len(by_root) - len(supported))
        result.append(dict(task=key[0], role=key[1], representation=key[2], difficulty=key[3],
            operation_role=key[4], queries=len(entries), roots=len(by_root),
            quantities=quantities, whole_root_quantities=root_counts,
            caps=dict(caps), stopping=dict(stops), failures=dict(errors)))
    return result


def training_trace(run, arm, budget, *, trace_key="short_goal_training", expected_exposure=(65468, 2752),
                   max_trace_bytes=16*1024**2):
    root = run.root / "attempts" / ("train_" + arm)
    paths = sorted(root.glob("*/metrics.jsonl"))
    if not 1 <= len(paths) <= 2:
        raise ValueError("the complete bounded fitted trace owners are required")
    rows, refs, owners = {}, [], []
    for path in paths:
        config_ref = reference(path.parent / "resolved_config.json", budget)
        owner = checked(config_ref, budget)
        if owner["plan"] != run.plan_ref or owner["name"] != "train_" + arm:
            raise ValueError("a fitted trace has a different plan or scientific role")
        data = raw(path, limit=max_trace_bytes, budget=budget)
        ref = dict(schema="native_reference_v1", manifest=str(path.resolve()), sha256=sha256(data).hexdigest())
        for line in data.splitlines():
            value = json.loads(line)
            step = value["step"]
            if type(step) is not int or not 1 <= step <= 1280:
                raise ValueError("a fitted trace contains an unregistered update")
            scientific = {key: item for key, item in value.items() if key != "progress"}
            if step in rows and {key: item for key, item in rows[step].items() if key != "progress"} != scientific:
                raise ValueError("a repeated fitting update changed its exact scientific trace")
            rows[step] = value
        refs.append(ref)
        owners.append(config_ref)
    if set(rows) != set(range(1, 1281)):
        raise ValueError("all 1280 fixed completed updates must appear in the owned trace")
    windows, total_views, total_native = {}, 0, 0
    for quarter in range(4):
        chosen = [rows[step] for step in range(320 * quarter + 1, 320 * (quarter + 1) + 1)]
        views = [view for value in chosen for view in value[trace_key]["views"]]
        if len(views) != 2560:
            raise ValueError("a fitting quarter omitted supported views")
        total_views += len(views)
        native = sum(value[trace_key]["native_work"]["actual"].get("canvases", 0) for value in chosen)
        total_native += native
        expected_layers = [8 if arm == "causal" else 16] * 36
        if any(value[trace_key]["original_layer_execution"] != dict(
                forward=expected_layers, backward=expected_layers) for value in chosen):
            raise ValueError("a fitting trace lost an actual original-layer forward or checkpoint replay")
        groups = defaultdict(list)
        for view in views:
            operation = view.get("operation") or {}
            if operation and operation["quarter"] != quarter:
                raise ValueError("an operation view crossed its registered training quarter")
            groups[view["family"], operation.get("code", "rehearsal"), operation.get("public_goal", "legacy")].append(view)
        by_view = []
        for key, values in sorted(groups.items()):
            errors = [error for view in values for error in view["ce_by_slot"]]
            slots = {str(slot + 1): dict(labels=sum(len(view["ce_by_slot"]) > slot for view in values),
                sum_ce=sum(view["ce_by_slot"][slot] for view in values if len(view["ce_by_slot"]) > slot),
                correct=sum(view["correct"][slot] for view in values if len(view["correct"]) > slot))
                for slot in range(8)}
            by_view.append(dict(task=key[0], view=key[1], public_goal=key[2], views=len(values),
                labels=len(errors), mean_label_ce=sum(errors) / len(errors),
                terminal_labels=sum(view["terminal"] for view in values),
                exact_supported_views=sum(all(view["correct"]) for view in values), by_slot=slots))
        windows[str(quarter + 1)] = dict(first_step=320 * quarter + 1, last_step=320 * (quarter + 1),
            mean_update_losses={key: statistics.mean(value["losses"][key] for value in chosen)
                                for key in chosen[0]["losses"]},
            mean_preclip_norm=statistics.mean(value["gradient_norm"] for value in chosen),
            clipped_updates=sum(value["gradient_clip_factor"] < 1 for value in chosen),
            mean_group_gradient_norms={key: statistics.mean(value["gradient_norm_by_group"][key] for value in chosen)
                                       for key in chosen[0]["gradient_norm_by_group"]},
            mean_group_updates={key: {field: statistics.mean(
                value[trace_key]["parameter_update"]["by_group"][key][field] for value in chosen)
                for field in ("intended_fp32_l2", "stored_parameter_l2")}
                for key in chosen[0][trace_key]["parameter_update"]["by_group"]},
            native_canvases=native, task_views=by_view)
    if total_views != 10240 or total_native != (0 if arm == "causal" else 10240):
        raise ValueError("the complete native or independent causal training exposure changed")
    if (rows[1280]["supervised_positions"], rows[1280]["terminal_anchors"]) != expected_exposure:
        raise ValueError("the actual complete supported-label and terminal exposure differs")
    return dict(steps=1280, scientific_role=arm, trace_owners=owners, raw_metrics=refs, quarters=windows,
                trace_sha256=canonical(rows), final_labels=rows[1280]["supervised_positions"],
                final_terminals=rows[1280]["terminal_anchors"], native_canvases=total_native)
