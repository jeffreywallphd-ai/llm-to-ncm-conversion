"""Preserve first-canvas internal predictions before independent scoring."""

from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ncm_lab.embedded.relation_input import routing
from ncm_lab.embedded.relations import suppress_relation_read
from .commitment_inference import backbone_calls
from .interface_evaluation import EvaluationMeter
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .relation_evaluation import candidate_profiles
from .relation_work import observed
from .spatial_input_plan import bounded_input
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, checked, reference


class DiagnosticMeter(EvaluationMeter):
    def charge(self, **amounts):
        amounts = dict(amounts)
        if "model_loads" in amounts:
            self.run.reserve("diagnostic_model_loads", amounts.pop("model_loads"))
        super().charge(**amounts)


def active_cases(plan, budget):
    all_cases = [*bounded_input(plan["spatial_input"]["core"], budget)["cases"],
                 *bounded_input(plan["spatial_input"]["added"], budget)["cases"],
                 *bounded_input(plan["learned_relations"]["directed_switches"], budget)["cases"]]
    cases = [case for case in all_cases if routing(next(iter(case["variants"].values()))["prompt_ids"]) is not None]
    if len(cases) != 395 or len({case["id"] for case in cases}) != 395:
        raise ValueError("all 395 distinct operation inputs must receive both diagnostic canvases")
    return cases


def prediction_tensors(operation):
    values = {key: getattr(operation, key) for key in (
        "reach_logits", "relation_logits", "reach", "relations", "addresses", "read")}
    if values["addresses"] is None:
        if operation.graph.kind != "graph":
            raise ValueError("a maze diagnostic requires its actual soft addresses")
        values["addresses"] = operation.read.new_empty((0, len(operation.graph.vertices)))
    return {key: value.detach().cpu().contiguous() for key, value in values.items()}


def execute(run, plan, fitted):
    budget = DiagnosticMeter(run)
    profile = candidate_profiles(plan, fitted, budget)[0]
    cases = active_cases(plan, budget)
    output = run.root / "diagnostics"
    jobs = []
    for case in cases:
        for suppressed in (False, True):
            contract = canonical([run.plan_ref, profile, case, suppressed, "first_canvas_v1"])
            path = output / (contract + ".json")
            cached = checked(reference(path, budget), budget) if path.exists() else None
            if cached is not None and cached["contract"] != contract:
                raise ValueError("an immutable diagnostic canvas contract changed")
            jobs.append((case, suppressed, contract, path, cached))
    backend, refs, total_work = None, [], Counter()
    try:
        if any(cached is None for *_, cached in jobs):
            budget.charge(model_loads=1)
            backend = RealBackend(profile, plan, budget)
        for case, suppressed, contract, path, cached in jobs:
            if cached is None:
                run.reserve("diagnostic_calls", 1)
                variant, = case["variants"].values()
                ids = variant["prompt_ids"]
                budget.charge(model_calls=1, source_positions=len(ids) + 8, answer_positions=8, canvas_positions=8)
                tensor = torch.tensor([ids], device=next(backend.model.parameters()).device)
                stamp = parameter_stamp(backend.model)
                lesion = suppress_relation_read(backend.model) if suppressed else nullcontext()
                with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), lesion, observed(backend, ids, 1) as work, physical_updates(
                        backend.model) as updates, backbone_calls(backend.model) as calls:
                    result = backend.model(tensor, torch.ones_like(tensor, dtype=torch.bool), return_aux=True)
                    logits = backend.model.backbone.lm_head(result.answer_states)[0]
                    logits[:, backend.blocked] = -torch.inf
                    predictions = logits.argmax(-1).cpu().tolist()
                if (len(updates) != 32 or calls["calls"] != 1 or len(result.cumulative_codes) != 16
                        or result.relations is None or len(result.relations) != 1
                        or result.relations[0] is None or parameter_stamp(backend.model) != stamp):
                    raise ValueError("the actual diagnostic skipped its frozen native or operation geometry")
                operation = result.relations[0]
                tensors = prediction_tensors(operation)
                # Persist model predictions before any access to scoring-only operation labels.
                raw_ref = run.tensor(output / (contract + ".pt"), tensors)
                cached = dict(contract=contract, record_id=case["id"], root_id=case["root_id"],
                              profile=profile["id"], weights_sha256=fitted["weights_sha256"],
                              suppressed=suppressed, public_identity=operation.graph.identity(),
                              tensors=raw_ref, predictions=predictions, relation_work=dict(work),
                              backbone_calls=1, hierarchy_updates=32,
                              source_positions=calls["first_layer_query_positions"])
                run.save(path, cached)
                del result, operation, tensors, logits
            tensor_path = Path(cached["tensors"]["manifest"])
            run.reserve("asset_read_bytes", tensor_path.stat().st_size)
            panels_check(cached["tensors"])
            refs.append(reference(path, budget))
            total_work.update(cached["relation_work"])
            if len(refs) % 50 == 0 or len(refs) == 790:
                event = dict(stage="operation_diagnostics", completed=len(refs), total=790)
                run.save(output / "status.json", event, replace=True)
                print(event, flush=True)
                run.event("diagnostic_canvas", completed=len(refs), total=790)
    finally:
        if backend is not None:
            backend.close()
    if len(refs) != 790 or total_work["active_canvases"] != 790:
        raise ValueError("all790 intact and suppressed operation canvases are required")
    return dict(canvases=refs, actual_operation_work=dict(total_work), raw_canvases=790, artifacts=refs)


def panels_check(ref):
    from .panel_evaluation import checked as verify

    return verify(ref, maximum=1024**2)


def operation_scores(prediction, target):
    """Score stored tensors after prediction publication, outside native forward."""
    reach_logits, relation_logits = prediction["reach_logits"], prediction["relation_logits"]
    distances = torch.tensor(target["distances"])[None]
    rounds = torch.arange(1, 65)[:, None]
    reached = (distances >= 0) & (distances <= rounds)
    if reach_logits.shape != reached.shape or relation_logits.shape != (*reached.shape, 6):
        raise ValueError("a stored operation canvas changed its actual node-round dimensions")
    reach = reach_logits >= 0
    final_reach = bool(torch.equal(reach[-1], reached[-1]))
    selected_rounds = {}
    for time in (1, 2, 4, 8, 16, 32, 64):
        truth, actual = reached[time - 1], reach[time - 1]
        positive, negative = int(truth.sum()), int((~truth).sum())
        selected_rounds[str(time)] = dict(
            positive_support=positive, negative_support=negative,
            positive_correct=int((actual & truth).sum()), negative_correct=int((~actual & ~truth).sum()),
            exact_reach_set=bool(torch.equal(actual, truth)))
        rates = [selected_rounds[str(time)][key] / support for key, support in (
            ("positive_correct", positive), ("negative_correct", negative)) if support]
        selected_rounds[str(time)]["balanced_accuracy"] = sum(rates) / len(rates)
    expected_hit = distances[0]
    actual_hit = torch.where(reach, rounds, 65).min(0).values
    actual_hit[target["source"]] = 0
    reachable = distances[0] >= 0
    errors = actual_hit[reachable] - expected_hit[reachable]
    output = dict(reach_correct=int((reach == reached).sum()), reach_positions=reached.numel(),
                  final_reach_exact=final_reach, round_measurements=selected_rounds,
                  first_arrival=dict(support=int(reachable.sum()), exact=int((errors == 0).sum()),
                                     early=int((errors < 0).sum()), late=int((errors > 0).sum()),
                                     signed_error_sum=int(errors.sum()),
                                     absolute_error_sum=int(errors.abs().sum()),
                                     unreachable_support=int((~reachable).sum()),
                                     unreachable_false_hits=int((actual_hit[~reachable] < 65).sum())),
                  reach_by_distance={str(distance): dict(
                      support=int((distances[0] == distance).sum()),
                      correct_by_round=[int((reach[index, distances[0] == distance]
                                            == reached[index, distances[0] == distance]).sum())
                                        for index in range(64)])
                                     for distance in sorted(set(target["distances"]))})
    if target["kind"] == "maze":
        classes = torch.tensor(target["classes"])[None]
        expected = torch.where(reached, classes, 5)
        predicted = relation_logits.argmax(-1)
        output.update(relation_correct=int((predicted == expected).sum()), relation_positions=expected.numel(),
                      final_relation_exact=bool(torch.equal(predicted[-1], expected[-1])),
                      start_relation_correct=bool(predicted[-1, target["anchors"][0]] == classes[0, target["anchors"][0]]))
        output["operation_exact"] = final_reach and output["final_relation_exact"]
        degree = Counter(left for left, _, _ in target["edges"])
        branching = torch.tensor([degree[node] > 1 for node in range(len(target["vertices"]))])
        for time in (1, 2, 4, 8, 16, 32, 64):
            truth, actual = expected[time - 1], predicted[time - 1]
            row = selected_rounds[str(time)]
            row["relation_by_class"] = {str(direction): [int(((actual == direction) & (truth == direction)).sum()),
                                                         int((truth == direction).sum())]
                                        for direction in range(6)}
            recalls = [a / b for direction, (a, b) in row["relation_by_class"].items()
                       if int(direction) < 4 and b]
            row["directional_macro_recall"] = sum(recalls) / len(recalls) if recalls else None
            movement = (truth < 4) & branching
            row["multi_exit_movement"] = [int(((actual == truth) & movement).sum()), int(movement.sum())]
            row["movement_self_unreached"] = {str(direction): int(((actual == direction) & (truth < 4)).sum())
                                               for direction in (4, 5)}
            row["timing_strata"] = {name: [int(((actual == truth) & mask).sum()), int(mask.sum())]
                                    for name, mask in (
                                        ("goal", distances[0] == 0),
                                        ("first_reached", distances[0] == time),
                                        ("already_reached", (distances[0] > 0) & (distances[0] < time)),
                                        ("unreached", (distances[0] < 0) | (distances[0] > time)))}
        addresses = prediction["addresses"]
        correct_mass, address_correct, true_choices, expected_choices = [], [], [], []
        node = target["anchors"][0]
        edges = {(left, direction): right for left, right, direction in target["edges"]}
        for index in range(min(8, len(addresses))):
            correct_mass.append(float(addresses[index, node]))
            address_correct.append(int(addresses[index].argmax()) == node)
            true_choices.append(int(predicted[-1, node]))
            direction = target["classes"][node]
            expected_choices.append(direction)
            node = node if direction == 4 else edges[node, direction]
        output["correct_address_mass"] = correct_mass
        output["correct_address_argmax"] = address_correct
        output["true_location_choices"] = true_choices
        output["expected_choices"] = expected_choices
        output["internal_choices"] = prediction["read"][:, 1:7].argmax(-1).tolist()
        output["internal_first_eight_exact"] = output["internal_choices"] == expected_choices
        output["true_location_eight_exact"] = true_choices == expected_choices
        output["internal_first_correct"] = output["internal_choices"][0] == expected_choices[0]
    else:
        options = target["anchors"]
        expected = reached[-1, options]
        actual = reach[-1, options]
        output.update(option_reach_correct=int((expected == actual).sum()), option_positions=2,
                      operation_exact=bool(torch.equal(expected, actual)))
    return output


def summarize(plan, result, budget):
    labels = {row["id"]: row for row in bounded_input(plan["learned_relations"]["evaluation_labels"], budget)["records"]}
    rows = {}
    for ref in result["canvases"]:
        row = checked(ref, budget)
        target = labels[row["record_id"]]
        path = Path(row["tensors"]["manifest"])
        size = path.stat().st_size
        budget.charge(read_bytes=2 * size, files=1, solver_nodes=64 * len(target["vertices"]))
        panels_check(row["tensors"])
        prediction = torch.load(path, map_location="cpu", weights_only=True)
        if row["public_identity"] != target["public_identity"]:
            raise ValueError("a stored internal prediction differs from its scoring-only graph identity")
        key = row["record_id"], row["suppressed"]
        if key in rows:
            raise ValueError("a diagnostic canvas repeats")
        rows[key] = dict(record_id=row["record_id"], root_id=row["root_id"],
                         suppressed=row["suppressed"], predictions=row["predictions"],
                         **operation_scores(prediction, target))
    if len(rows) != 790:
        raise ValueError("the complete internal diagnostic roster is required")
    intact = {key: value for (key, suppressed), value in rows.items() if not suppressed}
    lesion = {key: value for (key, suppressed), value in rows.items() if suppressed}
    for key in intact:
        fields = set(intact[key]) - {"predictions", "suppressed"}
        if any(intact[key][field] != lesion[key][field] for field in fields):
            raise ValueError("suppressing the learned read changed the stored internal operation itself")
    return SimpleNamespace(intact=intact, suppressed=lesion)
