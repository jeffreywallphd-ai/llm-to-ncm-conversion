"""Complete task/canvas/slot tables and grouped within-block event records."""

from collections import Counter, defaultdict

from .constraint_data import next_cell
from .structured_eval.runtime import canonical


def pair_counts(truth, predicted, alphabet):
    unequal = truth[0] != truth[1]
    collapsed = unequal and predicted[0] == predicted[1]
    return dict(opportunities=1, unequal=unequal, failures=truth != predicted,
        collapses=collapsed, valid_action_collapses=collapsed and all(token in alphabet for token in predicted),
        wrong_labels=sum(a != b for a, b in zip(truth, predicted, strict=True)),
        opposite_substitutions=sum(predicted[i] != truth[i] and predicted[i] == truth[1 - i] for i in (0, 1)))


def cohorts(case, start):
    if case["bank"] == "sort":
        return ("sort", "sort_" + case["row"]["metadata"]["edit"])
    pattern = case["row"]["metadata"]["pattern"]
    return ("move_" + pattern, "move_independent_later") if pattern == "independent" and start in (8, 16, 24, 32) else ("move_" + pattern,)


def summary(rows, cases, eos_ids, *, native):
    """Keep explicit empty slots and supported labels for every applicable question."""
    cases = {case["id"]: case for case in cases}
    if any(len(case["variants"]) != 1 for case in cases.values()):
        raise ValueError("each current question must preserve its one bound output encoding")
    variants = {key: next(iter(case["variants"].items())) for key, case in cases.items()}
    free, replay = {}, {}
    for body in rows:
        if body["record_id"] not in cases:
            continue
        destination = free if body["kind"] == "free" else replay if body["kind"] == "gold_prefix" else None
        if destination is None or body["record_id"] in destination:
            raise ValueError("replay tables require unique registered case/kind records")
        destination[body["record_id"]] = body
    if (set(free) != set(cases) or (native and set(replay) != set(cases))
            or (not native and replay)):
        raise ValueError("every frozen case requires its complete applicable decoding modes")
    if not replay:
        return dict(applicable=False, reason="causal decoding", queries=len(free),
                    task_canvas_slots=[], occasions={}, sequence=None)
    table, occasions, first_errors, terminal, histories, operation_replay = {}, {}, {}, {}, {}, {}
    action_tokens = {}
    for case in cases.values():
        if "operation" not in case:
            continue
        actions, tokens = case["row"]["reference"].split(","), case["variants"]["legacy"]["answer_ids"]
        if len(tokens) != len(actions) + 1:
            raise ValueError("operation replay requires one action token per actual cell move")
        for token, action in zip(tokens[:-1], actions, strict=True):
            if token in action_tokens and action_tokens[token] != action:
                raise ValueError("the operation alphabet changes across contextual questions")
            action_tokens[token] = action
    sequence_events = defaultdict(dict)
    sequence_tables = defaultdict(lambda: dict(slots=[Counter() for _ in range(8)],
        adjacent=[Counter() for _ in range(4)], late_pairs={name: Counter() for name in ("equal", "unequal")},
        sorting_digits={name: Counter() for name in ("tens", "units", "punctuation", "eos")},
        sorting_numbers={name: Counter() for name in ("within_canvas", "across_canvases")}))
    action_ids = {token for case in cases.values() if case.get("bank") == "move"
                  for token in case["variants"]["legacy"]["answer_ids"] if token not in eos_ids}
    for ident in sorted(cases):
        case, body, generated = cases[ident], replay[ident], free[ident]["generation"]["token_ids"]
        encoding, variant = variants[ident]
        target = variant["answer_ids"]
        gold_locations = []
        if "operation" in case:
            here = tuple(case["row"]["truth"]["start"])
            for action in case["row"]["reference"].split(","):
                gold_locations.append(here)
                here = next_cell(case["row"]["truth"]["maze"], here, action)
                if here is None:
                    raise ValueError("an operation reference leaves the public maze")
        if len(body["views"]) != (len(target) + 7) // 8:
            raise ValueError("a replay omitted an actual complete or terminal label canvas")
        predictions, observed, first = {}, [], None
        history = dict(blocks=0, correct_history_blocks=0, correct_history_failed_blocks=0,
                       failed_first_canvas=False, late_failed_with_correct_free_history=0)
        for block, view in enumerate(body["views"]):
            start = 8 * block
            labels, predicted = target[start:start + 8], view["predictions"]
            if (view["start"] != start or view["reference_ids"] != labels or view["valid_positions"] != len(labels)
                    or len(predicted) != 8 or len(view["token_ce"]) != len(labels)
                    or view["correct"] != [a == b for a, b in zip(predicted, labels, strict=False)]):
                raise ValueError("the replay changed its actual label support, position alignment or predictions")
            observed.extend(labels)
            predictions[start] = predicted
            agreement = generated[:start] == target[:start]
            stop = next((index + 1 for index, token in enumerate(predicted) if token in eos_ids), 8)
            if agreement and generated[start:start + stop] != predicted[:stop]:
                raise ValueError("free and replay predictions disagree under identical visible prefixes")
            failed = any(a != b for a, b in zip(predicted, labels, strict=False))
            history["blocks"] += 1
            history["correct_history_blocks"] += agreement
            history["correct_history_failed_blocks"] += agreement and failed
            history["failed_first_canvas"] = failed if block == 0 else history["failed_first_canvas"]
            history["late_failed_with_correct_free_history"] += block > 0 and agreement and failed
            representation = case.get("spatial_input", {}).get("representation",
                "table" if "operation" in case else encoding)
            key = (case["suite"], case["role"], representation, case["difficulty"], block)
            if key not in table:
                table[key] = dict(queries=0, exact_blocks=0, slots=[Counter() for _ in range(8)])
            value = table[key]
            value["queries"] += 1
            value["exact_blocks"] += not failed
            for slot, (truth, actual) in enumerate(zip(labels, predicted, strict=False)):
                correct = truth == actual
                is_eos = truth in eos_ids
                value["slots"][slot].update(supported=1, correct=correct, incorrect=not correct,
                    eos=is_eos, eos_correct=is_eos and correct, content=not is_eos,
                    content_correct=not is_eos and correct)
                if not correct and first is None:
                    first = start + slot
                if is_eos:
                    terminal[ident] = dict(position=start + slot, canvas=block, slot=slot + 1,
                        exact=correct, any_genuine_eos=actual in eos_ids,
                        free_genuine_eos=free[ident]["generation"]["eos_genuine"])
            if case.get("role") == "heldout_sequence":
                for cohort in cohorts(case, start):
                    counts = sequence_tables[cohort]
                    for slot, (truth, actual) in enumerate(zip(labels, predicted, strict=False)):
                        counts["slots"][slot].update(supported=1, wrong=truth != actual,
                            eos=truth in eos_ids, eos_errors=truth in eos_ids and truth != actual)
                        if case["bank"] == "sort":
                            role = "eos" if truth in eos_ids else ("tens", "units", "punctuation")[(start + slot) % 3]
                            counts["sorting_digits"][role].update(supported=1, wrong=truth != actual)
                        event = f"{ident}/{start}/{slot}"
                        sequence_events[cohort + "/slot_" + str(slot + 1)][event] = dict(
                            root=case["root_id"], length=case["row"]["metadata"].get("length", 0),
                            failed=truth != actual, labels=[truth])
                    for index in range(4):
                        slot = 2 * index
                        if slot + 1 >= len(labels):
                            continue
                        truth, actual = labels[slot:slot + 2], predicted[slot:slot + 2]
                        measured = pair_counts(truth, actual, action_ids)
                        counts["adjacent"][index].update(measured)
                        eligible = (all(15 <= token <= 24 for token in truth) if case["bank"] == "sort"
                                    else all(token in action_ids for token in truth))
                        if index == 3 and eligible:
                            name = "unequal" if truth[0] != truth[1] else "equal"
                            counts["late_pairs"][name].update(measured)
                            event = f"{ident}/{start}/{slot}"
                            sequence_events[cohort + "/late_" + name][event] = dict(
                                root=case["root_id"], length=case["row"]["metadata"].get("length", 0),
                                labels=truth, **measured)
            occasions[ident + "/" + str(start)] = dict(root=case["root_id"], start=start,
                supported=len(labels), reference_ids=labels, predictions=predicted,
                free_history_matches=agreement, failed=failed)
            if "operation" in case:
                action_checks, rollout_wall = [], None
                rollout_here = gold_locations[start] if start < len(gold_locations) else here
                visited = {rollout_here}
                rollout_revisit = None
                for slot, token in enumerate(predicted[:len(labels)]):
                    position = start + slot
                    if position >= len(gold_locations):
                        continue
                    action = action_tokens.get(token)
                    gold_next = (next_cell(case["row"]["truth"]["maze"], gold_locations[position], action)
                                 if action is not None else None)
                    action_checks.append(dict(position=position, slot=slot + 1,
                        kind="choice" if position % 2 == 0 else "repeated_cell",
                        valid_action=action is not None, wall_at_gold_location=action is not None and gold_next is None,
                        wrong=token != target[position]))
                    if rollout_wall is None:
                        following = (next_cell(case["row"]["truth"]["maze"], rollout_here, action)
                                     if action is not None else None)
                        if following is None:
                            rollout_wall = position
                        else:
                            if following in visited and rollout_revisit is None:
                                rollout_revisit = position
                            visited.add(following)
                            rollout_here = following
                operation_replay[ident + "/" + str(start)] = dict(actions=action_checks,
                    rollout_first_wall_or_invalid=rollout_wall, rollout_first_revisit=rollout_revisit,
                    reference_terminal_in_canvas=start <= len(target) - 1 < start + 8,
                    same_free_history=agreement)
        if observed != target or ident not in terminal:
            raise ValueError("the replay lost an actual reference position or its true EOS")
        first_errors[ident] = dict(replay=first,
            free=next((index for index, truth in enumerate(target)
                       if index >= len(generated) or generated[index] != truth), None))
        histories[ident] = history
        if case.get("role") == "heldout_sequence" and case["bank"] == "sort":
            for cohort in cohorts(case, 0):
                counts = sequence_tables[cohort]["sorting_numbers"]
                for number in range(16):
                    positions = (3 * number, 3 * number + 1)
                    actual = [predictions[position // 8 * 8][position % 8] for position in positions]
                    truth = [target[position] for position in positions]
                    location = "within_canvas" if positions[0] // 8 == positions[1] // 8 else "across_canvases"
                    counts[location].update(numbers=1, failed=actual != truth,
                        wrong_digits=sum(a != b for a, b in zip(actual, truth, strict=True)))
    sequences = [case for case in cases.values() if case.get("role") == "heldout_sequence"]
    if sequences:
        support = sum(sum(slot["supported"] for slot in sequence_tables[cohort]["slots"])
                      for cohort in ("sort", "move_independent", "move_doubled"))
        if (support != 11776 or sequence_tables["sort"]["late_pairs"]["unequal"]["opportunities"] != 242
                or sequence_tables["sort"]["late_pairs"]["equal"]["opportunities"] != 14
                or sequence_tables["move_independent_later"]["late_pairs"]["unequal"]["opportunities"] != 198
                or sequence_tables["move_independent_later"]["late_pairs"]["equal"]["opportunities"] != 58
                or sequence_tables["move_doubled"]["late_pairs"]["equal"]["opportunities"] != 320):
            raise ValueError("the registered sequence task, action and digit event denominators changed")
    return dict(applicable=True, queries=len(cases),
        task_canvas_slots=[dict(task=key[0], role=key[1], representation=key[2], difficulty=key[3],
            canvas=key[4], queries=value["queries"], exact_blocks=value["exact_blocks"],
            slots=[dict(slot=index + 1, **{name: counts[name] for name in (
                "supported", "correct", "incorrect", "eos", "eos_correct", "content", "content_correct")})
                for index, counts in enumerate(value["slots"])])
            for key, value in sorted(table.items())],
        occasions=occasions, first_errors=first_errors, terminal=terminal, free_vs_replay=histories,
        operation_replay=operation_replay,
        sequence=dict(tables=dict(sequence_tables), events=dict(sequence_events),
                      supported_labels=11776) if sequences else None,
        contract_sha256=canonical([[key, variants[key][1]["answer_ids"]] for key in sorted(cases)]))
