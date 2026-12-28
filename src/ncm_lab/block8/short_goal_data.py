"""Certified paired table mazes with matched full and nearer-goal questions."""

from collections import Counter, defaultdict

from .constraint_data import next_cell, token_layout
from .goal_state_data import training_row
from .maze_orientation_data import certify_route, topology
from .short_goal_graph import (
    DISTANCES, SEED, SIZES, cell_board, configurations, neutral_variant, priority, room_path, spanning_tree,
)
from .spatial_input_serialization import parse_table, render_table
from .structured_eval.runtime import canonical
from .structured_eval.scoring import validate_truth


HORIZONS = (2, 4, 6, 8)
WITNESS = {9: (527, 211, 131), 13: (923, 803, 723)}


def case_for(family, member, board, path, goal, horizon, role, tokenizer, budget):
    start = family["start"]
    if certify_route(board, start, goal, budget) != path or len(path) != horizon:
        raise ValueError("the full public task needs its independent optimal-route certificate")
    prompt = render_table(board, start, goal)
    restored = parse_table(prompt)
    if restored != (board, start, goal):
        raise ValueError("the public table does not reconstruct its exact problem")
    source_id = family["id"].replace(":", "-") + f"-m{member}-{role}"
    source = dict(id=source_id, root_id=family["id"], suite="maze", split=family["split"],
        distribution="short_goal_cycle_v1", difficulty=f"size{family['size']}-distance{family['distance']}",
        prompt=prompt, reference=",".join(path),
        truth=dict(maze=board, start=start, goal=goal, distance=horizon),
        lineage=dict(generator="short_goal_cycle_v1", seed=SEED, candidate=family["candidate"],
            paired_root=family["id"], member=member, role=role, horizon=horizon))
    validate_truth(source)
    prompt_ids, answer_ids = tokenizer.prompt(prompt), tokenizer.answer(source["reference"])
    budget.charge(tokenizer_positions=len(prompt_ids) + len(answer_ids))
    if not 1 <= len(prompt_ids) <= 512:
        return None, "prompt_limit"
    if (len(answer_ids) != horizon + 1 or answer_ids[-1] not in tokenizer.eos_ids
            or any(token in tokenizer.eos_ids for token in answer_ids[:-1])):
        return None, "action_token_layout"
    case = dict(id=source_id, root_id=family["id"], suite="maze", role="solve",
        difficulty=source["difficulty"], cap=32, context=4096, row=source,
        variants=dict(legacy=dict(prompt=prompt, prompt_ids=prompt_ids, answer_ids=answer_ids)),
        operation=dict(size=family["size"], distance=family["distance"], horizon=horizon,
            non_toward=family["non_toward"], member=member, role=role, split=family["split"]))
    if len(token_layout(training_row(case), tokenizer, budget)) != horizon:
        return None, "action_token_layout"
    return case, None


def materialize(configuration, split, tokenizer, budget, blocked, used_prompts):
    if split not in ("train", "dev"):
        raise ValueError("the operation bank has only training and tracking splits")
    family = dict(configuration, split=split)
    boards = [cell_board(family["size"], family[key]) for key in ("tree", "parent")]
    child_keys = [topology(member["board"]) for member in family["members"]]
    if child_keys[0] == child_keys[1]:
        return None, "equivalent_siblings"
    board_keys = {*(topology(board) for board in boards), *child_keys}
    if board_keys & blocked:
        return None, "prior_or_cross_family_topology"
    if split == "dev":
        width = (family["size"] - 1) // 2
        member = int(canonical([SEED, "nuisance", width, family["candidate"]]), 16) & 1
        neutral = neutral_variant(family, member, blocked | board_keys, budget)
        if neutral is None:
            return None, "no_neutral_edit"
        family["neutral"] = neutral
        board_keys.add(neutral["topology"])
    family["board_keys"] = sorted(board_keys)
    family["id"] = "short-goal:" + canonical(family["board_keys"])
    cases = []
    for member_index, member in enumerate(family["members"]):
        full, reason = case_for(family, member_index, member["board"], member["path"],
            family["goal"], family["distance"], "full", tokenizer, budget)
        if full is None:
            return None, reason
        near = {}
        position = tuple(family["start"])
        for horizon, action in enumerate(member["path"], 1):
            position = next_cell(member["board"], position, action)
            if position is None:
                raise ValueError("a certified training prefix contains an illegal cell move")
            if horizon not in HORIZONS:
                continue
            case, reason = case_for(family, member_index, member["board"],
                member["path"][:horizon], list(position), horizon,
                "near" + str(horizon), tokenizer, budget)
            if case is None:
                return None, reason
            before, after = full["variants"]["legacy"], case["variants"]["legacy"]
            old_lines, new_lines = before["prompt"].splitlines(), after["prompt"].splitlines()
            if (old_lines[:-3] != new_lines[:-3] or old_lines[-2:] != new_lines[-2:]
                    or not old_lines[-3].startswith("Goal ") or not new_lines[-3].startswith("Goal ")):
                raise ValueError("the nearer task changed a public field beyond its goal")
            if len(before["prompt_ids"]) != len(after["prompt_ids"]):
                return None, "near_prompt_length"
            if before["answer_ids"][:horizon] != after["answer_ids"][:horizon]:
                raise ValueError("matched nearer and distant views have different action labels")
            near[str(horizon)] = case
        if set(near) != set(map(str, HORIZONS)):
            raise ValueError("all four ordinary nearer goals must be certified")
        cases.append(dict(full=full, near=near))
    full_lengths = [len(member["full"]["variants"]["legacy"]["prompt_ids"]) for member in cases]
    if full_lengths[0] != full_lengths[1]:
        return None, "sibling_prompt_length"
    family["cases"] = cases
    if split == "dev":
        neutral = family["neutral"]
        case, reason = case_for(family, neutral["member"], neutral["board"], neutral["path"],
            family["goal"], family["distance"], "nuisance", tokenizer, budget)
        if case is None:
            return None, reason
        if len(case["variants"]["legacy"]["prompt_ids"]) != full_lengths[neutral["member"]]:
            return None, "nuisance_prompt_length"
        family["nuisance_case"] = case
    all_cases = [case for member in cases for case in (member["full"], *member["near"].values())]
    if split == "dev":
        all_cases.append(family["nuisance_case"])
    hashes = [canonical(case["variants"]["legacy"]["prompt_ids"]) for case in all_cases]
    if len(set(hashes)) != len(hashes) or set(hashes) & used_prompts:
        return None, "duplicate_serialized_question"
    family["prompt_hashes"] = hashes
    return family, None


def generate(tokenizer, budget, blocked_roots=(), used_prompts=()):
    """Fill every prospective stratum and reproduce the structural supply witness."""
    blocked, prompts = set(blocked_roots), set(used_prompts)
    accepted, rejected, witnesses = [], Counter(), {}
    for size in SIZES:
        remaining = {(split, distance, non_toward): (8 if split == "dev" else 32)
                     for split in ("dev", "train") for distance in DISTANCES for non_toward in (False, True)}
        witness = Counter()
        for index in range(20000):
            tree, removed = spanning_tree(size, index, budget)
            if index < 1024:
                lengths = {len(room_path(tree, *edge, budget)) for edge in removed}
                witness[10] += 10 in lengths
                witness[12] += 12 in lengths
                witness["both"] += {10, 12} <= lengths
            selected = None
            for split, distance in (("dev", 10), ("dev", 12), ("train", 10), ("train", 12)):
                if not any(remaining[split, distance, kind] for kind in (False, True)):
                    continue
                for candidate in configurations(size, index, tree, removed, distance, budget):
                    cell = split, distance, candidate["non_toward"]
                    if not remaining[cell]:
                        continue
                    selected, reason = materialize(candidate, split, tokenizer, budget, blocked, prompts)
                    if selected is None:
                        rejected[reason] += 1
                        continue
                    remaining[cell] -= 1
                    accepted.append(selected)
                    blocked.update(selected["board_keys"])
                    prompts.update(selected["prompt_hashes"])
                    break
                if selected is not None:
                    break
            if not any(remaining.values()) and index >= 1023:
                break
        counts = (witness[10], witness[12], witness["both"])
        if counts != WITNESS[size]:
            raise ValueError("the registered procedural cycle witness differs")
        witnesses[str(size)] = dict(trees=index + 1, cycle10=counts[0], cycle12=counts[1], both=counts[2])
        if any(remaining.values()):
            raise ValueError("the finite tree bank did not fill all registered split/distance/orientation quotas")
    if len(accepted) != 320 or sum(family["split"] == "train" for family in accepted) != 256:
        raise ValueError("the full operation-family census differs")
    return accepted, dict(rejected), witnesses


def evaluation(families):
    exposed = set()
    for size in SIZES:
        for distance in DISTANCES:
            pool = [family for family in families if family["split"] == "train"
                    and (family["size"], family["distance"]) == (size, distance)]
            pool.sort(key=lambda family: priority([SEED, "fit", family["id"]]))
            exposed.update(family["id"] for family in pool[:8])
    groups = defaultdict(list)
    for family in families:
        if family["split"] == "dev" or family["id"] in exposed:
            groups[family["split"], family["size"], family["distance"]].append(family)
    cases, entries = [], []
    for (split, size, distance), group in sorted(groups.items()):
        group.sort(key=lambda family: priority([SEED, "probe", family["id"]]))
        for index, family in enumerate(group):
            horizon = HORIZONS[index % len(HORIZONS)]
            full = [member["full"] for member in family["cases"]]
            near = [member["near"][str(horizon)] for member in family["cases"]]
            cases.extend(full)
            cases.extend(near)
            entry = dict(id=family["id"], split=split, exposed=split == "train", size=size,
                distance=distance, non_toward=family["non_toward"], horizon=horizon,
                full=[case["id"] for case in full], near=[case["id"] for case in near])
            if split == "dev":
                case = family["nuisance_case"]
                cases.append(case)
                entry.update(nuisance=case["id"], nuisance_member=family["neutral"]["member"])
            entries.append(entry)
    if len(exposed) != 32 or len(entries) != 96 or len(cases) != 448:
        raise ValueError("the tracking, exposed and neutral evaluation census differs")
    if len({case["id"] for case in cases}) != 448:
        raise ValueError("the operation roster repeats a question ID")
    cases.sort(key=lambda case: priority([SEED, "presentation", case["id"]]))
    return dict(schema="block8_short_goal_roster_v1", cases=cases, families=entries,
                exposed_families=sorted(exposed), fixture=False)
