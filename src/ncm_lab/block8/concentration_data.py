"""Concentrate verified Block8 views while preserving each donor slot's stratum."""

from collections import Counter, defaultdict

from .interface_data import measure_schedule
from .structured_eval.runtime import canonical


EXPOSURES = 10
FOCAL_SUITES = {"sudoku", "maze"}


def stratum(row, draw, eos):
    answer = row["answer_ids"]
    terminal = draw["start"]+draw["length"] == len(answer) and answer[-1] in eos
    return row["family"], row["difficulty"], draw["start"], draw["length"], terminal


def placements(focal, donors, demand, records, seed, group):
    """Interleave deficit views and choose one donor from each temporal stratum."""
    order = sorted(focal, key=lambda key: canonical([seed, "repeat", key]))
    repeated = [key for level in range(EXPOSURES) for key in order if demand[key] > level]
    if len(repeated) > len(donors):
        raise ValueError("inadequate exact-matched donors for a concentrated stratum")
    size = len(repeated)
    for index, key in enumerate(repeated):
        bin_ = donors[index*len(donors)//size:(index+1)*len(donors)//size]
        target_length = len(records[key[0]]["prompt_ids"])

        def rank(entry):
            step, slot, draw = entry
            prompt_distance = abs(len(records[draw["id"]]["prompt_ids"])-target_length) if group[0] == "maze" else 0
            return prompt_distance, canonical([seed, "donor", step, slot])

        pos, slot, _ = min(bin_, key=rank)
        yield (pos, slot), key


def concentrate(records, parent_draws, roster, eos, seed, parent_audit):
    by_id = {row["id"]: row for row in records}
    focal_ids = {case["id"].removesuffix("-ordinary-heldin") for case in roster
                 if case["role"] == "fit_solve" and case["suite"] in FOCAL_SUITES}
    focal_rows = [by_id[key] for key in sorted(focal_ids)]
    if (Counter(row["family"] for row in focal_rows) != {"sudoku": 4, "maze": 4}
            or len({row["group_id"] for row in focal_rows}) != 8
            or any(row["split"] != "train" for row in focal_rows)):
        raise ValueError("concentration requires the eight registered training roots")
    measured = measure_schedule(records, parent_draws, eos)
    if parent_audit != measured:
        raise ValueError("the ordinary control schedule changed")
    donors, focal = defaultdict(list), defaultdict(set)
    templates, occurrences = {}, Counter()
    for index, batch in enumerate(parent_draws):
        for slot, draw in enumerate(batch):
            key = draw["id"], draw["start"]
            occurrences[key] += 1
            row = by_id[key[0]]
            if row["family"] not in FOCAL_SUITES:
                continue
            group = stratum(row, draw, eos)
            if key[0] in focal_ids:
                if key in templates and templates[key] != draw:
                    raise ValueError("a registered focal block has inconsistent draw metadata")
                templates[key] = draw
                focal[group].add(key)
            else:
                donors[group].append((index, slot, draw))
    expected = {(row["id"], start) for row in focal_rows for start in range(0, len(row["answer_ids"]), 8)}
    if set(templates) != expected or len(expected) != 99 or sum(occurrences[key] for key in expected) != 140:
        raise ValueError("the mapped 99 blocks and their 140 original views must be complete")
    demand = {key: EXPOSURES-occurrences[key] for key in expected}
    if (min(demand.values()) < 0 or not any(sum(demand[key]+1 for key in group) > len(donors[stratum_])
                                           for stratum_, group in focal.items())):
        raise ValueError("ten exposures must be the maximum common exact-matched dose")
    remapped = {where: templates[key] for group, keys in focal.items()
                for where, key in placements(keys, donors[group], demand, by_id, seed, group)}
    replaced = Counter(by_id[draw["id"]]["family"] for draw in remapped.values())
    if replaced != {"sudoku": 733, "maze": 117}:
        raise ValueError("the registered 850 matched donor replacements differ")
    schedule = [[remapped.get((i, slot), draw) for slot, draw in enumerate(batch)]
                for i, batch in enumerate(parent_draws)]
    audit = measure_schedule(records, schedule, eos)
    for key in ("updates", "views", "supervised_positions", "eos_by_slot", "labels_by_slot"):
        if audit[key] != measured[key]:
            raise ValueError("concentrated schedule changed the matched exposure: " + key)
    final = Counter((draw["id"], draw["start"]) for batch in schedule for draw in batch)
    if any(final[key] != EXPOSURES for key in expected):
        raise ValueError("a focal view missed the fixed dose")
    dropped = occurrences.keys() - final.keys()
    unused = {key[0] for key in occurrences} - {key[0] for key in final}
    lost_roots = {by_id[k[0]]["group_id"] for k in occurrences} - {by_id[k[0]]["group_id"] for k in final}
    geometry = max(len(by_id[draw["id"]]["prompt_ids"])+draw["start"]+8 for batch in schedule for draw in batch)
    if geometry != 2329:
        raise ValueError("the verified maximum native geometry changed")
    mixed = min(i for i, _ in remapped)
    return schedule, audit, dict(focal_ids=sorted(focal_ids), focal_views=len(expected),
        initial_focal_draws=140, final_focal_draws=990, exposures=EXPOSURES,
        initial_focal_positions=sum(occurrences[key]*templates[key]["length"] for key in expected),
        final_focal_positions=sum(final[key]*templates[key]["length"] for key in expected),
        final_focal_eos=sum(final[key] for key in expected if stratum(by_id[key[0]], templates[key], eos)[-1]),
        replacements=dict(replaced), unchanged=8000-len(remapped), dropped_views=len(dropped),
        unvisited_rows=len(unused), unvisited_roots=len(lost_roots), native_max_geometry=geometry,
        mixed_draw_index=mixed)
