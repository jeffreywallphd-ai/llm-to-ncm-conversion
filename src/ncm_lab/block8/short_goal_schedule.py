"""Matched eight-view streams preserving every original R5 occurrence."""

from collections import Counter

from .curriculum_data import parts
from .goal_state_data import training_row
from .interface_data import measure_schedule
from .short_goal_data import HORIZONS
from .short_goal_graph import DISTANCES, SEED, SIZES, priority
from .structured_eval.runtime import canonical


OLD_SCHEDULE = "c78c37579ef1c31ab32568d8a175f84576e27a54ba34a8de14bcf55eee8e3927"
VIEW_CODES = ("full0-first", "full0-terminal", "full1-first", "full1-terminal",
              "prefix2", "prefix4", "prefix6", "prefix8")
LABELS_BY_SLOT = [10240, 10086, 9433, 8565, 7689, 6881, 6320, 6254]
EOS_BY_SLOT = [154, 141, 868, 364, 808, 49, 66, 302]


def operation_view(family, member, code, arm, quarter):
    if arm not in ("direct", "short_goal") or code not in range(8) or quarter not in range(4):
        raise ValueError("a registered practice role, code and quarter are required")
    item = family["cases"][member]
    sampled = code >= 4
    horizon = HORIZONS[code - 4] if sampled else None
    case = item["near"][str(horizon)] if sampled and arm == "short_goal" else item["full"]
    row = training_row(case)
    start = 8 if code in (1, 3) else 0
    length = horizon if sampled else min(8, len(row["answer_ids"]) - start)
    draw = dict(id=row["id"], record_sha256=canonical(row), start=start, length=length, pool="copy",
        operation=dict(family=family["id"], code=VIEW_CODES[code], quarter=quarter,
            sampled_prefix=sampled, true_parent_length=len(row["answer_ids"]),
            public_goal="near" if sampled and arm == "short_goal" else "distant"))
    return row, draw


def interleave(original, additional):
    if len(original) != 768 or len(additional) != 512:
        raise ValueError("the exact 768 old and 512 new updates are required")
    batches = []
    for group in range(256):
        old, new = 3 * group, 2 * group
        batches.extend((original[old], additional[new], original[old + 1],
                        additional[new + 1], original[old + 2]))
    if [batch for index, batch in enumerate(batches) if index % 5 in (0, 2, 4)] != original:
        raise ValueError("interleaving changed the ordered original stream")
    return batches


def additional_stream(families):
    groups = {}
    for size in SIZES:
        for distance in DISTANCES:
            group = [family for family in families if family["split"] == "train"
                     and (family["size"], family["distance"]) == (size, distance)]
            if len(group) != 64:
                raise ValueError("each operation-training stratum requires 64 complete families")
            groups[size, distance] = sorted(group, key=lambda family: priority([SEED, "order", family["id"]]))
    streams = {arm: [] for arm in ("direct", "short_goal")}
    code_counts = Counter()
    for quarter in range(4):
        units = {}
        for stratum, group in groups.items():
            values = [(family, (rank + 2 * quarter + offset) % 8)
                      for rank, family in enumerate(group) for offset in (0, 1)]
            values.sort(key=lambda value: priority([SEED, "unit", quarter, value[0]["id"], value[1]]))
            units[stratum] = values
        for index in range(128):
            batches = {arm: [] for arm in streams}
            order = sorted(groups, key=lambda stratum: priority([SEED, "batch", quarter, index, list(stratum)]))
            for stratum in order:
                family, code = units[stratum][index]
                code_counts[family["id"], code] += 1
                flip = int(canonical([SEED, "side", quarter, family["id"], code]), 16) & 1
                members = (1, 0) if flip else (0, 1)
                for arm in streams:
                    batches[arm].extend(operation_view(family, member, code, arm, quarter)[1]
                                        for member in members)
            for arm in streams:
                streams[arm].append(batches[arm])
    if len(code_counts) != 256 * 8 or set(code_counts.values()) != {1}:
        raise ValueError("each family must receive each paired view code exactly once")
    return streams


def training_records(original, families):
    new = [training_row(case) for family in families if family["split"] == "train"
           for member in family["cases"] for case in (member["full"], *member["near"].values())]
    if len(original) != 2199 or len(new) != 2560:
        raise ValueError("the complete original and contextual-goal target rows are required")
    result = [*original, *new]
    if len({row["id"] for row in result}) != 4759:
        raise ValueError("a contextual row ID is duplicated across owners")
    return result, new


def matched_census(records, direct, curriculum, eos_ids):
    if len(direct) != len(curriculum):
        raise ValueError("matched curricula have different update counts")
    rows = {row["id"]: row for row in records}
    native_source = causal_source = maximum = 0
    for left, right in zip(direct, curriculum, strict=True):
        if len(left) != len(right) or len(left) != 8:
            raise ValueError("every matched update requires eight supported views")
        for far, near in zip(left, right, strict=True):
            a, b = rows[far["id"]], rows[near["id"]]
            [(start_a, prompt_a, labels_a)] = parts(a, far, 8)
            [(start_b, prompt_b, labels_b)] = parts(b, near, 8)
            if (start_a != start_b or labels_a != labels_b or len(prompt_a) != len(prompt_b)
                    or a["answer_ids"][:start_a] != b["answer_ids"][:start_b]):
                raise ValueError("the matched views changed labels, masks, history or input length")
            for row, view, labels in ((a, far, labels_a), (b, near, labels_b)):
                operation = view.get("operation")
                if operation is None:
                    if far != near:
                        raise ValueError("an original rehearsal view changed between roles")
                    continue
                if operation["true_parent_length"] != len(row["answer_ids"]):
                    raise ValueError("sampled support replaced the true parent length")
                if operation["sampled_prefix"] and (
                        view["start"] != 0 or view["length"] not in HORIZONS
                        or any(value in eos_ids for value in labels)
                        or view["length"] >= len(row["answer_ids"])):
                    raise ValueError("an extra prefix invented an endpoint or terminal anchor")
            native_source += len(prompt_a) + 8
            causal_source += len(prompt_a) + len(labels_a) - 1
            maximum = max(maximum, len(prompt_a) + 8)
    actual = {arm: measure_schedule(records, batches, eos_ids)
              for arm, batches in (("direct", direct), ("short_goal", curriculum))}
    for arm, value in actual.items():
        if (value["updates"] != 1280 or sum(value["views"].values()) != 10240
                or sum(value["supervised_positions"].values()) != 65468
                or [value["labels_by_slot"].get(str(i), 0) for i in range(1, 9)] != LABELS_BY_SLOT
                or [value["eos_by_slot"].get(str(i), 0) for i in range(1, 9)] != EOS_BY_SLOT):
            raise ValueError("the registered complete dose or true terminal census differs for " + arm)
    if native_source > 3459961 or causal_source > 3433269 or maximum > 2329:
        raise ValueError("the matched source-position or scheduled geometry ceiling is exceeded")
    return dict(arms=actual, native_source=native_source, causal_source=causal_source,
                maximum_native_length=maximum, views=10240, labels=65468, terminal_anchors=2752)


def build(original_rows, original_draws, families, eos_ids):
    if len(original_draws) != 768 or canonical(original_draws) != OLD_SCHEDULE:
        raise ValueError("the complete immutable R5 draw stream is required")
    records, new = training_records(original_rows, families)
    additional = additional_stream(families)
    streams = {arm: interleave(original_draws, batches) for arm, batches in additional.items()}
    census = matched_census(records, streams["direct"], streams["short_goal"], eos_ids)
    return records, new, streams, census
