"""Ordered, whole-root training joins for frozen causal predictive targets."""

from collections import Counter, defaultdict

from .curriculum_data import parts
from .predictive_state_targets import CATEGORIES, group_key
from .predictive_state_training import category
from .structured_eval.runtime import canonical


def training_views(records, draws, eos_ids):
    rows = {row["id"]: row for row in records}
    if len(rows) != len(records):
        raise ValueError("training predictive owners must have unique record IDs")
    entries, keys, roots, index = [], [], [], []
    totals, source, labels, terminals = Counter(), Counter(), Counter(), Counter()
    owners, occurrences = defaultdict(set), Counter()
    for update, batch in enumerate(draws):
        for microview, draw in enumerate(batch):
            row = rows[draw["id"]]
            name = category(row, draw)
            if name not in CATEGORIES:
                continue
            if row["split"] not in ("train", "shared", "long_train"):
                raise ValueError("predictive targets can only use the original training roots")
            [(start, prefix, answer)] = parts(row, draw, 8)
            if (not prefix or any(token in eos_ids for token in answer[:-1])
                    or answer[-1] in eos_ids and start+len(answer) != len(row["answer_ids"])):
                raise ValueError("predictive targets require true labels and genuine terminal boundaries")
            item = dict(update=update, microview=microview, id=row["id"], start=start,
                        answer_ids=answer, category=name, root=row["group_id"],
                        source_row_sha256=canonical(row), source_positions=len(prefix)+len(answer)-1)
            entries.append(item)
            index.append([update, microview, row["id"], start, len(answer), name, item["source_positions"], answer])
            totals[name] += 1
            source[name] += item["source_positions"]
            labels[name] += len(answer)
            terminals[name] += answer[-1] in eos_ids
            occurrences[(row["id"], start, len(answer))] += 1
            for slot, token in enumerate(answer):
                key = group_key(name, slot, token)
                keys.append(key)
                roots.append(row["group_id"])
                owners[key].add(row["group_id"])
    if not entries:
        raise ValueError("the predictive assay has no supported generic training occurrences")
    return dict(entries=entries, keys=keys, roots=roots, groups=sorted(owners),
        group_distinct_roots={canonical(key): len(value) for key, value in owners.items()},
        census=dict(views=sum(totals.values()), labels=sum(labels.values()),
            source=sum(source.values()), terminals=sum(terminals.values()), groups=len(owners),
            distinct_views=len(occurrences), maximum_multiplicity=max(occurrences.values()),
            by_category={name: dict(views=totals[name], labels=labels[name], source=source[name], terminals=terminals[name])
                         for name in CATEGORIES}, ordered_index_sha256=canonical(index)))


def validate_cache_joins(cache, joins):
    """Every stored row has exactly one ordered training owner and group."""
    if (cache["census"] != joins["census"] or len(cache["entries"]) != len(joins["entries"])
            or cache["groups"] != [list(key) for key in joins["groups"]]
            or sum(info["shape"][0] for info in cache["chunks"]) != joins["census"]["labels"]):
        raise ValueError("the predictive cache changed its complete ordered training or group census")
    counts = Counter(joins["keys"])
    roots = defaultdict(set)
    for key, root in zip(joins["keys"], joins["roots"], strict=True):
        roots[key].add(root)
    if (cache["group_counts"] != [counts[key] for key in joins["groups"]]
            or cache["group_distinct_roots"] != [len(roots[key]) for key in joins["groups"]]):
        raise ValueError("a token prototype changed its training occurrence or independent root support")
    chunk, offset = 0, 0
    for saved, expected in zip(cache["entries"], joins["entries"], strict=True):
        if (any(saved[key] != value for key, value in expected.items())
                or saved["chunk"] != chunk or saved["offset"] != offset):
            raise ValueError("a predictive row changed its ordered owner, true labels or exact raw offset")
        offset += len(expected["answer_ids"])
        size = cache["chunks"][chunk]["shape"][0]
        if offset > size:
            raise ValueError("a predictive view crosses its declared closed raw chunk")
        if offset == size:
            chunk, offset = chunk+1, 0
    if chunk != len(cache["chunks"]) or offset:
        raise ValueError("the predictive cache contains unsupported or omitted raw rows")
