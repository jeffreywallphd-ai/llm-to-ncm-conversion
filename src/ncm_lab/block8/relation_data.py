"""Independent train-only operation labels and held-out directed switches."""

from collections import Counter, deque

from ncm_lab.embedded.relation_input import PublicGraph, RelationParser, graph_question
from .spatial_input_serialization import DIRECTIONS
from .structured_eval.runtime import canonical
from .structured_eval.scoring import score, validate_truth
from .structured_eval.serialization_data import paired_prompt


SCHEMA = "block8_learned_relation_labels_v1"
TRAIN_WITNESS = "df0e8359c27e05dc29481c1b5d3d79f2fcf07dbcde615576143d3371aebd140e"
EVAL_WITNESS = "6197b52fa196b63e1cc532a0270c41bd653159171452d600b07de8ff26049a78"
RAIL_WITNESS = "8b525d26e832ea6bf2f8c8a1eb3195bc00ada8ed1c1db69a67a694c2a1571ee3"
SEED = 20261225


def truth_graph(row):
    truth = row["truth"]
    if row["suite"] == "maze":
        vertices = tuple((r, c) for r, line in enumerate(truth["maze"])
                         for c, cell in enumerate(line) if cell == ".")
        lookup = {cell: index for index, cell in enumerate(vertices)}
        edges = tuple((index, lookup[r + dr, c + dc], direction)
                      for index, (r, c) in enumerate(vertices)
                      for direction, (_, dr, dc) in enumerate(DIRECTIONS)
                      if (r + dr, c + dc) in lookup)
        return PublicGraph("maze", vertices, edges, lookup[tuple(truth["goal"])],
                           (lookup[tuple(truth["start"])],))
    vertices = tuple(sorted({v for edge in truth["edges"] for v in edge}
                            | {truth["start"], *truth["options"]}, key=lambda v: int(v[1:])))
    lookup = {vertex: index for index, vertex in enumerate(vertices)}
    edges = tuple(sorted((lookup[left], lookup[right], 4) for left, right in truth["edges"]))
    return PublicGraph("graph", vertices, edges, lookup[truth["start"]],
                       tuple(lookup[value] for value in truth["options"]))


def certified_distances(graph, budget):
    outgoing = [[] for _ in graph.vertices]
    for left, right, _ in graph.edges:
        budget.charge(solver_nodes=1)
        outgoing[left].append(right)
    distances, queue = [-1] * len(graph.vertices), deque([graph.source])
    distances[graph.source] = 0
    while queue:
        left = queue.popleft()
        budget.charge(solver_nodes=1 + len(outgoing[left]))
        for right in outgoing[left]:
            if distances[right] < 0:
                distances[right] = distances[left] + 1
                queue.append(right)
    relaxed = [-1] * len(graph.vertices)
    relaxed[graph.source] = 0
    for _ in graph.vertices:
        changed = False
        for left, right, _ in graph.edges:
            budget.charge(solver_nodes=1)
            if relaxed[left] >= 0 and (relaxed[right] < 0 or relaxed[right] > relaxed[left] + 1):
                relaxed[right] = relaxed[left] + 1
                changed = True
        if not changed:
            break
    if distances != relaxed or max(distances) > 64:
        raise ValueError("independent reach-distance certification differs or exceeds the round horizon")
    return distances


def certify(key, graph, row, budget):
    expected = truth_graph(row)
    if graph.identity() != expected.identity():
        raise ValueError("public parsed relations differ from independently certified source fields")
    distances = certified_distances(expected, budget)
    classes = []
    if graph.kind == "maze":
        if min(distances) < 0 or len(graph.edges) != 2 * (len(graph.vertices) - 1):
            raise ValueError("a connected maze tree is required for unique predecessor labels")
        neighbors = [[] for _ in graph.vertices]
        for left, right, direction in graph.edges:
            neighbors[left].append((right, direction))
        for index, values in enumerate(neighbors):
            choices = [direction for right, direction in values if distances[right] == distances[index] - 1]
            if len(choices) != int(index != graph.source):
                raise ValueError("the certified maze predecessor is ambiguous")
            classes.append(choices[0] if choices else 4)
        here, actions = graph.anchors[0], []
        for _ in graph.vertices:
            if here == graph.source:
                break
            direction = classes[here]
            actions.append(DIRECTIONS[direction][0])
            here = next(right for right, label in neighbors[here] if label == direction)
        if here != graph.source or ",".join(actions) != row["reference"]:
            raise ValueError("the certified operation path differs from the entire reference")
    else:
        reachable = [index for index in graph.anchors if distances[index] >= 0]
        if len(reachable) != 1 or graph.vertices[reachable[0]] != row["reference"]:
            raise ValueError("the certified directed option differs from the reference")
    budget.charge(solver_nodes=8 * (len(graph.vertices) + len(graph.edges)))
    validate_truth(row)
    if not score(row, row["reference"], True)["complete_correct"]:
        raise ValueError("the trusted static reference scorer rejected an operation source")
    contract = [key, graph.vertices, graph.edges, graph.source, graph.anchors, distances, classes]
    return dict(id=key, kind=graph.kind, public_identity=graph.identity(),
                vertices=graph.vertices, edges=graph.edges, source=graph.source, anchors=graph.anchors,
                distances=distances, classes=classes, source_row_sha256=canonical(row)), contract


def labels(records, cases, draws, tokenizer, budget):
    parser = RelationParser(tokenizer.inner)
    training, scoring, witnesses = [], [], {}
    for name, requests, destination in (
        ("train", ((row["id"], row["prompt_ids"], row["answer_ids"], row.get("evaluation_row"),
                    row["family"] in ("graph", "maze")) for row in records), training),
        ("evaluation", ((case["id"], next(iter(case["variants"].values()))["prompt_ids"],
                         next(iter(case["variants"].values()))["answer_ids"], case["row"],
                         case["id"].startswith("table:") or case["suite"] == "graph"
                         and case["role"] in ("solve", "fit_solve")) for case in cases), scoring),
    ):
        contracts = []
        for key, ids, answer_ids, row, eligible in requests:
            graph = parser.parse(ids)
            if (graph is not None) != eligible:
                raise ValueError("public activation differs from the complete sealed membership")
            if graph is None:
                continue
            decoded = tokenizer.prompt(tokenizer.inner.decode(ids[3:ids.index(151645, 3)],
                                       skip_special_tokens=False, clean_up_tokenization_spaces=False))
            answer = tokenizer.answer(row["reference"])
            budget.charge(tokenizer_positions=len(decoded) + len(answer))
            if (decoded != ids or answer != answer_ids or answer[-1] not in tokenizer.eos_ids
                    or any(token in tokenizer.eos_ids for token in answer[:-1])):
                raise ValueError("the public prompt round trip or genuine reference EOS changed")
            value, contract = certify(key, graph, row, budget)
            destination.append(value)
            contracts.append(contract)
        witnesses[name] = canonical(sorted(contracts))
    if (len(training), len(scoring), witnesses["train"], witnesses["evaluation"]) != (
            554, 331, TRAIN_WITNESS, EVAL_WITNESS):
        raise ValueError("the independent complete operation-label witnesses differ")
    lookup, scheduled, batches = {row["id"]: row for row in training}, Counter(), Counter()
    for batch in draws:
        active = 0
        for draw in batch:
            row = lookup.get(draw["id"])
            if row is None:
                continue
            active += 1
            nodes, arcs = len(row["vertices"]), len(row["edges"])
            scheduled.update(active_canvases=1, rounds=64, nodes=nodes, node_rounds=64 * nodes,
                             arc_rounds=64 * arcs, slot_projections=8,
                             reach_positive=sum(max(0, 65 - max(1, d)) for d in row["distances"] if d >= 0),
                             frontier_positions=sum(int(1 <= d - 1 <= 64) + int(1 <= d <= 64)
                                                    for d in row["distances"] if d > 0))
            if row["kind"] == "maze":
                scheduled.update(address_steps=draw["start"] + 7, transition_entries=nodes**2,
                                 relation_labels=64 * nodes)
        batches[str(active)] += 1
    if (scheduled["active_canvases"], scheduled["node_rounds"], scheduled["relation_labels"],
            scheduled["address_steps"], scheduled["transition_entries"], dict(batches)) != (
            4887, 16526784, 16012608, 65181, 15512147,
            {"2": 479, "3": 393, "4": 432, "5": 156, "6": 38, "7": 2}):
        raise ValueError("the full scheduled operation exposure differs")
    return training, scoring, dict(witnesses=witnesses, scheduled=dict(scheduled), active_batch_histogram=dict(batches))


def rail_truth(depth, leaves, crossed):
    middle = (depth - 1) // 2

    def vertex(side, position):
        return ("a", "b")[side] + str(position)

    edges = []
    for side in (0, 1):
        for position in range(depth):
            destination = side ^ int(bool(crossed) and position == middle)
            edges.append([vertex(side, position), vertex(destination, position + 1)])
        edges.append([vertex(side, depth), "x"])
        for position in range(1, 5):
            if leaves & (1 << (position - 1)):
                parent = vertex(side, position)
                edges.extend([[parent, "l" + parent], ["l" + parent, parent]])
    edges.extend([["x", "y"], ["y", "x"]])
    names = sorted({value for edge in edges for value in edge})
    labels = sorted(range(10, 37), key=lambda value: canonical([SEED, "rail", depth, leaves, "label", value]))
    mapping = {name: f"v{label}" for name, label in zip(names, labels[:len(names)], strict=True)}
    order = sorted(range(len(edges)), key=lambda index: canonical([SEED, "rail", depth, leaves, "index", index]))
    renamed = [[mapping[value] for value in edges[index]] for index in order]
    options = [mapping[vertex(side, depth)] for side in (0, 1)]
    if leaves % 2:
        options.reverse()
    return dict(start=mapping["a0"], edges=renamed, options=options, distance=depth,
                pre_renaming_signature=canonical([edges, "a0", [vertex(0, depth), vertex(1, depth)]]),
                target=options[(leaves % 2) ^ crossed])


def has_cycle(truth, budget):
    nodes = {value for edge in truth["edges"] for value in edge} | {truth["start"], *truth["options"]}
    degree = Counter(right for _, right in truth["edges"])
    outgoing = {node: [] for node in nodes}
    for left, right in truth["edges"]:
        outgoing[left].append(right)
    queue, visited = deque(node for node in nodes if not degree[node]), 0
    while queue:
        node = queue.popleft()
        visited += 1
        budget.charge(solver_nodes=1 + len(outgoing[node]))
        for right in outgoing[node]:
            degree[right] -= 1
            if not degree[right]:
                queue.append(right)
    return visited != len(nodes)


def rail_cases(existing, tokenizer, budget):
    old = {canonical(row["prompt_ids"]) for row in existing}
    roots = {row.get("root_id", row.get("group_id")) for row in existing}
    sources = {canonical(source["truth"]): source["truth"] for row in existing
               if (source := row.get("row", row.get("evaluation_row"))) is not None
               and source.get("suite") == "graph"}
    if any(has_cycle(truth, budget) for truth in sources.values()):
        raise ValueError("a prior graph source contradicts the declared acyclic comparison scope")
    cases, pairs, witness, structures = [], [], [], set()
    for depth in (5, 7):
        for leaves in range(16):
            members = []
            root = "graph-rail-" + canonical([SCHEMA, SEED, depth, leaves])
            if root in roots:
                raise ValueError("a new directed family collides with a prior source root")
            roots.add(root)
            for crossed in (0, 1):
                budget.charge(candidates=1)
                truth = rail_truth(depth, leaves, crossed)
                structure = truth["pre_renaming_signature"]
                if structure in structures or not has_cycle(truth, budget):
                    raise ValueError("the new directed structure repeats or loses its declared cycles")
                structures.add(structure)
                key = f"rail-{depth}-{leaves:02d}-{crossed}"
                row = dict(id=key, root_id=root, split="dev", suite="graph", distribution="tracking",
                           difficulty=f"depth{depth}", truth=truth, reference=truth["target"],
                           prompt=graph_question(truth["edges"], truth["start"], truth["options"]),
                           lineage=dict(generator=SCHEMA, depth=depth, leaves=leaves, crossed=crossed))
                case = paired_prompt(row, "solve", 0, tokenizer, budget)
                if case is None:
                    raise ValueError("every directed switch must fit its frozen context and output contract")
                case = dict(case, variants=dict(legacy=case["variants"]["legacy"]))
                variant = case["variants"]["legacy"]
                signature = canonical(variant["prompt_ids"])
                if signature in old or len(variant["answer_ids"]) != 4:
                    raise ValueError("a directed switch collides or changes its four-token reference")
                old.add(signature)
                witness.append([key, variant["prompt_ids"], variant["answer_ids"]])
                members.append(case)
                cases.append(case)
            left, right = members
            a, b = left["row"]["truth"], right["row"]["truth"]
            endpoints = {a["start"], *a["options"]}
            changes = [(x, y) for x, y in zip(a["edges"], b["edges"], strict=True) if x != y]
            if (a["start"] != b["start"] or a["options"] != b["options"] or a["target"] == b["target"]
                    or len(left["variants"]["legacy"]["prompt_ids"]) != len(right["variants"]["legacy"]["prompt_ids"])
                    or len(changes) != 2 or any(x[0] != y[0] or endpoints.intersection(x + y) for x, y in changes)
                    or any(Counter(edge[index] for edge in a["edges"]) != Counter(edge[index] for edge in b["edges"])
                           for index in (0, 1))):
                raise ValueError("the directed switch changed its degree or endpoint controls")
            pairs.append(dict(root=root, depth=depth, members=[case["id"] for case in members]))
    if len(cases) != 64 or len(pairs) != 32 or canonical(witness) != RAIL_WITNESS:
        raise ValueError("the complete directed prompt and label witness differs")
    return cases, pairs
