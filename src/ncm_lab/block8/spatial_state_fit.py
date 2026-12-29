"""Train-only certificates and fixed-dose FP64 fitting of five state coefficients."""

from collections import Counter, deque
from dataclasses import asdict
from hashlib import sha256

import numpy as np

from ncm_lab.embedded.relation_input import PublicGraph, RelationParser
from ncm_lab.embedded.spatial_state import ROUNDS, UNREACHED

from .constraint_data import next_cell, token_layout
from .curriculum_data import parts
from .relation_data import truth_graph
from .structured_eval.runtime import canonical


SCHEMA = "block8_spatial_state_training_v1"


def distances(graph, seed, budget):
    """Certify queue distances against independent synchronous relaxations."""
    count = len(graph.vertices)
    outgoing = [[] for _ in graph.vertices]
    for left, right, _ in graph.edges:
        outgoing[left].append(right)
    found, pending = [-1]*count, deque([seed])
    found[seed] = 0
    while pending:
        left = pending.popleft()
        budget.charge(solver_nodes=1+len(outgoing[left]))
        for right in outgoing[left]:
            if found[right] < 0:
                found[right] = found[left]+1
                pending.append(right)
    relaxed = [-1]*count
    relaxed[seed] = 0
    for _ in range(count):
        previous = relaxed
        relaxed = previous.copy()
        budget.charge(solver_nodes=count+len(graph.edges))
        for left, right, _ in graph.edges:
            if previous[left] >= 0 and (relaxed[right] < 0 or relaxed[right] > previous[left]+1):
                relaxed[right] = previous[left]+1
        if relaxed == previous:
            break
    if found != relaxed or max(found) > ROUNDS:
        raise ValueError("independent training distances differ or exceed seventy rounds")
    return [value if value >= 0 else UNREACHED for value in found]


def training_cases(records, draws, tokenizer, budget):
    """Only records actually selected by the frozen stream provide state targets."""
    if (not 1 <= len(records) <= 4759 or not 1 <= len(draws) <= 1280
            or len({row["id"] for row in records}) != len(records)):
        raise ValueError("a bounded unique training corpus and frozen draw stream are required")
    rows = {row["id"]: row for row in records}
    occurrences = Counter()
    for batch in draws:
        if not 1 <= len(batch) <= 8:
            raise ValueError("a training update must contain at most eight supported views")
        for draw in batch:
            row = rows[draw["id"]]
            if row["split"] not in ("train", "shared", "long_train"):
                raise ValueError("state fitting can only use training records")
            list(parts(row, draw, 8))
            occurrences[row["id"]] += 1
            budget.charge(check_operations=1)
    parser = RelationParser(tokenizer.inner)
    result, active, location_count = [], Counter(), 0
    for key in sorted(occurrences):
        row = rows[key]
        graph = parser.parse(row["prompt_ids"])
        if graph is None:
            active["inactive"] += 1
            continue
        if row["split"] != "train":
            raise ValueError("an activated operation source requires its dedicated training split")
        source = row["evaluation_row"]
        if source.get("split") not in (None, "train") or graph.identity() != truth_graph(source).identity():
            raise ValueError("the parsed training topology differs from its independent source")
        ids = row["prompt_ids"]
        body = tokenizer.inner.decode(ids[3:ids.index(151645, 3)], skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)
        prompt_ids, answer_ids = tokenizer.prompt(body), tokenizer.answer(source["reference"])
        budget.charge(tokenizer_positions=len(prompt_ids)+len(answer_ids))
        if (prompt_ids != ids or answer_ids != row["answer_ids"] or answer_ids[-1] not in tokenizer.eos_ids
                or any(value in tokenizer.eos_ids for value in answer_ids[:-1]) or graph.offset != 0):
            raise ValueError("training prompt, reference token alignment or genuine EOS changed")
        seeds = (graph.anchors[0], graph.source) if graph.kind == "maze" else (graph.source,)
        certified = [distances(graph, seed, budget) for seed in seeds]
        route = []
        if graph.kind == "maze":
            edges = {(left, right) for left, right, _ in graph.edges}
            if (UNREACHED in certified[0] or len(graph.edges) != 2*(len(graph.vertices)-1)
                    or any((right, left) not in edges for left, right in edges)):
                raise ValueError("the selected maze must be a connected bidirectional tree")
            truth = source["truth"]
            position = tuple(truth["start"])
            lookup = {cell: index for index, cell in enumerate(graph.vertices)}
            route.append(lookup[position])
            actions = source["reference"].split(",") if source["reference"] else []
            if len(actions) != certified[0][graph.source] or len(answer_ids) != len(actions)+1:
                raise ValueError("the complete maze reference differs from its certified distance or token count")
            token_layout(row,tokenizer,budget)
            for offset, action in enumerate(actions, 1):
                position = next_cell(truth["maze"], position, action)
                if position is None or position not in lookup:
                    raise ValueError("the selected reference contains an illegal training move")
                here = lookup[position]
                if certified[0][here] != offset or certified[1][here] != len(actions)-offset:
                    raise ValueError("the selected training route differs from both distance certificates")
                route.append(here)
                budget.charge(solver_nodes=1)
            if route[-1] != graph.source:
                raise ValueError("the selected complete reference does not reach its public goal")
            location_count += len(route)
        else:
            reached = [index for index in graph.anchors if certified[0][index] != UNREACHED]
            if len(reached) != 1 or graph.vertices[reached[0]] != source["reference"]:
                raise ValueError("the selected directed reference must name exactly one reachable option")
        active[graph.kind] += 1
        result.append(dict(id=key, graph=asdict(graph), distances=certified, route=route,
                           training_row_sha256=canonical(row), occurrences=occurrences[key]))
    return dict(schema=SCHEMA, cases=result, selected_records=len(occurrences),
                census=dict(active), location_labels=location_count,
                ordered_training_sha256=canonical(result), evaluation_answers_read=0)


def case_graph(case):
    value = case["graph"]
    vertices = tuple(tuple(item) if value["kind"] == "maze" else item for item in value["vertices"])
    return PublicGraph(value["kind"], vertices, tuple(tuple(edge) for edge in value["edges"]),
                       value["source"], tuple(value["anchors"]), value["offset"])


def propagate(graph, coefficients, budget):
    """FP64 replay of the learned threshold, with no gold state or persistence."""
    count = len(graph.vertices)
    seeds = (graph.anchors[0], graph.source) if graph.kind == "maze" else (graph.source,)
    budget.charge(state_node_visits=ROUNDS*len(seeds)*(count+len(graph.edges)),
                  state_scalar_operations=ROUNDS*len(seeds)*(12*count+len(graph.edges)))
    states = np.zeros((len(seeds), count), dtype=np.float64)
    states[np.arange(len(seeds)), seeds] = 1
    hits = np.full(states.shape, UNREACHED, dtype=np.int64)
    hits[states.astype(bool)] = 0
    history = []
    for step in range(1, ROUNDS+1):
        incoming = np.zeros_like(states)
        for left, right, _ in graph.edges:
            incoming[:, right] = np.maximum(incoming[:, right], states[:, left])
        logits = coefficients[0] + coefficients[1]*(2*states-1) + coefficients[2]*(2*incoming-1)
        states = (logits > 0).astype(np.float64)
        hits[(hits == UNREACHED) & states.astype(bool)] = step
        history.append(states.copy())
    return states, hits, np.stack(history)


def local_signatures(cases, budget):
    support, targets = Counter(), {}
    for case in cases:
        graph = case_graph(case)
        truth = np.asarray(case["distances"], dtype=np.int64)
        expected_shape = (2 if graph.kind == "maze" else 1, len(graph.vertices))
        if truth.shape != expected_shape or np.any((truth < 0) | (truth > UNREACHED)):
            raise ValueError("the training distance tensor has invalid geometry")
        budget.charge(state_node_visits=ROUNDS*truth.shape[0]*(len(graph.vertices)+len(graph.edges)),
                      state_scalar_operations=ROUNDS*truth.size*8)
        for step in range(ROUNDS):
            states = truth <= step
            incoming = np.zeros_like(states)
            for left, right, _ in graph.edges:
                incoming[:, right] |= states[:, left]
            following = truth <= step+1
            for old, neighbor, target in zip(states.flat, incoming.flat, following.flat, strict=True):
                key = int(old), int(neighbor)
                label = 1 if target else -1
                if key in targets and targets[key] != label:
                    raise ValueError("verified state signatures have inconsistent next-state labels")
                support[key] += 1
                targets[key] = label
    patterns = [(0, 0), (0, 1), (1, 0), (1, 1)]
    if set(targets) != set(patterns) or any(support[key] <= 0 for key in patterns):
        raise ValueError("all four local signatures require nonzero verified training support")
    features = np.asarray([[1., 2*a-1., 2*b-1.] for a, b in patterns], dtype=np.float64)
    labels = np.asarray([targets[key] for key in patterns], dtype=np.float64)
    return features, labels, [dict(bits=list(key), target=targets[key], count=support[key]) for key in patterns]


def fit(certificate, budget):
    """Execute the registered 128-step transition and 512-step address fits."""
    cases = certificate["cases"]
    if (certificate.get("schema") != SCHEMA or not 1 <= len(cases) <= 890
            or [case["id"] for case in cases] != sorted({case["id"] for case in cases})
            or certificate["ordered_training_sha256"] != canonical(cases)):
        raise ValueError("a sorted checked train-only state certificate is required")
    features, labels, support = local_signatures(cases, budget)
    transition = np.zeros(3, dtype=np.float64)
    transition_losses = []
    for _ in range(128):
        budget.charge(state_transition_steps=1, state_scalar_operations=128)
        errors = features @ transition - labels
        transition_losses.append(float(np.mean(.5*errors**2)))
        transition -= .1*np.mean(features*errors[:, None], axis=0)
    deployed_transition = transition.astype(np.float32).astype(np.float64)
    fields, gold, sizes, training, coordinates, queries = [], [], [], [], [], []
    for case in cases:
        graph = case_graph(case)
        states, hits, history = propagate(graph, deployed_transition, budget)
        truth = np.asarray(case["distances"], dtype=np.int64)
        expected = truth[None, :, :] <= np.arange(1, ROUNDS+1)[:, None, None]
        budget.charge(state_scalar_operations=6*history.size)
        seeds = (graph.anchors[0],graph.source) if graph.kind=="maze" else (graph.source,)
        initial = np.zeros_like(states,dtype=bool)
        initial[np.arange(len(seeds)),seeds] = True
        previous = np.concatenate((initial[None],history[:-1]),axis=0)
        arrivals = (truth>0)&(truth<=ROUNDS)
        channels,nodes = np.nonzero(arrivals)
        rounds = truth[arrivals]-1
        training.append(dict(id=case["id"], hit_errors=int(np.count_nonzero(hits != truth)),
            reached_hit_errors=int(np.count_nonzero((hits!=truth)&(truth!=UNREACHED))),
            never_reached_hit_errors=int(np.count_nonzero((hits!=truth)&(truth==UNREACHED))),
            never_reached=int(np.count_nonzero(truth == UNREACHED)),
            first_arrival_state_errors=int(np.count_nonzero(history[rounds,channels,nodes]!=1)),
            prior_to_arrival_state_errors=int(np.count_nonzero(previous[rounds,channels,nodes]!=0)),
            opposite_front_agreement=(bool(hits[0,graph.source]==hits[1,graph.anchors[0]])
                                      if graph.kind=="maze" else None),
            zero_false_negative_by_round=np.count_nonzero(expected,axis=(1,2)).tolist(),
            false_positive_by_round=np.count_nonzero(history.astype(bool) & ~expected, axis=(1, 2)).tolist(),
            false_negative_by_round=np.count_nonzero(~history.astype(bool) & expected, axis=(1, 2)).tolist(),
            predicted_hits=hits.tolist(), final_states=states.tolist(),
            zero_initialization_hits=[[0 if index == seed else UNREACHED for index in range(len(graph.vertices))]
                                     for seed in ((graph.anchors[0], graph.source) if graph.kind == "maze" else (graph.source,))]))
        if graph.kind != "maze":
            continue
        distance = int(hits[0, graph.source])
        for time, target in enumerate(case["route"]):
            query = min(time, distance)
            offsets = np.stack((hits[0]-query, hits[1]-(distance-query)), axis=-1).astype(np.float64)
            fields.append(offsets**2)
            gold.append(int(target))
            sizes.append(len(graph.vertices))
            coordinates.append(np.asarray(graph.vertices, dtype=np.float64))
            queries.append(dict(id=case["id"], t=time, distance=len(case["route"])-1,
                                size=max(max(cell) for cell in graph.vertices)+2,
                                occurrences=case["occurrences"]))
    if not fields or len(fields) != certificate["location_labels"] or len(fields) > 12010:
        raise ValueError("the actual certified location target count changed")
    values = np.concatenate(fields, axis=0)
    counts = np.asarray(sizes, dtype=np.int64)
    starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts[:-1])))
    target_indices = starts+np.asarray(gold, dtype=np.int64)
    targets = values[target_indices]
    address = np.zeros(2, dtype=np.float64)
    mean, variance = np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    address_losses = []
    for step in range(1, 513):
        budget.charge(state_address_steps=1, state_location_scores=len(values),
                      state_scalar_operations=32*len(values)+32*len(fields))
        scores = values[:, 0]*address[0] + values[:, 1]*address[1]
        maxima = np.maximum.reduceat(scores, starts)
        exponentials = np.exp(scores-np.repeat(maxima, counts))
        sums = np.add.reduceat(exponentials, starts)
        probabilities = exponentials/np.repeat(sums, counts)
        loss = np.mean(maxima+np.log(sums)-scores[target_indices])
        gradient = np.mean(np.add.reduceat(probabilities[:, None]*values, starts, axis=0)-targets, axis=0)
        mean = .9*mean + .1*gradient
        variance = .999*variance + .001*gradient**2
        address -= .1*(mean/(1-.9**step))/(np.sqrt(variance/(1-.999**step))+1e-8)
        if not (np.isfinite(loss) and np.isfinite(address).all() and np.isfinite(gradient).all()):
            raise ValueError("the fixed state fit produced nonfinite arithmetic")
        address_losses.append(float(loss))
    coefficients = np.concatenate((transition, address)).astype(np.float32)
    budget.charge(state_location_scores=len(values), state_scalar_operations=32*len(values)+32*len(fields))
    deployed_address = coefficients[3:].astype(np.float64)
    scores = values[:, 0]*deployed_address[0] + values[:, 1]*deployed_address[1]
    maxima = np.maximum.reduceat(scores, starts)
    exponentials = np.exp(scores-np.repeat(maxima, counts))
    sums = np.add.reduceat(exponentials, starts)
    probabilities = exponentials/np.repeat(sums, counts)
    masses = exponentials[target_indices]/sums
    correct = np.asarray([int(np.argmax(scores[start:start+count])) == target
                          for start, count, target in zip(starts, counts, gold, strict=True)])
    margins = labels*(features @ transition)
    hit_errors = sum(item["hit_errors"] for item in training)
    acquisition = dict(transition_min_signed_margin=float(margins.min()), hit_errors=hit_errors,
        location_labels=len(fields), top_one_correct=int(correct.sum()), mass_at_least_point_nine=int((masses >= .9).sum()))
    acquisition["passed"] = bool(margins.min() >= .25 and hit_errors == 0 and correct.mean() >= .99
                               and np.mean(masses >= .9) >= .95)
    locations = []
    for query, start, count, target, coordinate, mass, top in zip(
            queries, starts, counts, gold, coordinates, masses, correct, strict=True):
        segment = slice(start, start+count)
        probability = probabilities[segment]
        predicted = probability @ coordinate
        error = float(np.linalg.norm(predicted-coordinate[target]))
        log_probability = scores[segment]-maxima[len(locations)]-np.log(sums[len(locations)])
        locations.append(dict(query, target_vertex=target, top_one_correct=bool(top), mass=float(mass),
            rank=1+int(np.count_nonzero(scores[segment] > scores[start+target])),
            entropy=float(-np.sum(probability*log_probability)), coordinate_error=error,
            zero_initialization_mass=1/int(count), zero_initialization_top_one_correct=target == 0,
            zero_initialization_entropy=float(np.log(count)),
            zero_initialization_coordinate_error=float(np.linalg.norm(coordinate.mean(0)-coordinate[target]))))
    return dict(schema="block8_spatial_state_fit_v1", training_sha256=canonical(certificate),
        ordered_training_sha256=certificate["ordered_training_sha256"], initial_coefficients=[0.]*5,
        transition_steps=128, address_steps=512, support=support,
        transition_losses=transition_losses, address_losses=address_losses,
        transition_fp64=transition.tolist(), address_fp64=address.tolist(),
        final_address_mean=mean.tolist(), final_address_variance=variance.tolist(),
        coefficients_fp32=coefficients.tolist(), final_coefficient_bytes_sha256=sha256(coefficients.tobytes()).hexdigest(),
        location_data_sha256=canonical(dict(case_ids=[case["id"] for case in cases if case_graph(case).kind == "maze"],
                                          sizes=sizes, targets=gold, features_fp64_sha256=sha256(values.tobytes()).hexdigest())),
        acquisition=acquisition, training=training, locations=locations,
        zero_initialization_method="Exact zero logits give no positive state after round zero and uniform attention.",
        scientific_selection="fixed final dose")
