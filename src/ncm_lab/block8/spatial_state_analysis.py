"""Post-generation public-state reconstruction and supported location measurements."""

from collections import Counter, deque
from dataclasses import replace
from hashlib import sha256

import numpy as np

from .constraint_data import next_cell
from .relation_data import truth_graph
from .spatial_state_reference import StateReference
from .structured_eval.runtime import WorkLease, canonical


def require(value, message):
    if not value:
        raise ValueError(message)


def queue_distances(graph, seed, budget):
    """Independent post-generation shortest paths on the public incidences."""
    outgoing = [[] for _ in graph.vertices]
    for left,right,_ in graph.edges:
        outgoing[left].append(right)
    distances = [71]*len(graph.vertices)
    distances[seed] = 0
    pending = deque([seed])
    while pending:
        left = pending.popleft()
        budget.charge(solver_nodes=1+len(outgoing[left]))
        for right in outgoing[left]:
            if distances[right]==71:
                distances[right] = distances[left]+1
                pending.append(right)
    return np.asarray(distances,dtype=np.int64)


def close(actual, expected, label):
    actual,expected = np.asarray(actual,dtype=np.float64),np.asarray(expected,dtype=np.float64)
    require(actual.shape==expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
            and (actual.size==0 or float(np.max(np.abs(actual-expected)))<=2e-5),
            "the independently reconstructed "+label+" differs")


def bits(values):
    return [sum(int(value)<<index for index,value in enumerate(row)) for row in values]


class StateMeasurements:
    """Read-only reconstruction. Scoring targets enter after raw generations close."""

    def __init__(self, coefficients, parser, budget, *, hidden_width=4096, read_kinds=None):
        self.budget,self.parser = budget,parser
        self.solver_work = WorkLease(budget)
        self.reference = StateReference(coefficients,budget.charge)
        self.scored = {}
        self.read_kinds = (dict(interpolation="interpolation", spatial="spatial",
                               slotearly="spatial", slotlate="spatial")
                           if read_kinds is None else dict(read_kinds))
        if not self.read_kinds or any(value not in ("interpolation", "spatial") for value in self.read_kinds.values()):
            raise ValueError("every delivered-read role requires its registered spatial processor")
        if type(hidden_width) is not int or hidden_width<=0:
            raise ValueError("the actual native hidden width is required for state-work recounting")
        self.hidden_width = hidden_width

    def inspect(self, body, case, arm, *, condition="intact", donor=None):
        require(arm in self.read_kinds,"a registered delivered-read role is required")
        read_kind = self.read_kinds[arm]
        variant, = case["variants"].values()
        free = body["kind"]=="free"
        work = body["generation"]["spatial_state_work"] if free else body["work"]["spatial_state"]
        packets = work["observations"]
        prefix_tokens = body["generation"]["token_ids"] if free else variant["answer_ids"]
        canvases = body["work"]["backbone_calls"] if free else len(body["views"])
        require(len(packets)==canvases,"a state trace omitted an actual native canvas")
        result,physical = [],Counter()
        for index,packet in enumerate(packets):
            graph = self.parser.parse(variant["prompt_ids"]+prefix_tokens[:8*index])
            row, = packet["reads"]
            expected = self.reference.read(graph)
            def processor(value):
                nodes = 0 if value is None else len(value.vertices)
                channels = 0 if value is None else 2 if value.kind=="maze" else 1
                queries = 9 if value is not None and value.kind=="maze" else 0
                physical.update(processor_calls=1,node_rounds=70*nodes*channels,
                    dense_incidence_terms=70*channels*nodes*nodes,location_scores=nodes*queries,
                    coordinate_products=2*nodes*queries)
            processor(graph)
            actual = np.asarray(row["used_read"],dtype=np.float32)
            require(actual.shape==(8,7) and sha256(actual.tobytes()).hexdigest()==row["used_read_sha256"]
                and row["condition"]==condition and row["kind"]==("other" if graph is None else graph.kind)
                and row["public_identity"]==(None if graph is None else graph.identity())
                and row["offset"]==(0 if graph is None else graph.offset)
                and row["predicted_distance"]==expected["distance"],"a state trace changed its public input or read bytes")
            selected = expected[read_kind].copy()
            if condition=="crossover" and graph is not None and graph.kind=="maze":
                selected[:,:4] = expected["interpolation" if read_kind=="spatial" else "spatial"][:,:4]
            if donor is not None:
                donor_variant, = donor["variants"].values()
                donor_graph = self.parser.parse(donor_variant["prompt_ids"])
                require(graph is not None and donor_graph is not None and donor_graph.kind==graph.kind,
                        "the complete public donor must share the recipient task")
                donor_graph = replace(donor_graph,offset=graph.offset)
                processor(donor_graph)
                other = self.reference.read(donor_graph)
                columns = slice(0,4) if graph.kind=="maze" else slice(5,7)
                selected[:,columns] = other[read_kind][:,columns]
                require(row["donor_public_identity"]==donor_graph.identity()
                    and row["donor_visible_offset"]==graph.offset
                    and row["donor_predicted_distance"]==other["distance"],"the donor trace changed its public binding")
            close(actual,selected,"delivered seven-channel read")
            if index==0 and graph is not None:
                require(row["states_bitsets"]==bits(expected["states"])
                    and row["round_state_bitsets"]==[bits(step) for step in expected["history"]]
                    and row["first_hits"]==expected["hits"].tolist(),"actual synchronous states or first-hit times differ")
                close(row["spatial"],expected["spatial"],"first spatial read")
                close(row["interpolation"],expected["interpolation"],"first interpolation read")
            if graph is not None and graph.kind=="maze":
                attention = np.asarray(row["attention"],dtype=np.float64)
                close(attention,expected["attention"],"attention probabilities")
                close(row["locations"],expected["locations"],"soft coordinates")
                close(row["attention_max_mass"],attention.max(axis=1),"maximum attention mass")
                close(row["attention_entropy"],-(attention*np.log(np.maximum(attention,np.finfo(float).tiny))).sum(axis=1),
                      "attention entropy")
                require(row["attention_argmax"]==attention.argmax(axis=1).tolist(),"the saved attention ranking differs")
            require(all(np.isfinite(value) and value>=0 for key,value in packet.items() if key!="reads"),
                    "a native projection norm is invalid")
            if condition=="zero":
                require(packet["fp32_state_projection_norm"]==packet["cast_state_projection_norm"]==0,
                        "state suppression left a residual contribution")
            trace_values = 56
            if index==0 and graph is not None:
                trace_values += 112+72*expected["states"].size
            if graph is not None and graph.kind=="maze":
                trace_values += 9*len(graph.vertices)+18+27
            physical.update(projection_calls=1,projection_products=21504,
                observation_elements=4*8*384+8*self.hidden_width,trace_values=trace_values)
            result.append(dict(graph=graph,read=row,expected=expected,delivered=actual))
        require(Counter(work["actual"])==physical,"the independently recounted state processor, donor, projection or trace work differs")
        return result

    def acquire(self, case, inspected, *, arm):
        """Aggregate each case and true location once across N and correct-history R."""
        if not inspected or inspected[0]["graph"] is None:
            return
        graph,expected = inspected[0]["graph"],inspected[0]["expected"]
        require(graph.identity()==truth_graph(case["row"]).identity(),"the public deployment topology differs from scoring truth")
        key = arm+"/"+case["id"]
        if key not in self.scored:
            seeds = (graph.anchors[0],graph.source) if graph.kind=="maze" else (graph.source,)
            truth = np.stack([queue_distances(graph,seed,self.solver_work) for seed in seeds])
            row = dict(id=case["id"],arm=arm,kind=graph.kind,hit_errors=int((expected["hits"]!=truth).sum()),
                node_support=int(truth.size),never_support=int((truth==71).sum()),
                never_errors=int(((truth==71)&(expected["hits"]!=71)).sum()),
                predicted_distance=expected["distance"],distance=None,queries={},
                directed_ordering=None,delivered_role=arm)
            if graph.kind=="graph":
                choices = expected["states"][0,list(graph.anchors)]
                desired = (truth[0,list(graph.anchors)]!=71).astype(float)
                row["directed_ordering"] = bool(np.array_equal(choices,desired) and desired.sum()==1)
            else:
                row["distance"] = int(truth[0,graph.source])
            self.scored[key] = row
        row = self.scored[key]
        if graph.kind!="maze":
            return
        here = tuple(case["row"]["truth"]["start"])
        locations = [graph.vertices.index(here)]
        for move in case["row"]["reference"].split(","):
            here = next_cell(case["row"]["truth"]["maze"],here,move)
            require(here is not None and here in graph.vertices,"a scoring route leaves the public maze")
            locations.append(graph.vertices.index(here))
        require(len(locations)==row["distance"]+1 and locations[-1]==graph.source,
                "the complete scoring reference differs from its independent shortest path")
        center = (max(max(cell) for cell in graph.vertices)+1)/2
        coordinates = np.asarray(graph.vertices,dtype=np.float64)-center
        for packet in inspected:
            for local in range(9):
                time = packet["graph"].offset+local
                if time>=len(locations):
                    continue
                attention = np.asarray(packet["read"]["attention"][local],dtype=np.float64)
                target = locations[time]
                delivered = (packet["delivered"][local,:2] if local<8 else packet["delivered"][-1,2:4])
                query = dict(time=time,target_vertex=target,mass=float(attention[target]),
                    rank=1+int((attention>attention[target]).sum()),top_one=int(np.argmax(attention))==target,
                    entropy=float(packet["read"]["attention_entropy"][local]),
                    spatial_coordinate_error=float(np.linalg.norm(np.asarray(packet["read"]["locations"][local])-coordinates[target])),
                    delivered_coordinate_error=float(np.linalg.norm(delivered-coordinates[target])))
                if str(time) in row["queries"]:
                    old = row["queries"][str(time)]
                    require(old["top_one"]==query["top_one"] and old["rank"]==query["rank"],
                            "identical public location queries changed their ordering")
                    close([old[field] for field in ("mass","entropy","spatial_coordinate_error","delivered_coordinate_error")],
                          [query[field] for field in ("mass","entropy","spatial_coordinate_error","delivered_coordinate_error")],
                          "repeated supported location measurements")
                row["queries"][str(time)] = query

    def summary(self, arm, operation):
        own = {value["id"]:value for value in self.scored.values() if value["arm"]==arm}
        distant = [family for family in operation["families"] if family["split"]=="dev"]
        families = {}
        for family in distant:
            members = [own[key] for key in family["full"]]
            families[family["id"]] = dict(exact_distance=all(row["predicted_distance"]==row["distance"] for row in members),
                both_top_nine=all(all(row["queries"].get(str(time),{}).get("top_one",False) for time in range(9))
                                  for row in members))
        heldout_ids = {case["id"] for case in operation["cases"] if case["operation"]["split"]=="dev"}
        heldout = [row for key,row in own.items() if key in heldout_ids]
        for row in heldout:
            require(set(row["queries"])=={str(time) for time in range(row["distance"]+1)},
                    "correct-history replay omitted a supported held-out location")
        queries = [query for row in heldout for query in row["queries"].values()]
        counts = dict(active_cases=len(own),hit_errors=sum(row["hit_errors"] for row in own.values()),
            nodes=sum(row["node_support"] for row in own.values()),never=sum(row["never_support"] for row in own.values()),
            never_errors=sum(row["never_errors"] for row in own.values()),
            exact_distant_distances=sum(row["exact_distance"] for row in families.values()),
            both_top_nine=sum(row["both_top_nine"] for row in families.values()),heldout_queries=len(queries),
            high_mass=sum(row["mass"]>=.9 for row in queries),top_one=sum(row["top_one"] for row in queries))
        requirements = dict(exact_hits=counts["hit_errors"]==0,all_distant_distances=counts["exact_distant_distances"]==64,
            top_nine_families=counts["both_top_nine"]>=60,
            high_mass=bool(queries) and counts["high_mass"]>=.95*len(queries))
        return dict(counts=counts,requirements=requirements,passed=all(requirements.values()),
            distant_families=families,cases=own,read_role=arm,
            coordinate_interpretation="Delivered interpolation coordinates" if arm=="interpolation" else "Delivered soft spatial coordinates",
            duplicate_case_time_queries_counted_once=True,content_sha256=canonical(own))
