"""Freeze public-input state interventions and their complete inference leases."""

from collections import Counter, defaultdict

from ncm_lab.embedded.relation_input import routing

from .prefix_preparation import reserve_census


def intervention_rosters(rosters, families):
    all_cases = {}
    for name, cases in rosters.items():
        if name not in ("legacy", "added", "graphs", "sequences", "operation"):
            raise ValueError("an unchanged ordinary case bank is required")
        for case in cases:
            if case["id"] in all_cases or len(case["variants"]) != 1:
                raise ValueError("the registered banks require unique single-variant cases")
            all_cases[case["id"]] = case
    if len(all_cases) != 1642:
        raise ValueError("the complete 1642-question ordinary matrix is required")
    active, mazes, kind_count = [], [], Counter()
    for key, case in sorted(all_cases.items()):
        variant, = case["variants"].values()
        route = routing(variant["prompt_ids"])
        if route is None:
            continue
        kind = route[0]
        active.append(dict(recipient=key, donor=None))
        kind_count[kind] += 1
        if kind == "maze":
            mazes.append(dict(recipient=key, donor=None))
    if (len(active), len(mazes), dict(kind_count)) != (843, 767, dict(maze=767, graph=76)):
        raise ValueError("the complete public marker activation census changed")
    sibling, neutral = [], []
    for family in families:
        if family["split"] != "dev":
            continue
        members = [member["full"]["id"] for member in family["cases"]]
        if len(members) != 2 or any(key not in all_cases for key in members):
            raise ValueError("both frozen distant siblings must remain in the tracking roster")
        sibling.extend(dict(recipient=members[index], donor=members[1-index]) for index in range(2))
        donor = family["nuisance_case"]["id"]
        if donor not in all_cases or family["neutral"]["member"] not in (0, 1):
            raise ValueError("the predesignated route-preserving public donor changed")
        neutral.append(dict(recipient=members[family["neutral"]["member"]], donor=donor))
    directed = []
    pairs = defaultdict(list)
    for case in rosters["graphs"]:
        pairs[case["root_id"]].append(case["id"])
    for root, members in sorted(pairs.items()):
        members.sort()
        if len(members) != 2:
            raise ValueError("a frozen directed family requires both public switch questions")
        directed.extend(dict(recipient=members[index], donor=members[1-index]) for index in range(2))
    result = dict(intact=[dict(row) for row in active], zero=[dict(row) for row in active],
                  crossover=mazes, sibling=sibling, neutral=neutral, directed=directed)
    if {key:len(value) for key,value in result.items()} != dict(
            intact=843, zero=843, crossover=767, sibling=128, neutral=64, directed=64):
        raise ValueError("the complete additional intervention matrix changed")
    for condition, requests in result.items():
        if len({request["recipient"] for request in requests}) != len(requests):
            raise ValueError("a diagnostic condition repeats a recipient")
        for request in requests:
            recipient = all_cases[request["recipient"]]
            request["cap"] = 8 if condition == "intact" else recipient["cap"]
            request["context"] = recipient.get("context", 4096)
    return result


def census(rosters, interventions):
    all_cases = {case["id"]:case for cases in rosters.values() for case in cases}
    ordinary = {name:reserve_census(cases, (8, 8, 1)) for name,cases in rosters.items()}
    diagnostic = {}
    donors = 0
    for condition, requests in interventions.items():
        cases = [dict(cap=row["cap"], variants=all_cases[row["recipient"]]["variants"]) for row in requests]
        diagnostic[condition] = reserve_census(cases, (8,))
        donors += sum(row["cap"]//8 for row in requests if row["donor"] is not None)
    result = Counter()
    for values in [*ordinary.values(), *diagnostic.values()]:
        result.update(values)
    if dict(result) != dict(passes=7635, calls=181311, source=57979889, answer=511032, canvas=376824):
        raise ValueError("the complete ordinary and intervention lease census differs")
    if donors != 1088:
        raise ValueError("the complete separately metered public-donor call count differs")
    return dict(ordinary=ordinary, diagnostics=diagnostic, per_arm=dict(result), donor_calls_per_arm=donors,
                both_arms={key:2*value for key,value in result.items()})
