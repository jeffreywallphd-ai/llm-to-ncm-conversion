"""Certify immutable operation labels without loading a teacher or generator."""

import argparse
from pathlib import Path

from ncm_lab.embedded.relation_input import RelationParser
from .relation_data import SCHEMA, certify, labels, rail_cases
from .spatial_input_plan import bounded_input
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, checked, raw, reference, source_identity, write


GIB, MIB = 1024**3, 1024**2
CAPS = dict(read_bytes=GIB, write_bytes=128 * MIB, retained_bytes=128 * MIB,
            files=32768, solver_nodes=50000000, candidates=512, tokenizer_positions=5000000)
DATA_SOURCE = ("block8/relation_data.py", "block8/relation_preparation.py",
               "embedded/relation_input.py")


def prepare(parent_ref, decision_ref, proposal_ref, output):
    output = Path(output).resolve()
    identity = canonical([SCHEMA, parent_ref, decision_ref, proposal_ref])
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(output, "operation_preparation", identity, policy).open() as budget:
        source = source_identity()
        budget.charge(read_bytes=8 * MIB, files=1024)
        raw(decision_ref["manifest"], limit=64 * 1024, budget=budget)
        raw(proposal_ref["manifest"], limit=128 * 1024, budget=budget)
        for ref in (decision_ref, proposal_ref):
            if reference(ref["manifest"], budget) != ref:
                raise ValueError("the accepted decision or proposal changed")
        parent = bounded_input(parent_ref, budget)
        if parent["schema"] != "block8_spatial_input_v1":
            raise ValueError("the closed matched spatial-input study is required")
        audit_ref = reference(Path(parent_ref["manifest"]).parent / "evaluation-audit.json", budget)
        audit = checked(audit_ref, budget)
        if audit["status"] != "passed" or audit["plan"] != parent_ref:
            raise ValueError("the predecessor must have a closed raw-outcome audit")
        corpus = bounded_input(parent["corpus"], budget)["records"]
        draws = bounded_input(parent["draws"], budget)
        core = bounded_input(parent["spatial_input"]["core"], budget)["cases"]
        added = bounded_input(parent["spatial_input"]["added"], budget)["cases"]
        cases = [*core, *added]
        if (len(corpus), len(draws), len(cases)) != (1687, 1500, 842):
            raise ValueError("the complete matched source data is required")
        tokenizer = RealTokenizer(dict(asset_root=parent["asset_root"], settings=parent["inputs"]["settings"]))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("the operation preparation tokenizer differs")
        work = WorkLease(budget)
        training, scoring, witness = labels(corpus, cases, draws, tokenizer, work)
        existing = [*corpus, *(dict(case, prompt_ids=next(iter(case["variants"].values()))["prompt_ids"])
                              for case in cases)]
        rails, pairs = rail_cases(existing, tokenizer, work)
        parser = RelationParser(tokenizer.inner)
        rail_labels = [certify(case["id"], parser.parse(case["variants"]["legacy"]["prompt_ids"]),
                               case["row"], work)[0] for case in rails]
        common = dict(schema=SCHEMA, corpus=parent["corpus"], draws=parent["draws"])
        train_ref = write(output / "training-operation-labels.json", dict(common, records=training), budget=budget)
        eval_ref = write(output / "evaluation-operation-labels.json",
                         dict(schema=SCHEMA, records=[*scoring, *rail_labels], fitting_use=False), budget=budget)
        rail_ref = write(output / "directed-switch-roster.json", dict(cases=rails, pairs=pairs), budget=budget)
        result = dict(schema=SCHEMA, parent=parent_ref, parent_audit=audit_ref,
                      decision=decision_ref, proposal=proposal_ref, model_calls=0, optimizer_updates=0,
                      corpus=parent["corpus"], draws=parent["draws"], tokenizer=tokenizer.identity(),
                      training_labels=train_ref, evaluation_labels=eval_ref, directed_switches=rail_ref,
                      witnesses=witness, actual_cpu_work=work.actual,
                      data_source={key: source[key] for key in DATA_SOURCE})
        result_ref = write(output / "operation-preparation.json", result, budget=budget)
        budget.record.update(result=result_ref, model_calls=0, optimizer_updates=0,
                             actual_cpu_work=work.actual)
        budget.durable()
    return result_ref


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.execute:
        print(prepare(reference(args.parent), reference(args.decision), reference(args.proposal), args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
