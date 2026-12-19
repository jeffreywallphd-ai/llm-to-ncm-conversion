#!/usr/bin/env python3
"""Prepare or execute the separately registered Block8 answer-format assay."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ncm_lab.block8.structured_eval.runtime import reference  # noqa: E402
from ncm_lab.block8.structured_eval.serialization_execution import execute  # noqa: E402
from ncm_lab.block8.structured_eval.serialization_plan import seal  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predecessor", type=Path)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--prior-preparation", action="append", type=Path, default=[])
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--resource-policy", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dict(status="planned", action=args.action, model_work=False, downloads=False)))
        return 0
    if args.action == "prepare":
        if args.predecessor is None or args.decision is None:
            parser.error("prepare requires the verified predecessor audit and accepted decision snapshot")
        decision = reference(args.decision)
        if args.decision.resolve().parent != args.output.resolve():
            parser.error("decision snapshot must be in the owned assay output directory")
        previous = tuple(reference(path) for path in args.prior_preparation)
        result = seal(reference(args.predecessor), decision, args.output, prior_preparation=previous)
    else:
        if args.acceptance is None or args.resource_policy is None:
            parser.error("run requires exact-source software acceptance and a bound guardian policy")
        result = execute(reference(args.output / "plan.json"), args.output,
                         reference(args.acceptance), reference(args.resource_policy))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
