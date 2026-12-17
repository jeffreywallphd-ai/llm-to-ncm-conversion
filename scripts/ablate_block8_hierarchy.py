"""Plan, run or inspect the frozen-checkpoint hierarchy contribution ablation."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ncm_lab.block8.hierarchy_ablation import execute_ablation, plan_ablation  # noqa: E402
from ncm_lab.runtime.io import read  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-plan", type=Path)
    parser.add_argument("--supersedes", type=Path, help="preserved earlier plan superseded by this design")
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(read(args.output / "status.json"), indent=2))
        return 0
    if args.parent_plan:
        path = plan_ablation(args.parent_plan, args.output, supersedes=args.supersedes)
    else:
        path = args.output / "plan.json"
        if not path.is_file():
            parser.error("--parent-plan required to create the experiment")
    if args.execute:
        return 0 if execute_ablation(path)["status"] == "completed" else 2
    print(json.dumps(dict(status="planned", plan=str(path)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
