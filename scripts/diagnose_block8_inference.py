"""Plan, execute or inspect bounded inference diagnostics without changing training."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ncm_lab.block8.inference_experiment import execute, plan_experiment  # noqa: E402
from ncm_lab.runtime.io import read  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(read(args.output / "status.json"), indent=2))
        return 0
    if args.experiment:
        path = plan_experiment(args.experiment, args.output)
    else:
        path = args.output / "plan.json"
        if not path.is_file():
            parser.error("--experiment is required to create the plan")
    if args.execute:
        return 0 if execute(path)["status"] == "completed" else 2
    print(json.dumps(dict(status="planned", plan=str(path)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
