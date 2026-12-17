"""Separate four-suite workflow. Default calls only describe intended work."""

import argparse
import json
from pathlib import Path

from .acquisition import acquire, pin_index
from .execution import execute
from .planning import plan
from .preparation import prepare
from .runtime import Phase, canonical, read, reference, write


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pin", "acquire", "prepare", "plan", "run", "accept"))
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation/block8_structured_next.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pin", type=Path, default=Path("configs/evaluation/structured_conceptarc_pin.json"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--pytest-receipt", type=Path)
    parser.add_argument("--ruff-receipt", type=Path)
    parser.add_argument("--tensor-receipt", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse the same output directory and verified atomic cases")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--software-fixture-responses", type=Path,
                        help="Explicit software-only orchestration fixture; real plans reject this")
    args = parser.parse_args(argv)
    if not args.execute:
        value = dict(status="planned", action=args.action, model_work_started=False,
                     network_work_started=False, current_experiment_changed=False)
        if args.action == "plan" and args.dataset:
            value = plan(args.config, reference(args.dataset), args.output)
        print(json.dumps(value, indent=2))
        return 0
    try:
        if args.action == "pin":
            config = read(args.config)
            with Phase(args.output, "pin", canonical([str(args.pin.resolve()), "official-ConceptARC"]),
                       config["budgets"]["acquire"]).open() as budget:
                result = write(args.pin, pin_index(budget), budget=budget)
        elif args.action == "acquire":
            result = acquire(args.pin, args.output, read(args.config)["budgets"]["acquire"])
        elif args.action == "prepare":
            if args.cache is None:
                raise ValueError("--cache must name the pinned acquired manifest")
            result = prepare(args.config, reference(args.cache), args.output)
        elif args.action == "plan":
            if args.dataset is None:
                raise ValueError("--dataset must name a complete prepared manifest")
            result = plan(args.config, reference(args.dataset), args.output, execute=True)
        elif args.action == "accept":
            from .acceptance import make

            if any(p is None for p in (args.pytest_receipt, args.ruff_receipt, args.tensor_receipt)):
                raise ValueError("all three completed validation component receipts are required")
            result = make(args.output, dict(full_pytest=reference(args.pytest_receipt),
                                           ruff=reference(args.ruff_receipt),
                                           tensor_integration=reference(args.tensor_receipt)))
        else:
            if args.plan is None:
                raise ValueError("--plan must name an immutable comparison plan")
            kwargs = {}
            if args.software_fixture_responses:
                from .fixtures import file_factory

                kwargs.update(backend_factory=file_factory(args.software_fixture_responses), allow_fixture=True)
            result = execute(reference(args.plan), args.output,
                validation_ref=reference(args.validation) if args.validation else None, **kwargs)
        print(json.dumps(result, indent=2))
        return 3 if result.get("status") == "pending" else 0
    except (Exception, KeyboardInterrupt) as exc:
        if args.action == "run":
            write(args.output / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"), immutable=False)
        print(json.dumps(dict(status="failed", error=f"{type(exc).__name__}: {exc}")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
