#!/usr/bin/env python3
"""Prepare, train and evaluate the matched native8 position-loss workflow."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ncm_lab.block8.position_weight_study import main

if __name__ == "__main__":
    # Keep one controller across authoring, training and structured evaluation.
    # Workers/monitors must remain callable while that controller owns the lock.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--output", type=Path)
    probe.add_argument("--execute", action="store_true")
    probe.add_argument("--monitor", action="store_true")
    probe.add_argument("--worker")
    selected, _ = probe.parse_known_args()
    if selected.execute and not selected.monitor and selected.worker is None and selected.output:
        from ncm_lab.block8.panel_evaluation import kernel_lock

        with kernel_lock(selected.output / "workflow-controller.lock"):
            raise SystemExit(main())
    else:
        raise SystemExit(main())
