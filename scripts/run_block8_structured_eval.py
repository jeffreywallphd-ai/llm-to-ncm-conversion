#!/usr/bin/env python3
"""Separate structured evaluation launcher; see docs/block8_structured_evaluation_workflow.md."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ncm_lab.block8.structured_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
