#!/usr/bin/env python3
"""Configure or execute the matched hierarchical Block8 copy pilot."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ncm_lab.block8.interface_study import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
