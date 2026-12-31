#!/usr/bin/env python3
"""Run the separately registered early-versus-late Block8 slot study."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from ncm_lab.block8.slot_query_study import main


if __name__ == "__main__":
    raise SystemExit(main())
