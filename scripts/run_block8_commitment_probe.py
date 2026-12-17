"""Run the frozen intermediate-commitment experiment."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncm_lab.block8.commitment_probe import main

if __name__ == "__main__":
    raise SystemExit(main())
