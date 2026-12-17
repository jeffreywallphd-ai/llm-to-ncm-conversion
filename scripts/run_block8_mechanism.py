"""Run frozen-model conditioning and commitment diagnostics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncm_lab.block8.mechanism import main

if __name__ == "__main__":
    raise SystemExit(main())
