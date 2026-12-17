"""Plan, execute or resume the overfit-gated hierarchy OPD workflow."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncm_lab.block8.opd import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
