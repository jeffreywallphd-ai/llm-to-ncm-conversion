"""Plan or explicitly execute a separate frozen development-panel evaluation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncm_lab.block8.panel_evaluation import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
