"""Follow step-based progress of the two-arm pilot without changing its artifacts."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from ncm_lab.block8.pilot import monitor  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--once",action="store_true")
    args = parser.parse_args()
    monitor(args.output,follow=not args.once)
