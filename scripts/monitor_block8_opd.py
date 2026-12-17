"""Read-only step and major-stage follower for the hierarchy OPD workflow."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ncm_lab.block8.opd import follow  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
if __name__ == "__main__":
    follow(parser.parse_args().output)
