#!/usr/bin/env python3
"""Monitor major stages and optimizer milestones across the seed program."""
import sys

from ncm_lab.block8.coverage_seed_study import main

if __name__ == "__main__":
    raise SystemExit(main(["--monitor", *sys.argv[1:]]))
