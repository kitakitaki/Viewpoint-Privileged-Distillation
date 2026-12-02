"""Evaluate the frozen direct-shape study on the fixed native reference pixels."""

import argparse
from pathlib import Path
import torch
from revision import evaluate
from revision.direct import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--core", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    score(args.run_root, list(("base", "direct", "student0", "angle") if args.core else evaluate.ALL))


if __name__ == "__main__":
    main()
