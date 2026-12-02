"""Evaluate a ForensiX detector's robustness under social-media & channel laundering.

Usage:
    python scripts/eval_robustness.py --model commfor --real data/real --fake data/fake \\
        --out results/robustness_commfor.json --md-out results/robustness_commfor.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import forensix
from forensix.dataset import MEDIA_SUFFIXES
from forensix.robustness import evaluate_robustness, robustness_to_markdown


def _collect(folder: Path, limit: int | None = None) -> list[Path]:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES)
    return files[:limit] if limit else files


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Registered ForensiX model name")
    parser.add_argument("--real", type=Path, required=True, help="Folder of real media")
    parser.add_argument("--fake", type=Path, required=True, help="Folder of fake media")
    parser.add_argument("--transforms", nargs="+", default=None, help="Subset of laundering transforms")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Save JSON report")
    parser.add_argument("--md-out", type=Path, default=None, help="Save Markdown table")
    args = parser.parse_args(argv)

    real_files = _collect(args.real, args.max_per_class)
    fake_files = _collect(args.fake, args.max_per_class)
    detector = forensix.load(args.model, device=args.device, weights_path=args.weights)
    report = evaluate_robustness(detector, real_files, fake_files, transforms=args.transforms)
    md = robustness_to_markdown(report)
    print(md)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md)


if __name__ == "__main__":
    main()
