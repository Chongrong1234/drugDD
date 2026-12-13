"""CLI entrypoint for generating Exp 1-4 LaTeX booktabs tables and vector figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lamdiff.evaluation.reporting import generate_all_paper_artifacts
from lamdiff.utils.paths import get_output_root


def main() -> None:
    out_root = get_output_root()
    parser = argparse.ArgumentParser(
        description="Generate LaTeX booktabs tables and PDF/PNG vector figures."
    )
    parser.add_argument("--eval-root", type=Path, default=out_root / "eval")
    parser.add_argument(
        "--artifact-out-dir", type=Path, default=out_root / "paper_artifacts"
    )
    parser.add_argument("--num-mols-if-missing", type=int, default=16)
    args = parser.parse_args()

    manifest = generate_all_paper_artifacts(
        eval_root=args.eval_root,
        artifact_out_dir=args.artifact_out_dir,
        num_mols_if_missing=args.num_mols_if_missing,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
