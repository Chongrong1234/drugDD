"""Preparation CLI for the CrossDocked2020 K=1 benchmark.

Usage
-----
    python -m lamdiff.data.prepare_crossdocked --list
    python -m lamdiff.data.prepare_crossdocked            # validate + build bundle
    python -m lamdiff.data.prepare_crossdocked --with-embeddings   # also cache ESM-C

The input is the auditable task table described in
:mod:`lamdiff.evaluation.benchmarks.crossdocked` (``data/crossdocked2020/test_pairs.csv``).
Validation is strict: a malformed table fails here, not three hours into docking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from lamdiff.data.registry import get_spec
from lamdiff.evaluation.benchmarks.crossdocked import (
    PAIR_TABLE_NAME,
    build_crossdocked_tasks,
    ensure_embeddings,
    load_or_build_bundle,
    preflight,
    read_pair_table,
)
from lamdiff.utils.logging import get_logger
from lamdiff.utils.paths import get_data_root

logger = get_logger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare / validate the CrossDocked2020 100-target test split."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=get_data_root() / "crossdocked2020",
        help="Directory holding test_pairs.csv (and the cached bundle).",
    )
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Also compute and cache full-length ESM-C embeddings for the test proteins.",
    )
    parser.add_argument(
        "--max-keep-residues", type=int, default=1536, help="Embedding truncation length."
    )
    parser.add_argument(
        "--molecules-per-task", type=int, default=100, help="Generation budget per target."
    )
    parser.add_argument(
        "--dock-per-task", type=int, default=None, help="Docking budget per target."
    )
    parser.add_argument("--list", action="store_true", help="Print readiness and exit.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable output.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    data_dir: Path = Path(args.data_dir)

    if args.list:
        report = preflight(data_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["pair_table_present"] else 1

    spec = get_spec("crossdocked2020")
    avail = spec.check()
    if not avail.ok:
        logger.error(avail.explain())
        logger.error(
            "The registry also expects a prepared bundle under %s.", spec.required[0].path
        )

    table = data_dir / PAIR_TABLE_NAME
    entries = read_pair_table(table)
    logger.info("Validated %d CrossDocked2020 task(s) from %s", len(entries), table)

    load_or_build_bundle(data_dir)

    if args.with_embeddings:
        cache = data_dir / f"esmc_crossdocked_L{args.max_keep_residues}.pt"
        embeddings = ensure_embeddings(entries, cache, max_keep_residues=args.max_keep_residues)
        logger.info("Cached %d protein embedding(s) -> %s", len(embeddings), cache)

    tasks = build_crossdocked_tasks(
        molecules_per_task=args.molecules_per_task,
        dock_molecules=args.dock_per_task,
        data_dir=data_dir,
    )
    summary = {
        "tasks": len(tasks),
        "first_task": tasks[0].task_id if tasks else None,
        "molecules_per_task": args.molecules_per_task,
        "dock_per_task": args.dock_per_task,
        "ready": True,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
