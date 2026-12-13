"""Structured runtime logging and deterministic CSV / WandB experiment tracking."""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_LOGGING_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a consistent, human-readable root logger for CLI execution."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    pkg_logger = logging.getLogger("lamdiff")
    pkg_logger.setLevel(level)
    if not pkg_logger.handlers:
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False
    _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under ``lamdiff``."""
    configure_logging()
    if not name.startswith("lamdiff"):
        name = f"lamdiff.{name}"
    return logging.getLogger(name)


class DualExperimentLogger:
    """Deterministic CSV metric logger with optional non-blocking offline WandB mirroring."""

    def __init__(
        self,
        log_dir: str | Path,
        experiment_name: str,
        enable_wandb: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "metrics.csv"
        self.history: List[Dict[str, Any]] = []
        self._fieldnames: Optional[List[str]] = None
        self._wandb_run = None

        if config is not None:
            (self.log_dir / "config.json").write_text(
                json.dumps(config, indent=2, default=str),
                encoding="utf-8",
            )

        if enable_wandb:
            try:
                import wandb  # type: ignore[import-not-found]

                self._wandb_run = wandb.init(
                    project="LaMDiff-MTD2025",
                    name=experiment_name,
                    config=config or {},
                    mode="offline",
                    dir=str(self.log_dir),
                )
            except Exception as exc:
                get_logger(__name__).warning("WandB initialization skipped: %s", exc)
                self._wandb_run = None

    def log(self, row: Dict[str, Any]) -> None:
        """Append a single scalar metric row to in-memory history, CSV, and optional WandB."""
        self.history.append(dict(row))
        write_header = not self.csv_path.exists() or self._fieldnames is None
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())

        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in self._fieldnames})

        if self._wandb_run is not None:
            self._wandb_run.log(row)

    def close(self) -> None:
        """Flush and close any external experiment tracking session."""
        if self._wandb_run is not None:
            self._wandb_run.finish()
