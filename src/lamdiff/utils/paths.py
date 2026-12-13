"""Centralized path and environment-variable resolution utilities."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent


def get_data_root(default: str | Path = "./data") -> Path:
    """Resolve ``DATA_ROOT`` from environment or fallback path."""
    env_root = os.environ.get("LAMDIFF_DATA_ROOT") or os.environ.get("DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return Path(default).expanduser()


def get_output_root(default: str | Path = "./outputs") -> Path:
    """Resolve ``LAMDIFF_OUTPUT_ROOT`` from environment or fallback path."""
    env_out = os.environ.get("LAMDIFF_OUTPUT_ROOT")
    if env_out:
        return Path(env_out).expanduser()
    return Path(default).expanduser()


def get_default_config_dir() -> Path:
    """Locate the repository ``configs/`` directory reliably across working directories."""
    cwd_configs = Path.cwd() / "configs"
    if cwd_configs.is_dir():
        return cwd_configs
    repo_configs = PROJECT_ROOT / "configs"
    if repo_configs.is_dir():
        return repo_configs
    return cwd_configs
