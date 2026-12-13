"""Common infrastructure utilities for logging, path resolution, and checkpoints."""

from lamdiff.utils.checkpoint import load_model_checkpoint, save_training_checkpoint
from lamdiff.utils.logging import DualExperimentLogger, configure_logging, get_logger
from lamdiff.utils.paths import (
    PACKAGE_ROOT,
    PROJECT_ROOT,
    get_data_root,
    get_default_config_dir,
    get_output_root,
)

__all__ = [
    "DualExperimentLogger",
    "PACKAGE_ROOT",
    "PROJECT_ROOT",
    "configure_logging",
    "get_data_root",
    "get_default_config_dir",
    "get_logger",
    "get_output_root",
    "load_model_checkpoint",
    "save_training_checkpoint",
]
