"""Command-line interfaces for training, benchmarking, and artifact generation."""

from lamdiff.cli.benchmark_speed import run_speed_benchmark
from lamdiff.cli.train import run_all_three_stages

__all__ = [
    "run_all_three_stages",
    "run_speed_benchmark",
]
