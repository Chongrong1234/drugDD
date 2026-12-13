"""Benchmark evaluation suites (Exp 1-4 and Official Five-Arena Protocol)."""

from lamdiff.evaluation.benchmarks.common import (
    build_target_conditioning_tensors,
    build_trained_lamdiff_bundle,
    evaluate_from_standardized_files,
    prepare_standardized_baseline_sdf,
)
from lamdiff.evaluation.benchmarks.exp1_general import run_exp1_general_benchmark
from lamdiff.evaluation.benchmarks.exp2_oncology import run_exp2_oncology_benchmark
from lamdiff.evaluation.benchmarks.exp3_selectivity import (
    CNS_PROPERTY_WINDOW,
    run_exp3_selectivity_benchmark,
)
from lamdiff.evaluation.benchmarks.exp4_ablations import run_exp4_ablations_benchmark
from lamdiff.evaluation.benchmarks.official_arenas import (
    build_leakfree_training_real_vina_dpo_dataset,
    run_arena1_test_set1,
    run_arena2_test_set2,
    run_arena3_jnk3_gsk3b,
    run_arena4_oncology,
    run_arena5_selectivity_and_ablations,
)

__all__ = [
    "CNS_PROPERTY_WINDOW",
    "build_leakfree_training_real_vina_dpo_dataset",
    "build_target_conditioning_tensors",
    "build_trained_lamdiff_bundle",
    "evaluate_from_standardized_files",
    "prepare_standardized_baseline_sdf",
    "run_arena1_test_set1",
    "run_arena2_test_set2",
    "run_arena3_jnk3_gsk3b",
    "run_arena4_oncology",
    "run_arena5_selectivity_and_ablations",
    "run_exp1_general_benchmark",
    "run_exp2_oncology_benchmark",
    "run_exp3_selectivity_benchmark",
    "run_exp4_ablations_benchmark",
]
