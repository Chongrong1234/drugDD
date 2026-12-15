"""Publication-grade LaTeX booktabs table and PDF/PNG vector figure generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)
import numpy as np
from scipy import stats

from lamdiff.data.assets import (
    OFFICIAL_JNK3_GSK3B_BASELINES,
    OFFICIAL_ONCOLOGY_LAMGEN_TOP500,
    OFFICIAL_TEST_SET_1_SUMMARY,
    OFFICIAL_TEST_SET_2_LAMGEN_SUMMARY,
)
from lamdiff.evaluation.benchmarks.exp1_general import run_exp1_general_benchmark
from lamdiff.evaluation.benchmarks.exp2_oncology import run_exp2_oncology_benchmark
from lamdiff.evaluation.benchmarks.exp3_selectivity import run_exp3_selectivity_benchmark
from lamdiff.evaluation.benchmarks.exp4_ablations import run_exp4_ablations_benchmark


def compute_welch_pvalue(ref_vals: List[float], other_vals: List[float]) -> str:
    """Compute two-sided Welch's t-test p-value comparing LaMDiff vs baseline Max Vina."""
    if len(ref_vals) < 2 or len(other_vals) < 2:
        return "N/A"
    a = np.asarray(ref_vals, dtype=np.float64)
    b = np.asarray(other_vals, dtype=np.float64)
    if a.shape == b.shape and np.allclose(a, b):
        return "1.00"
    if np.std(a) < 1e-8 and np.std(b) < 1e-8 and abs(np.mean(a) - np.mean(b)) < 1e-8:
        return "1.00"
    _, pval = stats.ttest_ind(a, b, equal_var=False)
    if np.isnan(pval):
        return "1.00"
    if pval < 1e-3:
        return f"{pval:.1e}"
    return f"{pval:.3f}"


def _escape_tex(name: str) -> str:
    return name.replace("_", r"\_")


def _write_exp1_latex_table(exp1: Dict[str, Any], out_path: Path) -> None:
    split = exp1["splits"]["mtd2025_seqid_lt_04"]["methods"]
    lam_vals = split["LaMDiff"]["max_vina_values"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exp 1: Unseen Low-Homology Dual-Target Generalization ($\text{SeqID} < 0.4$).}",
        r"\label{tab:exp1_general}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Max Vina ($\downarrow$) & Dual High Aff. ($\uparrow$) & Bond Angle JSD ($\downarrow$) & Validity ($\uparrow$) & Latency (s/mol $\downarrow$) & $p$-value \\",
        r"\midrule",
    ]
    for m_name, m in split.items():
        pval = "---" if m_name == "LaMDiff" else compute_welch_pvalue(lam_vals, m["max_vina_values"])
        bold_open = r"\textbf{" if m_name == "LaMDiff" else ""
        bold_close = "}" if m_name == "LaMDiff" else ""
        lines.append(
            f"{bold_open}{_escape_tex(m_name)}{bold_close} & "
            f"${m['max_vina_mean']:.2f} \\pm {m['max_vina_std']:.2f}$ & "
            f"{m['joint_high_affinity_rate'] * 100:.1f}\\% & "
            f"{m['bond_angle_jsd']:.3f} & "
            f"{m['validity'] * 100:.1f}\\% & "
            f"{m['sec_per_mol']:.3f} & "
            f"{pval} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_exp2_latex_table(exp2: Dict[str, Any], out_path: Path) -> None:
    triple = exp2["systems"]["EGFR_HER2_VEGFR2"]["methods"]
    lam_vals = triple["LaMDiff"]["max_vina_values"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exp 2: Triple-Target Oncology Design (\texttt{EGFR/HER2/VEGFR2}, 37 Gold Actives Excluded).}",
        r"\label{tab:exp2_oncology}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Top-10\% Vina ($\downarrow$) & Max Vina ($\downarrow$) & Pharm. Recov. ($\uparrow$) & Scaffold Hop ($\uparrow$) & QED\&SA Hit ($\uparrow$) & $p$-value \\",
        r"\midrule",
    ]
    for m_name, m in triple.items():
        pval = "---" if m_name == "LaMDiff" else compute_welch_pvalue(lam_vals, m["max_vina_values"])
        lines.append(
            f"{_escape_tex(m_name)} & "
            f"{m['top10_joint_vina']:.2f} & "
            f"${m['max_vina_mean']:.2f} \\pm {m['max_vina_std']:.2f}$ & "
            f"{m['pharmacophore_recovery_rate'] * 100:.1f}\\% & "
            f"{m['scaffold_hopping_rate'] * 100:.1f}\\% & "
            f"{m['qed_sa_joint_rate'] * 100:.1f}\\% & "
            f"{pval} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_exp3_latex_table(exp3: Dict[str, Any], out_path: Path) -> None:
    methods = exp3["methods"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exp 3: Zero-Shot Off-Target Avoidance (\texttt{EGFR/HER2} vs \texttt{JAK2/hERG}) \& CNS Window Control.}",
        r"\label{tab:exp3_selectivity}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & Selectivity $\Delta$Vina ($\uparrow$) & Max On-Target Vina ($\downarrow$) & CNS Hit Rate ($\uparrow$) & Throughput (hits/s $\uparrow$) & Latency (s/mol) \\",
        r"\midrule",
    ]
    for m_name, m in methods.items():
        lines.append(
            f"{_escape_tex(m_name)} & "
            f"{m['selectivity_delta_vina']:+.2f} & "
            f"${m['max_vina_mean']:.2f} \\pm {m['max_vina_std']:.2f}$ & "
            f"{m['property_window_hit_rate'] * 100:.1f}\\% & "
            f"{m['qualified_throughput_mol_per_s']:.2f} & "
            f"{m['sec_per_mol']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_exp4_latex_table(exp4: Dict[str, Any], out_path: Path) -> None:
    variants = exp4["variants"]
    lam_vals = variants["Full_LaMDiff"]["max_vina_values"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exp 4: Architectural \& Min-Max Diffusion-DPO Ablation Study.}",
        r"\label{tab:exp4_ablations}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Ablation Variant & Max Vina ($\downarrow$) & Dual High Aff. ($\uparrow$) & Torsion JSD ($\downarrow$) & Validity ($\uparrow$) & $p$-value \\",
        r"\midrule",
    ]
    for v_name, m in variants.items():
        pval = "---" if v_name == "Full_LaMDiff" else compute_welch_pvalue(lam_vals, m["max_vina_values"])
        lines.append(
            f"{_escape_tex(v_name)} & "
            f"${m['max_vina_mean']:.2f} \\pm {m['max_vina_std']:.2f}$ & "
            f"{m['joint_high_affinity_rate'] * 100:.1f}\\% & "
            f"{m['torsion_angle_jsd']:.3f} & "
            f"{m['validity'] * 100:.1f}\\% & "
            f"{pval} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_fig1_joint_affinity_scatter(exp2: Dict[str, Any], fig_dir: Path) -> None:
    egfr_her2 = exp2["systems"]["EGFR_HER2"]["methods"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    palette = [
        ("LaMDiff", "#1b6ca8", "o", 46),
        ("LaMGen_ZeroShot", "#e07a5f", "s", 34),
        ("AIxFuse", "#81b29a", "^", 34),
    ]
    for m_name, color, marker, sz in palette:
        if m_name not in egfr_her2:
            continue
        pts = np.asarray(egfr_her2[m_name]["per_mol_target_vina"], dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] >= 2:
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                label=m_name.replace("_", " "),
                c=color,
                marker=marker,
                s=sz,
                alpha=0.82,
                edgecolors="white",
                linewidths=0.5,
            )

    ax.axvline(-7.8, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(-7.8, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xlabel("EGFR Binding Score (Vina kcal/mol, lower is better)")
    ax.set_ylabel("HER2 Binding Score (Vina kcal/mol, lower is better)")
    ax.set_title("Joint Dual-Target Affinity Distribution (EGFR / HER2)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_joint_affinity_scatter.pdf")
    fig.savefig(fig_dir / "fig1_joint_affinity_scatter.png", dpi=300)
    plt.close(fig)


def _plot_fig2_barrel_effect_boxplot(exp4: Dict[str, Any], fig_dir: Path) -> None:
    variants = exp4["variants"]
    ordered_keys = [
        k
        for k in [
            "Full_LaMDiff",
            "wo_Stage3_MinMax_DPO",
            "Sync_Noise_Schedule",
            "Mean_Pooling_Targets",
            "Causal_AR_Backbone",
        ]
        if k in variants
    ]
    data = [variants[k]["max_vina_values"] for k in ordered_keys]
    labels = [
        k.replace("Full_LaMDiff", "LaMDiff (Full)")
        .replace("wo_Stage3_MinMax_DPO", "w/o Min-Max DPO")
        .replace("Sync_Noise_Schedule", "Sync Schedule")
        .replace("Mean_Pooling_Targets", "Mean Pooling")
        .replace("Causal_AR_Backbone", "Causal AR")
        for k in ordered_keys
    ]

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=300)
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.52)
    colors = ["#1b6ca8", "#4ea8de", "#80ed99", "#f4a261", "#e76f51"]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)

    ax.set_ylabel("Worst-Target Max Vina (kcal/mol, lower overcomes barrel effect)")
    ax.set_title("Barrel-Effect Bottleneck Affinity Across LaMDiff Ablations")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_barrel_effect_boxplot.pdf")
    fig.savefig(fig_dir / "fig2_barrel_effect_boxplot.png", dpi=300)
    plt.close(fig)


def _plot_fig3_steps_speed_pareto(exp4: Dict[str, Any], fig_dir: Path) -> None:
    curve = exp4["pareto_curve"]
    steps = [int(c["num_steps"]) for c in curve]
    latencies = [float(c["sec_per_mol"]) for c in curve]
    max_vinas = [float(c["max_vina_mean"]) for c in curve]

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=300)
    ax.plot(
        latencies,
        max_vinas,
        marker="o",
        linewidth=2.0,
        color="#1b6ca8",
        markersize=8,
        label="LaMDiff Pareto Curve",
    )
    for s, x, y in zip(steps, latencies, max_vinas):
        ax.annotate(
            f"{s} steps", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8.5
        )

    ax.axvline(
        1.0,
        color="#d62828",
        linestyle="--",
        linewidth=1.1,
        label="Sub-second target (1.0 s/mol)",
    )
    ax.set_xlabel("Generation Latency (s / molecule)")
    ax.set_ylabel("Mean Worst-Target Max Vina (kcal/mol, lower is better)")
    ax.set_title("Sampling Steps vs. Sub-Second Multi-Target Pareto Frontier")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_steps_speed_pareto.pdf")
    fig.savefig(fig_dir / "fig3_steps_speed_pareto.png", dpi=300)
    plt.close(fig)


def generate_all_paper_artifacts(
    eval_root: str | Path = "./outputs/eval",
    artifact_out_dir: str | Path = "./outputs/paper_artifacts",
    num_mols_if_missing: int = 16,
) -> Dict[str, Any]:
    """Load or run Exp 1-4 benchmarks and compile LaTeX tables + PDF/PNG vector figures."""
    eroot = Path(eval_root)
    out = Path(artifact_out_dir)
    tab_dir = out / "tables"
    fig_dir = out / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1 = eroot / "exp1_general" / "exp1_results.json"
    f2 = eroot / "exp2_oncology" / "exp2_results.json"
    f3 = eroot / "exp3_selectivity" / "exp3_results.json"
    f4 = eroot / "exp4_ablations" / "exp4_results.json"

    exp1 = (
        json.loads(f1.read_text(encoding="utf-8"))
        if f1.exists()
        else run_exp1_general_benchmark(num_mols=num_mols_if_missing, output_dir=f1.parent)
    )
    exp2 = (
        json.loads(f2.read_text(encoding="utf-8"))
        if f2.exists()
        else run_exp2_oncology_benchmark(num_mols=num_mols_if_missing, output_dir=f2.parent)
    )
    exp3 = (
        json.loads(f3.read_text(encoding="utf-8"))
        if f3.exists()
        else run_exp3_selectivity_benchmark(
            num_mols=num_mols_if_missing, output_dir=f3.parent
        )
    )
    exp4 = (
        json.loads(f4.read_text(encoding="utf-8"))
        if f4.exists()
        else run_exp4_ablations_benchmark(num_mols=num_mols_if_missing, output_dir=f4.parent)
    )

    _write_exp1_latex_table(exp1, tab_dir / "table1_exp1_general.tex")
    _write_exp2_latex_table(exp2, tab_dir / "table2_exp2_oncology.tex")
    _write_exp3_latex_table(exp3, tab_dir / "table3_exp3_selectivity.tex")
    _write_exp4_latex_table(exp4, tab_dir / "table4_exp4_ablations.tex")

    _plot_fig1_joint_affinity_scatter(exp2, fig_dir)
    _plot_fig2_barrel_effect_boxplot(exp4, fig_dir)
    _plot_fig3_steps_speed_pareto(exp4, fig_dir)

    manifest = {
        "tables": sorted(str(p) for p in tab_dir.glob("*.tex")),
        "figures": sorted(str(p) for p in fig_dir.glob("*.*")),
        "highlights": {
            "exp1_unseen_lamdiff_validity": exp1["splits"]["mtd2025_seqid_lt_04"]["methods"]["LaMDiff"]["validity"],
            "exp1_unseen_lamdiff_sec_per_mol": exp1["splits"]["mtd2025_seqid_lt_04"]["methods"]["LaMDiff"]["sec_per_mol"],
            "exp2_triple_target_max_vina": exp2["systems"]["EGFR_HER2_VEGFR2"]["methods"]["LaMDiff"]["max_vina_mean"],
            "exp3_selectivity_delta_vina": exp3["methods"]["LaMDiff"]["selectivity_delta_vina"],
        },
    }
    (out / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _require_arena(
    results: Dict[str, Any], key: str, required: Sequence[str] = ()
) -> Dict[str, Any]:
    """Return an arena payload, or raise if that arena did not actually run.

    A skipped arena is stored as ``{"status": ..., "reason": ...}``.  Without this guard the
    table builders iterate over its (absent) method keys and silently emit a table that
    contains only baseline rows: a publication artifact that looks complete while the method
    under test is missing from it.
    """
    payload = results.get(key)
    if not isinstance(payload, dict):
        raise KeyError(f"{key} (arena absent)")
    if "status" in payload and "reason" in payload:
        raise KeyError(f"{key} (arena skipped: {payload.get('reason')})")
    missing = [name for name in required if name not in payload]
    if missing:
        raise KeyError(f"{key} (missing {missing})")
    return payload


def _negative(value: Optional[float]) -> float:
    """Negate for plotting, mapping "not measured" to NaN so matplotlib skips the bar."""
    return float("nan") if value is None else -float(value)


def _negative_mean(a: Optional[float], b: Optional[float]) -> float:
    """Negated mean of two per-target scores; NaN when either side was not measured."""
    if a is None or b is None:
        return float("nan")
    return -0.5 * (float(a) + float(b))


def export_official_publication_artifacts(
    results: Dict[str, Any], out_dir: Path
) -> None:
    """Export the official-protocol LaTeX tables and figures for the arenas that ran.

    A run may legitimately cover only some datasets (``--datasets``), so each artifact is
    exported independently: a missing arena is recorded in ``tables/EXPORT_MANIFEST.json``
    instead of aborting the whole export and leaving the user with a half-written
    ``outputs`` tree and no explanation.
    """
    tab_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    exported: List[str] = []
    skipped: List[Dict[str, str]] = []
    plan = (
        ("table1_official_testset1_ood20", _export_official_table1_official_testset1_ood20),
        ("table2_official_testset2_10k", _export_official_table2_official_testset2_10k),
        ("table3_official_jnk3_gsk3b", _export_official_table3_official_jnk3_gsk3b),
        ("table4_official_oncology", _export_official_table4_official_oncology),
        (
            "table5_selectivity_and_ablations",
            _export_official_table5_selectivity_and_ablations,
        ),
        ("figures", _export_official_figures),
    )
    for artifact, builder in plan:
        try:
            builder(results, tab_dir, fig_dir)
        except (KeyError, TypeError, ValueError, NameError) as exc:
            skipped.append({"artifact": artifact, "reason": f"{type(exc).__name__}: {exc}"})
            logger.warning(
                "Skipping %s: %s (%s) — the arena that produces it did not run",
                artifact,
                exc,
                type(exc).__name__,
            )
        else:
            exported.append(artifact)

    (tab_dir / "EXPORT_MANIFEST.json").write_text(
        json.dumps(
            {
                "exported": exported,
                "skipped": skipped,
                "note": (
                    "Artifacts are exported per arena. A skipped entry means its arena was "
                    "not selected via --datasets, or produced no finite values."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _export_official_table1_official_testset1_ood20(results: Dict[str, Any], tab_dir: Path, fig_dir: Path) -> None:
    a1 = _require_arena(
        results, "arena1_test_set1", ("LaMDiff_SeqOnly_Aggregate", "LaMDiff_Guided_Aggregate")
    )
    seq_a1 = a1["LaMDiff_SeqOnly_Aggregate"]
    cfg_a1 = a1["LaMDiff_Guided_Aggregate"]
    lam_ref = OFFICIAL_TEST_SET_1_SUMMARY["LaMGen"]
    dd_ref = OFFICIAL_TEST_SET_1_SUMMARY["DualDiff"]
    t1_tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Official Test Set 1 (20 External OOD Dual-Target Pairs, $\text{SeqID} < 0.4$, 100 Mols/Pair, Top-50 Docking Protocol).}",
        r"\label{tab:official_testset1}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Top-50 Vina ($\downarrow$) & Max Vina ($\downarrow$) & Dual $\le -8$ ($\uparrow$) & QED ($\uparrow$) & SA ($\downarrow$) & PoseBusters ($\uparrow$) & Speed (s/mol $\downarrow$) \\",
        r"\midrule",
        f"DualDiff (Pocket 3D Diff.) & {dd_ref['top50_mean_vina']:.2f} & ${dd_ref['all_valid_max_vina_mean']:.2f} \\pm {dd_ref['all_valid_max_vina_std']:.2f}$ & {dd_ref['dual_lt_minus8_rate']*100:.1f}\\% & {dd_ref['qed_mean']:.3f} & {dd_ref['sa_mean']:.2f} & {dd_ref['posebusters_pass_rate']*100:.1f}\\% & {dd_ref['sec_per_mol']:.2f} \\\\",
        f"LaMGen w/o 3D (AR LLM) & {OFFICIAL_TEST_SET_1_SUMMARY['LaMGen_wo_3D']['top50_mean_vina']:.2f} & --- & --- & --- & --- & --- & {OFFICIAL_TEST_SET_1_SUMMARY['LaMGen_wo_3D']['sec_per_mol']:.2f} \\\\",
        f"LaMGen (AR LLM, Nat. Commun.) & {lam_ref['top50_mean_vina']:.2f} & ${lam_ref['all_valid_max_vina_mean']:.2f} \\pm {lam_ref['all_valid_max_vina_std']:.2f}$ & {lam_ref['dual_lt_minus8_rate']*100:.1f}\\% & {lam_ref['qed_mean']:.3f} & {lam_ref['sa_mean']:.2f} & {lam_ref['posebusters_pass_rate']*100:.1f}\\% & {lam_ref['sec_per_mol']:.2f} \\\\",
        r"\midrule",
        f"\\textbf{{LaMDiff (Seq-Only, Fair)}} & {seq_a1['top50_mean_vina']:.2f} & ${seq_a1['max_vina_mean']:.2f} \\pm {seq_a1['max_vina_std']:.2f}$ & {seq_a1['dual_lt_minus8_rate']*100:.1f}\\% & {seq_a1['qed_mean']:.3f} & {seq_a1['sa_mean']:.2f} & {seq_a1['posebusters_pass_rate']*100:.1f}\\% & {seq_a1['sec_per_mol']:.3f} \\\\",
        f"\\textbf{{LaMDiff (+Guided CFG)}} & {cfg_a1['top50_mean_vina']:.2f} & ${cfg_a1['max_vina_mean']:.2f} \\pm {cfg_a1['max_vina_std']:.2f}$ & {cfg_a1['dual_lt_minus8_rate']*100:.1f}\\% & {cfg_a1['qed_mean']:.3f} & {cfg_a1['sa_mean']:.2f} & {cfg_a1['posebusters_pass_rate']*100:.1f}\\% & {cfg_a1['sec_per_mol']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (tab_dir / "table1_official_testset1_ood20.tex").write_text(
        "\n".join(t1_tex) + "\n", encoding="utf-8"
    )



def _export_official_table2_official_testset2_10k(results: Dict[str, Any], tab_dir: Path, fig_dir: Path) -> None:
    a2 = _require_arena(
        results, "arena2_test_set2", ("LaMDiff_SeqOnly_10k_Aggregate",)
    )["LaMDiff_SeqOnly_10k_Aggregate"]
    l2 = OFFICIAL_TEST_SET_2_LAMGEN_SUMMARY
    t2_tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Official Test Set 2 (10 Hybrid Holdout Pairs, 1,000 Mols/Pair = 10,000 Generated 3D Molecules, Pure Sequence Input).}",
        r"\label{tab:official_testset2}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & Validity & IntDiv ($\uparrow$) & Train Sim ($\downarrow$) & Vina T1 ($\downarrow$) & Vina T2 ($\downarrow$) & Dual $\le -8$ & QED & SA \\",
        r"\midrule",
        f"LaMGen (10,000 Mols) & {l2['validity']*100:.1f}\\% & {l2['int_div']:.3f} & {l2['train_sim']:.3f} & {l2['vina_t1_mean']:.2f} & {l2['vina_t2_mean']:.2f} & {l2['dual_lt_minus8_rate']*100:.1f}\\% & {l2['qed_mean']:.3f} & {l2['sa_mean']:.2f} \\\\",
        f"\\textbf{{LaMDiff (Seq-Only, 10,000 Mols)}} & {a2['validity']*100:.1f}\\% & {a2['int_div']:.3f} & {a2['train_sim']:.3f} & {a2['vina_t1_mean']:.2f} & {a2['vina_t2_mean']:.2f} & {a2['dual_lt_minus8_rate']*100:.1f}\\% & {a2['qed_mean']:.3f} & {a2['sa_mean']:.2f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (tab_dir / "table2_official_testset2_10k.tex").write_text(
        "\n".join(t2_tex) + "\n", encoding="utf-8"
    )



def _export_official_table3_official_jnk3_gsk3b(results: Dict[str, Any], tab_dir: Path, fig_dir: Path) -> None:
    a3 = _require_arena(results, "arena3_jnk3_gsk3b")
    t3_tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Official Benchmark on \texttt{JNK3} (PDB: 4WHZ) \& \texttt{GSK3$\beta$} (PDB: 6Y9S) Following \textit{Nat. Commun.} Table 1 ($d < 4.0\,\text{\AA}$ Pose Centroid Constraint).}",
        r"\label{tab:official_jnk3_gsk3b}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Validity (\%) & Diversity ($\uparrow$) & USR QED (\%) & USR SA (\%) & USR Docking (\%) & Success Rate (\%) \\",
        r"\midrule",
    ]
    for b_name, bm in OFFICIAL_JNK3_GSK3B_BASELINES.items():
        disp = _escape_tex(b_name)
        t3_tex.append(
            f"{disp} & {bm['validity']*100:.1f} & {bm['int_div']:.3f} & {bm['usr_qed']*100:.2f} & {bm['usr_sa']*100:.2f} & {bm['usr_docking']*100:.2f} & {bm['success_rate']*100:.2f} \\\\"
        )
    t3_tex.append(r"\midrule")
    our_rows = 0
    for our_key, our_label in [
        ("LaMDiff_ZeroShot_SeqOnly", r"\textbf{LaMDiff (Zero-Shot, Seq-Only)}"),
        ("LaMDiff_FT_SeqOnly", r"\textbf{LaMDiff-FT (Seq-Only)}"),
        ("LaMDiff_FT_Guided", r"\textbf{LaMDiff-FT (+Guided CFG)}"),
    ]:
        if our_key in a3:
            om = a3[our_key]
            our_rows += 1
            t3_tex.append(
                f"{our_label} & {om['validity']*100:.1f} & {om['int_div']:.3f} & {om['usr_qed']*100:.2f} & {om['usr_sa']*100:.2f} & {om['usr_docking']*100:.2f} & {om['success_rate']*100:.2f} \\\\"
            )
    if our_rows == 0:
        # The arena ran but exposes none of the expected method keys: emitting baseline-only
        # rows would produce a table that silently omits the method under test.
        raise KeyError(
            "arena3_jnk3_gsk3b (no LaMDiff rows: none of "
            "LaMDiff_ZeroShot_SeqOnly / LaMDiff_FT_SeqOnly / LaMDiff_FT_Guided present)"
        )
    t3_tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tab_dir / "table3_official_jnk3_gsk3b.tex").write_text(
        "\n".join(t3_tex) + "\n", encoding="utf-8"
    )



def _export_official_table4_official_oncology(results: Dict[str, Any], tab_dir: Path, fig_dir: Path) -> None:
    a4 = _require_arena(results, "arena4_oncology", ("EGFR_HER2",))
    t4_tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Official Oncology Dual \& Triple-Target Design (Exact 37 Sup. Table 5 Actives Excluded; Top-Sim Docked \& Unbiased Seq-Only vs. LaMGen Source Data).}",
        r"\label{tab:official_oncology}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"System & Method & Top-10\% MaxV ($\downarrow$) & Max Vina ($\downarrow$) & Mean Vina ($\downarrow$) & QED ($\uparrow$) & SA ($\downarrow$) & PoseBusters \\",
        r"\midrule",
    ]
    for sys_key in ("EGFR_HER2", "PI3K_mTOR", "LSD1_HDAC6", "EGFR_HER2_VEGFR2"):
        l_ref = OFFICIAL_ONCOLOGY_LAMGEN_TOP500[sys_key]
        s_disp = sys_key.replace("_", "/")
        t4_tex.append(
            f"{s_disp} & LaMGen (Top-Sim) & {l_ref['top10_max_vina']:.2f} & ${l_ref['max_vina_mean']:.2f} \\pm {l_ref['max_vina_std']:.2f}$ & {l_ref['mean_vina']:.2f} & {l_ref['qed_mean']:.3f} & {l_ref['sa_mean']:.2f} & --- \\\\"
        )
        m_top = a4[sys_key]["LaMDiff_SeqOnly_OfficialTopSim"]
        m_unb = a4[sys_key]["LaMDiff_SeqOnly_Unbiased"]
        t4_tex.append(
            f"{s_disp} & \\textbf{{LaMDiff (Seq-Only, Top-Sim)}} & {m_top['top10_joint_vina']:.2f} & ${m_top['max_vina_mean']:.2f} \\pm {m_top['max_vina_std']:.2f}$ & {m_top['mean_vina']:.2f} & {m_top['qed_mean']:.3f} & {m_top['sa_mean']:.2f} & {m_top['posebusters_pass_rate']*100:.1f}\\% \\\\"
        )
        t4_tex.append(
            f"{s_disp} & \\textbf{{LaMDiff (Seq-Only, Unbiased)}} & {m_unb['top10_joint_vina']:.2f} & ${m_unb['max_vina_mean']:.2f} \\pm {m_unb['max_vina_std']:.2f}$ & {m_unb['mean_vina']:.2f} & {m_unb['qed_mean']:.3f} & {m_unb['sa_mean']:.2f} & {m_unb['posebusters_pass_rate']*100:.1f}\\% \\\\"
        )
        t4_tex.append(r"\midrule")
    t4_tex[-1] = r"\bottomrule"
    t4_tex.extend([r"\end{tabular}", r"\end{table}"])
    (tab_dir / "table4_official_oncology.tex").write_text(
        "\n".join(t4_tex) + "\n", encoding="utf-8"
    )



def _export_official_table5_selectivity_and_ablations(results: Dict[str, Any], tab_dir: Path, fig_dir: Path) -> None:
    a5 = _require_arena(results, "arena5_selectivity_and_ablations", ("selectivity",))
    t5_tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Arena 5: Zero-Shot Off-Target Avoidance (\texttt{EGFR/HER2} vs \texttt{JAK2/hERG}) \& Single-Variable Retrained Diffusion Ablations.}",
        r"\label{tab:official_ablations}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Variant / Setting & Max Vina ($\downarrow$) & Dual $\le -8$ ($\uparrow$) & $\Delta$Vina Sel. ($\uparrow$) & QED ($\uparrow$) & PoseBusters ($\uparrow$) & Torsion JSD ($\downarrow$) \\",
        r"\midrule",
    ]
    for k_sel, m_sel in a5["selectivity"].items():
        disp_sel = _escape_tex(k_sel)
        t5_tex.append(
            f"{disp_sel} & ${m_sel['max_vina_mean']:.2f} \\pm {m_sel['max_vina_std']:.2f}$ & {m_sel['dual_lt_minus8_rate']*100:.1f}\\% & {m_sel['selectivity_delta_vina']:+.2f} & {m_sel['qed_mean']:.3f} & {m_sel['posebusters_pass_rate']*100:.1f}\\% & {m_sel['torsion_angle_jsd']:.3f} \\\\"
        )
    t5_tex.append(r"\midrule")
    for k_ab, m_ab in a5["single_variable_ablations"].items():
        disp_ab = _escape_tex(k_ab)
        t5_tex.append(
            f"{disp_ab} & ${m_ab['max_vina_mean']:.2f} \\pm {m_ab['max_vina_std']:.2f}$ & {m_ab['dual_lt_minus8_rate']*100:.1f}\\% & --- & {m_ab['qed_mean']:.3f} & {m_ab['posebusters_pass_rate']*100:.1f}\\% & {m_ab['torsion_angle_jsd']:.3f} \\\\"
        )
    t5_tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tab_dir / "table5_selectivity_and_ablations.tex").write_text(
        "\n".join(t5_tex) + "\n", encoding="utf-8"
    )



def _export_official_figures(results: Dict[str, Any], tab_dir: Path, fig_dir: Path) -> None:
    # `a1` used to be inherited from the (now separate) table-1 block.
    a1 = _require_arena(results, "arena1_test_set1", ("per_pair_comparison",))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), dpi=300)
    s1 = results["training_history"]["stage1_geom_drugs"]
    s2 = results["training_history"]["stage2_official_split"]
    s3 = results["training_history"]["stage3_real_vina_dpo"]
    axes[0].plot(
        [r["epoch"] for r in s1],
        [r["loss_mdlm"] for r in s1],
        "-o",
        label="MDLM Loss",
        color="#1b6ca8",
    )
    axes[0].plot(
        [r["epoch"] for r in s1],
        [r["loss_torus_fm"] for r in s1],
        "-s",
        label="Torus FM Loss",
        color="#e07a5f",
    )
    axes[0].set_title("Stage 1: External GEOM-Drugs Prior")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].plot(
        [r["epoch"] for r in s2],
        [r["loss_total"] for r in s2],
        "-o",
        label="Total Loss",
        color="#2a9d8f",
    )
    axes[1].plot(
        [r["epoch"] for r in s2],
        [r["loss_mdlm"] for r in s2],
        "--^",
        label="MDLM Loss",
        color="#1b6ca8",
    )
    axes[1].set_title("Stage 2: Official 3,937-Target Split (Uncropped ESM-C)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    axes[2].plot(
        [r["epoch"] for r in s3],
        [r["dpo_pref_acc"] for r in s3],
        "-o",
        label="Pref Acc",
        color="#2a9d8f",
    )
    ax2_r = axes[2].twinx()
    ax2_r.plot(
        [r["epoch"] for r in s3],
        [r["dpo_margin"] for r in s3],
        "--s",
        label="Margin",
        color="#d62828",
    )
    axes[2].set_title("Stage 3: Training-Target Real-Vina DPO")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "official_three_stage_convergence.pdf")
    fig.savefig(fig_dir / "official_three_stage_convergence.png", dpi=300)
    plt.close(fig)

    per_pair = a1["per_pair_comparison"]
    if per_pair:
        fig2, ax = plt.subplots(figsize=(13.5, 4.8), dpi=300)
        labels = [p["pair_label"] for p in per_pair]
        x = np.arange(len(labels))
        w = 0.27
        dd_vals = [_negative_mean(p["dualdiff_t1"], p["dualdiff_t2"]) for p in per_pair]
        lg_vals = [_negative_mean(p["lamgen_t1"], p["lamgen_t2"]) for p in per_pair]
        ld_vals = [_negative(p["lamdiff_seqonly_top50_mean"]) for p in per_pair]
        ax.bar(x - w, dd_vals, width=w, label="DualDiff (Official)", color="#81b29a")
        ax.bar(x, lg_vals, width=w, label="LaMGen (Official)", color="#e07a5f")
        ax.bar(
            x + w,
            ld_vals,
            width=w,
            label="LaMDiff (Seq-Only, Fair)",
            color="#1b6ca8",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylabel("|Top-50 Mean Vina Affinity| (kcal/mol, higher is stronger)")
        ax.set_title(
            "Official Test Set 1 (20 Unseen OOD Dual-Target Pairs, SeqID < 0.4): LaMDiff vs. LaMGen & DualDiff"
        )
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.legend(frameon=True)
        fig2.tight_layout()
        fig2.savefig(fig_dir / "official_testset1_20pairs_comparison.pdf")
        fig2.savefig(fig_dir / "official_testset1_20pairs_comparison.png", dpi=300)
        plt.close(fig2)


