"""CI tests for Gate 0.1 Docking Referee integrity, strict anti-surrogate guardrails,
phantom-baseline removal, and CFG joint-null dropout / steric-clash fixes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lamdiff.data.conformer_torsion import embed_3d_template
from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.evaluation.docking import ParallelDockingEvaluator
from lamdiff.evaluation.docking_referee import (
    assert_cross_receptor_heterogeneity,
    compute_roc_auc,
)
from lamdiff.models.esmc_adapter import ESMCAdapter
from lamdiff.representations.property_conditioner import MultiTaskConditioner
from lamdiff.representations.tokenizer_valence import TopologyTokenizer
from lamdiff.training.losses import Stage1And2Loss


@pytest.mark.no_ci_surrogate
def test_strict_real_docking_default_forbids_surrogate() -> None:
    """Production defaults must forbid silent surrogate fallback."""
    mol = embed_3d_template("CC(=O)Oc1ccccc1C(=O)O", seed=42)
    docker_default = ParallelDockingEvaluator()
    assert docker_default.strict_real_docking is True
    with pytest.raises(RuntimeError, match="Surrogate docking is strictly forbidden"):
        docker_default.dock_molecule_to_target(mol, "EGFR")

    # Even with strict_real_docking=False, lacking LAMDIFF_CI_MODE=1 must still raise
    docker_non_ci = ParallelDockingEvaluator(strict_real_docking=False)
    with pytest.raises(RuntimeError, match="Surrogate docking is strictly forbidden"):
        docker_non_ci.dock_molecule_to_target(mol, "EGFR")


def test_cross_receptor_heterogeneity_catches_identical_scores() -> None:
    """Identical per-receptor columns (the classic surrogate failure mode) must fail."""
    fake_identical = np.array([[-4.6577, -4.6577], [-5.1200, -5.1200]])
    assert assert_cross_receptor_heterogeneity(fake_identical) is False

    real_heterogeneous = np.array([[-8.41, -7.12], [-9.03, -6.55]])
    assert assert_cross_receptor_heterogeneity(real_heterogeneous) is True


def test_enrichment_roc_auc_directionality() -> None:
    """Lower (more negative) Vina kcal/mol scores for actives yield ROC-AUC -> 1.0."""
    actives = [-9.5, -9.1, -8.8, -8.4]
    decoys = [-6.2, -5.9, -5.5, -5.1]
    assert compute_roc_auc(actives, decoys) == pytest.approx(1.0)
    assert compute_roc_auc(decoys, actives) == pytest.approx(0.0)


def test_cfg_joint_null_dropout_coverage() -> None:
    """Verify joint all-null dropout provides substantial CFG unconditional coverage."""
    torch.manual_seed(0)
    adapter = ESMCAdapter(esmc_dim=32, hidden_dim=32, cond_dropout=0.15, joint_drop_prob=0.15)
    adapter.train()
    prot = torch.randn(512, 2, 8, 32)
    _, _, _, eff_tgt_mask = adapter(prot)
    all_tgt_dropped = (~eff_tgt_mask.any(dim=1)).float().mean().item()
    assert all_tgt_dropped > 0.10, f"Expected >=10% all-target null coverage, got {all_tgt_dropped:.4f}"

    cond = MultiTaskConditioner(num_props=5, hidden_dim=32, cond_dropout=0.15, joint_drop_prob=0.25)
    cond.train()
    # Compare forward outputs against force_drop_all=True to count exact all-prop null rows
    props = torch.randn(512, 5)
    with torch.no_grad():
        null_out = cond(props, force_drop_all=True)
        train_out = cond(props, force_drop_all=False)
    exact_null_rate = (torch.abs(train_out - null_out).max(dim=-1).values < 1e-6).float().mean().item()
    assert exact_null_rate > 0.15, f"Expected >=15% all-prop null coverage, got {exact_null_rate:.4f}"


def test_steric_clash_loss_active_by_default() -> None:
    """Default Stage1And2Loss must compute non-zero steric clash penalty on eclipsed torsions."""
    tok = TopologyTokenizer()
    mdlm = AbsorbingMDLM(tok)
    torus_fm = RiemannianTorusFlowMatching()
    criterion = Stage1And2Loss(mdlm=mdlm, torus_fm=torus_fm)
    assert criterion.lambda_clash > 0.0

    sched = TopologyFirstScheduler().evaluate(torch.tensor([0.3, 0.5]))
    z_0 = torch.tensor(
        [tok.encode("CC(=O)Oc1ccccc1C(=O)O", max_len=24)] * 2, dtype=torch.long
    )
    z_t, _ = mdlm.q_sample(z_0, sched.alpha_topo)
    logits = torch.randn(2, 24, tok.vocab_size)
    # Place tau_t near 0 rad (cis-eclipsed, cos(0)=1.0 > 0.96) with zero velocity
    tau_t = torch.zeros(2, 2, 16)
    v_pred = torch.zeros(2, 2, 16)
    v_target = torch.zeros(2, 2, 16)
    tor_mask = torch.ones(2, 16, dtype=torch.bool)
    out = criterion(
        logits_topo=logits,
        v_pred=v_pred,
        z_0=z_0,
        z_t=z_t,
        tau_t=tau_t,
        v_target=v_target,
        torsion_mask=tor_mask,
        target_active_mask=None,
        sched=sched,
    )
    assert float(out.steric_clash.item()) > 0.0


def test_no_phantom_baselines_in_configs_or_source() -> None:
    """Fabricated baseline names must not appear in executable config or code.

    Comment lines are exempt so the quarantine decision itself can be documented at the
    place it was applied; what matters is that no baseline list, dict key or method name
    can reference them.
    """
    phantom = ("PolyTamGen", "FuseDiff")
    repo_root = Path(__file__).resolve().parents[1]
    offenders = []
    for subdir in ("configs", "src"):
        for path in (repo_root / subdir).rglob("*"):
            if not (path.is_file() and path.suffix in (".py", ".yaml", ".yml")):
                continue
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
            ):
                code = line.split("#", 1)[0]
                if any(name in code for name in phantom):
                    offenders.append(f"{path.relative_to(repo_root)}:{lineno}: {line.strip()}")
    assert not offenders, "phantom baseline(s) referenced in executable code:\n" + "\n".join(
        offenders
    )
