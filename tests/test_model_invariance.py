"""Bi-TriCouple-DiT target permutation invariance (< 1e-6), Topology-First Async Schedule,
and 16-pair single-batch overfit + 100% RDKit SanitizeMol chemical validity tests.
"""

from __future__ import annotations

import itertools

import pytest
import torch
from rdkit import Chem

from lamdiff.data.mock_fixtures import build_mock_mtd2025_dataset
from lamdiff.diffusion.async_scheduler import TopologyFirstScheduler
from lamdiff.diffusion.mdlm_discrete import AbsorbingMDLM
from lamdiff.diffusion.torus_flow_matching import RiemannianTorusFlowMatching
from lamdiff.models.bi_tricouple_dit import BiTriCoupleDiT
from lamdiff.sampling.composable_cfg_sampler import ComposableCFGSampler


def _activate_nonzero_adaln(model: BiTriCoupleDiT, seed: int = 7) -> None:
    """Perturb zero-initialized adaLN gates so all cross-target interaction paths are active."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "ada_mod" in name or "ada_modulation" in name:
                noise = torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.08
                param.add_(noise.to(param.device))


@pytest.mark.parametrize("num_targets", [2, 3])
def test_strict_target_permutation_invariance_and_equivariance(num_targets: int) -> None:
    """Verify invariance/equivariance < 1e-6 across all K! permutations."""
    torch.manual_seed(2026)
    vocab_size = 64
    bsz, mol_len, prot_len, esmc_dim, max_tor = 4, 24, 32, 128, 8

    model = BiTriCoupleDiT(
        vocab_size=vocab_size,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        num_inducing_queries=16,
        esmc_dim=esmc_dim,
        max_torsions=max_tor,
        cond_dropout=0.0,
        dropout=0.0,
    )
    _activate_nonzero_adaln(model)
    model.eval()

    z_topo = torch.randint(0, vocab_size, (bsz, mol_len))
    tau_t = (torch.rand(bsz, num_targets, max_tor) * 2.0 - 1.0) * 3.14159
    t = torch.tensor([0.15, 0.45, 0.70, 0.90])
    sched = TopologyFirstScheduler().evaluate(t)

    protein_emb = torch.randn(bsz, num_targets, prot_len, esmc_dim)
    protein_mask = torch.ones(bsz, num_targets, prot_len, dtype=torch.bool)
    for k in range(num_targets):
        protein_mask[:, k, prot_len - 3 * k - 1 :] = False
    target_active = torch.ones(bsz, num_targets, dtype=torch.bool)
    props = torch.randn(bsz, 5)

    with torch.no_grad():
        ref_logits, ref_v = model(
            z_topo=z_topo,
            tau_t=tau_t,
            t=t,
            alpha_topo=sched.alpha_topo,
            alpha_geom=sched.alpha_geom,
            protein_emb=protein_emb,
            protein_residue_mask=protein_mask,
            target_active_mask=target_active,
            props=props,
        )

        for perm in itertools.permutations(range(num_targets)):
            if perm == tuple(range(num_targets)):
                continue
            p_idx = list(perm)
            for use_cache in (False, True):
                cache = (
                    model.build_target_cache(
                        protein_emb[:, p_idx],
                        protein_mask[:, p_idx],
                        target_active[:, p_idx],
                    )
                    if use_cache
                    else None
                )
                perm_logits, perm_v = model(
                    z_topo=z_topo,
                    tau_t=tau_t[:, p_idx],
                    t=t,
                    alpha_topo=sched.alpha_topo,
                    alpha_geom=sched.alpha_geom,
                    protein_emb=None if use_cache else protein_emb[:, p_idx],
                    protein_residue_mask=protein_mask[:, p_idx],
                    target_active_mask=target_active[:, p_idx],
                    props=props,
                    target_cache=cache,
                )

                logit_err = torch.max(torch.abs(ref_logits - perm_logits)).item()
                vel_err = torch.max(torch.abs(ref_v[:, p_idx] - perm_v)).item()
                assert logit_err < 1e-6, (
                    f"K={num_targets} perm={perm} cache={use_cache}: logit err {logit_err:.2e}"
                )
                assert vel_err < 1e-6, (
                    f"K={num_targets} perm={perm} cache={use_cache}: vel err {vel_err:.2e}"
                )


def test_topology_first_async_scheduler_properties() -> None:
    """Verify early 40% reverse sampling (t: 1->0.6) prioritizes topology over 3D geometry."""
    sched = TopologyFirstScheduler(split_t=0.6, topo_fast_gain=0.85, geom_early_gain=0.15)
    grid = torch.linspace(0.0, 1.0, steps=101)
    st = sched.evaluate(grid)

    assert abs(st.alpha_topo[0].item() - 1.0) < 1e-6
    assert abs(st.alpha_geom[0].item() - 1.0) < 1e-6
    assert abs(st.alpha_topo[-1].item() - 0.0) < 1e-6
    assert abs(st.alpha_geom[-1].item() - 0.0) < 1e-6

    assert torch.all(st.alpha_topo[1:] <= st.alpha_topo[:-1] + 1e-6)
    assert torch.all(st.alpha_geom[1:] <= st.alpha_geom[:-1] + 1e-6)

    st_split = sched.evaluate(torch.tensor([0.6]))
    assert st_split.alpha_topo.item() >= 0.80
    assert st_split.alpha_geom.item() <= 0.20


def test_single_batch_overfit_200_steps_and_100_percent_rdkit_validity() -> None:
    """Overfit on 16 multi-target pairs for 200 steps and verify 100% SanitizeMol validity."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset, tokenizer, _ = build_mock_mtd2025_dataset(
        num_samples=16,
        max_targets=2,
        max_seq_len=36,
        max_torsions=8,
        max_protein_len=48,
        esmc_dim=192,
        seed=42,
    )

    batch_items = [dataset[i] for i in range(16)]
    z_0 = torch.stack([b["token_ids"] for b in batch_items]).to(device)
    tau_0 = torch.stack([b["torsions"] for b in batch_items]).to(device)
    tor_mask = torch.stack([b["torsion_mask"] for b in batch_items]).to(device)
    props = torch.stack([b["props"] for b in batch_items]).to(device)
    prot_emb = torch.stack([b["protein_emb"] for b in batch_items]).to(device)
    prot_mask = torch.stack([b["protein_residue_mask"] for b in batch_items]).to(device)
    tgt_active = torch.stack([b["target_active_mask"] for b in batch_items]).to(device)

    model = BiTriCoupleDiT(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        num_inducing_queries=16,
        esmc_dim=192,
        max_torsions=8,
        cond_dropout=0.05,
        dropout=0.0,
    ).to(device)

    scheduler = TopologyFirstScheduler()
    mdlm = AbsorbingMDLM(tokenizer)
    torus_fm = RiemannianTorusFlowMatching()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)

    mdlm_losses = []
    torus_losses = []
    model.train()

    base_strata = (torch.arange(16, device=device, dtype=torch.float32) + 0.5) / 16.0

    for _ in range(200):
        jitter = (torch.rand(16, device=device) - 0.5) * (1.0 / 16.0)
        t = (base_strata + jitter).clamp(0.02, 0.98)
        t = t[torch.randperm(16, device=device)]
        sched = scheduler.evaluate(t)

        z_t, _ = mdlm.q_sample(z_0, sched.alpha_topo)
        tau_t, v_target, _ = torus_fm.sample_noisy_interpolant(tau_0, sched.alpha_geom)

        logits_topo, v_pred = model(
            z_topo=z_t,
            tau_t=tau_t,
            t=t,
            alpha_topo=sched.alpha_topo,
            alpha_geom=sched.alpha_geom,
            protein_emb=prot_emb,
            protein_residue_mask=prot_mask,
            target_active_mask=tgt_active,
            props=props,
        )

        loss_mdlm = mdlm.compute_loss(
            logits_topo,
            z_0=z_0,
            z_t=z_t,
            alpha_topo=sched.alpha_topo,
            dalpha_topo_dt=sched.dalpha_topo_dt,
        )
        loss_torus = torus_fm.compute_loss(
            v_pred,
            v_target=v_target,
            torsion_mask=tor_mask,
            target_active_mask=tgt_active,
        )
        loss = loss_mdlm + loss_torus

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        mdlm_losses.append(float(loss_mdlm.item()))
        torus_losses.append(float(loss_torus.item()))

    mdlm_windows = [sum(mdlm_losses[i : i + 50]) / 50.0 for i in (0, 50, 100, 150)]
    torus_windows = [sum(torus_losses[i : i + 50]) / 50.0 for i in (0, 50, 100, 150)]

    assert mdlm_windows[0] > mdlm_windows[1] > mdlm_windows[2] > mdlm_windows[3]
    assert torus_windows[0] > torus_windows[1] > torus_windows[2] > torus_windows[3]

    sampler = ComposableCFGSampler(
        model=model,
        tokenizer=tokenizer,
        scheduler=scheduler,
        mdlm=mdlm,
        torus_fm=torus_fm,
    )
    neg_off_target = torch.randn(16, 1, 48, 192, device=device)
    sampled = sampler.sample(
        pos_protein_emb=prot_emb,
        pos_residue_mask=prot_mask,
        pos_active_mask=tgt_active,
        target_props=props,
        neg_protein_emb=neg_off_target,
        pos_guidance_scale=1.8,
        neg_guidance_scale=0.5,
        num_steps=20,
        seq_len=36,
        use_target_cache=True,
        reconstruct_3d=True,
        seed=123,
    )

    assert sampled.validity_rate == 1.0
    assert len(sampled.mols_3d) == 16
    heavy_counts = []
    for per_target_mols in sampled.mols_3d:
        assert len(per_target_mols) == 2
        for mol3d in per_target_mols:
            Chem.SanitizeMol(mol3d)
            assert mol3d.GetNumConformers() == 1
            heavy_counts.append(mol3d.GetNumHeavyAtoms())

    # `validity_rate` above means "decodes to a sanitizable molecule", not "drug-like".
    # A 200-step single-batch overfit reproduces the batch's molecules almost exactly, but
    # decoding is stochastic and a methane-sized token run is legitimate chemistry, so the
    # plausibility guard is a rate. What must never happen is an empty decode, or a
    # wholesale collapse to fragments.
    assert min(heavy_counts) >= 1, f"empty decode: heavy atom counts {heavy_counts}"
    plausible = sum(1 for n in heavy_counts if n >= 2)
    mean_heavy = sum(heavy_counts) / len(heavy_counts)
    # Both bounds are deliberately loose: several CUDA kernels in the attention/set
    # bottleneck path are non-deterministic, so a shared machine can shift an individual
    # decode between runs. What the check must catch is collapse — a model that emits
    # fragments, or fails to reproduce the batch's molecular size distribution at all.
    assert plausible >= 0.8 * len(heavy_counts), (
        f"only {plausible}/{len(heavy_counts)} decodes have >=2 heavy atoms: {heavy_counts}"
    )
    assert mean_heavy >= 8.0, f"decodes collapsed to fragments: {heavy_counts}"
