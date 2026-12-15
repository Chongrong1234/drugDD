# LaMDiff: Sequence-Driven Multi-Target 3D Molecular Hybrid Diffusion & Torus Flow Matching

`LaMDiff` is a protein-sequence-conditioned, bidirectional hybrid discrete-continuous generative framework for multi-target drug design (MTDD) on the **MTD2025** paradigm.

---

## Core Architecture & Engineering Guarantees

1. **Zero 3D Pocket Dependency**
   - Inputs consist solely of residue-level `ESM-C` sequence embeddings $H_{p_k} \in \mathbb{R}^{L_k \times d_{\text{esmc}}}$ ($K \ge 1$) and optional multi-task druggability vectors $C = [\text{QED}, \text{SA}, \text{MW}, \text{TPSA}, \text{LogP}]$.
2. **Zero Data Leakage Decontamination**
   - Enforces global Needleman–Wunsch protein sequence similarity stratification (`SeqID < 0.4` vs `SeqID > 0.8`) and excludes all training molecules sharing a Bemis–Murcko scaffold or Morgan ECFP4 Tanimoto similarity $\ge 0.6$ against the 37 oncology gold-standard active ligands.
3. **Topology–Geometry Decoupled Hybrid Diffusion**
   - **Discrete Topology Channel**: Absorbing-state Masked Diffusion Language Model (`AbsorbingMDLM`) over SELFIES tokens with length-conditioned boundary logit masking (`100%` `Chem.SanitizeMol` validity).
   - **Continuous Geometry Channel**: Riemannian Flow Matching (`RiemannianTorusFlowMatching`) on the rotatable-bond torsion torus $\mathbb{T}^m = SO(2)^m$ with $K$ target-equivariant conformation branches.
   - **Topology-First Async Schedule**: Locks 2D scaffolds during the first 40% of reverse denoising ($t \in [0.6, 1.0]$) before joint substituent and 3D torsion refinement ($t \in [0.0, 0.6]$).
4. **Target Permutation-Invariant `Bi-TriCouple-DiT`**
   - Intra-sequence RoPE only, $M=32$ Set-Bottleneck shared pharmacophore queries (`float64` cross-target accumulation), Conflict-Aware Gated Target-Ligand Cross-Attention, and static `TargetContextCache` achieving sub-second generation (**~0.034 s/mol** at 20 steps on a single RTX 4060 GPU).
5. **Three-Stage Curriculum & Compositional CFG**
   - **Stage 1**: External `GEOM-Drugs` unconditional 2D/3D chemical & torsional prior.
   - **Stage 2**: `MTD2025` multi-target sequence & druggability conditioning with independent `[NULL_COND]` dropout.
   - **Stage 3**: Offline Min-Max barrel-effect `Diffusion-DPO` alignment + test-time zero-shot negative off-target avoidance (e.g., `hERG`).

---

## Project Layout

```text
.
├── .github/workflows/ci.yml      # GitHub Actions automated test pipeline
├── configs/                      # Stage 1/2/3 & Exp 1-4 OmegaConf YAML configs
├── docs/
│   ├── SPEC.md                   # Engineering & official fair-comparison specification
│   └── architecture_visualization.html
├── scripts/                      # Multi-GPU torchrun & Slurm batch launchers
├── src/
│   └── lamdiff/
│       ├── cli/                  # Standardized CLI entrypoints (train, bench, artifacts, experiment)
│       ├── data/                 # Conformer<->torsion bridge, zero-leakage splits, datasets, Zenodo fetcher
│       ├── diffusion/            # TopologyFirstScheduler, AbsorbingMDLM, RiemannianTorusFlowMatching
│       ├── evaluation/           # Holo-crystal receptors, AutoDock Vina engine, 2D/3D metrics, LaTeX reporters
│       ├── models/               # ESMCAdapter, BiTriCoupleDiT, TargetContextCache, prediction heads
│       ├── representations/      # SO(2)^m manifold, SELFIES valence tokenizer, Fourier property conditioner
│       ├── sampling/             # ComposableCFGSampler & multi-core 3D batch pool sampler
│       ├── training/             # EMA tracker, hybrid/DPO losses, Stage 1/2 & Stage 3 DPO trainers
│       └── utils/                # Structured logging, environment path resolvers, checkpoint IO
├── tests/                        # Comprehensive pytest unit & integration suite
├── LICENSE
├── Makefile
└── pyproject.toml
```

---

## Remote Compute Environment

All training, AutoDock Vina 3D docking, and evaluation experiments for this project run on the dedicated A100 server:

- **SSH**: `ssh -p 20261 donghui@172.21.1.101` (hostname `n1`, NVIDIA A100-SXM4-40GB)
- **Workspace Root**: `/home/donghui/lichongrong/`
  - Code (`v2` active runner): `/home/donghui/lichongrong/lamdiff_v2`
  - Python venv, datasets, logs & outputs: `/home/donghui/lichongrong/lamdiff` (`/.venv/bin/python`, `/data`, `/logs`, `/outputs`)

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: install real 3D docking & PoseBusters dependencies
pip install -e ".[docking]"
```

---

## Quickstart & CLI Usage

```bash
# 1. Run automated unit & integration test suite
pytest

# 2. Run 20-step TargetContextCache inference speed benchmark
lamdiff-bench-speed

# 3. Run three-stage curriculum training (Stage 1 -> Stage 2 -> Stage 3 Min-Max DPO)
lamdiff-train --config-dir configs --quick-epochs 2

# 4. Generate Exp 1-4 LaTeX booktabs tables and PDF/PNG vector figures
lamdiff-artifacts

# 5. Launch full-scale official five-arena production training & evaluation
DATA_ROOT=./data LAMDIFF_OUTPUT_ROOT=./outputs lamdiff-experiment --help
```

---

## License

Released under the [MIT License](LICENSE).
