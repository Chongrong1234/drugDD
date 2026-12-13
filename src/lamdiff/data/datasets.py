"""PyTorch Dataset classes, dynamic protein collators, and GPU-resident protein embedding banks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from lamdiff.representations.property_conditioner import normalize_properties
from lamdiff.utils.logging import get_logger

logger = get_logger(__name__)


def normalize_target_id(target_id: str) -> str:
    """Normalize UniProt target ID so ``'P03366'`` and ``'P03366_WT'`` map consistently to ``'P03366_WT'``."""
    cleaned = target_id.strip()
    if "_" not in cleaned:
        return f"{cleaned}_WT"
    return cleaned


def parse_uniprot_and_mutation(target_id: str) -> Tuple[str, str | None]:
    """Split MTD2025 target ID like ``'P00533_WT'`` or ``'P00533_T790M'`` into ``(accession, mutation)``."""
    clean = target_id.strip()
    parts = clean.split("_", 1)
    acc = parts[0].strip()
    mut = parts[1].strip() if len(parts) > 1 and parts[1].strip() != "WT" else None
    return acc, mut


@dataclass
class MultiTargetSample:
    """Single multi-target training/evaluation item following tensor contracts."""

    smiles: str
    token_ids: Tensor
    torsions: Tensor
    torsion_mask: Tensor
    props: Tensor
    raw_props: Tensor
    protein_emb: Tensor
    protein_residue_mask: Tensor
    target_active_mask: Tensor
    target_names: List[str]


class MultiTargetMolecularDataset(Dataset):
    """PyTorch Dataset supporting Stage 1 (GEOM-Drugs) and Stage 2 (MTD2025) training."""

    def __init__(self, samples: Sequence[MultiTargetSample]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        sample = self.samples[idx]
        return {
            "token_ids": sample.token_ids,
            "torsions": sample.torsions,
            "torsion_mask": sample.torsion_mask,
            "props": sample.props,
            "raw_props": sample.raw_props,
            "protein_emb": sample.protein_emb,
            "protein_residue_mask": sample.protein_residue_mask,
            "target_active_mask": sample.target_active_mask,
        }


class ExternalGeomStage1Dataset(Dataset):
    """Stage 1 chemical & 3D torsional prior dataset over clean external GEOM-Drugs molecules."""

    def __init__(
        self,
        mol_entries: Sequence[Dict[str, Any]],
        token_ids_map: Dict[str, Tensor],
        max_targets: int = 3,
        esmc_dim: int = 1152,
    ) -> None:
        self.entries = [e for e in mol_entries if e["smiles"] in token_ids_map]
        self.token_ids_map = token_ids_map
        self.max_targets = max_targets
        self.dummy_prot = torch.zeros((max_targets, 4, esmc_dim), dtype=torch.float16)
        self.dummy_pmask = torch.ones((max_targets, 4), dtype=torch.bool)
        self.dummy_active = torch.zeros((max_targets,), dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        entry = self.entries[idx]
        smi = entry["smiles"]
        raw_p = torch.tensor(entry["raw_props"], dtype=torch.float32)
        norm_p = normalize_properties(raw_p)
        tor = (
            torch.tensor(entry["torsions"], dtype=torch.float32)
            .unsqueeze(0)
            .expand(self.max_targets, -1)
            .contiguous()
        )
        tmask = torch.tensor(entry["torsion_mask"], dtype=torch.bool)
        return {
            "token_ids": self.token_ids_map[smi],
            "torsions": tor,
            "torsion_mask": tmask,
            "props": norm_p,
            "raw_props": raw_p,
            "protein_emb": self.dummy_prot,
            "protein_residue_mask": self.dummy_pmask,
            "target_active_mask": self.dummy_active,
        }


class GPUResidentProteinBank:
    """Packs variable-length uncropped fp16 ESM-C residue matrices into one contiguous tensor
    for O(1) vectorized batch gather without host-to-device copy bottlenecks.
    """

    def __init__(
        self,
        esmc_embeddings: Dict[str, Tensor],
        device: torch.device,
        max_keep_residues: int = 1536,
    ) -> None:
        self.out_device = device
        self.tid_to_int: Dict[str, int] = {}
        chunks: List[Tensor] = []
        starts_list: List[int] = []
        lengths_list: List[int] = []
        offset = 0

        for idx, tid in enumerate(sorted(esmc_embeddings.keys())):
            self.tid_to_int[tid] = idx
            res_t = esmc_embeddings[tid]
            if res_t.shape[0] > max_keep_residues:
                res_t = res_t[-max_keep_residues:]
            res_fp16 = res_t.detach().to(dtype=torch.float16, device="cpu").contiguous()
            slen = int(res_fp16.shape[0])
            chunks.append(res_fp16)
            starts_list.append(offset)
            lengths_list.append(slen)
            offset += slen

        flat_cpu = (
            torch.cat(chunks, dim=0)
            if chunks
            else torch.zeros((4, 1152), dtype=torch.float16)
        )
        bank_bytes = flat_cpu.numel() * 2
        use_gpu_bank = device.type == "cuda" and bank_bytes <= 18 * (1024 ** 3)
        self.bank_device = device if use_gpu_bank else torch.device("cpu")

        self.flat_bank = flat_cpu.to(self.bank_device)
        self.starts = torch.tensor(starts_list, dtype=torch.long, device=self.bank_device)
        self.lengths = torch.tensor(lengths_list, dtype=torch.long, device=self.bank_device)
        logger.info(
            "Packed %d uncropped targets (%d total residues, %.2f GiB fp16) on %s.",
            len(self.tid_to_int),
            offset,
            bank_bytes / (1024 ** 3),
            self.bank_device,
        )

    @torch.no_grad()
    def gather_batch(self, target_int_ids: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        t_ids = target_int_ids.to(self.bank_device)
        active = t_ids >= 0
        safe_ids = t_ids.clamp(min=0)
        lens = torch.where(active, self.lengths[safe_ids], torch.zeros_like(safe_ids))
        max_lp = max(4, int(lens.max().item()))

        pos = torch.arange(max_lp, device=self.bank_device).view(1, 1, max_lp)
        valid_pos = pos < lens.unsqueeze(-1)
        inactive_pos0 = (~active).unsqueeze(-1) & (pos == 0)
        prot_mask = valid_pos | inactive_pos0

        max_idx = max(0, int(self.flat_bank.shape[0]) - 1)
        gather_idx = (self.starts[safe_ids].unsqueeze(-1) + pos).clamp(min=0, max=max_idx)
        prot_emb = self.flat_bank[gather_idx] * valid_pos.unsqueeze(-1)
        return (
            prot_emb.to(self.out_device),
            prot_mask.to(self.out_device),
            active.to(self.out_device),
        )


class GPUResidentProteinLoader:
    """DataLoader wrapper resolving target IDs directly via ``GPUResidentProteinBank``."""

    def __init__(self, base_loader: DataLoader, protein_bank: GPUResidentProteinBank) -> None:
        self.base_loader = base_loader
        self.protein_bank = protein_bank

    def __len__(self) -> int:
        return len(self.base_loader)

    def __iter__(self) -> Iterator[Dict[str, Tensor]]:
        for batch in self.base_loader:
            p_emb, p_mask, p_act = self.protein_bank.gather_batch(batch["target_int_ids"])
            batch["protein_emb"] = p_emb
            batch["protein_residue_mask"] = p_mask
            batch["target_active_mask"] = p_act
            yield batch


class OfficialDynamicStage2Dataset(Dataset):
    """Lightweight integer-indexed Stage 2 dataset paired with ``GPUResidentProteinBank``."""

    def __init__(
        self,
        assocs: Sequence[Tuple[str, List[str]]],
        molecules: Dict[str, Dict[str, Any]],
        token_ids_map: Dict[str, Tensor],
        tid_to_int: Dict[str, int],
        max_targets: int = 3,
    ) -> None:
        self.assocs = [
            (s, tl) for s, tl in assocs if s in molecules and s in token_ids_map
        ]
        self.molecules = molecules
        self.token_ids_map = token_ids_map
        self.tid_to_int = tid_to_int
        self.max_targets = max_targets

    def __len__(self) -> int:
        return len(self.assocs)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        smi, target_list = self.assocs[idx]
        mol_info = self.molecules[smi]
        raw_p = torch.tensor(mol_info["raw_props"], dtype=torch.float32)
        norm_p = normalize_properties(raw_p)
        base_tor = torch.tensor(mol_info["torsions"], dtype=torch.float32)
        tmask = torch.tensor(mol_info["torsion_mask"], dtype=torch.bool)
        multi_tor = base_tor.unsqueeze(0).repeat(self.max_targets, 1)

        t_ints = [-1] * self.max_targets
        for k in range(min(self.max_targets, len(target_list))):
            tid = normalize_target_id(target_list[k])
            t_ints[k] = self.tid_to_int[tid]

        return {
            "token_ids": self.token_ids_map[smi],
            "torsions": multi_tor,
            "torsion_mask": tmask,
            "props": norm_p,
            "raw_props": raw_p,
            "target_int_ids": torch.tensor(t_ints, dtype=torch.long),
        }


def dpo_dynamic_collate_fn(batch: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    """Dynamic protein length collator for variable-length fp16 ``DPOPairDataset``."""
    bsz = len(batch)
    max_k = batch[0]["protein_emb"].shape[0]
    esmc_dim = batch[0]["protein_emb"].shape[-1]
    max_lp = max(x["protein_emb"].shape[1] for x in batch)

    p_emb = torch.zeros((bsz, max_k, max_lp, esmc_dim), dtype=torch.float16)
    p_mask = torch.zeros((bsz, max_k, max_lp), dtype=torch.bool)
    for i, x in enumerate(batch):
        lp_i = x["protein_emb"].shape[1]
        p_emb[i, :, :lp_i] = x["protein_emb"]
        p_mask[i, :, :lp_i] = x["protein_residue_mask"]

    return {
        "win_tokens": torch.stack([x["win_tokens"] for x in batch]),
        "win_torsions": torch.stack([x["win_torsions"] for x in batch]),
        "win_torsion_mask": torch.stack([x["win_torsion_mask"] for x in batch]),
        "lose_tokens": torch.stack([x["lose_tokens"] for x in batch]),
        "lose_torsions": torch.stack([x["lose_torsions"] for x in batch]),
        "lose_torsion_mask": torch.stack([x["lose_torsion_mask"] for x in batch]),
        "props": torch.stack([x["props"] for x in batch]),
        "protein_emb": p_emb,
        "protein_residue_mask": p_mask,
        "target_active_mask": torch.stack([x["target_active_mask"] for x in batch]),
        "reward_margin": torch.stack([x["reward_margin"] for x in batch]),
    }
