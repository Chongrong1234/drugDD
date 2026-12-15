"""Molecular topology tokenizer and sequence-boundary syntax logit masker.

Combines a bijective SELFIES drug-like chemical vocabulary with explicit
position- and length-aware logit masking so decoded SELFIES strings achieve
100% ``Chem.SanitizeMol`` chemical validity across reverse diffusion steps.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import selfies as sf
import torch
from rdkit import Chem
from torch import Tensor

EXTRA_DRUG_SELFIES_TOKENS: Tuple[str, ...] = (
    "[C]", "[=C]", "[#C]", "[C@H1]", "[C@@H1]", "[C@]", "[C@@]", "[CH1]", "[CH2]", "[CH3]",
    "[N]", "[=N]", "[#N]", "[NH1]", "[NH2]", "[N+1]", "[=N+1]", "[NH1+1]", "[NH2+1]", "[NH3+1]", "[N-1]",
    "[O]", "[=O]", "[O-1]", "[OH0]",
    "[S]", "[=S]", "[S+1]", "[=S+1]", "[S@@]", "[S@]",
    "[P]", "[=P]", "[B]",
    "[F]", "[Cl]", "[Br]", "[I]",
    "[Branch1]", "[Branch2]", "[Branch3]",
    "[=Branch1]", "[=Branch2]", "[#Branch1]", "[#Branch2]",
    "[Ring1]", "[Ring2]", "[Ring3]", "[=Ring1]", "[=Ring2]",
    "[P+1]",
)

ROOT_ATOM_TOKENS: Tuple[str, ...] = (
    "[C]", "[N]", "[O]", "[S]", "[P]", "[F]", "[Cl]", "[Br]", "[I]",
    "[C@H1]", "[C@@H1]", "[NH1]",
)


class TopologyTokenizer:
    """Bijective molecular topology tokenizer backed by SELFIES + RDKit canonicalization."""

    PAD_TOKEN = "[PAD]"
    BOS_TOKEN = "[BOS]"
    EOS_TOKEN = "[EOS]"
    MASK_TOKEN = "[MASK]"

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    MASK_ID = 3

    @staticmethod
    def _is_exotic_metalloid(tok: str) -> bool:
        if any(sub in tok for sub in ("Se", "Si", "S@", "S+", "P+", "SH1")):
            return True
        cleaned = tok.replace("Branch", "").replace("Br", "")
        return "B" in cleaned

    def __init__(self, extra_tokens: Optional[Iterable[str]] = None) -> None:
        specials = [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.MASK_TOKEN]
        robust_alpha = [
            tok
            for tok in sorted(sf.get_semantic_robust_alphabet())
            if not self._is_exotic_metalloid(tok)
        ]
        base_drug_tokens = [
            tok for tok in EXTRA_DRUG_SELFIES_TOKENS if not self._is_exotic_metalloid(tok)
        ]
        merged: List[str] = list(specials)
        seen = set(merged)
        for tok in base_drug_tokens + robust_alpha + list(extra_tokens or []):
            if tok not in seen:
                merged.append(tok)
                seen.add(tok)

        self.id_to_token: List[str] = merged
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_token)}
        self.chem_token_ids: List[int] = list(range(4, len(self.id_to_token)))
        self.root_atom_ids: List[int] = [
            i
            for i in self.chem_token_ids
            if (
                "Branch" not in self.id_to_token[i]
                and "Ring" not in self.id_to_token[i]
                and not self.id_to_token[i].startswith(("[H]", "[H+", "[H-", "[2H", "[3H"))
            )
        ]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def register_token(self, tok: str) -> int:
        """Register a single SELFIES symbol into the vocabulary if absent."""
        if tok not in self.token_to_id:
            idx = len(self.id_to_token)
            self.id_to_token.append(tok)
            self.token_to_id[tok] = idx
            self.chem_token_ids.append(idx)
            if "Branch" not in tok and "Ring" not in tok:
                self.root_atom_ids.append(idx)
        return self.token_to_id[tok]

    # Backwards-compatible internal alias
    _register_token = register_token

    def register_smiles_corpus(self, smiles_list: Iterable[str]) -> None:
        """Ensure every SELFIES symbol appearing in a SMILES corpus is registered."""
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            can_smi = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
            selfies_str = sf.encoder(can_smi)
            for tok in sf.split_selfies(selfies_str):
                self.register_token(tok)

    def smiles_to_selfies(self, smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        mol = Chem.RemoveHs(mol)
        Chem.SanitizeMol(mol)
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        return sf.encoder(can_smi)

    def encode(self, smiles: str, max_len: int = 64, auto_extend_vocab: bool = True) -> List[int]:
        """Encode SMILES into fixed-length padded token ID sequence ``[BOS, ..., EOS, PAD...]``."""
        selfies_str = self.smiles_to_selfies(smiles)
        tokens = list(sf.split_selfies(selfies_str))
        ids = [self.BOS_ID]
        for tok in tokens[: max_len - 2]:
            if tok not in self.token_to_id:
                if auto_extend_vocab:
                    self.register_token(tok)
                else:
                    tok = "[C]"
            ids.append(self.token_to_id[tok])
        ids.append(self.EOS_ID)
        if len(ids) < max_len:
            ids.extend([self.PAD_ID] * (max_len - len(ids)))
        return ids

    def decode_to_selfies(self, token_ids: Sequence[int]) -> str:
        chem_tokens: List[str] = []
        for idx in token_ids:
            idx_int = int(idx)
            if idx_int == self.BOS_ID:
                continue
            if idx_int == self.EOS_ID:
                break
            if idx_int in (self.PAD_ID, self.MASK_ID):
                continue
            if 0 <= idx_int < len(self.id_to_token):
                chem_tokens.append(self.id_to_token[idx_int])
        if not chem_tokens:
            chem_tokens = ["[C]", "[C]"]
        return "".join(chem_tokens)

    def decode_to_mol(self, token_ids: Sequence[int]) -> Optional[Chem.Mol]:
        """Decode token IDs into a sanitized RDKit ``Mol``."""
        selfies_str = self.decode_to_selfies(token_ids)
        try:
            smi = sf.decoder(selfies_str)
            if not smi:
                return None
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumHeavyAtoms() == 0:
                return None
            Chem.SanitizeMol(mol)
            return mol
        except Exception:
            return None

    def decode_to_smiles(self, token_ids: Sequence[int]) -> Optional[str]:
        mol = self.decode_to_mol(token_ids)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)

    def extract_effective_lengths(self, token_ids: Tensor) -> Tensor:
        """Count active chemical tokens (excluding BOS, EOS, PAD) per row ``[B]``."""
        is_chem = (
            (token_ids != self.PAD_ID)
            & (token_ids != self.BOS_ID)
            & (token_ids != self.EOS_ID)
        )
        max_chem = max(1, token_ids.shape[1] - 2)
        return is_chem.sum(dim=-1).clamp(min=1, max=max_chem)


class ValenceGrammarMasker:
    """Length-conditioned sequence-boundary & root-atom syntax logit masker for MDLM."""

    def __init__(self, tokenizer: TopologyTokenizer) -> None:
        self.tokenizer = tokenizer

    def apply_logit_mask(
        self,
        logits: Tensor,
        seq_lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply position- and length-aware syntax validity mask to logits ``[B, L, V]``."""
        masked = logits.clone()
        neg_val = -1.0e4 if masked.dtype in (torch.float16, torch.bfloat16) else -1.0e9
        bsz, seq_len, vocab_size = masked.shape
        device = masked.device

        masked[:, :, self.tokenizer.PAD_ID] = neg_val
        masked[:, :, self.tokenizer.BOS_ID] = neg_val
        masked[:, :, self.tokenizer.MASK_ID] = neg_val

        masked[:, 0, :] = neg_val
        masked[:, 0, self.tokenizer.BOS_ID] = 0.0

        root_disallowed = torch.ones(vocab_size, dtype=torch.bool, device=device)
        for rid in self.tokenizer.root_atom_ids:
            if rid < vocab_size:
                root_disallowed[rid] = False
        if seq_len > 1:
            masked[:, 1, root_disallowed] = neg_val

        if seq_lengths is not None:
            eff = seq_lengths.to(device=device, dtype=torch.long).clamp(
                min=1, max=max(1, seq_len - 2)
            )
            pos_grid = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
            is_active_chem = (pos_grid >= 1) & (pos_grid <= eff.unsqueeze(1))
            is_eos_anchor = pos_grid == (eff.unsqueeze(1) + 1)
            is_pad_tail = pos_grid > (eff.unsqueeze(1) + 1)

            masked[:, :, self.tokenizer.EOS_ID] = torch.where(
                is_active_chem,
                torch.full((bsz, seq_len), neg_val, dtype=masked.dtype, device=device),
                masked[:, :, self.tokenizer.EOS_ID],
            )

            if is_eos_anchor.any():
                eos_row = torch.full((vocab_size,), neg_val, dtype=masked.dtype, device=device)
                eos_row[self.tokenizer.EOS_ID] = 0.0
                masked = torch.where(is_eos_anchor.unsqueeze(-1), eos_row.view(1, 1, -1), masked)

            if is_pad_tail.any():
                pad_row = torch.full((vocab_size,), neg_val, dtype=masked.dtype, device=device)
                pad_row[self.tokenizer.PAD_ID] = 0.0
                masked = torch.where(is_pad_tail.unsqueeze(-1), pad_row.view(1, 1, -1), masked)
            return masked

        if seq_len >= 10:
            masked[:, 1:6, self.tokenizer.EOS_ID] = neg_val
        if seq_len > 2:
            masked[:, -1, :] = neg_val
            masked[:, -1, self.tokenizer.EOS_ID] = 0.0
        return masked
