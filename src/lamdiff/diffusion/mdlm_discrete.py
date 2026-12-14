"""Absorbing-State Masked Diffusion Language Model (MDLM; Sahoo et al., NeurIPS 2024).

Implements forward ``[MASK]`` corruption, SUBS/MDLM carry-over parameterization with
chemical boundary masking, continuous-time NELBO loss weighting, and exact ancestral
reverse categorical unmasking steps.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from lamdiff.representations.tokenizer_valence import TopologyTokenizer, ValenceGrammarMasker


class AbsorbingMDLM:
    """Discrete absorbing-state diffusion over molecular topology tokens."""

    def __init__(
        self,
        tokenizer: TopologyTokenizer,
        valence_masker: Optional[ValenceGrammarMasker] = None,
        loss_weight_min: float = 0.2,
        loss_weight_max: float = 5.0,
    ) -> None:
        self.tokenizer = tokenizer
        self.masker = valence_masker or ValenceGrammarMasker(tokenizer)
        self.mask_id = tokenizer.MASK_ID
        self.bos_id = tokenizer.BOS_ID
        self.pad_id = tokenizer.PAD_ID
        self.loss_weight_min = float(loss_weight_min)
        self.loss_weight_max = float(loss_weight_max)

    def q_sample(
        self,
        z_0: Tensor,
        alpha_topo: Tensor,
        generator: Optional[torch.Generator] = None,
        seq_lengths: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Length-conditioned forward MDLM corruption ``q(z_t | z_0, L_eff)``."""
        bsz, seq_len = z_0.shape
        eff_lens = (
            seq_lengths.to(z_0.device)
            if seq_lengths is not None
            else self.tokenizer.extract_effective_lengths(z_0)
        )
        pos_grid = torch.arange(seq_len, device=z_0.device).unsqueeze(0).expand(bsz, seq_len)
        active_chem = (pos_grid >= 1) & (pos_grid <= eff_lens.unsqueeze(1))

        surv_prob = alpha_topo.view(bsz, 1).expand(bsz, seq_len)
        u = torch.rand(
            (bsz, seq_len), generator=generator, device=z_0.device, dtype=surv_prob.dtype
        )
        should_mask = active_chem & (u > surv_prob)
        z_t = torch.where(should_mask, torch.full_like(z_0, self.mask_id), z_0)
        return z_t, should_mask

    def parameterize_logits(
        self,
        raw_logits: Tensor,
        z_t: Optional[Tensor] = None,
        seq_lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply chemical syntax/length masking and MDLM SUBS carry-over constraint."""
        valid_logits = self.masker.apply_logit_mask(raw_logits, seq_lengths=seq_lengths)
        log_probs = F.log_softmax(valid_logits, dim=-1)

        if z_t is not None:
            unmasked = z_t != self.mask_id
            if unmasked.any():
                one_hot = F.one_hot(
                    z_t.clamp_min(0), num_classes=log_probs.shape[-1]
                ).to(log_probs.dtype)
                neg_val = -1.0e4 if log_probs.dtype in (torch.float16, torch.bfloat16) else -1.0e9
                carry_lp = torch.where(
                    one_hot > 0.5,
                    torch.zeros_like(log_probs),
                    torch.full_like(log_probs, neg_val),
                )
                log_probs = torch.where(unmasked.unsqueeze(-1), carry_lp, log_probs)
        return log_probs

    def compute_loss(
        self,
        raw_logits: Tensor,
        z_0: Tensor,
        z_t: Tensor,
        alpha_topo: Tensor,
        dalpha_topo_dt: Tensor,
        seq_lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute continuous-time MDLM NELBO loss strictly on masked chemical token positions."""
        eff_lens = (
            seq_lengths.to(z_0.device)
            if seq_lengths is not None
            else self.tokenizer.extract_effective_lengths(z_0)
        )
        valid_logits = self.masker.apply_logit_mask(raw_logits, seq_lengths=eff_lens)
        per_tok_ce = F.cross_entropy(
            valid_logits.transpose(1, 2),
            z_0,
            reduction="none",
        )

        is_masked = (z_t == self.mask_id).to(per_tok_ce.dtype)
        weight = (-dalpha_topo_dt / (1.0 - alpha_topo).clamp_min(0.05)).clamp(
            self.loss_weight_min, self.loss_weight_max
        )
        weighted = per_tok_ce * is_masked * weight.unsqueeze(-1)
        denom = is_masked.sum().clamp_min(1.0)
        return weighted.sum() / denom

    def reverse_step(
        self,
        z_t: Tensor,
        guided_logits: Tensor,
        alpha_t: Tensor,
        alpha_s: Tensor,
        is_final_step: bool = False,
        temperature: float = 0.85,
        generator: Optional[torch.Generator] = None,
        seq_lengths: Optional[Tensor] = None,
        unmask_strategy: str = "random",
        remask_ratio: float = 0.0,
    ) -> Tensor:
        """Perform one length-conditioned MDLM reverse unmasking step from ``t`` to ``s < t``.

        Supports:
        - ``unmask_strategy="random"``: exact ancestral independent unmasking (default).
        - ``unmask_strategy="confidence"``: MaskGIT/ReMDM confidence-ranked top-k unmasking.
        - ``remask_ratio > 0``: optional iterative ReMDM remasking of lowest-confidence
          placed chemical tokens on intermediate steps.
        """
        valid_logits = self.masker.apply_logit_mask(guided_logits, seq_lengths=seq_lengths)
        bsz, seq_len, vocab_size = valid_logits.shape

        if is_final_step:
            if temperature <= 1e-3:
                pred_z0 = valid_logits.argmax(dim=-1)
            else:
                probs = F.softmax(valid_logits / temperature, dim=-1)
                pred_z0 = torch.multinomial(
                    probs.view(-1, vocab_size), num_samples=1, generator=generator
                ).view(bsz, seq_len)
            return torch.where(z_t == self.mask_id, pred_z0, z_t)

        p_unmask = ((alpha_s - alpha_t) / (1.0 - alpha_t).clamp_min(1e-5)).clamp(0.0, 1.0)
        p_unmask = p_unmask.view(bsz, 1).expand(bsz, seq_len)

        probs_z0 = F.softmax(valid_logits / max(temperature, 1e-3), dim=-1)
        sampled_z0 = torch.multinomial(
            probs_z0.view(-1, vocab_size), num_samples=1, generator=generator
        ).view(bsz, seq_len)

        if unmask_strategy == "confidence":
            tok_conf = probs_z0.gather(-1, sampled_z0.unsqueeze(-1)).squeeze(-1)
            unmask_now = torch.zeros((bsz, seq_len), dtype=torch.bool, device=z_t.device)
            for b in range(bsz):
                masked_idx = torch.nonzero(z_t[b] == self.mask_id, as_tuple=False).squeeze(-1)
                n_masked = int(masked_idx.numel())
                if n_masked == 0:
                    continue
                k_unmask = int(round(float(p_unmask[b, 0].item()) * n_masked))
                k_unmask = max(0, min(n_masked, k_unmask))
                if k_unmask > 0:
                    scores = tok_conf[b, masked_idx]
                    top_local = torch.topk(scores, k=k_unmask, largest=True).indices
                    unmask_now[b, masked_idx[top_local]] = True
        elif unmask_strategy == "random":
            u = torch.rand(
                (bsz, seq_len), generator=generator, device=z_t.device, dtype=p_unmask.dtype
            )
            unmask_now = (z_t == self.mask_id) & (u < p_unmask)
        else:
            raise ValueError(
                f"Unsupported unmask_strategy={unmask_strategy!r}; expected 'random' or 'confidence'."
            )

        z_next = torch.where(unmask_now, sampled_z0, z_t)

        if remask_ratio > 0.0:
            eff_lens = (
                seq_lengths.to(z_t.device)
                if seq_lengths is not None
                else self.tokenizer.extract_effective_lengths(z_next)
            )
            pos_grid = torch.arange(seq_len, device=z_t.device).unsqueeze(0).expand(bsz, seq_len)
            placed_chem = (
                (pos_grid >= 1)
                & (pos_grid <= eff_lens.unsqueeze(1))
                & (z_next != self.mask_id)
            )
            placed_conf = probs_z0.gather(-1, z_next.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            for b in range(bsz):
                placed_idx = torch.nonzero(placed_chem[b], as_tuple=False).squeeze(-1)
                n_placed = int(placed_idx.numel())
                k_remask = int(round(float(remask_ratio) * n_placed))
                if k_remask > 0 and n_placed > 1:
                    k_remask = min(k_remask, n_placed - 1)
                    low_local = torch.topk(
                        placed_conf[b, placed_idx], k=k_remask, largest=False
                    ).indices
                    z_next[b, placed_idx[low_local]] = self.mask_id

        return z_next
