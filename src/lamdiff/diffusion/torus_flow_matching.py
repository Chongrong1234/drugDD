"""Riemannian Flow Matching on the rotatable-bond torsion torus ``T^m = SO(2)^m``.

Uses exact geodesic interpolation along shortest arcs on ``[-pi, pi)^m``:
    ``tau_t = Exp_{tau_0}((1 - alpha_geom(t)) * Log_{tau_0}(tau_1))``
with bounded clean-directed conditional velocity target:
    ``v_target = -Log_{tau_0}(tau_1) in (-pi, pi]^m``
so reverse Riemannian Euler ODE integration recovers ``tau_0`` without boundary
discontinuities or ``1/t`` singularities.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from lamdiff.representations.so2_manifold import (
    exp_map,
    geodesic_interpolate,
    log_map,
    periodic_velocity_loss,
    sample_uniform_torus,
)


class RiemannianTorusFlowMatching:
    """Multi-target Riemannian Torus Flow Matching over ``K`` target conformation branches."""

    def sample_noisy_interpolant(
        self,
        tau_0: Tensor,
        alpha_geom: Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Construct noisy torus state ``tau_t`` and clean-directed tangent velocity target."""
        tau_1 = sample_uniform_torus(
            tau_0.shape, device=tau_0.device, dtype=tau_0.dtype, generator=generator
        )
        gamma = (1.0 - alpha_geom).view(-1, 1, 1)
        tau_t = geodesic_interpolate(tau_0, tau_1, gamma)
        v_target = -log_map(tau_0, tau_1)
        return tau_t, v_target, tau_1

    def compute_loss(
        self,
        v_pred: Tensor,
        v_target: Tensor,
        torsion_mask: Tensor,
        target_active_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute masked Riemannian flow-matching loss across active targets and rotatable bonds."""
        joint_mask = torsion_mask.unsqueeze(1).expand_as(v_pred)
        if target_active_mask is not None:
            has_any_target = target_active_mask.any(dim=-1, keepdim=True)
            eff_t_mask = torch.where(
                has_any_target, target_active_mask, torch.ones_like(target_active_mask)
            )
            joint_mask = joint_mask & eff_t_mask.unsqueeze(-1)
        return periodic_velocity_loss(v_pred, v_target, mask=joint_mask)

    @staticmethod
    def reverse_euler_step(
        tau_t: Tensor,
        guided_velocity: Tensor,
        alpha_t: Tensor,
        alpha_s: Tensor,
    ) -> Tensor:
        """Advance torus state along Riemannian exponential map from ``t`` to ``s < t``."""
        delta_alpha = (alpha_s - alpha_t).view(-1, 1, 1)
        return exp_map(tau_t, delta_alpha * guided_velocity)
