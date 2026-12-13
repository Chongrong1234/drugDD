"""Riemannian operations on the flat torus T^m = SO(2)^m = [-pi, pi)^m.

All angle wrapping and logarithmic/exponential maps use smooth trigonometric
projections ``atan2(sin(x), cos(x))`` and periodic Fourier harmonics so that
values and derivatives across the ``-pi <-> +pi`` boundary are smooth without jumps.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor


def wrap_angle(theta: Tensor) -> Tensor:
    """Wrap arbitrary real angles onto ``[-pi, pi]`` smoothly via ``atan2(sin, cos)``.

    Note: ``d/d(theta) atan2(sin(theta), cos(theta)) == 1`` everywhere on R
    (including across +/-pi), avoiding remainder modulo derivative spikes.
    """
    return torch.atan2(torch.sin(theta), torch.cos(theta))


def circular_mean(tau: Tensor, dim: int = 1, keepdim: bool = True) -> Tensor:
    """Compute intrinsic Fréchet / circular mean on ``SO(2)^m`` avoiding +/-pi cut-locus bias."""
    sin_mean = torch.sin(tau).mean(dim=dim, keepdim=keepdim)
    cos_mean = torch.cos(tau).mean(dim=dim, keepdim=keepdim)
    return torch.atan2(sin_mean, cos_mean)


def log_map(tau_base: Tensor, tau_target: Tensor) -> Tensor:
    """Riemannian logarithmic map ``Log_{tau_base}(tau_target)`` in ``(-pi, pi]``.

    Returns the shortest signed geodesic tangent vector from ``tau_base`` to ``tau_target``.
    """
    diff = tau_target - tau_base
    return torch.atan2(torch.sin(diff), torch.cos(diff))


def exp_map(tau_base: Tensor, tangent: Tensor) -> Tensor:
    """Riemannian exponential map ``Exp_{tau_base}(tangent)`` on ``[-pi, pi]``."""
    shifted = tau_base + tangent
    return torch.atan2(torch.sin(shifted), torch.cos(shifted))


def geodesic_interpolate(tau_0: Tensor, tau_1: Tensor, weight_1: Tensor) -> Tensor:
    """Geodesic interpolation along shortest arc from ``tau_0`` (0) to ``tau_1`` (1)."""
    tangent = log_map(tau_0, tau_1)
    return exp_map(tau_0, weight_1 * tangent)


def geodesic_distance(tau_a: Tensor, tau_b: Tensor) -> Tensor:
    """Shortest geodesic distance ``d_T(tau_a, tau_b)`` in ``[0, pi]``."""
    return torch.abs(log_map(tau_a, tau_b))


def smooth_geodesic_loss(tau_pred: Tensor, tau_true: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """C^infinity periodic chordal distance ``1 - cos(tau_pred - tau_true)`` on ``SO(2)``."""
    loss = 1.0 - torch.cos(tau_pred - tau_true)
    if mask is not None:
        mask_f = mask.to(loss.dtype)
        denom = mask_f.sum().clamp_min(1.0)
        return (loss * mask_f).sum() / denom
    return loss.mean()


def periodic_velocity_loss(
    v_pred: Tensor,
    v_target: Tensor,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Riemannian tangent-space flow-matching loss on ``T_{tau_t} SO(2)^m``."""
    diff = v_pred - v_target
    sq_err = 0.5 * (diff ** 2) + 0.1 * (1.0 - torch.cos(diff))
    if mask is not None:
        mask_f = mask.to(sq_err.dtype)
        while mask_f.ndim < sq_err.ndim:
            mask_f = mask_f.unsqueeze(1)
        mask_f = mask_f.expand_as(sq_err)
        denom = mask_f.sum().clamp_min(1.0)
        return (sq_err * mask_f).sum() / denom
    return sq_err.mean()


def torus_fourier_embed(tau: Tensor, num_frequencies: int = 4) -> Tensor:
    """Intrinsic C^infinity periodic embedding of torus angles ``tau`` in ``[-pi, pi)``."""
    freqs = torch.arange(1, num_frequencies + 1, device=tau.device, dtype=tau.dtype)
    scaled = tau.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)


def sample_uniform_torus(
    shape: Tuple[int, ...],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Sample uniform prior angles ``U([-pi, pi)^m)`` on the torus."""
    u = torch.rand(shape, generator=generator, device=device, dtype=dtype)
    return (2.0 * math.pi) * u - math.pi
