"""Topology-First Asynchronous Noise Scheduler ``(alpha_topo(t), alpha_geom(t))``.

Convention:
- ``t in [0, 1]``, where ``t = 0`` is clean data (``alpha = 1``) and ``t = 1`` is pure noise (``alpha = 0``).
- Reverse sampling runs ``t: 1.0 -> 0.0``:
  * Early 40% of reverse trajectory (``t in [0.6, 1.0]``): ``alpha_topo`` rises rapidly from
    0.0 to ``topo_fast_gain`` (default 0.85) to lock molecular scaffold & rotatable bond topology,
    while ``alpha_geom`` rises gently (0.0 -> 0.15).
  * Late 60% of reverse trajectory (``t in [0.0, 0.6]``): ``alpha_topo`` finishes 0.85 -> 1.0
    (substituent refinement) while ``alpha_geom`` rises rapidly 0.15 -> 1.0 (3D torsion flow).
- Also supports synchronous baseline schedule (``sync_mode=True``) for ablation studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor


@dataclass
class ScheduleState:
    """Evaluated signal survival rates and derivatives at diffusion time ``t``."""

    t: Tensor
    alpha_topo: Tensor
    alpha_geom: Tensor
    dalpha_topo_dt: Tensor
    dalpha_geom_dt: Tensor


class TopologyFirstScheduler:
    """C^1-continuous monotonic dual-channel asynchronous schedule on ``t in [0, 1]``."""

    def __init__(
        self,
        split_t: float = 0.6,
        topo_fast_gain: float = 0.85,
        geom_early_gain: float = 0.15,
        sync_mode: bool = False,
    ) -> None:
        if not (0.05 < split_t < 0.95):
            raise ValueError(f"split_t must lie in (0.05, 0.95), got {split_t}")
        self.split_t = float(split_t)
        self.topo_fast_gain = float(topo_fast_gain)
        self.geom_early_gain = float(geom_early_gain)
        self.sync_mode = bool(sync_mode)

    @staticmethod
    def _piecewise_monotonic_hermite(
        t: Tensor,
        split_t: float,
        val_at_split: float,
    ) -> Tuple[Tensor, Tensor]:
        """Monotonic C^1 piecewise cubic Hermite interpolation decreasing from 1 (t=0) to 0 (t=1)."""
        s = split_t
        v_s = val_at_split
        m0 = (v_s - 1.0) / s
        m1 = (0.0 - v_s) / (1.0 - s)
        ms = (2.0 * m0 * m1 / (m0 + m1)) if (m0 * m1 > 0) else 0.0

        u1 = (t / s).clamp(0.0, 1.0)
        h00_1 = 2 * u1**3 - 3 * u1**2 + 1
        h10_1 = u1**3 - 2 * u1**2 + u1
        h01_1 = -2 * u1**3 + 3 * u1**2
        h11_1 = u1**3 - u1**2
        val1 = h00_1 * 1.0 + h10_1 * (s * m0) + h01_1 * v_s + h11_1 * (s * ms)

        dh00_1 = 6 * u1**2 - 6 * u1
        dh10_1 = 3 * u1**2 - 4 * u1 + 1
        dh01_1 = -6 * u1**2 + 6 * u1
        dh11_1 = 3 * u1**2 - 2 * u1
        dval1 = (dh00_1 * 1.0 + dh10_1 * (s * m0) + dh01_1 * v_s + dh11_1 * (s * ms)) / s

        w = 1.0 - s
        u2 = ((t - s) / w).clamp(0.0, 1.0)
        h00_2 = 2 * u2**3 - 3 * u2**2 + 1
        h10_2 = u2**3 - 2 * u2**2 + u2
        h01_2 = -2 * u2**3 + 3 * u2**2
        h11_2 = u2**3 - u2**2
        val2 = h00_2 * v_s + h10_2 * (w * ms) + h01_2 * 0.0 + h11_2 * (w * m1)

        dh00_2 = 6 * u2**2 - 6 * u2
        dh10_2 = 3 * u2**2 - 4 * u2 + 1
        dh01_2 = -6 * u2**2 + 6 * u2
        dh11_2 = 3 * u2**2 - 2 * u2
        dval2 = (dh00_2 * v_s + dh10_2 * (w * ms) + dh01_2 * 0.0 + dh11_2 * (w * m1)) / w

        in_seg1 = t <= s
        val = torch.where(in_seg1, val1, val2).clamp(0.0, 1.0)
        dval = torch.where(in_seg1, dval1, dval2)
        return val, dval

    def evaluate(self, t: Tensor) -> ScheduleState:
        """Compute ``(alpha_topo, alpha_geom)`` and time derivatives for ``t in [0, 1]``."""
        t_clamped = t.clamp(0.0, 1.0)
        if self.sync_mode:
            alpha = 1.0 - t_clamped
            dalpha = -torch.ones_like(t_clamped)
            return ScheduleState(
                t=t_clamped,
                alpha_topo=alpha,
                alpha_geom=alpha,
                dalpha_topo_dt=dalpha,
                dalpha_geom_dt=dalpha,
            )

        alpha_topo, d_topo = self._piecewise_monotonic_hermite(
            t_clamped, self.split_t, self.topo_fast_gain
        )
        alpha_geom, d_geom = self._piecewise_monotonic_hermite(
            t_clamped, self.split_t, self.geom_early_gain
        )
        return ScheduleState(
            t=t_clamped,
            alpha_topo=alpha_topo,
            alpha_geom=alpha_geom,
            dalpha_topo_dt=d_topo,
            dalpha_geom_dt=d_geom,
        )

    def get_sampling_timesteps(self, num_steps: int, device: torch.device) -> Tensor:
        """Return monotonically decreasing grid ``[1.0, ..., 0.0]`` of length ``num_steps + 1``."""
        return torch.linspace(1.0, 0.0, steps=num_steps + 1, device=device)
