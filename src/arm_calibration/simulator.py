"""
Imperfect physical arm simulator.

Models manufacturing tolerances, gear backlash, and gravity-linked flex so the
measured end-effector pose differs from the ideal kinematic model. This stands
in for either:
  - a physics/sim environment, or
  - a low-cost arm with camera / AprilTag ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import ArmModel, DHParams, Pose, dh_transform


@dataclass
class ImperfectionConfig:
    """Tunable sources of kinematic residual error."""

    # Per-link length scale error (multiplicative on DH `a` and `d`)
    length_scale_std: float = 0.008
    # Fixed joint zero offsets (rad)
    joint_offset_std: float = 0.015
    # Backlash half-width per joint (rad); direction depends on last motion
    backlash_std: float = 0.012
    # Soft link flex: tip sags under gravity proportional to horizontal reach
    flex_gain: float = 0.025  # m of Z drop per meter of XY reach
    # Camera / AprilTag measurement noise (m, 1-sigma)
    measurement_noise_std: float = 0.0005
    seed: int = 42


class ImperfectArm:
    """
    "True" plant that the ideal model never quite matches.

    Call ``measure(q)`` to get ground-truth (noisy) end-effector position as a
    camera/AprilTag pipeline would report it.
    """

    def __init__(
        self,
        ideal: ArmModel | None = None,
        config: ImperfectionConfig | None = None,
    ) -> None:
        self.ideal = ideal or ArmModel()
        self.config = config or ImperfectionConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self._true_dh = self._build_true_dh()
        self._joint_offsets = self.rng.normal(0.0, self.config.joint_offset_std, self.ideal.n_joints)
        self._backlash = np.abs(self.rng.normal(0.0, self.config.backlash_std, self.ideal.n_joints))
        self._last_q = np.zeros(self.ideal.n_joints)
        self._direction = np.ones(self.ideal.n_joints)

    def _build_true_dh(self) -> list[DHParams]:
        true: list[DHParams] = []
        for link in self.ideal.dh:
            scale_a = 1.0 + self.rng.normal(0.0, self.config.length_scale_std)
            scale_d = 1.0 + self.rng.normal(0.0, self.config.length_scale_std)
            true.append(
                DHParams(
                    a=link.a * scale_a,
                    alpha=link.alpha + self.rng.normal(0.0, 0.005),
                    d=link.d * scale_d,
                    theta_offset=link.theta_offset,
                )
            )
        return true

    def _apply_backlash(self, q: np.ndarray) -> np.ndarray:
        delta = q - self._last_q
        moving = np.abs(delta) > 1e-9
        self._direction[moving] = np.sign(delta[moving])
        # When reversing, the joint "loses" up to backlash before moving
        q_eff = q - self._direction * self._backlash
        self._last_q = q.copy()
        return q_eff

    def true_forward_kinematics(self, q: np.ndarray, apply_noise: bool = False) -> Pose:
        """Noise-free (optional noisy) true end-effector pose."""
        q = np.asarray(q, dtype=float).reshape(-1)
        q_eff = self._apply_backlash(q) + self._joint_offsets

        T = np.eye(4)
        for i, link in enumerate(self._true_dh):
            T = T @ dh_transform(link.a, link.alpha, link.d, q_eff[i] + link.theta_offset)

        pos = T[:3, 3].copy()
        # Gravity flex: tip sags more when the arm is outstretched horizontally
        xy_reach = float(np.linalg.norm(pos[:2]))
        pos[2] -= self.config.flex_gain * xy_reach

        if apply_noise and self.config.measurement_noise_std > 0:
            pos = pos + self.rng.normal(0.0, self.config.measurement_noise_std, 3)

        return Pose(position=pos, rotation=T[:3, :3].copy())

    def measure(self, q: np.ndarray) -> Pose:
        """Camera/AprilTag-style measurement of actual end-effector position."""
        return self.true_forward_kinematics(q, apply_noise=True)

    def commanded_vs_actual(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Pair ideal (commanded) pose with measured actual pose and residual."""
        q = np.asarray(q, dtype=float).reshape(-1)
        commanded = self.ideal.forward_kinematics(q).position
        actual = self.measure(q).position
        return {
            "q": q,
            "commanded": commanded,
            "actual": actual,
            "error": actual - commanded,
        }
