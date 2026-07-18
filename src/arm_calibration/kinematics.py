"""Ideal kinematic model: DH forward kinematics and numerical IK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class DHParams:
    """Classic Denavit–Hartenberg parameters for one joint."""

    a: float  # link length (m)
    alpha: float  # link twist (rad)
    d: float  # link offset (m)
    theta_offset: float = 0.0  # fixed joint offset (rad)


@dataclass(frozen=True)
class Pose:
    """Cartesian end-effector pose (position only for residual learning)."""

    position: np.ndarray  # shape (3,)
    rotation: np.ndarray | None = None  # optional 3x3

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", np.asarray(self.position, dtype=float).reshape(3))
        if self.rotation is not None:
            object.__setattr__(self, "rotation", np.asarray(self.rotation, dtype=float).reshape(3, 3))

    @property
    def xyz(self) -> np.ndarray:
        return self.position


def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Homogeneous transform for one DH joint."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


class ArmModel:
    """
    Ideal n-DOF serial arm using DH parameters.

    Default geometry approximates a small desktop 6-DOF arm (e.g. SO-ARM /
    low-cost educational arms) with link lengths in meters.
    """

    def __init__(
        self,
        dh: Sequence[DHParams] | None = None,
        joint_limits: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        self.dh = list(dh) if dh is not None else self.default_dh()
        self.n_joints = len(self.dh)
        if joint_limits is None:
            joint_limits = [(-np.pi, np.pi)] * self.n_joints
        if len(joint_limits) != self.n_joints:
            raise ValueError("joint_limits length must match number of DH frames")
        self.joint_limits = np.asarray(joint_limits, dtype=float)

    @staticmethod
    def default_dh() -> list[DHParams]:
        """6-DOF anthropomorphic arm (units: meters / radians)."""
        return [
            DHParams(a=0.0, alpha=np.pi / 2, d=0.12),
            DHParams(a=0.22, alpha=0.0, d=0.0),
            DHParams(a=0.18, alpha=0.0, d=0.0),
            DHParams(a=0.0, alpha=np.pi / 2, d=0.06),
            DHParams(a=0.0, alpha=-np.pi / 2, d=0.06),
            DHParams(a=0.0, alpha=0.0, d=0.08),
        ]

    def forward_kinematics(self, q: Sequence[float]) -> Pose:
        """Compute ideal end-effector pose from joint angles."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape[0] != self.n_joints:
            raise ValueError(f"expected {self.n_joints} joints, got {q.shape[0]}")
        T = np.eye(4)
        for i, link in enumerate(self.dh):
            T = T @ dh_transform(link.a, link.alpha, link.d, q[i] + link.theta_offset)
        return Pose(position=T[:3, 3].copy(), rotation=T[:3, :3].copy())

    def jacobian_position(self, q: Sequence[float], eps: float = 1e-6) -> np.ndarray:
        """Numerical 3xn positional Jacobian."""
        q = np.asarray(q, dtype=float).reshape(-1)
        base = self.forward_kinematics(q).position
        J = np.zeros((3, self.n_joints))
        for i in range(self.n_joints):
            dq = q.copy()
            dq[i] += eps
            J[:, i] = (self.forward_kinematics(dq).position - base) / eps
        return J

    def inverse_kinematics(
        self,
        target: np.ndarray | Pose,
        q0: Sequence[float] | None = None,
        max_nfev: int = 200,
    ) -> np.ndarray:
        """
        Numerical IK for position (orientation free).

        Minimizes ||FK(q) - target|| subject to joint limits.
        """
        target_xyz = target.position if isinstance(target, Pose) else np.asarray(target, dtype=float).reshape(3)
        if q0 is None:
            q0 = np.zeros(self.n_joints)
        else:
            q0 = np.asarray(q0, dtype=float).reshape(-1)

        def residual(q: np.ndarray) -> np.ndarray:
            return self.forward_kinematics(q).position - target_xyz

        result = least_squares(
            residual,
            q0,
            bounds=(self.joint_limits[:, 0], self.joint_limits[:, 1]),
            max_nfev=max_nfev,
            ftol=1e-12,
            xtol=1e-12,
        )
        return result.x

    def sample_joint_configs(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        margin: float = 0.05,
    ) -> np.ndarray:
        """Uniform samples inside joint limits (with a small margin)."""
        rng = rng or np.random.default_rng()
        lo = self.joint_limits[:, 0] + margin
        hi = self.joint_limits[:, 1] - margin
        return rng.uniform(lo, hi, size=(n, self.n_joints))
