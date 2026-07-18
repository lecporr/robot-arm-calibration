"""Fold residual predictions into inverse kinematics as a correction term."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .kinematics import ArmModel, Pose
from .model import ResidualErrorModel


class CorrectedIK:
    """
    Inverse kinematics that aims for the *actual* tip location.

    Ideal IK solves FK(q) ≈ target. After calibration we solve
        FK(q) + δ̂(q) ≈ target
    where δ̂ is the learned residual model. Two strategies are provided:

    - ``iterative``: alternate ideal IK toward (target − δ̂(q)) until stable
    - ``joint``: optimize ||FK(q) + δ̂(q) − target|| directly
    """

    def __init__(
        self,
        arm: ArmModel,
        residual_model: ResidualErrorModel,
        strategy: str = "joint",
        max_iters: int = 8,
    ) -> None:
        self.arm = arm
        self.model = residual_model
        self.strategy = strategy
        self.max_iters = max_iters

    def predict_actual(self, q: np.ndarray) -> np.ndarray:
        """Predicted actual tip = ideal FK + learned residual."""
        q = np.asarray(q, dtype=float).reshape(-1)
        return self.arm.forward_kinematics(q).position + self.model.predict(q)

    def solve(
        self,
        target: np.ndarray | Pose,
        q0: np.ndarray | None = None,
    ) -> np.ndarray:
        target_xyz = target.position if isinstance(target, Pose) else np.asarray(target, dtype=float).reshape(3)
        if q0 is None:
            q0 = self.arm.inverse_kinematics(target_xyz)
        else:
            q0 = np.asarray(q0, dtype=float).reshape(-1)

        if self.strategy == "iterative":
            return self._solve_iterative(target_xyz, q0)
        if self.strategy == "joint":
            return self._solve_joint(target_xyz, q0)
        raise ValueError(f"unknown strategy: {self.strategy}")

    def _solve_iterative(self, target: np.ndarray, q: np.ndarray) -> np.ndarray:
        for _ in range(self.max_iters):
            delta = self.model.predict(q)
            # Command a pose that, after predicted residual, lands on target
            adjusted = target - delta
            q_next = self.arm.inverse_kinematics(adjusted, q0=q)
            if np.linalg.norm(q_next - q) < 1e-6:
                return q_next
            q = q_next
        return q

    def _solve_joint(self, target: np.ndarray, q0: np.ndarray) -> np.ndarray:
        def residual(q: np.ndarray) -> np.ndarray:
            return self.predict_actual(q) - target

        result = least_squares(
            residual,
            q0,
            bounds=(self.arm.joint_limits[:, 0], self.arm.joint_limits[:, 1]),
            max_nfev=200,
            ftol=1e-12,
            xtol=1e-12,
        )
        return result.x
