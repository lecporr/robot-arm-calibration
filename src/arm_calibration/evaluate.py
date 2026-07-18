"""Before/after calibration metrics for end-effector positioning error."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .correct import CorrectedIK
from .kinematics import ArmModel
from .simulator import ImperfectArm


@dataclass(frozen=True)
class ErrorStats:
    mean: float
    median: float
    rmse: float
    p95: float
    max: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "mean_m": self.mean,
            "median_m": self.median,
            "rmse_m": self.rmse,
            "p95_m": self.p95,
            "max_m": self.max,
            "n": self.n,
        }

    def as_mm(self) -> dict[str, float | int]:
        return {
            "mean_mm": self.mean * 1000,
            "median_mm": self.median * 1000,
            "rmse_mm": self.rmse * 1000,
            "p95_mm": self.p95 * 1000,
            "max_mm": self.max * 1000,
            "n": self.n,
        }


def _stats(errors: np.ndarray) -> ErrorStats:
    norms = np.linalg.norm(errors, axis=1)
    return ErrorStats(
        mean=float(np.mean(norms)),
        median=float(np.median(norms)),
        rmse=float(np.sqrt(np.mean(norms**2))),
        p95=float(np.percentile(norms, 95)),
        max=float(np.max(norms)),
        n=int(len(norms)),
    )


@dataclass
class CalibrationReport:
    before: ErrorStats
    after: ErrorStats
    per_sample_before: np.ndarray
    per_sample_after: np.ndarray
    targets: np.ndarray

    @property
    def mean_reduction_ratio(self) -> float:
        if self.before.mean <= 0:
            return 0.0
        return 1.0 - (self.after.mean / self.before.mean)

    def summary(self) -> str:
        b, a = self.before.as_mm(), self.after.as_mm()
        return (
            "End-effector positioning error\n"
            f"  Before calibration: mean={b['mean_mm']:.2f} mm  "
            f"rmse={b['rmse_mm']:.2f} mm  p95={b['p95_mm']:.2f} mm\n"
            f"  After  calibration: mean={a['mean_mm']:.2f} mm  "
            f"rmse={a['rmse_mm']:.2f} mm  p95={a['p95_mm']:.2f} mm\n"
            f"  Mean error reduction: {100 * self.mean_reduction_ratio:.1f}%"
        )


def evaluate_positioning(
    ideal: ArmModel,
    plant: ImperfectArm,
    corrected: CorrectedIK | None,
    n_targets: int = 80,
    seed: int = 123,
) -> CalibrationReport:
    """
    Compare uncorrected vs residual-corrected IK on held-out workspace targets.

    For each random reachable target:
      1. Solve IK (ideal or corrected) → joint command q
      2. Execute on the imperfect plant and measure tip error vs target
    """
    rng = np.random.default_rng(seed)
    # Sample reachable targets via ideal FK of random configs
    qs = ideal.sample_joint_configs(n_targets, rng=rng)
    targets = np.vstack([ideal.forward_kinematics(q).position for q in qs])

    before_errs = []
    after_errs = []

    for i, target in enumerate(targets):
        # Warm-start plant backlash from a random pose
        warm = ideal.sample_joint_configs(1, rng=rng)[0]
        plant.true_forward_kinematics(warm, apply_noise=False)

        q_uncal = ideal.inverse_kinematics(target, q0=qs[i])
        actual_uncal = plant.measure(q_uncal).position
        before_errs.append(actual_uncal - target)

        if corrected is not None:
            plant.true_forward_kinematics(warm, apply_noise=False)
            q_cal = corrected.solve(target, q0=q_uncal)
            actual_cal = plant.measure(q_cal).position
            after_errs.append(actual_cal - target)
        else:
            after_errs.append(actual_uncal - target)

    before_arr = np.asarray(before_errs)
    after_arr = np.asarray(after_errs)
    return CalibrationReport(
        before=_stats(before_arr),
        after=_stats(after_arr),
        per_sample_before=np.linalg.norm(before_arr, axis=1),
        per_sample_after=np.linalg.norm(after_arr, axis=1),
        targets=targets,
    )
