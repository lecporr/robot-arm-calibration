"""Collect commanded-versus-actual pose pairs for residual learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .kinematics import ArmModel
from .simulator import ImperfectArm


FEATURE_COLS = [f"q{i}" for i in range(6)]  # resized at runtime
TARGET_COLS = ["ex", "ey", "ez"]


def collect_dataset(
    arm: ImperfectArm,
    n_samples: int = 400,
    seed: int = 0,
    reset_backlash_each: bool = True,
) -> pd.DataFrame:
    """
    Sample joint configurations and record residual error.

    Columns:
      q0..qn-1  joint angles (rad)
      cx,cy,cz  commanded (ideal FK) position
      ax,ay,az  actual (measured) position
      ex,ey,ez  residual = actual - commanded
    """
    rng = np.random.default_rng(seed)
    qs = arm.ideal.sample_joint_configs(n_samples, rng=rng)
    rows: list[dict[str, float]] = []

    for q in qs:
        if reset_backlash_each:
            # Approach from a random prior pose so backlash direction varies
            prior = arm.ideal.sample_joint_configs(1, rng=rng)[0]
            arm.true_forward_kinematics(prior, apply_noise=False)
        sample = arm.commanded_vs_actual(q)
        row: dict[str, float] = {f"q{i}": float(sample["q"][i]) for i in range(arm.ideal.n_joints)}
        row.update(
            {
                "cx": float(sample["commanded"][0]),
                "cy": float(sample["commanded"][1]),
                "cz": float(sample["commanded"][2]),
                "ax": float(sample["actual"][0]),
                "ay": float(sample["actual"][1]),
                "az": float(sample["actual"][2]),
                "ex": float(sample["error"][0]),
                "ey": float(sample["error"][1]),
                "ez": float(sample["error"][2]),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def joint_feature_matrix(df: pd.DataFrame, n_joints: int | None = None) -> np.ndarray:
    if n_joints is None:
        q_cols = sorted(c for c in df.columns if c.startswith("q") and c[1:].isdigit())
    else:
        q_cols = [f"q{i}" for i in range(n_joints)]
    return df[q_cols].to_numpy(dtype=float)


def residual_target_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET_COLS].to_numpy(dtype=float)


def make_default_collector(seed: int = 42) -> tuple[ArmModel, ImperfectArm]:
    ideal = ArmModel()
    plant = ImperfectArm(ideal=ideal)
    plant.rng = np.random.default_rng(seed)
    return ideal, plant
