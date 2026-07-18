"""Command-line entry point for the residual calibration pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .collect import collect_dataset, joint_feature_matrix, residual_target_matrix, save_dataset
from .correct import CorrectedIK
from .evaluate import evaluate_positioning
from .kinematics import ArmModel
from .model import ResidualErrorModel
from .simulator import ImperfectionConfig, ImperfectArm
from .visualize import plot_error_comparison, plot_residual_field


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arm-calibrate",
        description=(
            "Learn residual end-effector error from commanded-vs-actual poses "
            "and fold the prediction into inverse kinematics."
        ),
    )
    p.add_argument("--samples", type=int, default=500, help="Calibration poses to collect")
    p.add_argument("--eval-targets", type=int, default=100, help="Held-out IK targets for metrics")
    p.add_argument("--model", choices=("gbr", "rf", "mlp"), default="gbr")
    p.add_argument("--strategy", choices=("joint", "iterative"), default="joint")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=Path, default=Path("outputs"))
    p.add_argument("--skip-plots", action="store_true")
    p.add_argument(
        "--noise-mm",
        type=float,
        default=0.5,
        help="AprilTag / camera measurement noise (mm, 1-sigma)",
    )
    return p


def run_pipeline(args: argparse.Namespace) -> dict:
    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    ideal = ArmModel()
    plant = ImperfectArm(
        ideal=ideal,
        config=ImperfectionConfig(
            measurement_noise_std=args.noise_mm / 1000.0,
            seed=args.seed,
        ),
    )

    print(f"[1/4] Collecting {args.samples} commanded-vs-actual poses …")
    df = collect_dataset(plant, n_samples=args.samples, seed=args.seed)
    data_path = save_dataset(df, outdir / "calibration_data.csv")
    print(f"      Saved {data_path} ({len(df)} rows)")

    q = joint_feature_matrix(df, n_joints=ideal.n_joints)
    err = residual_target_matrix(df)
    q_train, q_test, err_train, err_test = train_test_split(
        q, err, test_size=0.2, random_state=args.seed
    )

    print(f"[2/4] Training residual model ({args.model}) …")
    model = ResidualErrorModel(kind=args.model, random_state=args.seed)
    model.fit(q_train, err_train)
    train_rmse = model.score_rmse(q_train, err_train)
    test_rmse = model.score_rmse(q_test, err_test)
    model_path = model.save(outdir / "residual_model.joblib")
    print(f"      Train RMSE={train_rmse * 1000:.2f} mm  Test RMSE={test_rmse * 1000:.2f} mm")
    print(f"      Saved {model_path}")

    print(f"[3/4] Evaluating IK before/after residual correction ({args.strategy}) …")
    corrected = CorrectedIK(ideal, model, strategy=args.strategy)
    report = evaluate_positioning(
        ideal,
        plant,
        corrected,
        n_targets=args.eval_targets,
        seed=args.seed + 7,
    )
    print(report.summary())

    metrics = {
        "model": args.model,
        "strategy": args.strategy,
        "n_samples": args.samples,
        "n_eval_targets": args.eval_targets,
        "residual_train_rmse_mm": train_rmse * 1000,
        "residual_test_rmse_mm": test_rmse * 1000,
        "before": report.before.as_mm(),
        "after": report.after.as_mm(),
        "mean_error_reduction_pct": 100 * report.mean_reduction_ratio,
    }
    metrics_path = outdir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"[4/4] Wrote {metrics_path}")

    if not args.skip_plots:
        err_plot = plot_error_comparison(report, outdir / "error_comparison.png")
        pred = model.predict(q_test)
        fit_plot = plot_residual_field(q_test, err_test, pred, outdir / "residual_fit.png")
        print(f"      Plots: {err_plot}, {fit_plot}")

    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Ensure matplotlib can write without a display
    import matplotlib

    matplotlib.use("Agg")
    metrics = run_pipeline(args)
    if metrics["mean_error_reduction_pct"] < 0:
        raise SystemExit("Calibration did not reduce mean error; check configuration.")


if __name__ == "__main__":
    main()
