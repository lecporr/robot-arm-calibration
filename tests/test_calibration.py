import numpy as np

from arm_calibration.collect import collect_dataset, joint_feature_matrix, residual_target_matrix
from arm_calibration.correct import CorrectedIK
from arm_calibration.evaluate import evaluate_positioning
from arm_calibration.kinematics import ArmModel
from arm_calibration.model import ResidualErrorModel
from arm_calibration.simulator import ImperfectionConfig, ImperfectArm


def _small_pipeline(seed: int = 1):
    ideal = ArmModel()
    plant = ImperfectArm(
        ideal=ideal,
        config=ImperfectionConfig(measurement_noise_std=0.0003, seed=seed),
    )
    df = collect_dataset(plant, n_samples=280, seed=seed)
    q = joint_feature_matrix(df, n_joints=ideal.n_joints)
    err = residual_target_matrix(df)
    model = ResidualErrorModel(kind="gbr", random_state=seed).fit(q, err)
    corrected = CorrectedIK(ideal, model, strategy="joint")
    return ideal, plant, model, corrected


def test_plant_has_nonzero_residual():
    ideal = ArmModel()
    plant = ImperfectArm(ideal=ideal, config=ImperfectionConfig(seed=0))
    q = np.array([0.3, -0.5, 0.4, 0.0, 0.2, 0.0])
    sample = plant.commanded_vs_actual(q)
    assert np.linalg.norm(sample["error"]) > 1e-4


def test_residual_model_predicts_shape():
    _, _, model, _ = _small_pipeline()
    pred = model.predict(np.zeros(6))
    assert pred.shape == (3,)


def test_calibration_reduces_mean_error():
    ideal, plant, _, corrected = _small_pipeline(seed=2)
    report = evaluate_positioning(ideal, plant, corrected, n_targets=40, seed=99)
    assert report.after.mean < report.before.mean
    assert report.mean_reduction_ratio > 0.15


def test_model_roundtrip(tmp_path):
    _, _, model, _ = _small_pipeline(seed=3)
    path = model.save(tmp_path / "m.joblib")
    loaded = ResidualErrorModel.load(path)
    q = np.linspace(-0.2, 0.2, 6)
    np.testing.assert_allclose(model.predict(q), loaded.predict(q), atol=1e-12)
