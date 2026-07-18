import numpy as np
import pytest

from arm_calibration.kinematics import ArmModel


def test_fk_shape_and_finite():
    arm = ArmModel()
    pose = arm.forward_kinematics(np.zeros(arm.n_joints))
    assert pose.position.shape == (3,)
    assert np.all(np.isfinite(pose.position))


def test_ik_reaches_target():
    arm = ArmModel()
    q_true = np.array([0.2, -0.4, 0.5, 0.1, -0.2, 0.0])
    target = arm.forward_kinematics(q_true).position
    q_sol = arm.inverse_kinematics(target, q0=np.zeros(arm.n_joints))
    reached = arm.forward_kinematics(q_sol).position
    assert np.linalg.norm(reached - target) < 1e-5


def test_sample_joint_configs_in_limits():
    arm = ArmModel()
    qs = arm.sample_joint_configs(50, rng=np.random.default_rng(0))
    assert qs.shape == (50, arm.n_joints)
    assert np.all(qs >= arm.joint_limits[:, 0])
    assert np.all(qs <= arm.joint_limits[:, 1])


def test_wrong_joint_count_raises():
    arm = ArmModel()
    with pytest.raises(ValueError):
        arm.forward_kinematics([0.0, 0.0])
