"""Residual-error learning for robotic arm calibration."""

from .kinematics import ArmModel, Pose
from .model import ResidualErrorModel
from .correct import CorrectedIK

__all__ = ["ArmModel", "Pose", "ResidualErrorModel", "CorrectedIK"]
__version__ = "0.1.0"
