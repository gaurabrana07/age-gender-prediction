"""Inference module."""

from .predictor import AgeGenderPredictor
from .gradcam import GradCAM, GradCAMPlusPlus

__all__ = [
    "AgeGenderPredictor",
    "GradCAM",
    "GradCAMPlusPlus",
]
