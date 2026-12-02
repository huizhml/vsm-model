"""Inference code for the published VSM weights: vsm_model.load(...).predict(...)."""
from .architecture import VSMNet
from .inference import FORMAT_VERSION, VSM, load

__version__ = '1.0.0'
__all__ = ['VSMNet', 'VSM', 'load', 'FORMAT_VERSION', '__version__']
