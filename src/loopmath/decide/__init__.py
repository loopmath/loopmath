"""The policy behind `next`: what to run, what to wait for, when to stop."""

from .thin import ThinPolicy

__all__ = ["ThinPolicy"]
