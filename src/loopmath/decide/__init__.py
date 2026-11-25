"""The policy behind `next`: what to run, what to wait for, when to stop."""

from .policy import Policy
from .thin import ThinPolicy

__all__ = ["Policy", "ThinPolicy"]
