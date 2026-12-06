"""Core configuration and deterministic constraint projection utilities."""

from src.core.allocation_constraints import (
    InfeasibleAllocationError,
    project_weights_to_constraints,
)

__all__ = [
    "InfeasibleAllocationError",
    "project_weights_to_constraints",
]
