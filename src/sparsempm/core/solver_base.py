"""Abstract solver interface shared by Dense and Sparse MLS-MPM solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import numpy as np

from .state import ParticleState, ProfileStats


class MPMSolver(ABC):
    """Unified interface so Dense and Sparse backends are interchangeable."""

    state: ParticleState

    @abstractmethod
    def activate_for_frame(self, frame_idx: int) -> None:
        """Activate any objects scheduled with spawn_frame <= frame_idx."""

    @abstractmethod
    def substep(self, dt: float, profile: bool = False) -> None:
        """Advance the entire multi-material system by one substep dt."""

    @abstractmethod
    def advance_frame(self, frame_idx: int, profile: bool = False) -> ProfileStats:
        """Advance simulation by one output frame (multiple substeps)."""

    @abstractmethod
    def export_frame_arrays(self) -> Dict[str, np.ndarray]:
        """Copy active particle & embedded-mesh arrays to host NumPy dicts."""
