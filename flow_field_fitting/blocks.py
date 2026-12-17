"""Subspace blocks for multi-flow connectivity fitting."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch


@dataclass
class LatentRegion:
    """Axis-aligned box in latent space for sampling regression points."""

    low: Tuple[float, ...]
    high: Tuple[float, ...]

    def __post_init__(self):
        if len(self.low) != len(self.high):
            raise ValueError("low and high must have the same dimension")


@dataclass
class Block:
    """
    One orthogonal latent subspace tied to columns of M.

    Latent coordinates for this block are m-defined: Z_q = M_q^T r.
    """

    q: int
    col_slice: slice
    R: int
    flow: Callable[[torch.Tensor], torch.Tensor]
    region: LatentRegion
    w_dyn: float = 1.0
    w_repr: float = 0.0  # optional N^T r ≈ Z auxiliary rows
