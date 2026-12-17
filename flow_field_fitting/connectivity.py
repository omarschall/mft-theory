"""Packaged low-rank connectivity (W, bias, encoders, decoders)."""

from dataclasses import dataclass, field
from typing import Any, List, Optional

import torch

from .blocks import Block


@dataclass
class LowRankConnectivity:
    """
    Low-rank recurrent weights plus optional heterogeneous bias.

    Dynamics (matches core.Update_Step): dx/dt = -x + r @ W.T + b
    with r = phi(x). Pass ``b`` to sample_activity via simulate() as input_current.
    """

    W: torch.Tensor  # (N, N)
    b: torch.Tensor  # (N,)
    M: torch.Tensor  # (N, K) encoder / m loadings
    N_dec: torch.Tensor  # (N, K) decoder / n loadings (fitted)
    blocks: List[Block] = field(default_factory=list)
    D: Optional[torch.Tensor] = None  # optional per-block gains, same convention as theory code
    meta: dict = field(default_factory=dict)

    @property
    def device(self):
        return self.W.device

    @property
    def N_neurons(self) -> int:
        return self.W.shape[0]

    @property
    def K(self) -> int:
        return self.M.shape[1]


def flatten_m(m_blocks: torch.Tensor, D: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Flatten task/block structure into encoder matrix M.

    Parameters
    ----------
    m_blocks : (Q, N, R) or (N, K) already flat
    D : optional (Q,) task gains applied to m columns per block
    """
    if m_blocks.ndim == 2:
        M = m_blocks
        if D is not None:
            raise ValueError("D scaling requires 3D m_blocks (Q, N, R)")
        return M

    Q, N, R = m_blocks.shape
    if D is None:
        M = m_blocks.permute(1, 0, 2).reshape(N, Q * R)
    else:
        M = (m_blocks * D.view(Q, 1, 1)).permute(1, 0, 2).reshape(N, Q * R)
    return M


def build_W(M: torch.Tensor, N_dec: torch.Tensor) -> torch.Tensor:
    """W = M @ N_dec.T, shape (N, N)."""
    return M @ N_dec.T


def pack_loadings(M: torch.Tensor, N_dec: torch.Tensor, Q: int, R: int) -> torch.Tensor:
    """
    Pack into (Q, N, 2R) layout used in theory notebooks (m in [:R], n in [R:]).

    Assumes M, N_dec were built from Q blocks of width R in order.
    """
    N = M.shape[0]
    m_q = M.reshape(N, Q, R).permute(1, 0, 2)
    n_q = N_dec.reshape(N, Q, R).permute(1, 0, 2)
    return torch.cat([m_q, n_q], dim=2)
