"""Random encoders, bias, and orthogonal subspace structure."""

from typing import List, Optional, Sequence, Tuple

import torch

from .blocks import Block, LatentRegion


def default_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def sample_bias(
    N: int,
    scale: float = 0.5,
    seed: Optional[int] = None,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """Heterogeneous constant drive b, shape (N,)."""
    device = default_device(device)
    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        return torch.randn(N, device=device, dtype=dtype, generator=g) * scale
    return torch.randn(N, device=device, dtype=dtype) * scale


def sample_m_gaussian(
    N: int,
    K: int,
    scale: Optional[float] = None,
    seed: Optional[int] = None,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """Unstructured random encoder M ~ N(0, scale^2/N), shape (N, K)."""
    device = default_device(device)
    if scale is None:
        scale = 1.0 / (N**0.5)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
    return torch.randn(N, K, device=device, dtype=dtype, generator=gen) * scale


def sample_orthogonal_m_blocks(
    N: int,
    R_list: Sequence[int],
    seed: Optional[int] = None,
    device=None,
    dtype=torch.float32,
) -> Tuple[torch.Tensor, List[slice]]:
    """
    Sample block-orthogonal encoders via QR on a random Gaussian matrix.

    Returns
    -------
    M : (N, K) with K = sum(R_list), columns orthonormal in R^N
    col_slices : list of slices indexing each block in column space
    """
    device = default_device(device)
    K = int(sum(R_list))
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
    G = torch.randn(N, K, device=device, dtype=dtype, generator=gen)
    Q, _ = torch.linalg.qr(G)
    M = Q[:, :K]

    slices = []
    start = 0
    for R in R_list:
        end = start + int(R)
        slices.append(slice(start, end))
        start = end
    return M, slices


def m_from_blocks(M: torch.Tensor, col_slice: slice) -> torch.Tensor:
    """Block encoder M_q, shape (N, R_q)."""
    return M[:, col_slice]


def blocks_from_specs(
    R_list: Sequence[int],
    flows: Sequence,
    regions: Sequence[LatentRegion],
    col_slices: Sequence[slice],
    w_dyn: float = 1.0,
    w_repr: float = 0.0,
) -> List[Block]:
    """Build Block list aligned with column slices of M."""
    if not (len(R_list) == len(flows) == len(regions) == len(col_slices)):
        raise ValueError("R_list, flows, regions, and col_slices must match in length")
    return [
        Block(
            q=i,
            col_slice=col_slices[i],
            R=int(R_list[i]),
            flow=flows[i],
            region=regions[i],
            w_dyn=w_dyn,
            w_repr=w_repr,
        )
        for i in range(len(R_list))
    ]
