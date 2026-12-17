"""Orchestrators: sample m, fit n, assemble W."""

from typing import Callable, List, Optional, Sequence, Union

import torch

from .blocks import Block, LatentRegion
from .connectivity import LowRankConnectivity, build_W, pack_loadings
from .regression import fit_n_block, fit_n_blocks
from .sampling import (
    blocks_from_specs,
    default_device,
    sample_bias,
    sample_m_gaussian,
    sample_orthogonal_m_blocks,
)


def sample_W_nef(
    N: int,
    R: int,
    flow: Callable[[torch.Tensor], torch.Tensor],
    region: LatentRegion,
    n_points: int = 4096,
    lam: float = 1e-4,
    orthogonal_m: bool = True,
    bias_scale: float = 0.5,
    m_scale: Optional[float] = None,
    spectral_scale: Optional[float] = None,
    seed: Optional[int] = None,
    device=None,
    w_dyn: float = 1.0,
    w_repr: float = 0.0,
    sampling_method: str = "random",
) -> LowRankConnectivity:
    """
    Single 2D (or R-D) subspace: sample m (and b), regress n to target flow, build W.
    """
    device = default_device(device)
    dtype = torch.float32

    if seed is not None:
        torch.manual_seed(seed)

    b = sample_bias(N, scale=bias_scale, seed=seed, device=device, dtype=dtype)

    if orthogonal_m:
        M, slices = sample_orthogonal_m_blocks(N, [R], seed=seed, device=device, dtype=dtype)
        col_slice = slices[0]
    else:
        M = sample_m_gaussian(N, R, scale=m_scale, seed=seed, device=device, dtype=dtype)
        col_slice = slice(0, R)

    blk = Block(
        q=0,
        col_slice=col_slice,
        R=R,
        flow=flow,
        region=region,
        w_dyn=w_dyn,
        w_repr=w_repr,
    )
    N_dec = fit_n_block(
        M, b, blk, n_points=n_points, lam=lam, seed=seed, sampling_method=sampling_method
    )
    W = build_W(M, N_dec)
    if spectral_scale is not None:
        W = _scale_W_spectral(W, spectral_scale)

    loadings = pack_loadings(M, N_dec, Q=1, R=R)
    return LowRankConnectivity(
        W=W,
        b=b,
        M=M,
        N_dec=N_dec,
        blocks=[blk],
        meta={
            "n_points": n_points,
            "lam": lam,
            "loadings": loadings.cpu().numpy(),
            "spectral_scale": spectral_scale,
        },
    )


def sample_W_nef_multiflow(
    N: int,
    R_list: Sequence[int],
    flows: Sequence[Callable],
    regions: Sequence[LatentRegion],
    n_points: int = 4096,
    lam: float = 1e-4,
    bias_scale: float = 0.5,
    spectral_scale: Optional[float] = None,
    seed: Optional[int] = None,
    device=None,
    w_dyn: float = 1.0,
    w_repr: float = 0.0,
    sampling_method: str = "random",
) -> LowRankConnectivity:
    """Multiple orthogonal subspaces, each with its own flow field."""
    device = default_device(device)
    dtype = torch.float32
    if seed is not None:
        torch.manual_seed(seed)

    b = sample_bias(N, scale=bias_scale, seed=seed, device=device, dtype=dtype)
    M, col_slices = sample_orthogonal_m_blocks(N, R_list, seed=seed, device=device, dtype=dtype)
    blocks = blocks_from_specs(R_list, flows, regions, col_slices, w_dyn=w_dyn, w_repr=w_repr)
    N_dec = fit_n_blocks(
        M,
        b,
        blocks,
        n_points=n_points,
        lam=lam,
        seed=seed,
        sampling_method=sampling_method,
    )
    W = build_W(M, N_dec)
    if spectral_scale is not None:
        W = _scale_W_spectral(W, spectral_scale)

    Q = len(R_list)
    R = R_list[0] if len(set(R_list)) == 1 else None
    meta = {"n_points": n_points, "lam": lam, "R_list": list(R_list)}
    if R is not None:
        meta["loadings"] = pack_loadings(M, N_dec, Q=Q, R=R).cpu().numpy()

    return LowRankConnectivity(
        W=W,
        b=b,
        M=M,
        N_dec=N_dec,
        blocks=blocks,
        meta=meta,
    )


def _scale_W_spectral(W: torch.Tensor, target_radius: float) -> torch.Tensor:
    """Rescale W so spectral radius (largest |eigenvalue|) equals target_radius."""
    eigvals = torch.linalg.eigvals(W)
    rho = eigvals.abs().max().item()
    if rho < 1e-12:
        return W
    return W * (target_radius / rho)
