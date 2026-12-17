"""Ridge regression for decoder loadings N."""

from typing import Optional

import torch

from .encoding import jacobian_latent_map, rates_at_latent
from .nonlinearities import phi_prime_torch
from .blocks import Block


def fit_n_loadings_ridge(
    A: torch.Tensor,
    B: torch.Tensor,
    lam: float = 1e-4,
) -> torch.Tensor:
    """
    Solve min_N ||A N - B||^2 + lam ||N||^2.

    A : (P, N_neurons)
    B : (P, R)
    Returns N : (N_neurons, R)
    """
    P, Nn = A.shape
    _, R = B.shape
    AtA = A.T @ A + lam * torch.eye(Nn, device=A.device, dtype=A.dtype)
    AtB = A.T @ B
    return torch.linalg.solve(AtA, AtB)


def dynamics_targets(
    M_q: torch.Tensor,
    Z_q: torch.Tensor,
    b: torch.Tensor,
    F_q,
    phi_prime=phi_prime_torch,
    jitter: float = 1e-4,
) -> torch.Tensor:
    """
    Target for N^T r_p such that m-defined latent velocity matches F(Z).

    Uses
      J_p @ (N^T r_p) ≈ F(z_p) + J_p @ z_p
    with J_p = M_q^T diag(phi'(x_p)) M_q, x_p = M_q z_p + b,
    solved as N^T r_p ≈ z_p + J_p^{-1} F(z_p).
    """
    J = jacobian_latent_map(M_q, Z_q, b, phi_prime)  # (P, R, R)
    Rdim = Z_q.shape[1]
    I = torch.eye(Rdim, device=Z_q.device, dtype=Z_q.dtype).unsqueeze(0)
    J_reg = J + jitter * I
    F_val = F_q(Z_q)
    rhs = F_val.unsqueeze(-1)
    delta = torch.linalg.solve(J_reg, rhs).squeeze(-1)
    return Z_q + delta


def fit_n_block(
    M: torch.Tensor,
    b: torch.Tensor,
    blk: Block,
    n_points: int = 4096,
    lam: float = 1e-4,
    seed: Optional[int] = None,
    sampling_method: str = "random",
) -> torch.Tensor:
    """
    Fit decoder columns for one block; returns N_q of shape (N, R_q).
    """
    from .flow_fields import sample_latent_points  # local import avoids cycle

    M_q = M[:, blk.col_slice]
    Z_q = sample_latent_points(
        blk.region,
        n_points,
        method=sampling_method,
        seed=seed,
        device=M.device,
        dtype=M.dtype,
    )

    A_dyn = rates_at_latent(M_q, Z_q, b)
    B_dyn = dynamics_targets(M_q, Z_q, b, blk.flow)

    if blk.w_repr > 0:
        B_repr = Z_q
        w_r = blk.w_repr
        w_d = blk.w_dyn
        A = torch.cat([A_dyn * w_d, A_dyn * w_r], dim=0)
        B = torch.cat([B_dyn * w_d, B_repr * w_r], dim=0)
    else:
        A, B = A_dyn * blk.w_dyn, B_dyn * blk.w_dyn

    return fit_n_loadings_ridge(A, B, lam=lam)


def fit_n_blocks(
    M: torch.Tensor,
    b: torch.Tensor,
    blocks: list,
    n_points: int = 4096,
    lam: float = 1e-4,
    seed: Optional[int] = None,
    sampling_method: str = "random",
) -> torch.Tensor:
    """
    Fit all blocks independently; returns full N_dec (N, K).
    """
    N_neurons, K = M.shape
    N_dec = torch.zeros(N_neurons, K, device=M.device, dtype=M.dtype)
    for i, blk in enumerate(blocks):
        blk_seed = None if seed is None else seed + 1000 * (i + 1)
        N_dec[:, blk.col_slice] = fit_n_block(
            M,
            b,
            blk,
            n_points=n_points,
            lam=lam,
            seed=blk_seed,
            sampling_method=sampling_method,
        )
    return N_dec
