"""Bias-aware encoding and m-defined latent readouts."""

from typing import Callable, Optional

import torch

from .nonlinearities import phi_torch


def rates_at_latent(
    M_q: torch.Tensor,
    Z_q: torch.Tensor,
    b: torch.Tensor,
    phi: Callable = phi_torch,
) -> torch.Tensor:
    """
    Firing rates at regression sample points on the encoding manifold.

    x_p = M_q z_p + b  =>  r_p = phi(x_p)

    Parameters
    ----------
    M_q : (N, R_q)
    Z_q : (P, R_q)
    b : (N,)

    Returns
    -------
    A : (P, N) with rows r_p^T
    """
    # (P, R_q) @ (R_q, N) + (P, N) from broadcast b
    x_p = Z_q @ M_q.T + b.unsqueeze(0)
    return phi(x_p)


def latent_from_rates(r: torch.Tensor, M_q: torch.Tensor) -> torch.Tensor:
    """
    m-defined latent coordinates Z_q = M_q^T r.

    r : (..., N)
    Returns (..., R_q)
    """
    return torch.matmul(r, M_q)


def jacobian_latent_map(
    M_q: torch.Tensor,
    Z_q: torch.Tensor,
    b: torch.Tensor,
    phi_prime: Callable,
) -> torch.Tensor:
    """
    J_p = M_q^T diag(phi'(x_p)) M_q for each sample p.

    Returns (P, R_q, R_q)
    """
    x_p = Z_q @ M_q.T + b.unsqueeze(0)
    pp = phi_prime(x_p)  # (P, N)
    # einsum: M_q^T @ diag(pp) @ M_q per p
    return torch.einsum("pn,ni,nj->pij", pp, M_q, M_q)
