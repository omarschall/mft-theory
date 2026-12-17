"""Thin wrappers around core.sample_activity (no edits to core)."""

from typing import Optional

import numpy as np
import torch

from .connectivity import LowRankConnectivity
from .encoding import latent_from_rates
from .nonlinearities import phi_torch


def simulate(
    conn: LowRankConnectivity,
    T_sim: float = 200.0,
    dt: float = 0.05,
    dt_save: float = 0.05,
    T_save_delay: float = 0.0,
    runga_kutta: bool = True,
    noise_sigma: float = 0.0,
    x0: Optional[torch.Tensor] = None,
    N_batch: int = 1,
    phi=phi_torch,
):
    """
    Run dynamics with packaged (W, b). Uses core.Sample_Activity.sample_activity.
    """
    from core.Sample_Activity import sample_activity

    b_drive = conn.b
    if b_drive.ndim == 1:
        input_current = b_drive
    else:
        input_current = b_drive

    return sample_activity(
        T_sim=T_sim,
        dt_save=dt_save,
        dt=dt,
        W=conn.W,
        phi_torch=phi,
        runga_kutta=runga_kutta,
        T_save_delay=T_save_delay,
        noise_sigma=noise_sigma,
        input_current=input_current,
        x0=x0,
        N_batch=N_batch,
    )


def estimate_latent_trajectory(
    r: np.ndarray,
    M_q: torch.Tensor,
) -> np.ndarray:
    """
    m-defined latent trajectory Z_q(t) = M_q^T r(t).

    r : (T, N) numpy from sample_activity
    M_q : (N, R_q) torch
    """
    r_t = torch.from_numpy(np.asarray(r, dtype=np.float32)).to(M_q.device)
    if r_t.ndim == 1:
        r_t = r_t.unsqueeze(0)
    Z = latent_from_rates(r_t, M_q)
    return Z.cpu().numpy()
