"""Utilities for projectively consistent crossy task loadings and tonic task selection.

The crossiness parameterization uses independent Gamma task energies:
    g_a ~ Gamma(d_a / 2, 1)
    score_a = g_a ** exp(gamma)
    w_a = score_a / sum_b score_b

gamma = 0 gives the exact isotropic Gaussian null. For any pair of tasks
(a, b), w_a / (w_a + w_b) has the same distribution regardless of how many
other tasks are present.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import numpy as np
from scipy.linalg import block_diag
import torch

def task_slices(task_dims: Sequence[int]) -> tuple[slice, ...]:
    """Return column slices for task blocks in a concatenated loading matrix."""
    dims = np.asarray(task_dims, dtype=int)
    if dims.ndim != 1 or len(dims) == 0 or np.any(dims <= 0):
        raise ValueError("task_dims must be a nonempty 1D sequence of positive integers.")
    edges = np.r_[0, np.cumsum(dims)]
    return tuple(slice(int(edges[a]), int(edges[a + 1])) for a in range(len(dims)))


def sample_unit_sphere(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n directions uniformly from the unit sphere in R^d."""
    if n <= 0 or d <= 0:
        raise ValueError("n and d must be positive.")
    x = rng.normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sample_projective_task_participation(
    n: int,
    task_dims: Sequence[int],
    gamma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample projectively consistent task-energy fractions.

    Parameters
    ----------
    n
        Number of neurons.
    task_dims
        Dimensionality of each task subspace.
    gamma
        Crossiness strength. gamma=0 is the exact isotropic null.
        The power applied to independent Gamma energies is beta=exp(gamma).
    rng
        NumPy random generator.

    Returns
    -------
    participation : ndarray, shape (n, n_tasks)
        Nonnegative task-energy fractions whose rows sum to one.

    Notes
    -----
    For any pair a,b,

        participation[:, a] / (participation[:, a] + participation[:, b])

    is unaffected by the presence of other tasks.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if gamma < 0:
        raise ValueError("gamma must be nonnegative.")
    if rng is None:
        rng = np.random.default_rng()

    dims = np.asarray(task_dims, dtype=float)
    if dims.ndim != 1 or len(dims) == 0 or np.any(dims <= 0):
        raise ValueError("task_dims must be a nonempty 1D sequence of positive values.")

    base_energy = rng.gamma(
        shape=(dims / 2.0)[None, :],
        scale=1.0,
        size=(n, len(dims)),
    )

    # Work in log space so large gamma does not overflow.
    beta = np.exp(gamma)
    log_scores = beta * np.log(np.maximum(base_energy, np.finfo(float).tiny))
    log_scores -= log_scores.max(axis=1, keepdims=True)
    scores = np.exp(log_scores)

    return scores / scores.sum(axis=1, keepdims=True)


def sample_projective_crossy_task_loadings(
    n_neurons: int,
    task_dims: Sequence[int],
    gamma: float = 0.0,
    radial_sampler=None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample loadings isotropic within tasks and crossy across task blocks.

    At gamma=0 with the default radius, rows of m are exactly N(0, I).
    """
    if rng is None:
        rng = np.random.default_rng()

    dims = np.asarray(task_dims, dtype=int)
    if dims.ndim != 1 or len(dims) == 0 or np.any(dims <= 0):
        raise ValueError("task_dims must be a nonempty 1D sequence of positive integers.")

    total_dim = int(dims.sum())
    if radial_sampler is None:
        radius = np.sqrt(rng.chisquare(total_dim, size=n_neurons))
    else:
        radius = np.asarray(radial_sampler(n_neurons, rng), dtype=float)
        if radius.shape != (n_neurons,):
            raise ValueError("radial_sampler must return shape (n_neurons,).")
        if np.any(radius < 0):
            raise ValueError("radial_sampler returned a negative radius.")

    participation = sample_projective_task_participation(
        n=n_neurons,
        task_dims=dims,
        gamma=gamma,
        rng=rng,
    )

    blocks = []
    for a, d in enumerate(dims):
        direction = sample_unit_sphere(n_neurons, int(d), rng)
        blocks.append(
            radius[:, None]
            * np.sqrt(participation[:, a, None])
            * direction
        )

    return np.concatenate(blocks, axis=1), participation


def participation_from_loadings(
    loadings,
    task_dims: Sequence[int],
    *,
    dimension_normalize: bool = False,
    eps: float = 1e-12,
):
    """Recover task preferences from NumPy or Torch loadings.

    By default this uses block squared norms, matching the generative definition.
    Set dimension_normalize=True to compare mean squared loading per dimension,
    which can be useful when task subspaces have unequal dimensions.
    """
    slices = task_slices(task_dims)
    is_torch = loadings.__class__.__module__.startswith("torch")

    if is_torch:
        import torch
        energies = torch.stack(
            [loadings[:, sl].square().sum(dim=1) for sl in slices],
            dim=1,
        )
        if dimension_normalize:
            denom = torch.as_tensor(task_dims, dtype=energies.dtype, device=energies.device)
            energies = energies / denom[None, :]
        return energies / energies.sum(dim=1, keepdim=True).clamp_min(eps)

    loadings = np.asarray(loadings)
    energies = np.stack(
        [np.square(loadings[:, sl]).sum(axis=1) for sl in slices],
        axis=1,
    )
    if dimension_normalize:
        energies = energies / np.asarray(task_dims)[None, :]
    return energies / np.maximum(energies.sum(axis=1, keepdims=True), eps)


def tonic_task_input(
    participation,
    active_tasks: int | Iterable[int] | None,
    *,
    amplitude: float = 1.0,
    task_scales=None,
    combine: str = "sum",
):
    """Construct one tonic input vector from task participation.

    active_tasks=None or an empty iterable gives the no-input condition.
    combine='sum' reproduces additive task drives.
    combine='max' prevents overlap from increasing current.
    task_scales can compensate task-specific dynamical strengths.
    """
    n_tasks = participation.shape[1]

    if active_tasks is None:
        active = []
    elif np.isscalar(active_tasks):
        active = [int(active_tasks)]
    else:
        active = [int(a) for a in active_tasks]

    if any(a < 0 or a >= n_tasks for a in active):
        raise IndexError(f"active_tasks must lie in [0, {n_tasks - 1}].")

    is_torch = participation.__class__.__module__.startswith("torch")
    if is_torch:
        import torch
        if len(active) == 0:
            return torch.zeros(
                participation.shape[0],
                dtype=participation.dtype,
                device=participation.device,
            )
        selected = participation[:, active]
        if task_scales is not None:
            scales = torch.as_tensor(
                task_scales, dtype=participation.dtype, device=participation.device
            )
            selected = selected * scales[active][None, :]
        if combine == "sum":
            out = selected.sum(dim=1)
        elif combine == "max":
            out = selected.max(dim=1).values
        else:
            raise ValueError("combine must be 'sum' or 'max'.")
        return amplitude * out

    participation = np.asarray(participation)
    if len(active) == 0:
        return np.zeros(participation.shape[0], dtype=participation.dtype)
    selected = participation[:, active]
    if task_scales is not None:
        selected = selected * np.asarray(task_scales)[active][None, :]
    if combine == "sum":
        out = selected.sum(axis=1)
    elif combine == "max":
        out = selected.max(axis=1)
    else:
        raise ValueError("combine must be 'sum' or 'max'.")
    return amplitude * out


def tonic_input_bank(
    participation,
    conditions: Sequence[int | Iterable[int] | None],
    *,
    amplitude: float = 1.0,
    task_scales=None,
    combine: str = "sum",
):
    """Build a list of tonic input vectors for an ordered condition list."""
    return [
        tonic_task_input(
            participation,
            condition,
            amplitude=amplitude,
            task_scales=task_scales,
            combine=combine,
        )
        for condition in conditions
    ]

def task_connectivity_core(sigma_mn_all):
    """
    Construct the fixed block-diagonal task dynamics matrix A.
    """
    sigma_mn_all = np.asarray(sigma_mn_all)
    R, R2, N_tasks = sigma_mn_all.shape

    if R != R2:
        raise ValueError("sigma_mn_all must have shape (R, R, N_tasks).")

    return block_diag(*[
        sigma_mn_all[:, :, i_task]
        for i_task in range(N_tasks)
    ])


def connectivity_from_D(
    m,
    A,
    D,
    *,
    R,
    N=None,
    device=None,
    dtype=torch.float32,
):
    """
    Rebuild J for a new vector of task strengths D while reusing A.
    """
    m = np.asarray(m)
    D = np.asarray(D)

    if N is None:
        N = m.shape[0]

    if m.shape[1] != len(D) * R:
        raise ValueError(
            "m.shape[1] must equal len(D) * R."
        )

    J = (
        m
        @ np.diag(np.repeat(D, R))
        @ A
        @ m.T
    ) / N

    if device is None:
        return J

    return torch.as_tensor(
        J,
        dtype=dtype,
        device=device,
    )