"""Target flow fields and latent-space sampling regions."""

from typing import Callable, Literal, Optional, Tuple, Union

import torch

from .blocks import LatentRegion


def hopf_limit_cycle_field(
    Z: torch.Tensor,
    omega: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Supercritical Hopf normal form in 2D (limit cycle at radius sqrt(alpha/beta)).

    For kappa = (x, y):
      dx/dt = alpha*x - omega*y - beta*(x^2 + y^2)*x
      dy/dt = omega*x + alpha*y - beta*(x^2 + y^2)*y

    Z : (P, 2) or (..., 2)
    """
    x = Z[..., 0]
    y = Z[..., 1]
    r2 = x**2 + y**2
    dx = alpha * x - omega * y - beta * r2 * x
    dy = omega * x + alpha * y - beta * r2 * y
    return torch.stack([dx, dy], dim=-1)


def rotation_field(Z: torch.Tensor, omega: float = 1.0) -> torch.Tensor:
    """Pure rotation: (dx, dy) = (-omega*y, omega*x)."""
    x = Z[..., 0]
    y = Z[..., 1]
    return torch.stack([-omega * y, omega * x], dim=-1)


def make_flow_field(
    kind: Literal["hopf", "rotation", "callable"],
    **kwargs,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Factory for flow field callables F(Z) -> (P, R) or (..., R)."""
    if kind == "hopf":
        omega = kwargs.get("omega", 1.0)
        alpha = kwargs.get("alpha", 1.0)
        beta = kwargs.get("beta", 1.0)

        def F(Z):
            return hopf_limit_cycle_field(Z, omega=omega, alpha=alpha, beta=beta)

        return F
    if kind == "rotation":
        omega = kwargs.get("omega", 1.0)

        def F(Z):
            return rotation_field(Z, omega=omega)

        return F
    if kind == "callable":
        fn = kwargs.get("fn")
        if fn is None:
            raise ValueError("kind='callable' requires fn=...")
        return fn
    raise ValueError(f"Unknown flow field kind: {kind}")


def sample_latent_points(
    region: Union[LatentRegion, Tuple[Tuple[float, ...], Tuple[float, ...]]],
    n_points: int,
    method: Literal["random", "grid"] = "random",
    seed: Optional[int] = None,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """
    Sample points in latent space for regression.

    Returns (P, R) with R = len(region.low).
    """
    if isinstance(region, LatentRegion):
        low = region.low
        high = region.high
    else:
        low, high = region

    R = len(low)
    device = torch.device(device) if device is not None else torch.device("cpu")
    low_t = torch.tensor(low, device=device, dtype=dtype)
    high_t = torch.tensor(high, device=device, dtype=dtype)
    span = high_t - low_t

    if method == "random":
        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
        u = torch.rand(n_points, R, device=device, dtype=dtype, generator=gen)
        return low_t + u * span

    if method == "grid":
        if R != 2:
            raise ValueError("grid sampling only implemented for R=2")
        n_side = int(n_points**0.5)
        xs = torch.linspace(low[0], high[0], n_side, device=device, dtype=dtype)
        ys = torch.linspace(low[1], high[1], n_side, device=device, dtype=dtype)
        gx, gy = torch.meshgrid(xs, ys, indexing="xy")
        Z = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
        return Z[:n_points]

    raise ValueError(f"Unknown sampling method: {method}")
