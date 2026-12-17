"""Nonlinearities matching the rest of mft-theory (erf saturating activation)."""

import torch


def phi_torch(x):
    """Saturating nonlinearity: erf((sqrt(pi)/2)*x)."""
    return torch.erf((torch.sqrt(torch.tensor(torch.pi, device=x.device, dtype=x.dtype)) / 2) * x)


def phi_prime_torch(x):
    """Derivative of erf((sqrt(pi)/2)*x) = exp(-(pi/4)*x^2)."""
    return torch.exp(-(torch.pi / 4) * x**2)
