#!/usr/bin/env python
"""
Example: fit low-rank connectivity to a 2D Hopf limit-cycle flow in kappa space,
simulate with sample_activity, and plot target vs empirical flow / trajectories.

Run from repo root:
  python -m flow_field_fitting.run_limit_cycle_example
or:
  python flow_field_fitting/run_limit_cycle_example.py
"""

import argparse
import os
import sys

import numpy as np
import torch

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

# Allow running as script from repo root or package path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from flow_field_fitting.blocks import LatentRegion
from flow_field_fitting.flow_fields import hopf_limit_cycle_field, make_flow_field, sample_latent_points
from flow_field_fitting.fit_connectivity import sample_W_nef
from flow_field_fitting.simulate import estimate_latent_trajectory, simulate


def parse_args():
    p = argparse.ArgumentParser(description="Limit-cycle NEF connectivity demo")
    p.add_argument("--N", type=int, default=500)
    p.add_argument("--n-points", type=int, default=6000)
    p.add_argument("--lam", type=float, default=1e-3)
    p.add_argument("--T-sim", type=float, default=300.0)
    p.add_argument("--omega", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.15)
    p.add_argument("--spectral-scale", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-show", action="store_true", help="Save figures instead of plt.show()")
    p.add_argument("--out-dir", type=str, default=None)
    return p.parse_args()


def _empirical_flow_bins(Z, x_range, y_range, n_bins=24):
    """Lightweight bin-average flow estimate (no matplotlib dependency)."""
    velocity_sum = np.zeros((n_bins, n_bins, 2))
    counts = np.zeros((n_bins, n_bins))
    x_edges = np.linspace(x_range[0], x_range[1], n_bins + 1)
    y_edges = np.linspace(y_range[0], y_range[1], n_bins + 1)
    if Z.shape[0] < 2:
        return velocity_sum, counts, x_edges, y_edges
    velocities = np.diff(Z, axis=0)
    positions = 0.5 * (Z[:-1] + Z[1:])
    for pos, vel in zip(positions, velocities):
        x, y = pos
        if (x < x_range[0]) or (x > x_range[1]) or (y < y_range[0]) or (y > y_range[1]):
            continue
        x_bin = int(np.floor((x - x_range[0]) / (x_range[1] - x_range[0]) * n_bins))
        y_bin = int(np.floor((y - y_range[0]) / (y_range[1] - y_range[0]) * n_bins))
        x_bin = min(x_bin, n_bins - 1)
        y_bin = min(y_bin, n_bins - 1)
        velocity_sum[x_bin, y_bin] += vel
        counts[x_bin, y_bin] += 1
    mask = counts > 0
    avg_flow = np.zeros_like(velocity_sum)
    avg_flow[mask] = velocity_sum[mask] / counts[mask, None]
    return avg_flow, counts, x_edges, y_edges


def plot_target_flow(region, omega, alpha, beta, n_grid=25):
    Z = sample_latent_points(region, n_grid * n_grid, method="grid", device="cpu")
    F = hopf_limit_cycle_field(Z, omega=omega, alpha=alpha, beta=beta).numpy()
    x = Z[:, 0].numpy().reshape(n_grid, n_grid)
    y = Z[:, 1].numpy().reshape(n_grid, n_grid)
    u = F[:, 0].reshape(n_grid, n_grid)
    v = F[:, 1].reshape(n_grid, n_grid)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.streamplot(x[0, :], y[:, 0], u, v, color="#555555", density=1.2)
    ax.set_xlabel(r"$\kappa_1$")
    ax.set_ylabel(r"$\kappa_2$")
    ax.set_title("Target flow (Hopf limit cycle)")
    ax.set_aspect("equal")
    lim = max(abs(region.low[0]), abs(region.high[0]))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    return fig


def main():
    args = parse_args()
    if not _HAS_MPL and not args.out_dir:
        print("matplotlib not installed; use --out-dir to skip plots or install matplotlib.")
        args.out_dir = os.path.join(_REPO_ROOT, "flow_field_fitting", "_example_output")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    region = LatentRegion(low=(-3.0, -3.0), high=(3.0, 3.0))
    flow = make_flow_field(
        "hopf",
        omega=args.omega,
        alpha=args.alpha,
        beta=args.beta,
    )

    print("Fitting connectivity (orthogonal m, bias-aware regression)...")
    conn = sample_W_nef(
        N=args.N,
        R=2,
        flow=flow,
        region=region,
        n_points=args.n_points,
        lam=args.lam,
        orthogonal_m=True,
        bias_scale=0.4,
        spectral_scale=args.spectral_scale,
        seed=args.seed,
        device=device,
    )
    conn.W = conn.W.to(device)
    conn.b = conn.b.to(device)
    conn.M = conn.M.to(device)
    conn.N_dec = conn.N_dec.to(device)

    M_q = conn.M[:, :2]
    print(f"  W shape {tuple(conn.W.shape)}, ||W||_F = {conn.W.norm().item():.3f}")
    print(f"  b std = {conn.b.std().item():.3f}")

    print("Simulating network...")
    x, r = simulate(
        conn,
        T_sim=args.T_sim,
        dt=0.05,
        dt_save=0.1,
        T_save_delay=20.0,
        runga_kutta=True,
    )
    Z = estimate_latent_trajectory(r, M_q)
    if Z.ndim == 3:
        Z = Z[:, 0, :]

    x_range = (region.low[0], region.high[0])
    y_range = (region.low[1], region.high[1])
    avg_flow, counts, x_edges, y_edges = _empirical_flow_bins(Z, x_range, y_range, n_bins=24)

    if not _HAS_MPL:
        print("Done (no plots). Trajectory Z std:", float(Z.std()))
        return

    fig_target = plot_target_flow(region, args.omega, args.alpha, args.beta)
    fig_emp, ax_emp = plt.subplots(figsize=(5, 5))
    speed = np.log10(np.sqrt(avg_flow[:, :, 0] ** 2 + avg_flow[:, :, 1] ** 2) + 1e-3)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    ax_emp.streamplot(
        x_centers, y_centers, avg_flow[:, :, 0].T, avg_flow[:, :, 1].T,
        color=speed.T, cmap="Greys", density=1.2,
    )
    ax_emp.plot(Z[:, 0], Z[:, 1], color="#69469C", lw=0.8, alpha=0.9)
    ax_emp.set_xlim(x_range)
    ax_emp.set_ylim(y_range)
    ax_emp.set_xlabel(r"$\kappa_1$")
    ax_emp.set_ylabel(r"$\kappa_2$")
    ax_emp.set_title("Empirical flow in m-defined $\\kappa$ space")
    ax_emp.set_aspect("equal")

    fig_traj, ax = plt.subplots(figsize=(5, 5))
    ax.plot(Z[:, 0], Z[:, 1], color="#69469C", lw=0.8, alpha=0.9)
    ax.set_xlabel(r"$\kappa_1 = m^T r$")
    ax.set_ylabel(r"$\kappa_2$")
    ax.set_title("Single simulation trajectory (m-defined latents)")
    ax.set_aspect("equal")
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)

    out_dir = args.out_dir or os.path.join(_REPO_ROOT, "flow_field_fitting", "_example_output")
    if args.no_show or args.out_dir:
        os.makedirs(out_dir, exist_ok=True)
        fig_target.savefig(os.path.join(out_dir, "target_flow.png"), dpi=150, bbox_inches="tight")
        fig_emp.savefig(os.path.join(out_dir, "empirical_flow.png"), dpi=150, bbox_inches="tight")
        fig_traj.savefig(os.path.join(out_dir, "trajectory.png"), dpi=150, bbox_inches="tight")
        print(f"Saved figures to {out_dir}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
