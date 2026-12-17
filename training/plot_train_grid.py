"""
Visualize outputs from ``train_grid.py`` using a compressed checkpoint (.npz).

Set ``CHECKPOINT_SAVE_PATH`` in ``train_grid.py``, train once, then run:

    python -m training.plot_train_grid --checkpoint runs/train_grid_checkpoint.npz

Plots (single condition): ``f_target``, filtered ``f`` (network output ``y``),
instantaneous readout ``u`` from ``phi @ V``, squared error heat over time,
the static task input raster (flattened; pacman column is overwritten only
inside ``run_network_batched``), plus a few snapshots of ``(n_bins × n_cols)``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch

from training.rnn_util import run_network_batched


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--checkpoint",
        type=str,
        default="runs/train_grid_checkpoint.npz",
        help="Written by train_grid.CHECKPOINT_SAVE_PATH",
    )
    ap.add_argument(
        "--cond",
        type=int,
        default=0,
        help="Condition index inside the saved train tensors",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="",
        help="If set, save figure to this path (e.g. .png/.pdf)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = ap.parse_args(argv)

    path = Path(args.checkpoint).expanduser()
    if not path.is_file():
        raise SystemExit(
            f"Checkpoint not found: {path}\n"
            "In train_grid.py set CHECKPOINT_SAVE_PATH to this path (or similar) "
            "and rerun training to export weights + tensors."
        )

    cp = np.load(path, allow_pickle=False)
    dtype = torch.float32
    device = args.device

    def sc(k: str):
        return float(np.asarray(cp[k]).squeeze())

    N = int(np.asarray(cp["N"]).squeeze())
    n_bins = int(np.asarray(cp["n_bins"]).squeeze())
    n_cols = int(np.asarray(cp["n_cols"]).squeeze())
    vmin, vmax = sc("vmin"), sc("vmax")
    pac_col = int(np.asarray(cp["pacman_col"]).squeeze())
    dt = sc("dt")
    tau_out = sc("tau_out")
    lam_fb = sc("lambda_fb")
    fdelay = int(np.asarray(cp["f_sensory_delay"]).squeeze())
    relu_b = (
        float(np.asarray(cp["relu_b"]).squeeze())
        if "relu_b" in cp.files
        else 1.0
    )

    inputs = torch.as_tensor(cp["inputs_train"], device=device, dtype=dtype)
    targets = torch.as_tensor(cp["targets_train"], device=device, dtype=dtype)
    mask_tv = torch.as_tensor(cp["loss_mask_train"], device=device, dtype=dtype)

    n_cond, T, n_flat = inputs.shape
    assert n_flat == n_bins * n_cols

    if not (0 <= args.cond < n_cond):
        raise SystemExit(f"--cond must be in [0, {n_cond - 1}]")

    J = torch.as_tensor(cp["J"], dtype=dtype, device=device).unsqueeze(0)
    U = torch.as_tensor(cp["U"], dtype=dtype, device=device).unsqueeze(0)
    V = torch.as_tensor(cp["V"], dtype=dtype, device=device).unsqueeze(0)
    W_fb = torch.as_tensor(cp["W_fb"], dtype=dtype, device=device).unsqueeze(0)
    g = torch.tensor([sc("g")], dtype=dtype, device=device)
    gamma = torch.tensor([sc("gamma")], dtype=dtype, device=device)

    inp_1 = inputs[args.cond : args.cond + 1]
    targ_1 = targets[args.cond : args.cond + 1]
    mask_1 = mask_tv[args.cond : args.cond + 1]

    pacman_feedback = {
        "n_bins": n_bins,
        "n_cols": n_cols,
        "col": pac_col,
        "value_bounds": (vmin, vmax),
    }

    with torch.no_grad():
        _, phi, f_seq = run_network_batched(
            J,
            U,
            V,
            g,
            gamma,
            dt,
            inp_1,
            nonlinearity="relu",
            b=relu_b,
            lambda_fb=lam_fb,
            noise_kernel=None,
            ic_val=sc("ic_val"),
            W_fb=W_fb,
            tau_out=tau_out,
            ic_f=sc("ic_f"),
            pacman_feedback=pacman_feedback,
            f_sensory_delay=fdelay,
        )
        gamma_e = (gamma + 1e-8).view(1, 1, 1, 1)
        u_seq = torch.einsum("bctn,bno->bcto", phi, V) / (N * gamma_e)

    f_np = f_seq[0, 0, :, 0].cpu().numpy()
    u_np = u_seq[0, 0, :, 0].cpu().numpy()
    targ_np = targ_1[0, :, 0].cpu().numpy()
    mask_np = mask_1[0, :, 0].cpu().numpy()
    inp_np = inputs[args.cond].cpu().numpy()

    t_axis = np.arange(T, dtype=np.float64)
    err = (f_np - targ_np) ** 2

    fig = plt.figure(figsize=(11, 13), constrained_layout=True)
    gsm = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[1.4, 0.95, 2.8, 1.1])

    ax0 = fig.add_subplot(gsm[0])
    ax0.plot(t_axis, targ_np, color="C0", lw=2.2, label="f_target")
    ax0.plot(t_axis, f_np, color="C1", lw=1.6, label="f filtered (y)")
    ax0.plot(
        t_axis,
        u_np,
        color="C2",
        lw=1,
        alpha=0.85,
        label=r"$u$: instant. readout on $\phi$",
    )
    ax0.axhline(vmin, color="0.7", lw=0.5, linestyle=":")
    ax0.axhline(vmax, color="0.7", lw=0.5, linestyle=":")
    m_on = mask_np > 0.5
    if np.any(m_on):
        i0 = int(np.argmax(m_on))
        i1 = T - int(np.argmax(m_on[::-1])) - 1
        ax0.axvspan(float(t_axis[i0]), float(t_axis[i1]), color="k", alpha=0.08)
    ax0.set_ylabel("scalar")
    ax0.set_title(
        f"condition {args.cond} / train paper | dt={dt}, τ_out={tau_out}, pacman_col={pac_col}"
    )
    ax0.legend(loc="upper right", fontsize="small", frameon=False)
    ax0.set_xlim(0.0, float(T - 1))

    ax1 = fig.add_subplot(gsm[1], sharex=ax0)
    ax1.fill_between(t_axis, 0.0, err, color="C3", alpha=0.2)
    ax1.semilogy(t_axis, np.maximum(err, 1e-12), color="C3", lw=1)
    ax1.set_ylabel("(f − f_target)²")
    ax1.set_xlabel("time")

    ax2 = fig.add_subplot(gsm[2], sharex=ax0)
    im = ax2.imshow(
        inp_np.T,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(0.0, float(T - 1), -0.5, float(n_flat) - 0.5),
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.02, pad=0.02)
    cbar.set_label("cue (task static raster)")
    ax2.set_ylabel("flat pixel (row + n_bins·col)")
    ax2.set_title(
        "Static inputs from checkpoint (pacman column left blank here; redrawn online from f)"
    )

    snap_m = np.flatnonzero(m_on)
    if snap_m.size > 2:
        pick = snap_m[np.linspace(0, snap_m.size - 1, 3).astype(int)]
    else:
        pick = np.unique(
            np.clip(np.array([T // 4, T // 2, (3 * T) // 4]), 0, T - 1)
        )[:3]
    gss = gridspec.GridSpecFromSubplotSpec(1, len(pick), subplot_spec=gsm[3])

    for k, tt in enumerate(pick):
        axs = fig.add_subplot(gss[0, k])
        frame = inp_np[int(tt)].reshape(n_bins, n_cols)
        axs.imshow(frame, origin="lower", aspect="equal", vmin=0, vmax=1, cmap="Blues")
        axs.axvline(
            pac_col - 0.5,
            color="tab:orange",
            lw=2,
            alpha=0.9,
            label="pac column" if k == 0 else None,
        )
        axs.set_title(f"t = {int(tt)}")
        axs.set_xlabel("col")
        if k == 0:
            axs.set_ylabel("value bin")

    fig.suptitle(
        (
            f"Noise-free re-run for plotting | λ_fb={lam_fb}, "
            f"f-sensory delay={fdelay}"
        ),
        fontsize=11,
    )

    if args.out:
        outp = Path(args.out).expanduser()
        outp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outp, dpi=150)
        print(f"Saved figure → {outp.resolve()}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
