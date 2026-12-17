"""
Same training recipe as train.py, but with:
  - 2D curve rasters (paper / GP tasks) flattened to n_bins * n_cols inputs
  - motor low-pass on the readout (tau_out); supervised signal is still curve f_target
  - W_fb driven by delayed filtered f (matching rnn_util when tau_out is set)
  - optional pacman column (cleared in task builder, painted each step from f)

Run from repo root (no ``.py`` suffix):  python -m training.train_grid

To plot (after setting ``CHECKPOINT_SAVE_PATH`` below once):  python -m training.plot_train_grid
"""

from pathlib import Path

import numpy as np
import torch

from training.tasks import make_task_batch, make_train_test_task_batches
from training.rnn_util import run_network_batched, sgld_step_batched_clipped

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32

# Match train.py sequencing / jitter / horizons
H = 30  # scalar train.py input width → use as temporal columns in the raster
delay = 0
total_time = 190

# Vertical bins for scalar → row one-hot (independent knob; richer than scalar H)
n_bins = 10
n_cols = H
PACMAN_COLUMN = n_cols - 1  # newest time column (cleared in task tensor for agent to fill)

n_inputs = n_bins * n_cols

batches = make_train_test_task_batches(
    total_time=total_time,
    train_mode="paper",
    test_mode="gp",
    train_n_cond=10,
    test_n_cond=40,
    T_total=100,
    t_end=3.0,
    runway=30,
    end_padding=35,
    H=H,  # ignored for grid inputs; keeps kwargs aligned with train.py
    delay=delay,
    train_start_jitter=4,
    test_start_jitter=4,
    gp_length_scale_range=(0.35, 1.0),
    gp_amplitude_range=(0.2, 0.35),
    train_seed=0,
    test_seed=1,
    device=device,
    dtype=dtype,
    input_mode="grid",
    n_bins=n_bins,
    n_cols=n_cols,
    sensory_delay=0,
    grid_pacman_column=PACMAN_COLUMN,
)

# Training set: paper curves (2D)
inputs_train = batches["train"]["inputs"]
targets_train = batches["train"]["targets"]
loss_mask_train = batches["train"]["loss_mask"]
train_meta = batches["train"]["metadata"]

# Generalization test set: GP curves
inputs_test_gp = batches["test"]["inputs"]
targets_test_gp = batches["test"]["targets"]
loss_mask_test_gp = batches["test"]["loss_mask"]

# Optional extra evaluation: paper curves, different seed
inputs_test_paper, targets_test_paper, loss_mask_test_paper, _ = make_task_batch(
    mode="paper",
    n_cond=10,
    T_total=100,
    t_end=3.0,
    total_time=total_time,
    runway=30,
    end_padding=35,
    H=H,
    delay=delay,
    start_jitter=4,
    seed=2,
    device=device,
    dtype=dtype,
    input_mode="grid",
    n_bins=n_bins,
    n_cols=n_cols,
    sensory_delay=0,
    grid_pacman_column=PACMAN_COLUMN,
)


def masked_mse_per_model(yhat, targets, loss_mask):
    """yhat (B,n_cond,T,1); targets (n_cond,T,1); mask (n_cond,T,1)."""
    err2 = (yhat - targets.unsqueeze(0)) ** 2
    w = loss_mask.unsqueeze(0)
    return (err2 * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1e-8)


# Curve / pacman vertical binning (must match tasks grid + overlay)
vmin, vmax = train_meta["grid_value_bounds"]
pacman_feedback = {
    "n_bins": train_meta["n_bins"],
    "n_cols": train_meta["n_cols"],
    "col": int(PACMAN_COLUMN),
    "value_bounds": (float(vmin), float(vmax)),
}

# Same RNN hyperparameters as train.py (except n_inputs for the grid)
B = 4
N = 500
n_outputs = 1

g = torch.full((B,), 1.2, device=device)
gamma = torch.full((B,), 1.0, device=device)
lambda_fb = 1.0
dt = 0.5
beta = 1e3
step_size = 2e-2
clip_norm = 1e32
ic_val = 0.4
ic_f = 0.4  # initial filtered motor state (broadcast to all batches / conditions)

# Motor low-pass time constant (shared dt with recurrent integration)
tau_out = 5.0
f_sensory_delay = 0

torch.manual_seed(1)
J = torch.randn(B, N, N, device=device).requires_grad_()
U = torch.randn(B, N, n_inputs, device=device).requires_grad_()
V = torch.randn(B, N, n_outputs, device=device).requires_grad_()
W_fb = torch.randn(B, N, n_outputs, device=device).requires_grad_()

noise_kernel = {"type": "ou", "tau": 5, "sigma": 1}
n_steps = 30000
loss_hist = []

for step in range(n_steps):
    mse, energy, phi, yhat, clipped, grad_norm = sgld_step_batched_clipped(
        J, U, V, g, gamma, dt,
        inputs_train,
        targets_train,
        beta=beta,
        nonlinearity="relu",
        b=1,
        lambda_fb=lambda_fb,
        noise_kernel=noise_kernel,
        step_size=step_size,
        clip_norm=clip_norm,
        ic_val=ic_val,
        W_fb=W_fb,
        tau_out=tau_out,
        ic_f=ic_f,
        pacman_feedback=pacman_feedback,
        f_sensory_delay=f_sensory_delay,
    )
    loss_hist.append(mse.detach().cpu().numpy())

    if step % 100 == 0:
        with torch.no_grad():
            mse_train_masked = masked_mse_per_model(yhat, targets_train, loss_mask_train)
        print(
            step,
            "best train masked mse:",
            mse_train_masked.min().item(),
            "mean train masked mse:",
            mse_train_masked.mean().item(),
        )

loss_hist = np.array(loss_hist)


def eval_run(inp):
    return run_network_batched(
        J, U, V, g, gamma, dt, inp,
        nonlinearity="relu",
        b=1,
        lambda_fb=lambda_fb,
        noise_kernel=noise_kernel,
        ic_val=ic_val,
        W_fb=W_fb,
        tau_out=tau_out,
        ic_f=ic_f,
        pacman_feedback=pacman_feedback,
        f_sensory_delay=f_sensory_delay,
    )


with torch.no_grad():
    _, _, yhat_train_paper = eval_run(inputs_train)
    _, _, yhat_test_paper = eval_run(inputs_test_paper)
    _, _, yhat_test_gp = eval_run(inputs_test_gp)

train_mse = masked_mse_per_model(yhat_train_paper, targets_train, loss_mask_train)
paper_test_mse = masked_mse_per_model(yhat_test_paper, targets_test_paper, loss_mask_test_paper)
gp_test_mse = masked_mse_per_model(yhat_test_gp, targets_test_gp, loss_mask_test_gp)

best = torch.argmin(train_mse).item()
print(
    f"Best model idx={best} | "
    f"train_paper={train_mse[best].item():.6f} | "
    f"test_paper={paper_test_mse[best].item():.6f} | "
    f"test_gp={gp_test_mse[best].item():.6f}"
)

pred_train_paper_best = yhat_train_paper[best, :, :, 0].detach().cpu().numpy()
pred_test_paper_best = yhat_test_paper[best, :, :, 0].detach().cpu().numpy()
pred_test_gp_best = yhat_test_gp[best, :, :, 0].detach().cpu().numpy()

pred_all_concat = np.concatenate(
    [pred_train_paper_best, pred_test_paper_best, pred_test_gp_best],
    axis=0,
)
targ_all_concat = np.concatenate(
    [
        targets_train[:, :, 0].detach().cpu().numpy(),
        targets_test_paper[:, :, 0].detach().cpu().numpy(),
        targets_test_gp[:, :, 0].detach().cpu().numpy(),
    ],
    axis=0,
)

n_train = pred_train_paper_best.shape[0]
n_test_paper = pred_test_paper_best.shape[0]
split_indices = {
    "train_paper": slice(0, n_train),
    "test_paper": slice(n_train, n_train + n_test_paper),
    "test_gp": slice(n_train + n_test_paper, pred_all_concat.shape[0]),
}

# Set to a path (e.g. "runs/train_grid_checkpoint.npz") and rerun training to
# export best-model weights + train tensors for ``python -m training.plot_train_grid``.
CHECKPOINT_SAVE_PATH = None

if CHECKPOINT_SAVE_PATH:
    out = Path(CHECKPOINT_SAVE_PATH).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    bi = int(best)
    np.savez_compressed(
        out,
        J=J[bi].detach().cpu().numpy(),
        U=U[bi].detach().cpu().numpy(),
        V=V[bi].detach().cpu().numpy(),
        W_fb=W_fb[bi].detach().cpu().numpy(),
        best_idx=np.array(bi, dtype=np.int64),
        g=np.float64(g[bi].item()),
        gamma=np.float64(gamma[bi].item()),
        lambda_fb=np.float32(lambda_fb),
        dt=np.float32(dt),
        ic_val=np.float32(ic_val),
        ic_f=np.float32(ic_f),
        tau_out=np.float32(tau_out),
        f_sensory_delay=np.int64(f_sensory_delay),
        N=np.int64(N),
        n_bins=np.int64(n_bins),
        n_cols=np.int64(n_cols),
        pacman_col=np.int64(PACMAN_COLUMN),
        vmin=np.float32(vmin),
        vmax=np.float32(vmax),
        n_outputs=np.int64(n_outputs),
        relu_b=np.float32(1),
        inputs_train=inputs_train.detach().cpu().numpy(),
        targets_train=targets_train.detach().cpu().numpy(),
        loss_mask_train=loss_mask_train.detach().cpu().numpy(),
    )
    print(f"Wrote plotting checkpoint → {out.resolve()}")

# Example trajectory-only save (no weights):
# np.savez(
#     "trajectories_grid_concat.npz",
#     pred=pred_all_concat,
#     targ=targ_all_concat,
#     ...
# )
