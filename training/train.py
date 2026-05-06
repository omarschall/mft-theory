import numpy as np
import torch

from training.tasks import make_task_batch, make_train_test_task_batches
from training.rnn_util import run_network_batched, sgld_step_batched_clipped

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float32

# ------------------ task setup (paper train -> gp test) ------------------
H = 30
delay = 0
total_time = 190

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
    H=H,
    delay=delay,
    train_start_jitter=4,
    test_start_jitter=4,
    gp_length_scale_range=(0.35, 1.0),
    gp_amplitude_range=(0.2, 0.35),
    train_seed=0,
    test_seed=1,
    device=device,
    dtype=dtype,
)

# Training set: paper curves
inputs_train = batches["train"]["inputs"]
targets_train = batches["train"]["targets"]
loss_mask_train = batches["train"]["loss_mask"]

# Generalization test set: GP curves
inputs_test_gp = batches["test"]["inputs"]
targets_test_gp = batches["test"]["targets"]
loss_mask_test_gp = batches["test"]["loss_mask"]

# Optional extra evaluation set: paper curves (fresh sample, different seed)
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
)


def masked_mse_per_model(yhat, targets, loss_mask):
    """
    yhat:    (B, n_cond, T, 1)
    targets: (n_cond, T, 1)
    mask:    (n_cond, T, 1)
    """
    err2 = (yhat - targets.unsqueeze(0)) ** 2
    w = loss_mask.unsqueeze(0)
    return (err2 * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1e-8)


# ------------------ RNN hyperparameters ------------------
B = 4
N = 500
n_inputs = H
n_outputs = 1

g = torch.full((B,), 1.2, device=device)
gamma = torch.full((B,), 1.0, device=device)  # replace if you use a params dict
lambda_fb = 1.0                                # replace if you use a params dict
dt = 0.5
beta = 1e3
step_size = 2e-2
clip_norm = 1e32
ic_val = 0.4

torch.manual_seed(1)
J = torch.randn(B, N, N, device=device).requires_grad_()
U = torch.randn(B, N, n_inputs, device=device).requires_grad_()
V = torch.randn(B, N, n_outputs, device=device).requires_grad_()
W_fb = torch.randn(B, N, n_outputs, device=device).requires_grad_()  # set None to disable feedback

noise_kernel = {"type": "ou", "tau": 5, "sigma": 1}
n_steps = 30000
loss_hist = []

# ------------------ train on paper ------------------
for step in range(n_steps):
    mse, energy, phi, yhat, clipped, grad_norm = sgld_step_batched_clipped(
        J, U, V, g, gamma, dt,
        inputs_train, targets_train,
        beta=beta,
        nonlinearity="relu",
        b=1,
        lambda_fb=lambda_fb,
        noise_kernel=noise_kernel,
        step_size=step_size,
        clip_norm=clip_norm,
        ic_val=ic_val,
        W_fb=W_fb,
    )
    loss_hist.append(mse.detach().cpu().numpy())

    if step % 100 == 0:
        with torch.no_grad():
            mse_train_masked = masked_mse_per_model(yhat, targets_train, loss_mask_train)
        print(
            step,
            "best train masked mse:", mse_train_masked.min().item(),
            "mean train masked mse:", mse_train_masked.mean().item(),
        )

loss_hist = np.array(loss_hist)

# ------------------ evaluate all models on paper + GP ------------------
with torch.no_grad():
    _, _, yhat_train_paper = run_network_batched(
        J, U, V, g, gamma, dt,
        inputs_train,
        nonlinearity="relu",
        b=1,
        lambda_fb=lambda_fb,
        noise_kernel=noise_kernel,
        ic_val=ic_val,
        W_fb=W_fb,
    )
    _, _, yhat_test_paper = run_network_batched(
        J, U, V, g, gamma, dt,
        inputs_test_paper,
        nonlinearity="relu",
        b=1,
        lambda_fb=lambda_fb,
        noise_kernel=noise_kernel,
        ic_val=ic_val,
        W_fb=W_fb,
    )
    _, _, yhat_test_gp = run_network_batched(
        J, U, V, g, gamma, dt,
        inputs_test_gp,
        nonlinearity="relu",
        b=1,
        lambda_fb=lambda_fb,
        noise_kernel=noise_kernel,
        ic_val=ic_val,
        W_fb=W_fb,
    )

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

# Handy notebook outputs
pred_train_paper_best = yhat_train_paper[best, :, :, 0].detach().cpu().numpy()
pred_test_paper_best = yhat_test_paper[best, :, :, 0].detach().cpu().numpy()
pred_test_gp_best = yhat_test_gp[best, :, :, 0].detach().cpu().numpy()

# Concatenate trajectories across train/test splits for easy saving.
# Shapes:
# - pred_all_concat: (n_train + n_test_paper + n_test_gp, T)
# - targ_all_concat: (n_train + n_test_paper + n_test_gp, T)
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

# Helpful indices to recover each split after loading.
n_train = pred_train_paper_best.shape[0]
n_test_paper = pred_test_paper_best.shape[0]
split_indices = {
    "train_paper": slice(0, n_train),
    "test_paper": slice(n_train, n_train + n_test_paper),
    "test_gp": slice(n_train + n_test_paper, pred_all_concat.shape[0]),
}

# Example save:
# np.savez(
#     "trajectories_concat.npz",
#     pred=pred_all_concat,
#     targ=targ_all_concat,
#     best_model=np.array(best, dtype=np.int64),
#     n_train=np.array(n_train, dtype=np.int64),
#     n_test_paper=np.array(n_test_paper, dtype=np.int64),
# )