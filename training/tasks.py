import numpy as np
import torch

try:
    from .tasks_grid import make_grid_io_from_sequences
except ImportError:
    from tasks_grid import make_grid_io_from_sequences

# --- target curves ---
def sig(t, k=80, c=0.5):
    z = np.clip(k * (t - c), -60.0, 60.0)
    return 1 / (1 + np.exp(-z))

def wide_box(t, a, b, k=80):
    return sig(t, k, a) * (1 - sig(t, k, b))

def curve1(t):
    env = wide_box(t, 0.7, 2.3)
    x = (t-0.7)/1.6
    return 0.15 + env*(0.75*np.sin(np.pi*x)**2)

def curve2(t):
    env = wide_box(t, 0.7, 2.3)
    x = (t-0.7)/1.6
    return 0.18 + env*(0.45*np.sin(2*np.pi*x)**2)

def curve3(t):
    env = wide_box(t, 0.7, 2.3)
    x = (t-0.7)/1.6
    amp = 0.15 + 0.45*sig(x, k=10, c=0.3)
    return 0.15 + env*(amp*np.sin(4*np.pi*x)**2)

def curve4(t):  # low -> high, stays high
    return 0.15 + 0.75*sig(t, k=5, c=1.5)

def curve5(t):  # high baseline, 4-cycle downward oscillatory packet
    env = wide_box(t, 0.85, 2.15, k=80)
    x = (t-0.85)/1.3
    return 0.85 - env*(0.32 + 0.23*np.sin(2*np.pi*4*x))

def curve6(t):  # high -> low, stays low
    return 0.9 - 0.75*sig(t, k=5, c=1.5)

def curve7(t):  # fast low -> high
    return 0.15 + 0.75*sig(t, k=50, c=1.1)

def curve8(t):  # high hold
    return 0.9 + 0*t

def curve9(t):  # fast high -> low
    return 0.9 - 0.75*sig(t, k=50, c=1.9)

def curve10(t): # chirp, 4 cycles, low baseline
    env = wide_box(t, 0.85, 2.25, k=80)
    x = np.clip((t-0.85)/1.4, 0, 1)
    phase = 2*np.pi*(2*x + 2*x**2)
    return 0.15 + env*(0.45 + 0.25*np.sin(phase))

def get_paper_curves():
    """Returns the 10 hand-designed curves from the paper."""
    return [curve1, curve2, curve3, curve4, curve5, curve6, curve7, curve8, curve9, curve10]


def _rescale_to_range(x, low=0.1, high=0.9):
    x_min = x.min()
    x_max = x.max()
    if np.isclose(x_max, x_min):
        return np.full_like(x, 0.5 * (low + high))
    x_norm = (x - x_min) / (x_max - x_min)
    return low + (high - low) * x_norm


def sample_gp_curves(
    tt,
    n_curves,
    length_scale_range=(0.35, 1.0),
    amplitude_range=(0.2, 0.35),
    baseline=0.5,
    value_range=(0.1, 0.9),
    seed=None,
):
    """
    Samples slow, coherent trajectories from RBF Gaussian processes.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(tt, dtype=np.float64)
    T = t.size
    curves = np.zeros((n_curves, T), dtype=np.float32)
    eye = np.eye(T, dtype=np.float64)

    for i in range(n_curves):
        ell = rng.uniform(*length_scale_range)
        amp = rng.uniform(*amplitude_range)
        dt = t[:, None] - t[None, :]
        K = np.exp(-0.5 * (dt / ell) ** 2) + 1e-6 * eye
        L = np.linalg.cholesky(K)
        z = L @ rng.standard_normal(T)
        y = baseline + amp * z
        curves[i] = _rescale_to_range(y, low=value_range[0], high=value_range[1]).astype(np.float32)
    return curves


def build_condition_sequences(
    Y_base,
    runway=20,
    start_jitter=0,
    end_padding=0,
    total_time=None,
    seed=None,
):
    """
    Places each base pattern into a longer sequence with optional start-time jitter.
    """
    rng = np.random.default_rng(seed)
    Y_base = np.asarray(Y_base, dtype=np.float32)
    n_cond, T_base = Y_base.shape
    max_jitter = int(max(0, start_jitter))

    end_padding = int(max(0, end_padding))
    required_time = max(0, runway + max_jitter) + T_base + end_padding
    if total_time is None:
        T_long = required_time
    else:
        T_long = int(total_time)
        if T_long < required_time:
            raise ValueError(
                f"total_time={T_long} is too short; need at least {required_time} "
                f"for runway={runway}, start_jitter={start_jitter}, T_base={T_base}, "
                f"end_padding={end_padding}"
            )
    Y_long = np.zeros((n_cond, T_long), dtype=np.float32)
    loss_mask = np.zeros((n_cond, T_long, 1), dtype=np.float32)
    start_indices = np.zeros((n_cond,), dtype=np.int64)

    for i in range(n_cond):
        jitter = rng.integers(-max_jitter, max_jitter + 1) if max_jitter > 0 else 0
        start = max(0, runway + jitter)
        end = start + T_base

        start_val = Y_base[i, 0]
        end_val = Y_base[i, -1]

        Y_long[i, :] = end_val
        Y_long[i, :start] = start_val
        Y_long[i, start:end] = Y_base[i]
        loss_mask[i, start:end, 0] = 1.0
        start_indices[i] = start

    return Y_long, loss_mask, start_indices


def make_io_from_sequences(Y_long, H=30, delay=0):
    """
    Builds future-window inputs and delayed targets.
    Input at time n is [y(n), ..., y(n+H-1)].
    Target at time n is y(n+delay), with end padding.
    """
    if H <= 0:
        raise ValueError("H must be >= 1")
    if delay < 0:
        raise ValueError("delay must be >= 0")

    Y_long = np.asarray(Y_long, dtype=np.float32)
    n_cond, T_long = Y_long.shape
    pad = max(H, delay)
    Ypad = np.concatenate([Y_long, np.repeat(Y_long[:, -1:], pad, axis=1)], axis=1)

    inputs_np = np.stack([Ypad[:, n:n + H] for n in range(T_long)], axis=1).astype(np.float32)
    targets_np = Ypad[:, delay:delay + T_long, None].astype(np.float32)
    return inputs_np, targets_np


def make_task_batch(
    mode="paper",
    n_cond=None,
    T_total=100,
    t_end=3.0,
    total_time=None,
    runway=20,
    end_padding=0,
    H=30,
    delay=0,
    start_jitter=0,
    gp_length_scale_range=(0.35, 1.0),
    gp_amplitude_range=(0.2, 0.35),
    device=None,
    dtype=torch.float32,
    seed=None,
    input_mode="scalar",
    n_bins=None,
    n_cols=None,
    sensory_delay=0,
    grid_value_bounds=(0.0, 1.0),
    grid_pacman_column=None,
):
    """
    Main task generator returning tensors compatible with run_network_batched.
    If total_time is set, all generated sequences share that fixed length, independent
    of mode, jitter, H, and delay.

    input_mode
    ----------
    ``"scalar"`` (default)
        Same as before: input at time n is ``[y(n), ..., y(n+H-1)]`` (see
        make_io_from_sequences).
    ``"grid"``
        Input at time n is a flattened ``(n_bins, n_cols)`` one-hot raster of
        the curve (see training.tasks_grid.make_grid_io_from_sequences); targets
        remain scalar ``f_target`` from the same ``Y_long`` with the same
        ``delay``. Requires ``n_bins`` and ``n_cols``. ``H`` is ignored.
        Optionally ``grid_pacman_column`` reserves a cleared column for visual f.
    """
    tt = np.linspace(0.0, t_end, T_total, dtype=np.float32)
    mode = mode.lower()

    if mode == "paper":
        curve_fns = get_paper_curves()
        if n_cond is None:
            n_cond = len(curve_fns)
        Y_base = np.stack([curve_fns[i % len(curve_fns)](tt) for i in range(n_cond)], axis=0).astype(np.float32)
    elif mode == "gp":
        if n_cond is None:
            n_cond = 10
        Y_base = sample_gp_curves(
            tt,
            n_curves=n_cond,
            length_scale_range=gp_length_scale_range,
            amplitude_range=gp_amplitude_range,
            seed=seed,
        )
    elif mode == "mixed":
        if n_cond is None:
            n_cond = 10
        n_paper = min(len(get_paper_curves()), n_cond // 2)
        n_gp = n_cond - n_paper
        paper_curves = get_paper_curves()
        Y_paper = np.stack([paper_curves[i](tt) for i in range(n_paper)], axis=0).astype(np.float32)
        Y_gp = sample_gp_curves(
            tt,
            n_curves=n_gp,
            length_scale_range=gp_length_scale_range,
            amplitude_range=gp_amplitude_range,
            seed=seed,
        )
        Y_base = np.concatenate([Y_paper, Y_gp], axis=0)
    else:
        raise ValueError("mode must be one of {'paper', 'gp', 'mixed'}")

    Y_long, loss_mask_np, start_indices = build_condition_sequences(
        Y_base,
        runway=runway,
        start_jitter=start_jitter,
        end_padding=end_padding,
        total_time=total_time,
        seed=seed,
    )
    input_mode = input_mode.lower()
    if input_mode == "scalar":
        inputs_np, targets_np = make_io_from_sequences(Y_long, H=H, delay=delay)
    elif input_mode == "grid":
        if n_bins is None or n_cols is None:
            raise ValueError('input_mode="grid" requires n_bins and n_cols')
        inputs_np, targets_np = make_grid_io_from_sequences(
            Y_long,
            n_bins=n_bins,
            n_cols=n_cols,
            delay=delay,
            sensory_delay=sensory_delay,
            grid_value_bounds=grid_value_bounds,
            pacman_column=grid_pacman_column,
        )
    else:
        raise ValueError('input_mode must be "scalar" or "grid"')

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    inputs = torch.tensor(inputs_np, device=device, dtype=dtype)
    targets = torch.tensor(targets_np, device=device, dtype=dtype)
    loss_mask = torch.tensor(loss_mask_np, device=device, dtype=dtype)

    metadata = {
        "tt": tt,
        "Y_base": Y_base,
        "Y_long": Y_long,
        "start_indices": start_indices,
        "runway": runway,
        "end_padding": end_padding,
        "total_time": Y_long.shape[1],
        "H": H,
        "delay": delay,
        "mode": mode,
        "input_mode": input_mode,
    }
    if input_mode == "grid":
        metadata.update(
            n_bins=n_bins,
            n_cols=n_cols,
            n_inputs_flat=n_bins * n_cols,
            sensory_delay=int(sensory_delay),
            grid_value_bounds=tuple(grid_value_bounds),
            grid_flatten_order="row_bin_col",
            grid_pacman_column=grid_pacman_column,
        )
    return inputs, targets, loss_mask, metadata


def make_train_test_task_batches(
    total_time,
    train_mode="paper",
    test_mode="gp",
    train_n_cond=None,
    test_n_cond=None,
    T_total=100,
    t_end=3.0,
    runway=20,
    end_padding=20,
    H=30,
    delay=0,
    train_start_jitter=0,
    test_start_jitter=0,
    gp_length_scale_range=(0.35, 1.0),
    gp_amplitude_range=(0.2, 0.35),
    train_seed=0,
    test_seed=1,
    device=None,
    dtype=torch.float32,
    train_overrides=None,
    test_overrides=None,
    input_mode="scalar",
    n_bins=None,
    n_cols=None,
    sensory_delay=0,
    grid_value_bounds=(0.0, 1.0),
    grid_pacman_column=None,
):
    """
    Builds train and test task batches with a shared fixed total_time.
    Common use case: train_mode='paper', test_mode='gp'.
    """
    common = dict(
        T_total=T_total,
        t_end=t_end,
        total_time=total_time,
        runway=runway,
        end_padding=end_padding,
        H=H,
        delay=delay,
        gp_length_scale_range=gp_length_scale_range,
        gp_amplitude_range=gp_amplitude_range,
        device=device,
        dtype=dtype,
        input_mode=input_mode,
        n_bins=n_bins,
        n_cols=n_cols,
        sensory_delay=sensory_delay,
        grid_value_bounds=grid_value_bounds,
        grid_pacman_column=grid_pacman_column,
    )
    train_kwargs = dict(common)
    train_kwargs.update(
        mode=train_mode,
        n_cond=train_n_cond,
        start_jitter=train_start_jitter,
        seed=train_seed,
    )
    if train_overrides:
        train_kwargs.update(train_overrides)

    test_kwargs = dict(common)
    test_kwargs.update(
        mode=test_mode,
        n_cond=test_n_cond,
        start_jitter=test_start_jitter,
        seed=test_seed,
    )
    if test_overrides:
        test_kwargs.update(test_overrides)

    train_batch = make_task_batch(**train_kwargs)
    test_batch = make_task_batch(**test_kwargs)

    return {
        "train": {
            "inputs": train_batch[0],
            "targets": train_batch[1],
            "loss_mask": train_batch[2],
            "metadata": train_batch[3],
        },
        "test": {
            "inputs": test_batch[0],
            "targets": test_batch[1],
            "loss_mask": test_batch[2],
            "metadata": test_batch[3],
        },
    }


# Backward-compatible default tensors (close to original behavior)
inputs, targets, loss_mask, task_meta = make_task_batch(
    mode="paper",
    n_cond=10,
    T_total=100,
    t_end=3.0,
    total_time=120,
    runway=20,
    end_padding=0,
    H=30,
    delay=0,
    start_jitter=0,
)


if __name__ == "__main__":
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required for the local plotting sanity check. "
            "Install it and rerun this file."
        ) from exc

    # Quick local sanity check before long runs.
    tt = np.linspace(0.0, 3.0, 100, dtype=np.float32)
    paper_base = np.stack([f(tt) for f in get_paper_curves()], axis=0).astype(np.float32)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    demo_runway = 35
    demo_jitter = 8
    demo_end_padding = 35
    demo_total_time = demo_runway + demo_jitter + tt.shape[0] + demo_end_padding
    jitter_values = [0, 4, 8]
    for j in jitter_values:
        Y_long_j, _, start_idx_j = build_condition_sequences(
            paper_base,
            runway=demo_runway,
            start_jitter=j,
            end_padding=demo_end_padding,
            total_time=demo_total_time,
            seed=0,
        )
        t_long = np.arange(Y_long_j.shape[1])
        ax = axes[0, 0]
        for k in range(min(5, Y_long_j.shape[0])):
            ax.plot(t_long, Y_long_j[k], alpha=0.8, lw=1.5)
        ax.set_title("Paper curves with jitter overlays")
        ax.set_ylabel("value")
        ax.grid(alpha=0.2)
        print(f"jitter={j} start indices (first 5): {start_idx_j[:5]}")

    axes[0, 1].set_title("One paper curve at different jitters")
    # Explicitly apply fixed offsets so each trace is visibly shifted.
    one_curve = paper_base[0]
    for j in jitter_values:
        start = demo_runway + j
        total_len = demo_total_time
        y = np.full((total_len,), one_curve[-1], dtype=np.float32)
        y[:start] = one_curve[0]
        y[start:start + one_curve.shape[0]] = one_curve
        axes[0, 1].plot(np.arange(total_len), y, label=f"jitter={j}", lw=2)
    axes[0, 1].set_ylabel("value")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(alpha=0.2)

    gp_a = sample_gp_curves(tt, n_curves=8, length_scale_range=(0.25, 0.5), seed=2)
    gp_b = sample_gp_curves(tt, n_curves=8, length_scale_range=(0.8, 1.4), seed=3)
    gp_a_long, _, _ = build_condition_sequences(
        gp_a, runway=demo_runway, start_jitter=4, end_padding=demo_end_padding, total_time=demo_total_time, seed=11
    )
    gp_b_long, _, _ = build_condition_sequences(
        gp_b, runway=demo_runway, start_jitter=4, end_padding=demo_end_padding, total_time=demo_total_time, seed=12
    )

    axes[1, 0].set_title("GP samples: faster kernels")
    t_gp = np.arange(gp_a_long.shape[1])
    for i in range(gp_a_long.shape[0]):
        axes[1, 0].plot(t_gp, gp_a_long[i], lw=1.5, alpha=0.9)
    axes[1, 0].set_xlabel("step")
    axes[1, 0].set_ylabel("value")
    axes[1, 0].grid(alpha=0.2)

    axes[1, 1].set_title("GP samples: slower kernels")
    for i in range(gp_b_long.shape[0]):
        axes[1, 1].plot(t_gp, gp_b_long[i], lw=1.5, alpha=0.9)
    axes[1, 1].set_xlabel("step")
    axes[1, 1].set_ylabel("value")
    axes[1, 1].grid(alpha=0.2)

    plt.tight_layout()
    plt.show()