"""
Visual (2D grid) encodings of scalar curve sequences for RNN tasks.

Kept in a separate module so scalar-window tasks in tasks.py stay unchanged
by default; import from here or use make_task_batch(..., input_mode=\"grid\").
"""

import numpy as np


def scalar_targets_from_curve(Y_long, delay=0):
    """Same target convention as make_io_from_sequences: y(n+delay), edge-hold pad."""
    Y_long = np.asarray(Y_long, dtype=np.float32)
    n_cond, T_long = Y_long.shape
    if delay < 0:
        raise ValueError("delay must be >= 0")
    if delay == 0:
        return Y_long[:, :, np.newaxis].astype(np.float32)
    Ypad = np.concatenate([Y_long, np.repeat(Y_long[:, -1:], delay, axis=1)], axis=1)
    return Ypad[:, delay : delay + T_long, np.newaxis].astype(np.float32)


def make_grid_io_from_sequences(
    Y_long,
    n_bins,
    n_cols,
    delay=0,
    sensory_delay=0,
    grid_value_bounds=(0.0, 1.0),
    pacman_column=None,
):
    """
    Scroll the scalar trajectory into a discrete (n_bins x n_cols) raster per step.

    Rows index scalar value (row 0 = vmin, row n_bins-1 = vmax). Each column
    samples one time index along the trajectory; column n_cols-1 is the most
    recent visible time, column 0 the oldest, so as n increases the pattern
    moves rightward through the window (world scrolling past the viewer).

    Parameters
    ----------
    Y_long : (n_cond, T) array
    n_bins, n_cols : int
        Vertical quantization and horizontal viewport width.
    delay : int >= 0
        Target index shift: target at step n is Y_long[n + delay] with edge
        extension (same as scalar tasks).
    sensory_delay : int >= 0
        Extra lag applied only to the raster: column n_cols-1 reads
        Y_long[n - sensory_delay], clipped to [0, T-1] with edge values.
    grid_value_bounds : (vmin, vmax)
        Linear binning range for mapping scalar y to row index.
    pacman_column : int or None
        If set, that column is cleared (zeros) so the RNN forward can paint the
        filtered position there (``rnn_util.run_network_batched`` pacman_feedback).

    Returns
    -------
    inputs_np : (n_cond, T, n_bins * n_cols), float32
        Row-major flatten of (n_bins, n_cols): index = row + n_bins * col.
    targets_np : (n_cond, T, 1), float32
        f_target from the same curves (delayed by ``delay``).
    """
    if n_bins < 1 or n_cols < 1:
        raise ValueError("n_bins and n_cols must be >= 1")
    if sensory_delay < 0:
        raise ValueError("sensory_delay must be >= 0")

    Y_long = np.asarray(Y_long, dtype=np.float32)
    n_cond, T_long = Y_long.shape
    vmin, vmax = float(grid_value_bounds[0]), float(grid_value_bounds[1])
    span = max(vmax - vmin, 1e-8)

    # Time index at RNN step n, column col (0 = left / oldest in window).
    n_idx = np.arange(T_long, dtype=np.int64)[:, None]
    col = np.arange(n_cols, dtype=np.int64)[None, :]
    tau = n_idx - int(sensory_delay) - (n_cols - 1 - col)
    tau = np.clip(tau, 0, T_long - 1)

    # yvals[c, n, col] = Y_long[c, tau[n, col]]
    yvals = Y_long[:, tau]  # (n_cond, T_long, n_cols)

    row = np.floor((yvals - vmin) / span * n_bins).astype(np.int64)
    row = np.clip(row, 0, n_bins - 1)

    grid = np.zeros((n_cond, T_long, n_bins, n_cols), dtype=np.float32)
    c = np.arange(n_cond, dtype=np.int64)[:, None, None]
    t = np.arange(T_long, dtype=np.int64)[None, :, None]
    k = np.arange(n_cols, dtype=np.int64)[None, None, :]
    grid[c, t, row, k] = 1.0

    inputs_np = grid.reshape(n_cond, T_long, n_bins * n_cols)
    if pacman_column is not None:
        pc = int(pacman_column)
        if pc < 0 or pc >= n_cols:
            raise ValueError("pacman_column out of range for n_cols")
        zero_idx = np.arange(n_bins, dtype=np.int64) + n_bins * pc
        inputs_np[:, :, zero_idx] = 0.0
    targets_np = scalar_targets_from_curve(Y_long, delay=delay)
    return inputs_np, targets_np
