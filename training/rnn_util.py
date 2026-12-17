"""
Batched RNN training via (preconditioned) Langevin Dynamics.

This module trains multiple RNNs simultaneously on a single GPU using batched
tensor operations. All B RNNs in a batch share the same training data but have
independent weights and potentially different hyperparameters (g, gamma).

Key differences from rnn_util.py:
- All weight matrices have batch dimension: J is (B, N, N) instead of (N, N)
- Forward pass uses torch.bmm for batched matrix multiply
- psgld_step returns tensors (not floats) to avoid GPU syncs every iteration
- Training loop only syncs to CPU every LOG_INTERVAL iterations
"""

import numpy as np
import torch

IC_VAL = 0.0  # Initial condition for network state (used by cluster scripts below)


def _noise_kernel_disabled(noise_kernel):
    """True if no hidden-state process noise (None or 'none')."""
    return noise_kernel is None or (
        isinstance(noise_kernel, str) and noise_kernel.lower() == "none"
    )


def _instantaneous_readout(phi_bcn, V, gamma, N):
    """Raw output u before any motor low-pass."""
    gamma_loop = (gamma + 1e-8).view(-1, 1, 1)
    return torch.einsum("bcn,bno->bco", phi_bcn, V) / (N * gamma_loop)


def _overlay_pacman_column(flat_bci, f_feedback, pacman_feedback, device, dtype):
    """
    Overwrite one grid column with a one-hot vertical marker from filtered f.

    Expected flatten order matches tasks_grid: index = row + n_bins * col.
    ``f_feedback`` is (B, n_cond, n_outputs); binning uses channel 0.
    """
    n_bins = int(pacman_feedback["n_bins"])
    n_cols = int(pacman_feedback["n_cols"])
    pac_col = int(pacman_feedback["col"])
    bounds = pacman_feedback.get("value_bounds", (0.0, 1.0))
    vmin = float(bounds[0])
    vmax = float(bounds[1])
    span = max(vmax - vmin, 1e-8)

    B, n_cond, n_in = flat_bci.shape
    if n_bins * n_cols != n_in:
        raise ValueError(
            f"pacman_feedback grid {n_bins}x{n_cols} does not match input dim {n_in}"
        )
    if not (0 <= pac_col < n_cols):
        raise ValueError("pacman_feedback['col'] out of range for n_cols")

    g = flat_bci.reshape(B, n_cond, n_bins, n_cols)
    # Copy so we don't mutate shared input buffers.
    out = g.clone()
    out[:, :, :, pac_col] = 0

    fz = f_feedback[..., :1].to(dtype=dtype)
    row = torch.floor((fz - vmin) / span * n_bins).long().clamp(0, n_bins - 1)
    b_idx = torch.arange(B, device=device).view(B, 1)
    c_idx = torch.arange(n_cond, device=device).view(1, n_cond)
    out[b_idx, c_idx, row.squeeze(-1), pac_col] = 1.0
    return out.reshape(B, n_cond, n_in)


def _ou_update_eta(eta, dt, tau, sigma, B, n_cond, N, device, dtype, generator=None):
    """
    One AR(1) / discrete-time OU step with steady-state marginal variance sigma**2.
    eta_{t+1} = a * eta_t + b * z, z ~ N(0, I), a = exp(-dt/tau), b = sigma * sqrt(1 - a^2).
    """
    a = float(np.exp(-dt / tau))
    b = float(sigma * np.sqrt(max(0.0, 1.0 - a * a)))
    z = torch.randn(
        (B, n_cond, N),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    return a * eta + b * z


# --- Original run_network_batched used by cluster scripts (run_rnn_cluster_sgld_jan29.py etc.) ---
# def run_network_batched(J, U, V, g, gamma, dt, inputs):
#     """U and inputs were required; ic was hardcoded to IC_VAL=0.0."""
#     device, dtype = J.device, J.dtype
#     B, N, _ = J.shape
#     n_cond, T, n_inputs = inputs.shape
#     n_outputs = V.shape[2]
#     inputs_expanded = inputs.unsqueeze(0).expand(B, -1, -1, -1)
#     x = torch.zeros((B, n_cond, T, N), dtype=dtype, device=device)
#     x[:, :, 0, :] = IC_VAL
#     scale = (g / np.sqrt(N)).view(B, 1, 1)
#     for t in range(1, T):
#         prev = x[:, :, t - 1, :]
#         phi_prev = torch.tanh(prev)
#         rec_input = torch.einsum('bcn,bmn->bcm', phi_prev, J)
#         ext_input = torch.einsum('bci,bni->bcn', inputs_expanded[:, :, t - 1, :], U)
#         x[:, :, t, :] = (1 - dt) * prev + dt * (scale * rec_input + ext_input)
#     phi = torch.tanh(x)
#     gamma_expanded = (gamma + 1e-8).view(B, 1, 1, 1)
#     y = torch.einsum('bctn,bno->bcto', phi, V) / (N * gamma_expanded)
#     return x, phi, y


def run_network_batched(J, U, V, g, gamma, dt, inputs, n_cond=1, T=None, ic_val=0.0,
                        nonlinearity='tanh', b=None, g_I=None, W_fb=None, lambda_fb=1.0,
                        noise_kernel=None, generator=None,
                        tau_out=None, ic_f=0.0,
                        pacman_feedback=None, f_sensory_delay=0):
    """
    Run batched RNN forward pass.

    Parameters
    ----------
    J : (B, N, N)
        Recurrent weight matrices for B RNNs
    U : (B, N, n_inputs) or None
        Input weight matrices. None for no external inputs.
    W_fb : (B, N, n_outputs) or None
        Output-feedback weights. When tau_out is None, past instantaneous readouts
        u[t-1] are fed back as W_fb @ u[t-1]. When tau_out is set (motor low-pass),
        the feedback uses the delayed filtered state f (same delay as pacman vision).
    lambda_fb : float
        Fixed multiplier on W_fb @ (instantaneous u or delayed f when tau_out is set).
        Ignored when W_fb is None.
    V : (B, N, n_outputs)
        Output weight matrices
    g : (B,)
        Per-RNN recurrent gain
    gamma : (B,)
        Per-RNN output scaling
    dt : float
        Integration timestep
    inputs : (n_cond, T, n_inputs) or None
        External inputs (shared across all RNNs in batch). None for no external inputs.
    n_cond : int
        Number of conditions. Only used when inputs is None (inferred from inputs otherwise).
    T : int or None
        Number of timesteps. Only used when inputs is None (inferred from inputs otherwise).
    ic_val : float
        Initial condition for network state x[:,:,0,:].
    noise_kernel : None, str, or dict
        Hidden-state process noise. None or 'none': no noise.
        Dict with type='ou', 'tau' (correlation time), 'sigma' (steady-state std per
        unit): online Ornstein-Uhlenbeck (AR(1)) noise added to the drive each step.
    generator : torch.Generator or None
        Optional RNG for the OU innovation (reproducibility).
    tau_out : float or None
        If not None, low-pass filtered output obeying Euler with the same dt as x:
            f_t = f_{t-1} + (dt / tau_out) * ( - f_{t-1} + u_{t-1} )
        where u_t is the instantaneous readout from phi_t. Returned ``y`` is f
        (shape matches targets); when None, ``y`` is instantaneous u as before.
    ic_f : float or tensor broadcastable to (B, n_cond, n_outputs)
        Initial filtered output f at t=0.
    pacman_feedback : None or dict
        Required keys: ``n_bins``, ``n_cols``, ``col``. Optional ``value_bounds``
        ``(vmin, vmax)``. Zeros pacman_column then sets one active bin from the
        feedback f scalar (channel 0) at the same sensory delay as W_fb.f.
        Requires tau_out not None (vision of the filtered position).
        Task inputs should leave that grid column blank (see tasks_grid.pacman_column).
    f_sensory_delay : int >= 0
        Past index offset for sensory f: feedback (and pacman if used) reads
        f_hist[..., max(0, t - 1 - f_sensory_delay)] while stepping x[t].

    Returns
    -------
    x : (B, n_cond, T, N)
        Preactivations
    phi : (B, n_cond, T, N)
        Activations, tanh(x)
    y : (B, n_cond, T, n_outputs)
        Readouts matched to targets: instantaneous u unless tau_out is set, then f.

    Dynamics (per RNN i)
    --------------------
    x[i]_t = (1 - dt) * x[i]_{t-1} + dt * [(g[i]/sqrt(N)) * J[i] @ tanh(x[i]_{t-1}) + U[i] @ u_{t-1}]
    phi[i]_t = tanh(x[i]_t)
    u[i]_t = (phi[i]_t @ V[i]) / (N * gamma[i]); optional f low-pass of u; optional y = f
    """
    device, dtype = J.device, J.dtype
    B, N, _ = J.shape
    has_inputs = (U is not None and inputs is not None)
    if has_inputs:
        n_cond, T, n_inputs = inputs.shape
        # Expand inputs to batch dimension: (n_cond, T, n_inputs) -> (B, n_cond, T, n_inputs)
        inputs_expanded = inputs.unsqueeze(0).expand(B, -1, -1, -1)
    else:
        assert T is not None, "T must be provided when inputs is None"
    n_outputs = V.shape[2]

    use_motor_lp = tau_out is not None
    if pacman_feedback is not None and not use_motor_lp:
        raise ValueError("pacman_feedback requires tau_out (filtered f) to be set")
    if pacman_feedback is not None and not has_inputs:
        raise ValueError("pacman_feedback requires nonempty inputs (U and inputs tensors)")
    if use_motor_lp and tau_out <= 0:
        raise ValueError("tau_out must be positive when using motor low-pass")
    coef_f = (dt / tau_out) if use_motor_lp else None
    fdelay = max(0, int(f_sensory_delay))

    # Initialize state
    x = torch.zeros((B, n_cond, T, N), dtype=dtype, device=device)
    x[:, :, 0, :] = ic_val

    # Scale factors: (B,) -> (B, 1, 1) for broadcasting
    scale = (g / np.sqrt(N)).view(B, 1, 1)

    use_ou = False
    tau, sigma_ou = None, None
    if not _noise_kernel_disabled(noise_kernel):
        if not isinstance(noise_kernel, dict):
            raise TypeError("noise_kernel must be None, 'none', or a dict with type='ou'")
        if noise_kernel.get("type", "ou") != "ou":
            raise ValueError("noise_kernel['type'] must be 'ou'")
        tau = float(noise_kernel["tau"])
        sigma_ou = float(noise_kernel["sigma"])
        if tau <= 0 or sigma_ou < 0:
            raise ValueError("OU noise requires tau > 0 and sigma >= 0")
        use_ou = sigma_ou > 0.0
        if use_ou:
            eta = torch.zeros((B, n_cond, N), dtype=dtype, device=device)

    # Filtered outputs f_t: accumulate in a list so we never in-place-assign into
    # a tensor that still has live strided views in the graph (breaks autograd).
    if use_motor_lp:
        ic_t = torch.as_tensor(ic_f, dtype=dtype, device=device)
        bc_shape = (B, n_cond, n_outputs)
        if ic_t.ndim == 0:
            f_list = [torch.full(bc_shape, ic_t.item(), dtype=dtype, device=device)]
        else:
            f_list = [ic_t.broadcast_to(bc_shape).clone()]
    else:
        f_list = None

    for t in range(1, T):
        prev = x[:, :, t - 1, :]  # (B, n_cond, N)
        if nonlinearity == 'tanh':
            phi_prev = torch.tanh(prev)  # (B, n_cond, N)
        elif nonlinearity == 'relu':
            phi_prev = torch.relu(prev - b)  # (B, n_cond, N)

        # Recurrent input: (B, n_cond, N) @ (B, N, N)^T -> (B, n_cond, N)
        rec_input = torch.einsum('bcn,bmn->bcm', phi_prev, J)  # (B, n_cond, N)
        if g_I is not None: #add inhibitory term based on mean firing rate of each unit
            rec_input = rec_input - g_I * phi_prev.mean(dim=1, keepdim=True)

        drive = scale * rec_input

        fb_source = None
        if use_motor_lp:
            idx_fb = max(0, t - 1 - fdelay)
            fb_source = f_list[idx_fb]

        if has_inputs:
            inp_slice = inputs_expanded[:, :, t - 1, :]
            if pacman_feedback is not None:
                inp_slice = _overlay_pacman_column(
                    inp_slice, fb_source, pacman_feedback, device=device, dtype=dtype,
                )
            ext_input = torch.einsum("bci,bni->bcn", inp_slice, U)
            drive = drive + ext_input
        if W_fb is not None:
            if use_motor_lp:
                y_prev_fb = fb_source
            else:
                y_prev_fb = _instantaneous_readout(phi_prev, V, gamma, N)
            fb_input = torch.einsum("bco,bno->bcn", y_prev_fb, W_fb)
            drive = drive + lambda_fb * fb_input
        if use_ou:
            eta = _ou_update_eta(eta, dt, tau, sigma_ou, B, n_cond, N, device, dtype, generator)
            drive = drive + eta
        x[:, :, t, :] = (1 - dt) * prev + dt * drive

        if use_motor_lp:
            u_prev = _instantaneous_readout(phi_prev, V, gamma, N)
            fp = f_list[t - 1]
            f_list.append(fp + coef_f * (-fp + u_prev))

    if nonlinearity == 'tanh':
        phi = torch.tanh(x)  # (B, n_cond, T, N)
    elif nonlinearity == 'relu':
        phi = torch.relu(x - b)  # (B, n_cond, T, N)

    # Output matched to supervised signal
    gamma_expanded = (gamma + 1e-8).view(B, 1, 1, 1)
    if use_motor_lp:
        y = torch.stack(f_list, dim=2)
    else:
        y = torch.einsum("bctn,bno->bcto", phi, V) / (N * gamma_expanded)

    return x, phi, y


def compute_energy_batched(J, U, V, g, gamma, dt, inputs, targets, beta, ic_val=0.0,
                           nonlinearity='tanh', b=None, g_I=None, W_fb=None, lambda_fb=1.0,
                           noise_kernel=None, generator=None,
                           tau_out=None, ic_f=0.0, pacman_feedback=None, f_sensory_delay=0):
    """
    Compute energy for Gibbs distribution (batched).

    Parameters
    ----------
    J : (B, N, N)
        Recurrent weight matrices
    U : (B, N, n_inputs) or None
        Input weight matrices. None for no external inputs.
    V : (B, N, n_outputs)
        Output weight matrices
    g, gamma : (B,)
        Per-RNN hyperparameters
    dt : float
        Integration timestep
    inputs : (n_cond, T, n_inputs) or None
        External inputs (shared). None for no external inputs.
    targets : (n_cond, T, n_outputs)
        Target outputs (shared)
    beta : float
        Inverse temperature
    ic_val : float
        Initial condition for network state.

    Returns
    -------
    energy : (B,)
        Per-RNN energy (stays on GPU, no .item() call)
    mse : (B,)
        Per-RNN mean squared error
    phi : (B, n_cond, T, N)
        Activations
    y : (B, n_cond, T, n_outputs)
        Network outputs
    """
    B = J.shape[0]
    N = J.shape[1]
    n_cond = targets.shape[0]
    T = targets.shape[1]

    _, phi, y = run_network_batched(
        J, U, V, g, gamma, dt, inputs, n_cond=n_cond, T=T, ic_val=ic_val,
        nonlinearity=nonlinearity, b=b, g_I=g_I, W_fb=W_fb, lambda_fb=lambda_fb,
        noise_kernel=noise_kernel, generator=generator,
        tau_out=tau_out, ic_f=ic_f, pacman_feedback=pacman_feedback,
        f_sensory_delay=f_sensory_delay,
    )

    # MSE per RNN: mean over (n_cond, T, n_outputs), result is (B,)
    # targets is (n_cond, T, n_outputs), y is (B, n_cond, T, n_outputs)
    targets_expanded = targets.unsqueeze(0)  # (1, n_cond, T, n_outputs)
    mse = ((y - targets_expanded) ** 2).mean(dim=(1, 2, 3))  # (B,)

    # Energy likelihood: (B,)
    energy_likelihood = 0.5 * N * (gamma ** 2) * mse

    # Energy prior: sum of squared weights per RNN
    J_norm = (J ** 2).sum(dim=(1, 2))  # (B,)
    V_norm = (V ** 2).sum(dim=(1, 2))  # (B,)
    prior_sum = J_norm + V_norm
    if U is not None:
        U_norm = (U ** 2).sum(dim=(1, 2))  # (B,)
        prior_sum = prior_sum + U_norm
    if W_fb is not None:
        W_fb_norm = (W_fb ** 2).sum(dim=(1, 2))  # (B,)
        prior_sum = prior_sum + W_fb_norm
    energy_prior = (0.5 / beta) * prior_sum

    energy = energy_likelihood + energy_prior  # (B,)

    if not torch.isfinite(phi).all():
        raise RuntimeError("NaN in phi")
    if not torch.isfinite(y).all():
        raise RuntimeError("NaN in y")

    return energy, mse, phi, y


def sgld_step_batched_clipped(
    J, U, V,
    g, gamma, dt,
    inputs, targets,
    beta, step_size,
    clip_norm=1.0,
    ic_val=0.0,
    nonlinearity='tanh', b=None, g_I=None, W_fb=None, lambda_fb=1.0,
    noise_kernel=None, generator=None,
    tau_out=None, ic_f=0.0, pacman_feedback=None, f_sensory_delay=0,
):
    """
    SGLD with gradient NORM clipping (per batch element).

    For each RNN in the batch, computes the gradient norm and clips if > clip_norm.
    Returns clipped_mask (B,) indicating which RNNs had gradients clipped.

    Parameters
    ----------
    J : (B, ...) tensor
        Recurrent weights (requires_grad=True)
    U : (B, ...) tensor or None
        Input weights (requires_grad=True). None for no external inputs.
    V : (B, ...) tensor
        Output weights (requires_grad=True)
    W_fb : (B, ...) tensor or None
        Optional output-feedback weights (requires_grad=True).
    lambda_fb : float
        Fixed feedback strength multiplier.
    noise_kernel : None, 'none', or dict
        See run_network_batched. Forward pass is stochastic if OU noise is active.
    generator : torch.Generator or None
        Optional RNG for OU innovations.
    tau_out, ic_f, pacman_feedback, f_sensory_delay
        Same as ``run_network_batched`` — motor low-pass on the readout and
        optional pacman column overlay driven by delayed f.
    g, gamma : (B,)
        Per-RNN hyperparameters
    dt : float
        Integration timestep
    inputs : tensor or None
        Training inputs (shared across batch). None for no external inputs.
    targets : tensor
        Training targets (shared across batch)
    beta : float
        Inverse temperature
    step_size : float
        Learning rate
    clip_norm : float
        Maximum gradient norm per batch element
    ic_val : float
        Initial condition for network state.

    Returns
    -------
    mse : (B,) tensor
        Per-RNN MSE (ON GPU - no sync)
    energy : (B,) tensor
        Per-RNN energy (ON GPU - no sync)
    phi : (B, n_cond, T, N)
        Activations (detached)
    y : (B, n_cond, T, n_outputs)
        Outputs (detached)
    clipped_mask : (B,) bool tensor
        True for RNNs whose gradients were clipped
    grad_norm : (B,) tensor
        Gradient norm for each RNN (before clipping)
    """
    B = J.shape[0]

    # Forward pass and energy computation
    energy, mse, phi, y = compute_energy_batched(
        J, U, V, g, gamma, dt, inputs, targets, beta, ic_val=ic_val,
        nonlinearity=nonlinearity, b=b, g_I=g_I, W_fb=W_fb, lambda_fb=lambda_fb,
        noise_kernel=noise_kernel, generator=generator,
        tau_out=tau_out, ic_f=ic_f, pacman_feedback=pacman_feedback,
        f_sensory_delay=f_sensory_delay,
    )

    # Total energy is sum over batch (for gradient computation)
    total_energy = energy.sum()

    # Compute gradients
    params = [J]
    if U is not None:
        params.append(U)
    params.append(V)
    if W_fb is not None:
        params.append(W_fb)
    grads = torch.autograd.grad(total_energy, tuple(params), create_graph=False)

    idx = 0
    grad_J = grads[idx]
    idx += 1
    grad_U = None
    if U is not None:
        grad_U = grads[idx]
        idx += 1
    grad_V = grads[idx]
    idx += 1
    grad_W_fb = None
    if W_fb is not None:
        grad_W_fb = grads[idx]

    # Noise scale (isotropic, no preconditioning)
    noise_scale = np.sqrt(2.0 * step_size / beta)

    with torch.no_grad():
        # Compute gradient norm per batch element
        grad_norm_J = grad_J.view(B, -1).norm(dim=1)  # (B,)
        grad_norm_V = grad_V.view(B, -1).norm(dim=1)  # (B,)
        norm_sq = grad_norm_J**2 + grad_norm_V**2
        if U is not None:
            grad_norm_U = grad_U.view(B, -1).norm(dim=1)  # (B,)
            norm_sq = norm_sq + grad_norm_U**2
        if W_fb is not None:
            grad_norm_W_fb = grad_W_fb.view(B, -1).norm(dim=1)  # (B,)
            norm_sq = norm_sq + grad_norm_W_fb**2
        grad_norm = torch.sqrt(norm_sq)  # (B,)

        # Compute clip factor per batch element: min(1, clip_norm / grad_norm)
        clip_factor = torch.clamp(clip_norm / (grad_norm + 1e-8), max=1.0)  # (B,)
        clipped_mask = clip_factor < 1.0  # (B,) bool - True if clipped

        # Apply clipping: scale gradients per batch element
        clip_reshape = clip_factor.view(B, 1, 1)

        # SGLD update: theta += -step_size * clipped_grad + noise_scale * noise
        J.add_(-step_size * grad_J * clip_reshape + noise_scale * torch.randn_like(J))
        V.add_(-step_size * grad_V * clip_reshape + noise_scale * torch.randn_like(V))
        if U is not None:
            U.add_(-step_size * grad_U * clip_reshape + noise_scale * torch.randn_like(U))
        if W_fb is not None:
            W_fb.add_(-step_size * grad_W_fb * clip_reshape + noise_scale * torch.randn_like(W_fb))

    # Return tensors (no .item() - stays on GPU)
    return mse.detach(), energy.detach(), phi.detach(), y.detach(), clipped_mask.detach(), grad_norm.detach()

