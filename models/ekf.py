"""Batched Extended Kalman Filters (numpy, vectorised over the batch dimension).

Three observers are provided:

* :func:`ekf_phase_tracker` -- per-arm ENF phase/frequency tracker on the complex
  baseband of one bus voltage (state: phase, frequency offset, amplitude).
* :func:`ekf_branch_rl` -- coupled two-bus RL branch observer.  Models the camera
  branch voltage as the main-bus voltage seen through a gain/phase ``g, delta``
  minus the series RL drop of the branch current:
  ``v_C = g (cos d * x_M + sin d * xq_M) - R i - L di/dt``  (KVL for
  ``L di/dt + R i = dv``).  State ``[g, d, R, L]``.
* :func:`ekf_source_rl` -- single-outlet observer used on PLAID: a harmonic
  source behind a series RL impedance,
  ``v = sum_h a_h cos(h th) + b_h sin(h th) - R i - L di/dt``;
  state ``[th, w, a1, b1, a3, b3, a5, b5, R, L]``.

All filters return their innovation sequences, which feed the wavelet-scattering
stage of :class:`models.circuit_observer.WaveletRLObserver`.
"""
from __future__ import annotations

import numpy as np


def _update(x, P, y, yhat, H, R):
    """Measurement update, batched. y,yhat: (B,m); H: (B,m,n); R: (m,m).

    Scalar measurements (m = 1) use a closed-form gain (no matrix inverse) and the
    symmetric Joseph-equivalent form P <- P - K S K^T, which is markedly faster for the
    long 400 Hz / 6 kHz sequences used here.
    """
    if H.shape[1] == 1:
        PHt = np.einsum("bij,bj->bi", P, H[:, 0])  # (B,n)
        S = np.einsum("bi,bi->b", H[:, 0], PHt) + R[0, 0]  # (B,)
        K = PHt / S[:, None]
        e = y - yhat
        x = x + K * e
        P = P - np.einsum("bi,bj->bij", K, PHt)
        P = 0.5 * (P + np.swapaxes(P, 1, 2))
        return x, P, e, S[:, None, None]
    S = H @ P @ np.swapaxes(H, 1, 2) + R  # (B,m,m)
    PHt = P @ np.swapaxes(H, 1, 2)  # (B,n,m)
    K = PHt @ np.linalg.inv(S)
    e = y - yhat
    x = x + (K @ e[..., None])[..., 0]
    n = x.shape[1]
    IKH = np.eye(n)[None] - K @ H
    P = IKH @ P @ np.swapaxes(IKH, 1, 2) + K @ R @ np.swapaxes(K, 1, 2)  # Joseph form
    return x, P, e, S


def ekf_phase_tracker(z: np.ndarray, fs: float, q_phi: float = 1e-6, q_f: float = 1e-6,
                      q_a: float = 1e-5, r: float | np.ndarray | None = None,
                      f_init: np.ndarray | None = None):
    """Track phase / frequency offset / amplitude of a complex baseband tone.

    z: (B, T) complex baseband (carrier already removed).  Returns dict with
    ``phi`` (B,T), ``f`` (B,T) frequency offset in Hz, ``a`` (B,T), ``innov`` (B,T) complex,
    ``nis`` (B,T) normalised innovation squared.
    """
    B, T = z.shape
    Ts = 1.0 / fs
    F = np.array([[1, 2 * np.pi * Ts, 0], [0, 1, 0], [0, 0, 1]], float)
    a0 = np.abs(z[:, : int(fs)]).mean(1)
    Q = np.zeros((B, 3, 3))
    Q[:, 0, 0], Q[:, 1, 1], Q[:, 2, 2] = q_phi, q_f, q_a * a0 ** 2
    if r is None:
        # measurement noise from the spread of |z| over the first seconds
        r = np.maximum(np.var(np.abs(z[:, : int(5 * fs)]), 1), 1e-6 * a0 ** 2)
    r = np.broadcast_to(np.asarray(r, float), (B,))
    x = np.zeros((B, 3))
    x[:, 0] = np.angle(z[:, 0])
    x[:, 1] = 0.0 if f_init is None else f_init
    x[:, 2] = a0
    P = np.zeros((B, 3, 3))
    P[:, 0, 0], P[:, 1, 1], P[:, 2, 2] = 1.0, 0.01, (0.1 * a0) ** 2 + 1e-12
    phi = np.empty((B, T)); f = np.empty((B, T)); a = np.empty((B, T))
    inn = np.empty((B, T), complex); nis = np.empty((B, T))
    Rm = np.zeros((B, 2, 2)); Rm[:, 0, 0] = r / 2; Rm[:, 1, 1] = r / 2
    for k in range(T):
        x = x @ F.T
        P = F @ P @ F.T + Q
        c, s = np.cos(x[:, 0]), np.sin(x[:, 0])
        A = x[:, 2]
        yhat = np.stack([A * c, A * s], 1)
        H = np.zeros((B, 2, 3))
        H[:, 0, 0] = -A * s; H[:, 0, 2] = c
        H[:, 1, 0] = A * c;  H[:, 1, 2] = s
        y = np.stack([z[:, k].real, z[:, k].imag], 1)
        # batched update with per-trial R
        S = H @ P @ np.swapaxes(H, 1, 2) + Rm
        Kg = P @ np.swapaxes(H, 1, 2) @ np.linalg.inv(S)
        e = y - yhat
        x = x + (Kg @ e[..., None])[..., 0]
        IKH = np.eye(3)[None] - Kg @ H
        P = IKH @ P @ np.swapaxes(IKH, 1, 2) + Kg @ Rm @ np.swapaxes(Kg, 1, 2)
        phi[:, k], f[:, k], a[:, k] = x[:, 0], x[:, 1], x[:, 2]
        inn[:, k] = e[:, 0] + 1j * e[:, 1]
        nis[:, k] = np.einsum("bi,bij,bj->b", e, np.linalg.inv(S), e)
    return {"phi": phi, "f": f, "a": a, "innov": inn, "nis": nis}


def ekf_branch_rl(vC: np.ndarray, xM: np.ndarray, xqM: np.ndarray, i: np.ndarray, didt: np.ndarray,
                  r: float, q=(1e-7, 1e-7, 1e-6, 1e-6), x0=None, P0=(0.1, 0.1, 1.0, 1.0)):
    """Coupled main-bus -> camera-branch RL observer (batched).

    vC, xM, xqM, i, didt: (B, T) real.  ``xqM`` is the Hilbert quadrature of ``xM``.
    State ``[g, d, R, L]``; measurement ``g(cos d xM + sin d xqM) - R i - L didt``.
    Returns dict with state trajectories and innovations.
    """
    B, T = vC.shape
    x = np.zeros((B, 4)) if x0 is None else np.array(x0, float).copy()
    if x0 is None:
        x[:, 0] = 1.0
    P = np.tile(np.diag(P0), (B, 1, 1))
    Q = np.diag(q)
    Rm = np.full((1, 1), r)
    out = np.empty((B, T, 4)); inn = np.empty((B, T)); nis = np.empty((B, T))
    for k in range(T):
        P = P + Q
        g, d, R, L = x.T
        cd, sd = np.cos(d), np.sin(d)
        yhat = g * (cd * xM[:, k] + sd * xqM[:, k]) - R * i[:, k] - L * didt[:, k]
        H = np.stack([cd * xM[:, k] + sd * xqM[:, k], g * (-sd * xM[:, k] + cd * xqM[:, k]),
                      -i[:, k], -didt[:, k]], 1)[:, None, :]
        x, P, e, S = _update(x, P, vC[:, k:k + 1], yhat[:, None], H, Rm)
        out[:, k] = x
        inn[:, k] = e[:, 0]
        nis[:, k] = e[:, 0] ** 2 / S[:, 0, 0]
    return {"state": out, "innov": inn, "nis": nis}


def ekf_source_rl(v: np.ndarray, i: np.ndarray, didt: np.ndarray, fs: float, f0: float,
                  r: float, harmonics=(1, 3, 5), q_th=1e-10, q_w=1e-8, q_ab=1e-6, q_R=1e-9, q_L=1e-9,
                  L_scale: float = 1e-3, init_s: float = 0.1, nonneg_rl: bool = True):
    """Harmonic source + series RL impedance observer (batched, PLAID).

    ``L`` is estimated in units of ``L_scale`` henry (default mH) for conditioning.
    Returns dict: ``state`` (B,T,n), ``innov`` (B,T), ``source`` (B,T) estimated source
    voltage, ``drop`` (B,T) estimated RL drop ``R i + L di/dt``.
    """
    B, T = v.shape
    nh = len(harmonics)
    n = 2 + 2 * nh + 2
    Ts = 1.0 / fs
    F = np.eye(n); F[0, 1] = Ts
    Q = np.diag([q_th, q_w] + [q_ab] * (2 * nh) + [q_R, q_L])
    x = np.zeros((B, n))
    # Initialise frequency (zero-padded periodogram peak) and harmonic phasors by
    # least squares on the first ``init_s`` seconds (before switch-on for off-on clips).
    m = int(init_s * fs)
    tt = np.arange(m) * Ts
    hs0 = np.asarray(harmonics, float)
    for b in range(B):
        seg = v[b, :m] - v[b, :m].mean()
        nf = 1 << 18
        F_ = np.abs(np.fft.rfft(seg * np.hanning(m), nf))
        ff = np.fft.rfftfreq(nf, Ts)
        band = (ff > f0 - 2) & (ff < f0 + 2)
        w0 = 2 * np.pi * ff[band][np.argmax(F_[band])]
        Phi = np.concatenate([np.stack([np.cos(h * w0 * tt), np.sin(h * w0 * tt)], 1) for h in hs0], 1)
        coef = np.linalg.lstsq(Phi, v[b, :m], rcond=None)[0]
        x[b, 1] = w0
        x[b, 2:2 + 2 * nh] = coef
    P = np.tile(np.diag([1e-4, (2 * np.pi * 0.01) ** 2] + [1.0] * (2 * nh) + [1.0, 1.0]), (B, 1, 1))
    Rm = np.full((1, 1), r)
    hs = np.asarray(harmonics, float)
    out = np.empty((B, T, n)); inn = np.empty((B, T)); src = np.empty((B, T)); drop = np.empty((B, T))
    di = didt * L_scale
    for k in range(T):
        x = x @ F.T
        P = F @ P @ F.T + Q
        th = x[:, 0]
        C = np.cos(np.outer(th, hs)); S_ = np.sin(np.outer(th, hs))
        ab = x[:, 2:2 + 2 * nh].reshape(B, nh, 2)
        s_hat = (ab[..., 0] * C + ab[..., 1] * S_).sum(1)
        d_hat = x[:, -2] * i[:, k] + x[:, -1] * di[:, k]
        yhat = s_hat - d_hat
        H = np.zeros((B, 1, n))
        H[:, 0, 0] = (hs * (-ab[..., 0] * S_ + ab[..., 1] * C)).sum(1)
        H[:, 0, 2:2 + 2 * nh] = np.stack([C, S_], -1).reshape(B, 2 * nh)
        H[:, 0, -2] = -i[:, k]
        H[:, 0, -1] = -di[:, k]
        x, P, e, _ = _update(x, P, v[:, k:k + 1], yhat[:, None], H, Rm)
        if nonneg_rl:  # projection onto the physically admissible set R, L >= 0
            x[:, -2:] = np.maximum(x[:, -2:], 0.0)
        out[:, k] = x
        inn[:, k] = e[:, 0]
        src[:, k] = s_hat
        drop[:, k] = d_hat
    return {"state": out, "innov": inn, "source": src, "drop": drop}
