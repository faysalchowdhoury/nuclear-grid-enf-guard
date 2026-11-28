"""ENF signal-processing primitives (estimation, Hilbert IF, CRLB)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, stft


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def select_harmonic(x: np.ndarray, fs: float, f0: float = 50.0, hmax: int = 3, half_bw: float = 0.3) -> int:
    """Pick the ENF harmonic with the highest in-band to near-band power ratio."""
    n = x.shape[-1]
    X = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    best, h_best = -np.inf, 1
    for h in range(1, hmax + 1):
        if h * f0 + 2 > fs / 2:
            break
        inb = (np.abs(f - h * f0) <= h * half_bw)
        side = (np.abs(f - h * f0) > h * half_bw + 0.5) & (np.abs(f - h * f0) <= h * half_bw + 3)
        r = X[inb].sum() / (X[side].mean() * inb.sum() + 1e-30)
        if r > best:
            best, h_best = r, h
    return h_best


def stft_enf(x: np.ndarray, fs: float, f0: float = 50.0, h: int = 1, win_s: float = 8.0,
             hop_s: float = 1.0, nfft_mult: int = 4, half_bw: float = 0.5) -> np.ndarray:
    """Frame-wise ENF estimate (Hz, at the fundamental) via zero-padded periodogram
    peak with quadratic interpolation inside ``h*f0 +- h*half_bw``.

    ``x`` may be (..., N); returns (..., n_frames).
    """
    nper = int(win_s * fs)
    nfft = nper * nfft_mult
    f, _, Z = stft(x, fs=fs, window="hann", nperseg=nper, noverlap=nper - int(hop_s * fs),
                   nfft=nfft, boundary=None, padded=False, axis=-1)
    P = np.abs(Z) ** 2  # (..., F, T)
    band = np.where(np.abs(f - h * f0) <= h * half_bw)[0]
    Pb = P[..., band, :]
    k = np.argmax(Pb, axis=-2)
    kk = np.clip(k, 1, len(band) - 2)
    a = np.take_along_axis(Pb, (kk - 1)[..., None, :], -2)[..., 0, :]
    b = np.take_along_axis(Pb, kk[..., None, :], -2)[..., 0, :]
    c = np.take_along_axis(Pb, (kk + 1)[..., None, :], -2)[..., 0, :]
    den = a - 2 * b + c
    delta = np.where(np.abs(den) > 0, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
    df = f[1] - f[0]
    fpk = f[band][kk] + delta * df
    return fpk / h


def analytic(x: np.ndarray, fs: float, fc: float, bw: float = 2.0) -> np.ndarray:
    return hilbert(bandpass(x, fs, fc - bw / 2, fc + bw / 2), axis=-1)


def hilbert_if(x: np.ndarray, fs: float, fc: float, bw: float = 2.0, h: int = 1,
               avg_s: float = 1.0) -> np.ndarray:
    """Hilbert instantaneous frequency (fundamental Hz), block-averaged to ``avg_s``."""
    z = analytic(x, fs, fc * h, bw * h)
    ph = np.unwrap(np.angle(z), axis=-1)
    m = int(avg_s * fs)
    nb = ph.shape[-1] // m
    # mean IF over a block == phase increment / duration (exact, no differentiation noise)
    p = ph[..., : nb * m + 1 if nb * m + 1 <= ph.shape[-1] else nb * m]
    idx = np.arange(nb) * m
    end = np.minimum(idx + m, ph.shape[-1] - 1)
    return (p[..., end] - p[..., idx]) / ((end - idx) / fs) / (2 * np.pi * h)


def baseband(x: np.ndarray, fs: float, fc: float, out_fs: float = 20.0, bw: float = 4.0) -> np.ndarray:
    """Complex demodulation to baseband around ``fc`` and decimation to ``out_fs``."""
    n = x.shape[-1]
    t = np.arange(n) / fs
    y = x * np.exp(-2j * np.pi * fc * t)
    sos = butter(6, bw / 2, fs=fs, output="sos")
    y = sosfiltfilt(sos, y.real, axis=-1) + 1j * sosfiltfilt(sos, y.imag, axis=-1)
    step = int(round(fs / out_fs))
    return 2 * y[..., ::step]


def pearson(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    a = a - a.mean(axis, keepdims=True)
    b = b - b.mean(axis, keepdims=True)
    return (a * b).sum(axis) / np.sqrt((a * a).sum(axis) * (b * b).sum(axis) + 1e-30)


def crlb_freq_var(snr: float | np.ndarray, n: int, fs: float) -> np.ndarray:
    """CRLB (Hz^2) on an unbiased frequency estimate from N samples at rate fs:

        Var(f_hat) >= 6 fs^2 / ((2 pi)^2 * SNR * N (N^2 - 1)).

    This is the Rife-Boorstyn bound for a complex tone b exp(j(w n + phi)) in circular white
    noise of total variance s^2, with SNR = b^2 / s^2.  For a REAL tone A cos(.) in real white
    noise of variance sigma^2 the exact bound (Kay 1993, eq. 3.41: 12/((2 pi)^2 eta N(N^2-1)),
    eta = A^2/(2 sigma^2)) is recovered with the effective SNR := A^2 / (4 sigma^2), which is
    what :func:`tone_snr` returns."""
    return 6.0 * fs ** 2 / ((2 * np.pi) ** 2 * np.asarray(snr) * n * (n ** 2 - 1))


def multibus_crlb(snrs, n: int, fs: float) -> float:
    """K independent arms observing the same frequency: Fisher information adds."""
    return 1.0 / sum(1.0 / crlb_freq_var(s, n, fs) for s in snrs)


def tone_snr(x: np.ndarray, fs: float, fc: float, half_bw: float = 0.5) -> float:
    """Estimate the effective real-tone SNR A^2/(4 sigma^2) (see :func:`crlb_freq_var`) for the
    tone near ``fc`` from the periodogram
    (tone power in a narrow band vs. median noise PSD across a 10 Hz neighbourhood)."""
    n = x.size
    X = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    inb = np.abs(f - fc) <= half_bw
    nb = (np.abs(f - fc) > 1.0) & (np.abs(f - fc) <= 6.0)
    noise_bin = np.median(X[nb])
    p_tone = X[inb].sum() - noise_bin * inb.sum()
    # Parseval (one-sided): sum_k |X_k|^2 over the tone = n A^2/4 sum(w^2); noise bin
    # E|X_k|^2 = sigma^2 sum(w^2)  =>  A^2/sigma^2 = 4 p_tone / (n * noise_bin),
    # effective SNR A^2/(4 sigma^2) = p_tone / (n * noise_bin).
    return float(max(p_tone / (n * max(noise_bin, 1e-30)), 1e-12))
