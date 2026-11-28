"""Unit tests for the analytic pieces and the observers.

These tests check mathematical properties of the implementation (bounds, identities,
filter behaviour).  Where a test needs a waveform it uses a deterministic analytic
test signal; such signals are used only as unit-test fixtures, never as benchmark data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from models import enf
from models.baselines import CNN1D, spectral_kurtosis_score
from models.ekf import ekf_branch_rl, ekf_phase_tracker
from theory import capacity as C

ROOT = Path(__file__).resolve().parents[1]


def _tone(f, fs, n, a=1.0, ph=0.3):
    t = np.arange(n) / fs
    return a * np.cos(2 * np.pi * f * t + ph)


def test_crlb_formula_matches_closed_form():
    fs, n, snr = 400.0, 400, 100.0
    v = enf.crlb_freq_var(snr, n, fs)
    assert v == pytest.approx(6 * fs ** 2 / ((2 * np.pi) ** 2 * snr * n * (n ** 2 - 1)))
    # K equal arms: Fisher information adds
    assert enf.multibus_crlb([snr] * 3, n, fs) == pytest.approx(v / 3)


def test_crlb_matches_kay_real_tone():
    """Kay (1993) eq. 3.41: var(f) >= 12 / ((2 pi)^2 eta N (N^2-1)) cycles/sample, eta = A^2/(2 sigma^2)."""
    A, sigma, n, fs = 1.0, 0.3, 500, 400.0
    eta = A ** 2 / (2 * sigma ** 2)
    kay = 12 / ((2 * np.pi) ** 2 * eta * n * (n ** 2 - 1)) * fs ** 2
    assert enf.crlb_freq_var(A ** 2 / (4 * sigma ** 2), n, fs) == pytest.approx(kay)


def test_crlb_scales_as_n_cubed():
    a = enf.crlb_freq_var(10.0, 1000, 400.0)
    b = enf.crlb_freq_var(10.0, 2000, 400.0)
    assert a / b == pytest.approx(8.0, rel=1e-2)


def test_stft_enf_recovers_frequency():
    fs = 400.0
    x = _tone(50.03, fs, int(60 * fs))
    e = enf.stft_enf(x, fs, 50.0, 1)
    assert np.allclose(e, 50.03, atol=2e-3)


def test_hilbert_if_recovers_frequency():
    fs = 400.0
    x = _tone(49.98, fs, int(30 * fs))
    e = enf.hilbert_if(x, fs, 50.0)
    assert np.median(np.abs(e[2:-2] - 49.98)) < 1e-3


def test_tone_snr_estimator():
    rng = np.random.default_rng(0)
    fs, n = 400.0, 40000
    sigma = 0.1
    x = _tone(50.0, fs, n) + sigma * rng.standard_normal(n)
    est = enf.tone_snr(x, fs, 50.0)
    true = 1.0 / (4 * sigma ** 2)  # effective real-tone SNR A^2 / (4 sigma^2)
    assert 0.6 * true < est < 1.6 * true


def test_ekf_phase_tracker_frequency_offset():
    fs = 400.0
    x = _tone(50.02, fs, int(60 * fs))[None]
    z = enf.baseband(x, fs, 50.0, out_fs=20.0)
    tr = ekf_phase_tracker(z, 20.0, q_phi=1e-7, q_f=1e-7, q_a=1e-6, r=1e-4)
    assert abs(np.median(tr["f"][0, -200:]) - 0.02) < 2e-3


def test_branch_rl_ekf_identifies_R_L():
    rng = np.random.default_rng(1)
    fs, n = 4000.0, 8000
    t = np.arange(n) / fs
    xM = np.cos(2 * np.pi * 50 * t)
    xq = np.sin(2 * np.pi * 50 * t)
    i = 0.3 * np.cos(2 * np.pi * 50 * t - 0.7) + 0.1 * np.cos(2 * np.pi * 250 * t)
    di = np.gradient(i, 1 / fs)
    R, L = 0.2, 1e-3
    vC = xM - R * i - L * di + 1e-4 * rng.standard_normal(n)
    out = ekf_branch_rl(vC[None], xM[None], xq[None], i[None], di[None], r=1e-8,
                        q=(1e-12, 1e-12, 1e-9, 1e-12))
    g, d, Rh, Lh = out["state"][0, -1]
    assert Rh == pytest.approx(R, abs=0.02)
    assert Lh == pytest.approx(L, abs=2e-4)


def test_two_tone_capture_lemma():
    """Lemma 1: for a<1 the composite phase stays within arcsin(a) of the stronger tone."""
    fs = 400.0
    n = int(120 * fs)
    t = np.arange(n) / fs
    for a in (0.3, 0.8):
        z = np.exp(1j * 2 * np.pi * 50 * t) + a * np.exp(1j * (2 * np.pi * 50.05 * t + 1.0))
        dev = np.angle(z * np.exp(-1j * 2 * np.pi * 50 * t))
        assert np.max(np.abs(dev)) <= np.arcsin(a) + 1e-9
    a = 1.5
    z = np.exp(1j * 2 * np.pi * 50 * t) + a * np.exp(1j * 2 * np.pi * 50.05 * t)
    wind = np.unwrap(np.angle(z))[-1] - np.unwrap(np.angle(z))[0]
    assert wind / (2 * np.pi * 120) == pytest.approx(50.05, abs=0.01)


def test_capacity_monotone_and_inverse():
    caps = [C.capacity_bps(a) for a in (0, 20, 40, 80)]
    assert all(x > y for x, y in zip(caps, caps[1:]))
    a = C.min_attenuation(32.0)
    assert C.capacity_bps(a) == pytest.approx(32.0, rel=1e-3)


def test_spectral_kurtosis_tone_vs_beat():
    fs = 400.0
    n = int(60 * fs)
    x1 = _tone(50.0, fs, n)
    x2 = x1 + 0.8 * _tone(50.05, fs, n, ph=1.0)
    s = spectral_kurtosis_score(np.stack([x1, x2]), fs)
    assert s[0] < -0.9 and s[1] > s[0] + 0.2


def test_cnn_shapes():
    import torch
    m = CNN1D(4)
    y = m(torch.zeros(2, 4, 12000))
    assert y.shape == (2,)


@pytest.mark.skipif(not (ROOT / "artifacts" / "results_summary.json").exists(), reason="benchmarks not run")
def test_results_summary_complete():
    r = json.loads((ROOT / "artifacts" / "results_summary.json").read_text())
    assert r["seeds"] == [42, 101, 202, 303, 404]
    for k in ("nagothu", "cnn1d", "spectral_kurtosis", "ours_full_K3", "crlb_floor"):
        assert k in r["metrics"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "data_provenance.json").exists(), reason="data not downloaded")
def test_provenance_has_hashes():
    p = json.loads((ROOT / "artifacts" / "data_provenance.json").read_text())
    n = 0
    for ds in p["datasets"].values():
        for f in ds["files"].values():
            if "sha256" in f:
                assert len(f["sha256"]) == 64
                n += 1
    assert n > 100


def test_figures_exist_and_are_400dpi():
    from PIL import Image
    names = ["fig1_nuclear_observer_architecture.png", "fig2_crlb_mdr_waterfall.png",
             "fig3_inductive_transient_separation.png", "fig4_shannon_filter_attenuation.png",
             "fig5_ups_inverter_cross_bus_matrix.png"]
    for nm in names:
        p = ROOT / "figures" / nm
        if not p.exists():
            pytest.skip(f"{nm} not generated yet")
        im = Image.open(p)
        dpi = im.info.get("dpi", (0, 0))
        assert round(dpi[0]) == 400
        assert im.getpixel((2, 2))[:3] == (255, 255, 255)
