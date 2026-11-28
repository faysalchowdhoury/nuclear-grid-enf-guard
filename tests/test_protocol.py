"""Regression tests for the evaluation protocol: recording-level isolation, matched-PFA
reporting, the E5 window allocation / paired design, and the E5 manifest.

Waveforms here are deterministic unit-test fixtures, never benchmark data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import e5_optical as E5
from experiments import trials as T
from experiments.run_benchmarks import auc, mdr_at_test_pfa
from models import enf
from models.baselines import K2_CHANNELS, CHANNELS, nagothu_single_bus_score
from models.circuit_observer import media_enf_trace

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 101, 202, 303, 404]


def test_split_is_recording_level_and_disjoint():
    for s in SEEDS:
        fit, cal, test = T.split(48, s)
        assert not (set(fit) & set(cal)) and not (set(fit) & set(test)) and not (set(cal) & set(test))
        assert sorted(fit + cal + test) == list(range(48))


def test_mdr_at_test_pfa_separable_and_interpolated():
    s0 = np.arange(100, dtype=float)          # 100 clean scores 0..99
    assert mdr_at_test_pfa(s0, s0 + 1000, 0.01) == 0.0
    assert mdr_at_test_pfa(s0, s0 - 1000, 0.01) == 1.0
    # attack scores equal to the clean ones: ROC is the diagonal, so MDR = 1 - PFA
    assert mdr_at_test_pfa(s0, s0.copy() + 0.5, 0.03) == pytest.approx(0.97, abs=0.011)
    assert auc(s0, s0 + 1000) == 1.0


def test_e5_windows_are_eleven_disjoint_half_open_and_inside_overlap():
    assert E5.WINDOWS == [(60 * k, 60 * k + 60) for k in range(11)]
    assert E5.check_disjoint()
    assert not E5.check_disjoint([(0, 60), (59, 120)])
    # last optical frame of the last window ends inside the matched 663 s span
    last_frame_end = E5.WINDOWS[-1][0] + E5.N_FRAMES - 1 + E5.MEDIA_WIN_S
    assert last_frame_end <= 663 + 3
    assert E5.N_FRAMES == 53


def _fake_recs(n):
    return [T.Recording(f"r{i}", np.zeros(T.N * 2, np.float32), np.zeros(T.N * 2, np.float32), 1, 0.9)
            for i in range(n)]


def test_e5_specs_paired_with_test_split_donors():
    recs = _fake_recs(48)
    for s in SEEDS:
        _, _, test = T.split(48, s)
        sp = E5.make_specs(test, recs, s)
        assert len(sp) == 11 * 3
        assert {x["donor"] for x in sp if x["y"] == 1} <= set(test)
        for k in range(11):
            grp = [x for x in sp if x["window"] == k]
            assert [x["y"] for x in grp] == [0, 1, 1] and {x["pair_id"] for x in grp} == {f"w{k:02d}"}
            assert sorted(x["snr"] for x in grp if x["y"] == 1) == [0, 10]
        assert sp == E5.make_specs(test, recs, s)  # deterministic per seed


def test_wilson_interval():
    lo, hi = E5.wilson(0.0, 11)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.2 < hi < 0.3
    lo, hi = E5.wilson(0.5, 11)
    assert lo < 0.5 < hi and hi - lo > 0.4


def test_precomputed_media_enf_overrides_waveform():
    fs, n = 400.0, 24000
    t = np.arange(n) / fs
    media = np.stack([np.cos(2 * np.pi * 50.02 * t), np.zeros(n)])
    pre = np.full((2, 53), np.nan)
    pre[1] = 49.98
    me = media_enf_trace({"media": media, "h_media": np.ones(2, int), "media_enf": pre}, fs)
    assert me.shape == (2, 53)
    assert np.allclose(me[0], 50.02, atol=2e-3) and np.allclose(me[1], 49.98)
    # the single-bus baseline must use the same override
    br = np.stack([np.cos(2 * np.pi * 50.0 * t)] * 2)
    s = nagothu_single_bus_score(media, br, fs, media_enf=pre)
    assert np.isfinite(s).all()


def test_k2_cnn_channels_exclude_ups():
    assert [CHANNELS[i] for i in K2_CHANNELS] == ["M", "C", "media"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "e5_manifest.json").exists(), reason="E5 not run")
def test_e5_manifest_provenance_and_isolation():
    man = json.loads((ROOT / "artifacts" / "e5_manifest.json").read_text())
    prov = json.loads((ROOT / "artifacts" / "data_provenance.json").read_text())
    files = prov["datasets"]["ENF-Moving-Video-DB"]["files"]
    assert man["optical_source"]["sha256"] == files[E5.VIDEO_FILE]["sha256"]
    assert man["mains_source"]["sha256"] == files[E5.MAINS]["sha256"]
    assert man["optical_source"]["trace_sha256"] == E5.sha256(E5.OPT_CACHE)
    assert man["windows_disjoint"] and len(man["windows"]) == 11
    assert man["seeds"] == SEEDS
    assert len(man["trials"]) == 11 * 3 * len(SEEDS)
    g0 = json.loads((ROOT / "artifacts" / "gate0_enfwhu.json").read_text())
    n_inc = g0["n_included"]
    recs_ids = sorted(k for k in g0["per_recording"] if k not in g0["excluded"])
    for s in SEEDS:
        _, _, test = T.split(n_inc, s)
        test_ids = {recs_ids[i] for i in test}
        donors = {t["donor_rid"] for t in man["trials"] if t["seed_run"] == s and t["y"] == 1}
        assert donors <= test_ids, f"seed {s}: E5 donor outside the held-out test split"
    for t in man["trials"]:
        assert t["interval_s"] in [list(w) for w in E5.WINDOWS]


@pytest.mark.skipif(not (ROOT / "artifacts" / "results_summary.json").exists(), reason="benchmarks not run")
def test_results_summary_has_revision_rows():
    r = json.loads((ROOT / "artifacts" / "results_summary.json").read_text())
    M = r["metrics"]
    for key in ("1.0", "3.0", "3.0_norl"):
        assert "ours_no_scattering" in M["E2_motor"][key]
    for k in ("cnn1d_sync_trained", "cnn1d_K2_fallback", "ours_no_scattering_sync_trained",
              "ours_no_scattering_K2_fallback", "ours_no_scattering_recalibrated"):
        assert k in M["E3_ups_battery"]
    assert "ours_no_scattering" in M["E4_attack_main_bus"]
    assert "mdr_at_pfa1_-20" in M["ours_full_K3"] and "mdr_at_pfa3_-20" in M["nagothu"]
    e5 = r["E5_video_optical"]
    assert e5["n_optical_windows"] == 11 and e5["n_seeds"] == 5 and e5["n_trials"] == 165
    assert e5["n_paired_conditions"] == 3
