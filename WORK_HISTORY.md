# Work history and resume guide

Read this first when resuming. It records what has been done, the current state and the open decisions.
The local working copy was deleted after this push. Everything needed to continue is in this repository,
apart from the raw data (see "Restoring the local environment").

## Timeline

1. **Initial build** (commits `1a7f130`, `c3bf853`).
   - Data pipeline: ENF-WHU plus Zenodo mains WAVs.
   - EKF/wavelet observer.
   - Theory scripts.
   - Five-seed benchmarks E1–E4.
   - Figures 1–5.
   - IEEEtran manuscript.
2. **TIFS revision** (Gates 1–8, Tasks 1–6; included in the commit that adds this file).
   - Authors: Faysal A. Chowdhoury (corresponding) and Lu Sun, RIT.
   - E2–E4 gained `ours_no_scattering` ablation rows.
   - E1 gained matched-PFA miss rates at 1% and 3% (`tab_e1_matched`).
   - A fair SNMP-aware comparator, `cnn1d_K2_fallback`, was added.
   - New experiment E5 (`experiments/e5_optical.py`): a zero-shot, paired optical test on 11 half-open 60 s windows.
   - Cache format: legacy cache hacks were removed and `CACHE_SCHEMA = 2` rejects stale caches.
   - New `experiments/anomaly_audit.py` and `tests/test_protocol.py`.
   - Manuscript updated, with TIFS declarations added.
3. **Independent publication-readiness audit.** Scripts and outputs are in `audit/`.
   - Every reported number was recomputed independently: 0 mismatches (`audit/outputs/verify_report.json`).
   - A clean rebuild reproduced every artifact, table, macro and figure bit-identically (`audit/outputs/clean1_run*.log`).
   - Split and donor isolation hold in all seeds, and the data hashes match.

## Open audit findings (not yet fixed)

### P0 — blocking

1. **Naive replay is missed.** Donor media with no power-line imprint triggers only 8/210 observer alarms on ENF-WHU (single-bus check: 109/210) and 2/110 on E5 (single-bus check: 60/110). The diagnostic is `audit/scripts/media_only.py`. This contradicts:
   - method.tex:38-39 ("checks the media against every arm…");
   - theory.tex:90;
   - discussion.tex:3.
2. **E5 decisions come from the rigidity features, not the optical media features.** Zeroing the media block changes 0 of 165 decisions. E5 therefore validates cross-grid rigidity, not optical processing. Reword discussion.tex:30-33 and abstract.tex:16-17.
3. **`scripts/run_all.sh` omits `python -m experiments.anomaly_audit`.** It must run before `paper.make_tables`. Without it, `\FloorMaxTrialsBelowZ` and `\FloorTwoOhTwoMfive` are undefined and LaTeX fails on a clean checkout.

### P1

- **AUC "seed interval" uses the wrong resampling unit** (run_benchmarks.py:461-464, results.tex:87-88). Recording-level bootstrap CIs overlap in every seed; use a recording-level bootstrap of the AUC difference.
- **E5 Wilson interval with n_eff = 11** (e5_optical.py:160, method.tex:164, results.tex:231). Use window-level Clopper–Pearson (0/11 gives [0, 28.5%]) and disclose window dependence and donor reuse (33 donors / 110 uses, at most 8 per donor).
- **Calibration-threshold uncertainty is not reported.** Bootstrapping the 10 calibration recordings: seed-42 ours −20 dB MDR ranges 52–100%; spectral-kurtosis test PFA reaches 10.7%.
- **`artifacts/gate0_enfwhu.json` is stale.**
  - 65 recordings have a different ρ under the current code; the included set (48) is unchanged.
  - gate0.py:145 writes the cache with `gate0=False`, which makes `test_e5_manifest_provenance_and_isolation` fail spuriously on a clean run.
- **Four artifact tests skip silently on a clean checkout** (test_core.py:137, test_protocol.py:96).
- **Missing related work:** ENF anti-forensics (Chuang, Garg, Wu: TIFS 2013 and CCS 2012), relevant to the "first" claim at intro.tex:31.
- **Abstract wording:**
  - "equally well" should become "comparably";
  - qualify "made no errors" (see P0-1 and P0-2);
  - "CNN matches" applies to E3 only.

### P2

- **Hard-coded values to turn into macros:**
  - results.tex:35 (1.2–2.7×);
  - results.tex:277-278 (6 kb/s–200 Mb/s, ≥190×);
  - Fig. 4 caption "40 windows";
  - CRLB "300 segments".
- **Wording:**
  - results.tex:151: make the RL ablation wording paired;
  - results.tex:127: "more than doubles" holds in the mean only (seed 202 at E2 is 1.87×).
- **method.tex:22** says 4 s windows; E5 uses 8 s.
- **Disclosures and template:**
  - the COI statement (body.tex:26) needs author confirmation;
  - `\markboth{Manuscript draft}` is still in main.tex;
  - there is no funding section.
- **Other:**
  - consider qualifying "Nuclear Facility" in the title, since no plant data were used;
  - document the peak RAM needed;
  - PLAID clip 1705 is non-deterministic but has no effect.

## Decision pending

The recommended fix plan is **Option B**:

- correct the manuscript wording;
- add the `anomaly_audit` step to `run_all.sh`;
- add a naive-replay condition to E1 and E5, reporting the observer alone, the single-bus check alone and an OR-fusion;
- add a recording-level AUC bootstrap and exact Clopper–Pearson bounds for E5;
- fix the gate0 cache.

The alternatives are A (text-only fixes) and C (retrain with no-imprint replays). No option has been authorized yet.

## Standing rules for this project

- **Git identity:** "S M Tanvir Faysal Alam Chowdhoury" / faysalchowdhoury@users.noreply.github.com.
- **Commit messages:** no AI co-author trailers.
- **Data:** use real data only. Never alter results to improve performance, and never remove unfavorable findings.
- **Authors:** Faysal A. Chowdhoury¹,* and Lu Sun², RIT. Corresponding address: smcite@rit.edu.

## Restoring the local environment

```bash
git clone https://github.com/faysalchowdhoury/nuclear-grid-enf-guard.git
cd nuclear-grid-enf-guard
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install -e .[test]   # exact versions used (Python 3.12.9): requirements-lock.txt
bash scripts/run_all.sh   # re-downloads data/ (hash-checked, see data_provenance), rebuilds artifacts/cache/
python -m experiments.anomaly_audit && python -m paper.make_tables   # until P0-3 is fixed
```

`data/` and `artifacts/cache/` are gitignored. They are regenerated by the pipeline; source URLs and SHA-256 hashes are in the data provenance file. The full rebuild takes a few hours. Run it alone, because concurrent jobs caused an out-of-memory failure.
