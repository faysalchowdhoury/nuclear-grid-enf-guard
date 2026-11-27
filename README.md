# nuclear-grid-enf-guard

**Status: work in progress (paused).** Data pipeline, models, theory scripts, two figures and
unit tests are in place. The multi-seed benchmarks, figures 2, 3 and 5, and the manuscript
have **not** been produced yet, so this repository contains no experimental results.

Research code for *Three-Arm Bus Rigidity and Wavelet-Kalman Attestation Against Power-Line
Manipulation of Nuclear Facility Surveillance*.

## What is here

| Path | Contents |
|---|---|
| `data_pipeline/` | `download.py` (ENF-WHU, PLAID 2018, Zenodo ENF Moving Video DB, all real public data, SHA-256 logged); `video_rows.py` (streams a rolling-shutter video and extracts row luminance without storing it); `gate0.py` (sample-rate, rolling-shutter `T_ro`, and coherence feasibility checks) |
| `models/` | `enf.py` (ENF estimation, Hilbert IF, CRLB); `ekf.py` (batched phase-tracker, coupled RL-branch and harmonic-source RL EKFs); `circuit_observer.py` (`WaveletRLObserver`: three-arm rigidity, kymatio scattering of RL innovations, Neyman-Pearson verifier; no PINNs); `baselines.py` (Nagothu-style single-bus, 1D-CNN, spectral kurtosis) |
| `theory/` | `crlb.py` (CRLB verified on real carriers and real noise); `capacity.py` (2-30 MHz covert PLC Shannon capacity and minimum filter attenuation) |
| `experiments/` | `trials.py` (three-arm trial construction); `plaid_rl.py` (R, L identification from real PLAID V/I); `run_benchmarks.py` (E1-E4, seeds 42/101/202/303/404) |
| `figures/` | Fig. 1 (architecture) and Fig. 4 (capacity/nomogram) are generated; 2, 3 and 5 still need to be written |
| `artifacts/` | `data_provenance.json`, `gate0_enfwhu.json`, `plaid_rl_fits.json`, `theory_capacity.json` |

## Data and honesty notes

* Every carrier is a real recording; see `artifacts/data_provenance.json`.
* **Modelled components:** the attack waveform is a *real* donor mains recording that is
  scaled and added. The online-UPS arm is a PLL/crystal model driven by the real main-bus
  phase, because no public online-UPS recordings exist. The 2-30 MHz capacity analysis uses
  published empirical noise and cable models, because no plant noise floor is public.
* No nuclear-plant data was used. ENF-WHU (campus, 50 Hz), PLAID (US homes, 60 Hz) and the
  Zenodo video DB (Spain, 50 Hz) serve as stand-ins.
* Gate 0: 48 of 130 ENF-WHU recordings pass the media-ENF presence test (rho >= 0.5).

## Reproduce (so far)

```bash
python -m venv .venv && .venv/Scripts/pip install -e .[test]
python -m data_pipeline.download all
python -m data_pipeline.video_rows
python -m experiments.plaid_rl
python -m theory.capacity
python -m figures.fig1_architecture && python -m figures.fig4_capacity
pytest
```
