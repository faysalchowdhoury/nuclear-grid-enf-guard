# nuclear-grid-enf-guard

Code, data pipeline, figures and manuscript for

> **Three-Arm Bus Rigidity and Wavelet-Kalman Attestation Against Power-Line Manipulation of
> Nuclear Facility Surveillance**: Faysal A. Chowdhoury and Lu Sun

Electrical-network-frequency (ENF) authentication of camera footage compares the ENF in the video
with the ENF on the camera's own power branch. An adversary who can reach that branch, for example
through a covert 2–30 MHz power-line command channel driving load modulation, can imprint the ENF
of replayed footage on it, and the check passes. This repository studies a verifier that
measures **three** electrical arms (main plant bus, camera PoE branch, online UPS) and treats their
pairwise phase differences as a rigid triangle.

* **Theory** (`theory/`, `paper/sections/theory.tex`): a capture lemma, the three-arm rigidity
  theorem (contradiction, localisation, and why two arms cannot work), the CRLB that sets the
  thresholds, and the covert-PLC Shannon capacity with the filter attenuation that closes it.
* **Observer** (`models/circuit_observer.py`): per-arm phase EKFs, a coupled RL-branch EKF
  (`L di/dt + R i = Δv`), 1D wavelet scattering (kymatio) of its innovation, and a Neyman–Pearson
  verifier. There are no PINNs and no neural network in the signal path.
* **Baselines** (`models/baselines.py`): single-bus ENF correlation (Nagothu-style), an
  unstructured 1D-CNN and a spectral-kurtosis detector.

All results, figures and table entries are generated from `artifacts/*.json`. The paper's numbers
are `\input` from `paper/generated/`, which `paper/make_tables.py` writes.

## Data (real recordings only)

| Dataset | Licence | Used for |
|---|---|---|
| ENF-WHU (Hua et al., TIFS 2021) | MIT | mains references → bus arms; audio → media; ENF-free recordings → real sensor noise |
| ENF Moving Video Database (Zenodo 10.5281/zenodo.3549379) | CC-BY-4.0 | rolling-shutter video + simultaneous mains → Gate 0 timing/coherence check; E5 zero-shot optical replay evaluation (11 non-overlapping 60 s windows, manifest in `artifacts/e5_manifest.json`) |
| PLAID 2018 (Medico et al., Sci. Data 2020) | CC-BY-4.0 | real induction-motor inrush V/I → R, L identification, motor-start stress |

`artifacts/data_provenance.json` lists every file's URL, licence and SHA-256. The large originals
are streamed through memory and only decimated arrays are kept. The 2.7 GB video is decoded to row
luminance in a single HTTP pass, and its MD5 is checked against Zenodo.

**Modelled, not recorded** (stated in the paper as well):
1. The attack imprint is a *real* donor mains recording scaled to the injection SNR.
2. The online-UPS arm is a PLL/crystal model driven by the real main-bus phase, because no public
   online-UPS recordings exist.
3. The 2–30 MHz capacity analysis uses published empirical noise and cable models.

No nuclear-plant data were used.

## Layout

```
data_pipeline/  download.py (ENF-WHU, PLAID, Zenodo, SHA-256), video_rows.py (streamed rolling-shutter
                extraction), gate0.py (sample rates, T_ro estimation, coherence), http_range.py
models/         enf.py, ekf.py (batched EKFs), circuit_observer.py (WaveletRLObserver), baselines.py
theory/         crlb.py (CRLB on real carriers), capacity.py (covert PLC capacity, A_min)
experiments/    trials.py (three-arm trials), plaid_rl.py (R, L identification), e5_optical.py (E5 windows,
                optical ENF, paired specs), run_benchmarks.py (E1-E5)
figures/        fig1..fig5 scripts and 400-dpi PNGs (white background, Times New Roman)
paper/          main.tex, sections/, references.bib, make_tables.py, generated/, main.pdf
tests/          pytest suite
scripts/        run_all.sh (end-to-end)
```

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install -e .[test]
bash scripts/run_all.sh            # or: docker build -t enf-guard . && docker run --rm -v "$PWD:/work" enf-guard
```

Seeds: 42, 101, 202, 303, 404. `OPENBLAS_NUM_THREADS=1` is recommended on machines with little
free memory.

## Honest limitations

* ENF-WHU media ENF is weak for many recordings: only 48/130 pass the Gate 0 presence test, so each
  seed's test split covers about 14 recordings.
* The UPS arm is modelled, and the bus arms come from a campus grid and residential appliances, not
  from a plant.
* E5 uses one 663 s video/mains pair: 11 optical windows are the unit of evidence, and the five
  seeds only re-draw donors and sensor noise. It is a controlled replay injection on real optical
  ENF, not a physical camera compromise, and donor media is audio ENF (ENF-WHU has no video).
* A 50 Hz imprint is nearly collinear with 50 Hz branch current. With the commissioning prior the
  RL-EKF still absorbs part of the imprint during motor running (Fig. 3d).
