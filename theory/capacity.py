"""Frequency-selective Shannon capacity of a covert 2-30 MHz PLC command channel and the
minimum power-line filter attenuation that defeats it.

    C(A) = int_{2 MHz}^{30 MHz} log2( 1 + S(f) |H(f)|^2 10^{-A/10} / N(f) ) df

* S(f): attacker transmit PSD.  Nominal: the HomePlug-AV / EN 50561-1 in-band limit
  (-50 dBm/Hz); an unconstrained covert transmitter (-30 dBm/Hz) is also evaluated.
* |H(f)|^2: Zimmermann-Dostert cable loss exp(-2 (a0 + a1 f^k) d) with a0 = 0,
  a1 = 7.8e-10 s/m, k = 1 (IEEE Trans. Commun. 50(4), 2002) plus a fixed branch/coupling
  loss L_c.
* N(f): measured-model indoor background noise (Esmailian, Kschischang & Gulak,
  Int. J. Commun. Syst. 16:381-400, 2003): N(f) = -145 + 53.23 f_MHz^-0.337 dBm/Hz, and a
  +20 dB "industrial switching" variant representing heavy-drive plant buses.

NOTE: these are published empirical models evaluated analytically -- no measured plant
noise floor is publicly available, and the 2-30 MHz band cannot be observed in the
<= 15 kHz recordings used elsewhere in this repository.

The covert command load needed to steer an ENF imprint is modest: one 16-bit phase/frequency
set-point per second plus framing, R_cmd ~ 32 bit/s.  The minimum filter attenuation
A_min solves C(A_min) = R_cmd.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

F = np.linspace(2e6, 30e6, 5601)
A1 = 7.8e-10


def noise_dbm_hz(f, industrial_db: float = 0.0):
    return -145.0 + 53.23 * (f / 1e6) ** -0.337 + industrial_db


def channel_db(f, d_m: float, coupling_db: float = 20.0):
    return 8.686 * A1 * f * d_m + coupling_db


def snr_lin(f, A_db, tx_dbm_hz=-50.0, d_m=100.0, industrial_db=0.0, coupling_db=20.0):
    return 10 ** ((tx_dbm_hz - channel_db(f, d_m, coupling_db) - A_db - noise_dbm_hz(f, industrial_db)) / 10)


def capacity_bps(A_db, **kw) -> float:
    return float(np.trapezoid(np.log2(1 + snr_lin(F, A_db, **kw)), F))


def capacity_density(A_db, **kw):
    return np.log2(1 + snr_lin(F, A_db, **kw))


def min_attenuation(r_cmd: float = 32.0, **kw) -> float:
    g = lambda A: np.log10(capacity_bps(A, **kw) + 1e-300) - np.log10(r_cmd)
    return float(brentq(g, -50, 400))


def main():
    out = {"band_hz": [2e6, 30e6], "r_cmd_bps": 32.0, "models": {}}
    scen = {
        "regulated_tx_residential_noise": dict(tx_dbm_hz=-50.0, industrial_db=0.0),
        "regulated_tx_industrial_noise": dict(tx_dbm_hz=-50.0, industrial_db=20.0),
        "unconstrained_tx_residential_noise": dict(tx_dbm_hz=-30.0, industrial_db=0.0),
        "unconstrained_tx_industrial_noise": dict(tx_dbm_hz=-30.0, industrial_db=20.0),
    }
    for name, kw in scen.items():
        rows = {}
        for d in (10, 50, 100, 200, 400):
            rows[str(d)] = {"C0_bps": capacity_bps(0.0, d_m=d, **kw),
                            "A_min_db": min_attenuation(d_m=d, **kw)}
        out["models"][name] = rows
    # closed-form check: for large A, C ~ 10^{-A/10}/ln2 * int S/N df  => A_min ~ linear in log
    kw = scen["regulated_tx_residential_noise"]
    lin = float(np.trapezoid(snr_lin(F, 0.0, d_m=100, **kw), F) / np.log(2))
    out["low_snr_closed_form_A_min_db_d100"] = 10 * np.log10(lin / 32.0)
    ART.mkdir(exist_ok=True)
    (ART / "theory_capacity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
