"""Download and compact the real public datasets used in this study.

Datasets (all real recordings; nothing here is generated):

* ENF-WHU (MIT licence, Hua et al., IEEE TIFS 2021) -- 130 real audio recordings
  (H1, 8 kHz) with simultaneously captured mains reference (H1_ref, 400 Hz) and
  real recordings that carry no ENF (H0).
* ENF Moving Video Database (CC-BY-4.0, Zenodo 10.5281/zenodo.3549379) -- real
  rolling-shutter smartphone videos and simultaneously captured mains voltage
  (1 kHz).  Video decoding is done in ``video_rows.py`` by streaming.
* PLAID 2018 (CC-BY-4.0, figshare 10.6084/m9.figshare.10084619) -- real 30 kHz
  voltage/current of plug loads including induction-motor appliances.

Because local disk space is limited, large originals are streamed through
memory, hashed (SHA-256 of the exact bytes received) and stored only in a
decimated/compact form under ``data/processed``.  Every file's URL, licence and
hash is appended to ``artifacts/data_provenance.json``.

Usage::

    python -m data_pipeline.download all
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

from data_pipeline.http_range import HTTPRangeFile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROV = ROOT / "artifacts" / "data_provenance.json"

ENFWHU_REPO = "ghua-ac/ENF-WHU-Dataset"
ENFWHU_RAW = f"https://raw.githubusercontent.com/{ENFWHU_REPO}/master/ENF-WHU-Dataset"
ZENODO_REC = "3549379"
PLAID_ARTICLE = "10084619"
PLAID_SUBMETERED = "https://ndownloader.figshare.com/files/18183113"
PLAID_META = "https://ndownloader.figshare.com/files/19812581"

ENF_FS = 400  # common processed rate for ENF-WHU channels (matches H1_ref)

PLAID_INDUCTIVE = ["Air Conditioner", "Fridge", "Fan", "Washing Machine", "Vacuum"]
PLAID_RESISTIVE = ["Hairdryer", "Heater", "Incandescent Light Bulb"]
PLAID_N_INDUCTIVE = 24
PLAID_N_RESISTIVE = 12

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "nuclear-grid-enf-guard-research/0.1"


# --------------------------------------------------------------------------- utils
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(url: str, retries: int = 5) -> bytes:
    for k in range(retries):
        try:
            r = SESSION.get(url, timeout=300)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:  # pragma: no cover - network
            if k == retries - 1:
                raise
            print(f"  retry {k + 1} {url}: {e}", file=sys.stderr)
            time.sleep(2 * (k + 1))
    raise RuntimeError("unreachable")


PARTS = ROOT / "artifacts" / "provenance_parts"


def load_prov() -> dict:
    """Provenance is kept as one part file per dataset (so downloaders can run in
    parallel) and merged into ``artifacts/data_provenance.json`` by :func:`merge`."""
    ds = {}
    if PROV.exists():
        ds.update(json.loads(PROV.read_text()).get("datasets", {}))
    for f in sorted(PARTS.glob("*.json")) if PARTS.exists() else []:
        ds[f.stem] = json.loads(f.read_text())
    return {"datasets": ds}


def save_prov(p: dict, key: str | None = None) -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    for k, v in p["datasets"].items():
        if key is None or k == key:
            (PARTS / f"{k}.json").write_text(json.dumps(v, indent=1))


MODELLED = {
    "attack_imprint": "Synthesised by definition: the real H1_ref mains recording that accompanies the "
                      "replayed (donor) recording, scaled to the injection SNR and added to the attacked arm.",
    "ups_arm": "No public online-UPS recordings exist. Synchronised mode: type-2 PLL (wn = 2*pi*0.2 rad/s, "
               "zeta = 0.707) driven by the real main-bus phase; battery mode: free-running crystal "
               "(|offset| <= 50 ppm). Real ENF-WHU H0 noise is added.",
    "plc_capacity": "Analytical: Esmailian et al. (2003) indoor noise model, Zimmermann-Dostert (2002) cable "
                    "loss, HomePlug-AV/EN 50561 transmit mask; no recordings of the 2-30 MHz band were used.",
    "motor_time_scaling": "Real PLAID currents re-interpreted at 25 kHz (60->50 Hz time scaling, amplitudes "
                          "unchanged) and dropped across R, L identified from PLAID V/I.",
}


def merge(modelled: dict | None = None) -> None:
    p = load_prov()
    old = json.loads(PROV.read_text()) if PROV.exists() else {}
    out = {"generated_by": "data_pipeline/download.py + data_pipeline/video_rows.py",
           "policy": "All benchmark carriers are real public recordings. sha256 is computed over the "
                     "exact bytes received from the listed URL (for streamed/zip members: the "
                     "member or full stream). Components that are modelled rather than recorded "
                     "are listed under modelled_components.",
           "datasets": p["datasets"],
           "modelled_components": modelled or MODELLED}
    PROV.write_text(json.dumps(out, indent=1))


def decimate(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    g = gcd(fs_in, fs_out)
    return resample_poly(x.astype(np.float64), fs_out // g, fs_in // g).astype(np.float32)


# --------------------------------------------------------------------------- ENF-WHU
def _gh_listing(sub: str) -> list[str]:
    r = SESSION.get(
        f"https://api.github.com/repos/{ENFWHU_REPO}/git/trees/HEAD?recursive=1", timeout=120
    )
    r.raise_for_status()
    pre = f"ENF-WHU-Dataset/{sub}/"
    return sorted(
        t["path"][len(pre):]
        for t in r.json()["tree"]
        if t["type"] == "blob" and t["path"].startswith(pre) and t["path"].endswith(".wav")
    )


def enfwhu() -> None:
    out = PROC / "enfwhu"
    out.mkdir(parents=True, exist_ok=True)
    prov = load_prov()
    entry = prov["datasets"].setdefault(
        "ENF-WHU",
        {
            "citation": "G. Hua, H. Liao, H. Zhang, D. Ye, J. Ma, 'Robust ENF Estimation Based on "
            "Harmonic Enhancement and Maximum Weight Clique', IEEE TIFS 16:3874-3887, 2021, "
            "doi:10.1109/TIFS.2021.3099697",
            "source": f"https://github.com/{ENFWHU_REPO}",
            "license": "MIT",
            "grid": "China (50 Hz nominal), Wuhan University campus",
            "processing": f"audio decimated to {ENF_FS} Hz with polyphase anti-alias filter; "
            "H1_ref kept at native 400 Hz; sha256 refers to the original downloaded bytes",
            "files": {},
        },
    )

    def job(sub_name: tuple[str, str]):
        sub, name = sub_name
        key = f"{sub}/{name}"
        dst = out / sub / (Path(name).stem + ".npy")
        if dst.exists() and key in entry["files"]:
            return key, entry["files"][key]
        url = f"{ENFWHU_RAW}/{sub}/{name}"
        b = fetch(url)
        x, fs = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        x = x[:, 0]
        if fs != ENF_FS:
            x = decimate(x, fs, ENF_FS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, x)
        return key, {"url": url, "sha256": sha256(b), "bytes": len(b), "fs_native": fs,
                     "fs_processed": ENF_FS, "n_processed": int(x.size)}

    jobs = [(s, n) for s in ("H1_ref", "H1", "H0") for n in _gh_listing(s)]
    print(f"ENF-WHU: {len(jobs)} files")
    with ThreadPoolExecutor(8) as ex:
        for i, (k, v) in enumerate(ex.map(job, jobs)):
            entry["files"][k] = v
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)} {k}", flush=True)
                save_prov(prov, "ENF-WHU")
    save_prov(prov, "ENF-WHU")


# --------------------------------------------------------------------------- Zenodo video DB
def zenodo_wavs() -> None:
    out = RAW / "zenodo_enf_video"
    out.mkdir(parents=True, exist_ok=True)
    meta = SESSION.get(f"https://zenodo.org/api/records/{ZENODO_REC}", timeout=120).json()
    prov = load_prov()
    entry = prov["datasets"].setdefault(
        "ENF-Moving-Video-DB",
        {
            "citation": "S. Fernandez-Menduina, F. Perez-Gonzalez, 'ENF Moving Video Database', "
            "Zenodo, 2019, doi:10.5281/zenodo.3549379",
            "source": f"https://zenodo.org/records/{ZENODO_REC}",
            "license": meta["metadata"].get("license", {}).get("id", "cc-by-4.0"),
            "grid": "Spain (50 Hz nominal, Continental Europe synchronous area)",
            "files": {},
        },
    )
    for f in meta["files"]:
        key = f["key"]
        if key.endswith(".wav"):
            dst = out / key
            b = dst.read_bytes() if dst.exists() else fetch(f["links"]["self"])
            dst.write_bytes(b)
            md5 = hashlib.md5(b).hexdigest()
            assert "md5:" + md5 == f["checksum"], f"md5 mismatch for {key}"
            entry["files"][key] = {"url": f["links"]["self"], "sha256": sha256(b), "zenodo_md5": md5,
                                   "bytes": len(b)}
        else:
            entry["files"].setdefault(key, {"url": f["links"]["self"], "zenodo_md5": f["checksum"][4:],
                                            "bytes": f["size"], "note": "not downloaded"})
    save_prov(prov, "ENF-Moving-Video-DB")
    print("Zenodo mains wavs:", sum(k.endswith('.wav') for k in entry["files"]))


# --------------------------------------------------------------------------- PLAID
def _select_plaid(meta: dict) -> list[str]:
    sel = []
    for types, n in ((PLAID_INDUCTIVE, PLAID_N_INDUCTIVE), (PLAID_RESISTIVE, PLAID_N_RESISTIVE)):
        for t in types:
            ids = sorted((int(k) for k, v in meta.items()
                          if v["appliance"]["type"] == t and v["appliance"].get("status") == "off-on"))
            if not ids:
                ids = sorted(int(k) for k, v in meta.items() if v["appliance"]["type"] == t)
            idx = np.linspace(0, len(ids) - 1, min(n, len(ids))).round().astype(int)
            sel += [str(ids[i]) for i in idx]
    return sel


def plaid() -> None:
    out = PROC / "plaid"
    out.mkdir(parents=True, exist_ok=True)
    mb = fetch(PLAID_META)
    meta = json.loads(mb)
    (out / "metadata_submetered.json").write_bytes(mb)
    art = SESSION.get(f"https://api.figshare.com/v2/articles/{PLAID_ARTICLE}", timeout=60).json()
    zmd5 = next(f["computed_md5"] for f in art["files"] if f["name"] == "submetered.zip")
    prov = load_prov()
    entry = prov["datasets"].setdefault(
        "PLAID-2018-submetered",
        {
            "citation": "R. Medico et al., 'A voltage and current measurement dataset for plug load "
            "appliance identification in households', Scientific Data 7:49, 2020, "
            "doi:10.1038/s41597-020-0389-7; figshare doi:10.6084/m9.figshare.10084619",
            "source": f"https://figshare.com/articles/dataset/{PLAID_ARTICLE}",
            "archive_url": PLAID_SUBMETERED,
            "archive_md5_figshare": zmd5,
            "metadata_url": PLAID_META,
            "metadata_sha256": sha256(mb),
            "license": art["license"]["name"],
            "grid": "USA (60 Hz nominal), 30 kHz sampling",
            "processing": "selected CSV members extracted via HTTP range requests; sha256 is of "
            "each extracted CSV member; stored as float32 (current A, voltage V)",
            "files": {},
        },
    )
    sel = _select_plaid(meta)
    z = zipfile.ZipFile(HTTPRangeFile(PLAID_SUBMETERED, SESSION, block=1 << 19))
    names = {Path(n).stem: n for n in z.namelist() if n.endswith(".csv")}
    for i, pid in enumerate(sel):
        dst = out / f"{pid}.npz"
        if dst.exists() and pid in entry["files"]:
            continue
        b = z.read(names[pid])
        arr = np.loadtxt(io.BytesIO(b), delimiter=",", dtype=np.float32)
        app = meta[pid]["appliance"]
        np.savez_compressed(dst, i=arr[:, 0], v=arr[:, 1], fs=30000, type=app["type"],
                            status=app.get("status", ""), location=meta[pid].get("location", ""))
        entry["files"][pid] = {"member": names[pid], "sha256": sha256(b), "type": app["type"],
                               "status": app.get("status", ""), "location": meta[pid].get("location", "")}
        if i % 10 == 0:
            print(f"  PLAID {i}/{len(sel)} {pid} {app['type']}", flush=True)
            save_prov(prov, "PLAID-2018-submetered")
    save_prov(prov, "PLAID-2018-submetered")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["enfwhu", "zenodo", "plaid", "all", "merge"])
    a = ap.parse_args()
    if a.what == "merge":
        merge()
        return
    if a.what in ("zenodo", "all"):
        zenodo_wavs()
    if a.what in ("plaid", "all"):
        plaid()
    if a.what in ("enfwhu", "all"):
        enfwhu()


if __name__ == "__main__":
    main()
