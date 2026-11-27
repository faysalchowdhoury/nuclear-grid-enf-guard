"""Stream a real rolling-shutter video from Zenodo and extract per-row luminance.

The MP4 (2.7 GB) is never written to disk.  One HTTP pass feeds three consumers:

1. a SHA-256 / MD5 hasher (the MD5 is checked against Zenodo's published value),
2. ``ffmpeg`` decoding video -> per-row mean luminance (gray16, width averaged
   down to ``COLS`` columns with area filtering, all 720 rows preserved, frames
   passed through with their original presentation timestamps -- no
   frame-rate conversion, which would destroy rolling-shutter timing),
3. ``ffmpeg`` decoding the audio track -> mono float32 at 1 kHz.

Outputs in ``data/processed/video/<stem>/``: ``rows.npy`` (n_frames x 720 x COLS,
uint16), ``pts.npy`` (frame timestamps, s), ``audio_1k.npy``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import requests

from data_pipeline.download import PROC, ZENODO_REC, load_prov, save_prov

COLS = 4
H, W = 720, 1280
# Static-scene video and the mains recording that overlaps it (start 13 s later).
DEFAULT_VIDEO = "MOV1_20190505_110016A.mp4"
DEFAULT_REF = "74852a0e021cL_tensiunator3_20190505_110029.wav"


def run(video: str) -> None:
    url = f"https://zenodo.org/api/records/{ZENODO_REC}/files/{video}/content"
    out = PROC / "video" / Path(video).stem
    out.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise SystemExit("ffmpeg is required")
    audio_path = out / "audio_1k.f32"
    cmd = [ff, "-hide_banner", "-nostats", "-i", "pipe:0",
           "-map", "0:v:0", "-fps_mode", "passthrough",
           "-vf", f"showinfo,format=gray16le,scale={COLS}:{H}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "gray16le", "pipe:1",
           "-map", "0:a:0", "-ac", "1", "-ar", "1000", "-f", "f32le", "-y", str(audio_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sha, md5 = hashlib.sha256(), hashlib.md5()
    nbytes = [0]

    def feed():
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                sha.update(chunk)
                md5.update(chunk)
                nbytes[0] += len(chunk)
                try:
                    p.stdin.write(chunk)
                except BrokenPipeError:
                    break
        p.stdin.close()

    pts: list[float] = []

    def err():
        pat = re.compile(rb"pts_time:\s*([0-9.]+)")
        for line in p.stderr:
            m = pat.search(line)
            if m and b"Parsed_showinfo" in line:
                pts.append(float(m.group(1)))

    frames: list[np.ndarray] = []

    def rd():
        fsz = H * COLS * 2
        while True:
            b = p.stdout.read(fsz)
            if len(b) < fsz:
                break
            frames.append(np.frombuffer(b, dtype="<u2").reshape(H, COLS).copy())

    ts = [threading.Thread(target=f, daemon=True) for f in (feed, err, rd)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    p.wait()
    rows = np.stack(frames)
    n = min(len(pts), len(rows))
    np.save(out / "rows.npy", rows[:n])
    np.save(out / "pts.npy", np.asarray(pts[:n]))
    audio = np.fromfile(audio_path, dtype="<f4")
    np.save(out / "audio_1k.npy", audio)
    audio_path.unlink()

    meta = requests.get(f"https://zenodo.org/api/records/{ZENODO_REC}", timeout=60).json()
    zmd5 = next(f["checksum"][4:] for f in meta["files"] if f["key"] == video)
    ok = md5.hexdigest() == zmd5
    prov = load_prov()
    e = prov["datasets"]["ENF-Moving-Video-DB"]["files"]
    e[video] = {"url": url, "sha256": sha.hexdigest(), "zenodo_md5": zmd5, "md5_verified": ok,
                "bytes": nbytes[0], "frames_decoded": int(n), "resolution": [W, H],
                "processing": f"streamed (not stored); rows width-averaged to {COLS} cols (gray16, "
                              "area filter), original PTS kept (fps_mode passthrough); audio 1 kHz mono"}
    save_prov(prov, "ENF-Moving-Video-DB")
    print(json.dumps({"frames": int(n), "audio_s": audio.size / 1000, "md5_ok": ok}))
    if not ok:
        raise SystemExit("MD5 mismatch against Zenodo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=DEFAULT_VIDEO)
    run(ap.parse_args().video)
