"""Compare JSON / NPZ artifacts between the repository and the clean rebuild (numeric tolerance)."""
import json
import sys
from pathlib import Path

import numpy as np

A, Bdir = Path(sys.argv[1]), Path(sys.argv[2])
names = sys.argv[3:]


def walk(a, b, path, out, tol=1e-9):
    if isinstance(a, dict):
        if set(a) != set(b):
            out.append((path, "keys differ", sorted(set(a) ^ set(b))[:5]))
        for k in set(a) & set(b):
            walk(a[k], b[k], f"{path}.{k}", out, tol)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, "len", len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, float) or isinstance(b, float):
        if not (a is None or b is None) and not (np.isnan(a) and np.isnan(b)) and abs(a - b) > tol * max(1, abs(a)):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))


for n in names:
    pa, pb = A / n, Bdir / n
    if not pb.exists():
        print(f"{n}: MISSING in rebuild")
        continue
    if n.endswith(".npz"):
        za, zb = np.load(pa), np.load(pb)
        diffs = [k for k in za.files if not np.allclose(za[k], zb[k], equal_nan=True)]
        print(f"{n}: {'IDENTICAL' if not diffs else 'DIFF ' + str(diffs)}")
        continue
    if n.endswith(".tex"):
        same = pa.read_text() == pb.read_text()
        if same:
            print(f"{n}: IDENTICAL")
        else:
            la, lb = pa.read_text().splitlines(), pb.read_text().splitlines()
            d = [(x, y) for x, y in zip(la, lb) if x != y][:6]
            print(f"{n}: DIFF ({len(la)} vs {len(lb)} lines)", d)
        continue
    out = []
    walk(json.loads(pa.read_text()), json.loads(pb.read_text()), "", out)
    print(f"{n}: {'IDENTICAL (tol 1e-9)' if not out else str(len(out)) + ' diffs'}")
    for o in out[:8]:
        print("   ", o)
