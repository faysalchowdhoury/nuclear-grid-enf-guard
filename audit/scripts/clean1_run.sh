#!/usr/bin/env bash
# Clean-copy reproduction of scripts/run_all.sh (network download steps omitted: data/ copied).
cd "$(dirname "$0")/clean1" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/c/Users/sheel/Downloads/nuclear-grid-enf-guard/.venv/Scripts/python.exe
step() { echo "=== STEP $* ==="; "$@"; echo "=== EXIT $? : $* ==="; }
step $PY -m data_pipeline.download merge
step $PY -m experiments.plaid_rl
step $PY -m data_pipeline.gate0
step $PY -m theory.crlb
step $PY -m theory.capacity
# stale-cache rejection test: an old-schema cache must be refused, not migrated
mkdir -p artifacts/cache
$PY -c "import numpy as np; np.savez('artifacts/cache/seed42.npz', fit=np.array({'X': np.zeros((2, 173))}, dtype=object))"
step $PY -m experiments.run_benchmarks --seeds 42
mkdir -p stale_test && mv artifacts/cache/seed42.npz stale_test/
step $PY -m experiments.run_benchmarks
for f in fig1_architecture fig2_waterfall fig3_transient fig4_capacity fig5_coherence; do step $PY -m figures.$f; done
step $PY -m paper.make_tables
(cd paper && step latexmk -pdf -interaction=nonstopmode main.tex > latex_documented.log 2>&1; echo "latex exit $?")
step $PY -m pytest -q
echo "=== ALL DONE ==="
