#!/usr/bin/env bash
# Second pass (after an out-of-memory failure caused by concurrent audit jobs): documented steps from
# run_benchmarks onward, exactly in scripts/run_all.sh order; then the extra anomaly_audit step.
cd "$(dirname "$0")/clean1" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/c/Users/sheel/Downloads/nuclear-grid-enf-guard/.venv/Scripts/python.exe
step() { echo "=== STEP $* ==="; "$@"; echo "=== EXIT $? : $* ==="; }
step $PY -m experiments.run_benchmarks
for f in fig1_architecture fig2_waterfall fig3_transient fig4_capacity fig5_coherence; do step $PY -m figures.$f; done
step $PY -m paper.make_tables
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex > latex_documented.log 2>&1; echo "latex(documented order) exit $?"; grep -E "^! " main.log | sort | uniq -c | head)
step $PY -m pytest -q
echo "=== EXTRA: anomaly_audit (not in run_all.sh) ==="
step $PY -m experiments.anomaly_audit > /dev/null
step $PY -m paper.make_tables
(cd paper && latexmk -C > /dev/null 2>&1; latexmk -pdf -interaction=nonstopmode main.tex > latex_full.log 2>&1; echo "latex(with audit) exit $?"; grep -cE "^! " main.log)
echo "=== ALL DONE ==="
