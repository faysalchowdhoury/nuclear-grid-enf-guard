#!/usr/bin/env bash
# End-to-end reproduction: data -> Gate 0 -> theory -> benchmarks -> figures -> paper -> tests.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=${PY:-python}

$PY -m data_pipeline.download all
$PY -m data_pipeline.video_rows
$PY -m data_pipeline.download merge
$PY -m experiments.plaid_rl
$PY -m data_pipeline.gate0
$PY -m theory.crlb
$PY -m theory.capacity
$PY -m experiments.run_benchmarks
$PY -m figures.fig1_architecture
$PY -m figures.fig2_waterfall
$PY -m figures.fig3_transient
$PY -m figures.fig4_capacity
$PY -m figures.fig5_coherence
$PY -m paper.make_tables
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex)
$PY -m pytest -q
