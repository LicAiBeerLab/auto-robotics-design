#!/usr/bin/env bash
# Execute one of the apps/ notebooks headless with papermill, on a reduced copy:
# NB_NAME (default optimization, the README example; or first_optimization_setup),
# NB_POP (population, default 8), NB_GEN (generations, default 2),
# NB_TOPOLOGIES (preset list for first_optimization_setup, default 0), 1 process.
# The upstream sizes are 50 x 30 (optimization) and 64 x 50 on 8 processes
# (first_optimization_setup). The executed notebook is written to $NB_OUT
# (default: a new temporary folder).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${NB_NAME:-optimization}"
OUT="${NB_OUT:-$(mktemp -d)}"
mkdir -p "$OUT"
python docker/reduce_notebook.py "apps/${NAME}.ipynb" "$OUT/${NAME}_reduced.ipynb" \
    --topologies "${NB_TOPOLOGIES:-0}" --pop "${NB_POP:-8}" --gen "${NB_GEN:-2}"
status=0
# Notebooks use the inline backend (first_optimization_setup calls plt.show("name.png"),
# which the Agg backend rejects).
env -u MPLBACKEND papermill --cwd "$OUT" --kernel python3 "$OUT/${NAME}_reduced.ipynb" "$OUT/${NAME}_executed.ipynb" || status=$?
echo "[notebook] executed notebook: $OUT/${NAME}_executed.ipynb (papermill exit $status)"
if [ -d "$OUT/results" ]; then
    find "$OUT/results" -name history.pkl -print0 | xargs -0 -r python docker/summarize_history.py
fi
exit "$status"
