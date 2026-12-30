#!/usr/bin/env bash
# Reproduce the full project: data -> train -> evaluate -> plot.
set -euo pipefail
cd "$(dirname "$0")"

export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mplconfig}"
mkdir -p "$MPLCONFIGDIR" results plots data/raw

N_SHARDS="${N_SHARDS:-20}"
if [ "$(ls data/raw/*.csv.gz 2>/dev/null | wc -l)" -lt "$N_SHARDS" ]; then
  echo "Downloading $N_SHARDS Borg task_events shards (~4 MB each)..."
  for i in $(seq 0 $((N_SHARDS - 1))); do
    p=$(printf "part-%05d-of-00500.csv.gz" "$i")
    [ -f "data/raw/$p" ] || curl -sS -o "data/raw/$p" \
      "https://storage.googleapis.com/clusterdata-2011-2/task_events/$p"
  done
fi

if [ ! -f data/trace.npz ]; then
  python3 data/build_trace.py
fi

STEPS="${STEPS:-2000000}"
EPISODES="${EPISODES:-30}"

python3 train.py --steps "$STEPS"
python3 evaluate.py --episodes "$EPISODES"
python3 plots.py

echo "Done. See plots/ and results/eval.json"
