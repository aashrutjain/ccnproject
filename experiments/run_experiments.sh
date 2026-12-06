#!/usr/bin/env bash
# Runs the full UDP vs TCP comparison and writes experiments/results/summary.csv.
#
# Start the server first in another terminal (python -m server.main), then:
#   sudo ./experiments/run_experiments.sh sample.mp4
#
# Needs sudo for tc. Use the same python that has the project's packages, e.g.
#   sudo PYTHON=~/.venvs/ccn/bin/python ./experiments/run_experiments.sh sample.mp4

set -e
VIDEO=${1:?usage: run_experiments.sh VIDEO}
PYTHON=${PYTHON:-python3}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-20}
OUT=experiments/results/summary.csv
NETEM=experiments/netem

trap "$NETEM/clear_loss.sh" EXIT  # always remove the loss rule, even on Ctrl+C

for LOSS in 0 1 5 10 20; do
  for TRANSPORT in udp tcp; do
    "$NETEM/set_loss.sh" "$LOSS"
    echo "=== $TRANSPORT, ${LOSS}% loss ==="
    "$PYTHON" -m tools.test_sender --video "$VIDEO" --transport "$TRANSPORT" \
      --duration "$SECONDS_PER_RUN" --quiet --csv "$OUT" --loss "$LOSS"
    "$NETEM/clear_loss.sh"
    sleep 2  # let the server settle between runs
  done
done

echo "results in $OUT"
