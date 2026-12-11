#!/usr/bin/env bash
# Runs the full UDP vs TCP comparison and writes experiments/results/summary.csv.
#
# The server must already be running at HOST (this script never starts one).
# Local server on this machine (python -m server.main), loss on loopback:
#   sudo PYTHON=~/.venvs/ccn/bin/python ./experiments/run_experiments.sh sample.mp4
#
# Remote server, loss on the interface that reaches it:
#   sudo PYTHON=~/.venvs/ccn/bin/python HOST=10.0.0.5 IFACE=eth0 ./experiments/run_experiments.sh sample.mp4
#
# Needs sudo for tc. Use the same python that has the project's packages.
# On a real interface netem only touches outgoing packets, so the loss applies to
# client->server traffic only; on lo it hits both directions.

set -e
VIDEO=${1:?usage: run_experiments.sh VIDEO}
PYTHON=${PYTHON:-python3}
HOST=${HOST:-127.0.0.1}
IFACE=${IFACE:-lo}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-20}
OUT=experiments/results/summary.csv
NETEM=experiments/netem

trap "$NETEM/clear_loss.sh $IFACE" EXIT  # always remove the loss rule, even on Ctrl+C

for LOSS in 0 1 5 10 20; do
  for TRANSPORT in udp tcp; do
    "$NETEM/set_loss.sh" "$LOSS" "$IFACE"
    echo "=== $TRANSPORT, ${LOSS}% loss, $HOST via $IFACE ==="
    "$PYTHON" -m tools.test_sender --video "$VIDEO" --host "$HOST" --transport "$TRANSPORT" \
      --duration "$SECONDS_PER_RUN" --quiet --csv "$OUT" --loss "$LOSS"
    "$NETEM/clear_loss.sh" "$IFACE"
    sleep 2  # let the server settle between runs
  done
done

echo "results in $OUT"
