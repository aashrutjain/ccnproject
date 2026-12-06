#!/usr/bin/env bash
# Remove the netem rule and go back to a normal network.
#   sudo ./experiments/netem/clear_loss.sh [INTERFACE]

IFACE=${1:-lo}
tc qdisc del dev "$IFACE" root 2>/dev/null || true  # fine if there was no rule
echo "loss on $IFACE cleared"
