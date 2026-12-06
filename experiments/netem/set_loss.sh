#!/usr/bin/env bash
# Make the network drop a percentage of packets, using Linux tc/netem.
#
#   sudo ./experiments/netem/set_loss.sh 5        # 5% loss on loopback
#   sudo ./experiments/netem/set_loss.sh 5 eth0   # 5% loss on eth0
#
# On loopback (lo) every packet in both directions passes through, so frames,
# replies, and TCP ACKs are all subject to the loss. That's why we run the
# experiments with client and server on the same machine.
#
# We drop packets in the kernel, below TCP, so TCP sees real loss and
# retransmits. Dropping them in our own Python code would skip all that.

set -e
LOSS=${1:?usage: set_loss.sh PERCENT [INTERFACE]}
IFACE=${2:-lo}

# "replace" adds the rule, or changes it if one is already there
tc qdisc replace dev "$IFACE" root netem loss "${LOSS}%"
echo "loss on $IFACE set to ${LOSS}%"
