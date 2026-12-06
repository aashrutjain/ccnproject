"""
Sends one settings change to a running server over the TCP control channel.

    python -m tools.send_control --conf 0.6
    python -m tools.send_control --classes 0 2     # only people and cars
    python -m tools.send_control --all-classes
"""

import argparse
import socket

from shared import protocol


def main():
    parser = argparse.ArgumentParser(description="Change server detection settings")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--conf", type=float, help="new confidence threshold (0 to 1)")
    parser.add_argument("--classes", type=int, nargs="+", help="COCO class ids to keep")
    parser.add_argument("--all-classes", action="store_true", help="detect every class again")
    args = parser.parse_args()

    changes = {}
    if args.conf is not None:
        changes["conf_threshold"] = args.conf
    if args.classes:
        changes["classes"] = args.classes
    if args.all_classes:
        changes["classes"] = None
    if not changes:
        raise SystemExit("nothing to change (use --conf, --classes, or --all-classes)")

    with socket.create_connection((args.host, protocol.TCP_CONTROL_PORT)) as sock:
        protocol.send_msg(sock, protocol.pack_control(changes))
        ack = protocol.unpack_control(protocol.recv_msg(sock))
    print(f"server now using: {ack}")


if __name__ == "__main__":
    main()
