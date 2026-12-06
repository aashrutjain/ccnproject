"""
Starts the whole server.

    python -m server.main

Four threads run at once:

    UdpReceiver ----\
                     >--> LatestFrame --> InferenceWorker --> replies (UDP or TCP)
    TcpReceiver ----/                          ^
                                               | reads
    ControlServer --> Settings ----------------/

The main thread itself just prints a stats line once per second.
"""

import argparse
import threading
import time

from server.control_server import ControlServer
from server.detector import Detector
from server.inference_worker import InferenceWorker
from server.latest_frame import LatestFrame
from server.settings import Settings
from server.tcp_receiver import TcpReceiver
from server.udp_receiver import UdpReceiver


def main():
    parser = argparse.ArgumentParser(description="Edge object detection server")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--image-size", type=int, default=320, help="YOLO input size (320 is ~3x faster than 640)")
    parser.add_argument("--conf", type=float, default=0.25, help="starting confidence threshold")
    parser.add_argument("--timeout-ms", type=float, default=100, help="drop incomplete UDP frames after this long")
    args = parser.parse_args()

    print(f"loading {args.model}...", flush=True)
    detector = Detector(args.model, args.image_size)

    settings = Settings(args.conf)
    latest_frame = LatestFrame()

    udp = UdpReceiver(latest_frame, args.timeout_ms / 1000)
    tcp = TcpReceiver(latest_frame)
    control = ControlServer(settings)
    worker = InferenceWorker(latest_frame, detector, settings, udp.sock)

    # daemon=True: these threads stop automatically when the main thread exits
    for target in [udp.run, tcp.run, control.run, worker.run]:
        threading.Thread(target=target, daemon=True).start()

    print("listening: UDP 9000 (frames), TCP 9001 (frames), TCP 9002 (control)", flush=True)

    # Print one stats line per second until Ctrl+C.
    prev_processed = 0
    prev_ms = 0.0
    try:
        while True:
            time.sleep(1)

            # The worker keeps running totals; the difference from last second
            # gives this second's numbers.
            processed = worker.frames_processed - prev_processed
            total_ms = worker.total_server_ms - prev_ms
            prev_processed = worker.frames_processed
            prev_ms = worker.total_server_ms
            mean_ms = total_ms / processed if processed else 0.0

            r = udp.reassembler
            print(
                f"fps={processed:2d} server_ms={mean_ms:6.1f} | "
                f"udp done={r.frames_completed} expired={r.frames_expired} "
                f"missing={r.chunks_missing} dup={r.chunks_duplicate} late={r.chunks_late} "
                f"bad={udp.malformed} | tcp frames={tcp.frames_received} | "
                f"replaced={latest_frame.replaced}",
                flush=True,
            )
    except KeyboardInterrupt:
        print("shutting down")


if __name__ == "__main__":
    main()
