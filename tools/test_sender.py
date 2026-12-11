"""
A stand-in client for testing the server and running experiments.

Streams a video file (or webcam) to the server over UDP or TCP, listens for
detection replies, and reports latency. It does no drawing; that's the real
client's job.

    python -m tools.test_sender --video sample.mp4
    python -m tools.test_sender --video sample.mp4 --transport tcp --duration 20
    python -m tools.test_sender --webcam
"""

import argparse
import csv
import os
import socket
import statistics
import threading
import time

import cv2

from shared import protocol


class ReplyCollector:
    """Records the round-trip time of every reply that comes back."""

    def __init__(self, verbose):
        self.verbose = verbose
        self.rtt_ms = {}  # frame_id -> round-trip time in ms

    def record(self, message):
        arrival = protocol.now()
        frame_id, capture_time, server_ms, boxes = protocol.unpack_detections(message)

        # capture_time is our own timestamp, echoed back by the server
        rtt = (arrival - capture_time) * 1000
        self.rtt_ms[frame_id] = rtt

        if self.verbose:
            top = ", ".join(f"{int(b[0])}:{b[1]:.2f}" for b in boxes[:4])
            print(f"frame {frame_id:5d}  rtt {rtt:6.1f} ms  server {server_ms:5.1f} ms  "
                  f"network+queue {rtt - server_ms:6.1f} ms  boxes {len(boxes):2d}  [{top}]",
                  flush=True)

    def listen_udp(self, sock):
        while True:
            try:
                message, _ = sock.recvfrom(65535)
                self.record(message)
            except ValueError:
                print("bad reply", flush=True)
            except OSError:
                return  # socket was closed, we're done

    def listen_tcp(self, sock):
        while True:
            try:
                self.record(protocol.recv_msg(sock))
            except ValueError:
                print("bad reply", flush=True)
            except (ConnectionError, OSError):
                return


def percentile(sorted_values, pct):
    index = int(len(sorted_values) * pct / 100)
    return sorted_values[min(index, len(sorted_values) - 1)]


def main():
    parser = argparse.ArgumentParser(description="Stub client for testing the server")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="video file to stream")
    source.add_argument("--webcam", type=int, nargs="?", const=0, help="webcam index (default 0)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--transport", choices=["udp", "tcp"], default="udp")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality, 1-100")
    parser.add_argument("--duration", type=float, default=0, help="seconds to run, looping the video (0 = play once)")
    parser.add_argument("--quiet", action="store_true", help="don't print every reply")
    parser.add_argument("--csv", help="append a summary row to this CSV file")
    parser.add_argument("--loss", default="", help="loss percent, only used as a label in the CSV")
    args = parser.parse_args()

    if args.webcam is not None:
        capture = cv2.VideoCapture(args.webcam)
    else:
        capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit("couldn't open the video source")

    collector = ReplyCollector(verbose=not args.quiet)

    # Set up the connection and a background thread that listens for replies.
    if args.transport == "udp":
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        listen = collector.listen_udp
    else:
        sock = socket.create_connection((args.host, protocol.TCP_DATA_PORT))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # no Nagle delay
        listen = collector.listen_tcp
    threading.Thread(target=listen, args=(sock,), daemon=True).start()

    print(f"sending to {args.host} over {args.transport.upper()} at {args.fps} fps, "
          f"JPEG quality {args.quality}", flush=True)

    frames_sent = 0
    packets_sent = 0
    bytes_sent = 0
    start = time.monotonic()
    next_send = start

    try:
        while True:
            if args.duration and time.monotonic() - start >= args.duration:
                break

            ok, image = capture.read()
            if not ok:
                if args.duration and args.video:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video
                    continue
                break

            capture_time = protocol.now()
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            jpeg = encoded.tobytes()

            if args.transport == "udp":
                packets = protocol.chunk_frame(frames_sent, jpeg, capture_time)
                for packet in packets:
                    sock.sendto(packet, (args.host, protocol.UDP_PORT))
                packets_sent += len(packets)
            else:
                protocol.send_msg(sock, protocol.pack_whole_frame(frames_sent, jpeg, capture_time))

            frames_sent += 1
            bytes_sent += len(jpeg)

            # Sleep until the next frame is due, so we send at a steady fps.
            next_send += 1 / args.fps
            time.sleep(max(0, next_send - time.monotonic()))

        time.sleep(1)  # give the last replies a moment to arrive
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        capture.release()

    # ---- summary ----
    rtts = sorted(collector.rtt_ms.values())
    replies = len(rtts)
    print(f"\nsent {frames_sent} frames ({bytes_sent / max(frames_sent, 1) / 1000:.1f} KB avg"
          + (f", {packets_sent} UDP packets" if args.transport == "udp" else "")
          + f"), got {replies} replies")

    latency = ["", "", ""]  # blank when nothing came back
    if rtts:
        mean = statistics.mean(rtts)
        median = statistics.median(rtts)
        p95 = percentile(rtts, 95)
        print(f"rtt ms: mean {mean:.1f}  median {median:.1f}  p95 {p95:.1f}  "
              f"min {rtts[0]:.1f}  max {rtts[-1]:.1f}")
        latency = [round(mean, 1), round(median, 1), round(p95, 1)]

    if args.csv:
        is_new_file = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new_file:
                writer.writerow(["transport", "loss_pct", "fps", "frames_sent", "replies",
                                 "reply_rate", "rtt_mean_ms", "rtt_median_ms", "rtt_p95_ms"])
            writer.writerow([args.transport, args.loss, args.fps, frames_sent, replies,
                             round(replies / max(frames_sent, 1), 3)] + latency)


if __name__ == "__main__":
    main()
