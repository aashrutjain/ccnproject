import argparse
import socket
import statistics
import threading
import time

import cv2

from shared import protocol


class ReplyListener:
    def __init__(self, sock):
        self.sock = sock
        self.latencies = {}
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                packet, _ = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            t = protocol.now()
            try:
                fid, capture_ts, server_ms, dets = protocol.unpack_detections(packet)
            except ValueError:
                print("bad reply")
                continue
            rtt = (t - capture_ts) * 1000
            self.latencies[fid] = rtt
            top = ", ".join(f"{d[0]}:{d[1]:.2f}" for d in dets[:4])
            print(f"frame {fid:5d}  rtt {rtt:6.1f} ms  server {server_ms:5.1f} ms  "
                  f"net+queue {rtt - server_ms:6.1f} ms  dets {len(dets):2d}  [{top}]", flush=True)


def main():
    ap = argparse.ArgumentParser(description="stub client for testing the UDP server")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--webcam", type=int, nargs="?", const=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=protocol.UDP_PORT)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    source = args.webcam if args.webcam is not None else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"couldn't open {source}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    listener = ReplyListener(sock)
    rx = threading.Thread(target=listener.run, daemon=True)
    rx.start()

    dest = (args.host, args.port)
    sent = chunks = total_bytes = 0
    print(f"sending to {dest[0]}:{dest[1]} at {args.fps} fps, quality {args.quality}")
    next_send = time.monotonic()
    try:
        while not args.max_frames or sent < args.max_frames:
            ok, img = cap.read()
            if not ok:
                break
            capture_ts = protocol.now()
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            if not ok:
                continue
            pkts = protocol.chunk_frame(sent, buf.tobytes(), capture_ts)
            for p in pkts:
                sock.sendto(p, dest)
            sent += 1
            chunks += len(pkts)
            total_bytes += len(buf)
            next_send += 1 / args.fps
            time.sleep(max(0, next_send - time.monotonic()))
        time.sleep(1)  # wait for the last few replies
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop.set()
        rx.join(timeout=1)
        sock.close()
        cap.release()

    lat = sorted(listener.latencies.values())
    print(f"\nsent {sent} frames ({chunks} chunks, avg {total_bytes / max(sent, 1) / 1000:.1f} KB/frame), "
          f"got {len(lat)} replies ({sent - len(lat)} with no reply)")
    if lat:
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        print(f"rtt ms: mean {statistics.mean(lat):.1f}  median {statistics.median(lat):.1f}  "
              f"p95 {p95:.1f}  min {lat[0]:.1f}  max {lat[-1]:.1f}")


if __name__ == "__main__":
    main()
