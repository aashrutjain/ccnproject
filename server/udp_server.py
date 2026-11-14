import argparse
import socket
import threading
import time

from shared import protocol
from server.detector import Detector, Settings
from server.reassembler import Reassembler


class LatestFrame:
    def __init__(self):
        self.cond = threading.Condition()
        self.item = None
        self.dropped = 0

    def put(self, item):
        with self.cond:
            if self.item is not None:
                self.dropped += 1
            self.item = item
            self.cond.notify()

    def get(self, timeout):
        with self.cond:
            if self.item is None:
                self.cond.wait(timeout)
            item, self.item = self.item, None
            return item


class UdpServer:
    def __init__(self, host, port, detector, settings, timeout):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self.sock.bind((host, port))
        # short timeout so expire() still runs when no packets are coming in
        self.sock.settimeout(0.02)
        self.detector = detector
        self.settings = settings
        self.reasm = Reassembler(timeout=timeout)
        self.slot = LatestFrame()
        self.stop = threading.Event()
        self.malformed = 0
        self.lock = threading.Lock()
        self.processed = 0
        self.total_ms = 0.0

    def receive_loop(self):
        while not self.stop.is_set():
            try:
                packet, addr = self.sock.recvfrom(65535)
                frame = self.reasm.add(addr, packet)
                if frame:
                    self.slot.put(frame)
            except socket.timeout:
                pass
            except ValueError:
                self.malformed += 1
            except OSError:
                break
            self.reasm.expire()

    def inference_loop(self):
        while not self.stop.is_set():
            frame = self.slot.get(timeout=0.2)
            if frame is None:
                continue
            conf, classes = self.settings.get()
            start = time.perf_counter()
            try:
                dets = self.detector.detect(frame.jpeg, conf, classes)
            except ValueError as e:
                print(f"frame {frame.frame_id}: {e}")
                continue
            server_ms = (time.perf_counter() - start) * 1000
            reply = protocol.pack_detections(frame.frame_id, frame.capture_ts, server_ms, dets)
            try:
                self.sock.sendto(reply, frame.addr)
            except OSError as e:
                print(f"frame {frame.frame_id}: sendto failed: {e}")
            with self.lock:
                self.processed += 1
                self.total_ms += server_ms

    def log_stats(self):
        with self.lock:
            n, total = self.processed, self.total_ms
            self.processed, self.total_ms = 0, 0.0
        s = self.reasm.stats()
        mean_ms = total / n if n else 0.0
        print(f"fps={n:3d}  server_ms={mean_ms:6.1f}  done={s['frames_completed']} "
              f"expired={s['frames_expired']} dropped={self.slot.dropped} "
              f"chunks={s['chunks_received']} missing={s['chunks_missing']} "
              f"dup={s['chunks_duplicate']} late={s['chunks_late']} "
              f"malformed={self.malformed}", flush=True)

    def run(self):
        threads = [threading.Thread(target=self.receive_loop, daemon=True),
                   threading.Thread(target=self.inference_loop, daemon=True)]
        for t in threads:
            t.start()
        try:
            while True:
                time.sleep(1)
                self.log_stats()
        except KeyboardInterrupt:
            print("shutting down")
        finally:
            self.stop.set()
            for t in threads:
                t.join(timeout=2)
            self.sock.close()


def main():
    ap = argparse.ArgumentParser(description="UDP edge detection server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=protocol.UDP_PORT)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--timeout-ms", type=float, default=100)
    args = ap.parse_args()

    print(f"loading {args.model}...", flush=True)
    detector = Detector(args.model)
    server = UdpServer(args.host, args.port, detector, Settings(args.conf), args.timeout_ms / 1000)
    rcvbuf = server.sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    print(f"listening on udp {args.host}:{args.port} (rcvbuf {rcvbuf} bytes)", flush=True)
    server.run()


if __name__ == "__main__":
    main()
