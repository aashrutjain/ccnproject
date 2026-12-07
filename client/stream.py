import csv
import socket
import threading
from collections import OrderedDict

import cv2

from shared import protocol


FRAME_TIMEOUT = 2.0


def set_confidence(host, confidence):
    with socket.create_connection((host, protocol.TCP_CONTROL_PORT), timeout=2) as sock:
        protocol.send_msg(sock, protocol.pack_control({"conf_threshold": confidence}))
        return protocol.unpack_control(protocol.recv_msg(sock))["conf_threshold"]


class Stream(threading.Thread):
    def __init__(self, args, host, transport, fps, quality):
        super().__init__(daemon=True)
        self.source = args.video if args.video is not None else args.webcam
        self.csv_path = args.csv
        self.loss = args.loss
        self.host = host
        self.transport = transport
        self.fps = fps
        self.quality = quality

        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.sock = None
        self.pending = OrderedDict()
        self.preview = None
        self.result = None
        self.sent = self.replies = 0
        self.latency_ms = None
        self.error = None
        self.finished_video = False

    def connect(self):
        if self.transport == "tcp":
            sock = socket.create_connection((self.host, protocol.TCP_DATA_PORT), timeout=2)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(None)
            return sock

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect((self.host, protocol.UDP_PORT))
            sock.settimeout(0.2)
        except OSError:
            sock.close()
            raise
        return sock

    def stop(self):
        self.stopped.set()
        sock = self.sock
        if self.transport == "tcp" and sock is not None:
            # Wake the reply thread when we stop.
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def run(self):
        capture = cv2.VideoCapture(self.source)
        try:
            if not capture.isOpened():
                source = f"webcam {self.source}" if isinstance(self.source, int) else self.source
                raise OSError(f"Couldn't open {source}")
            with self.connect() as sock, open(self.csv_path, "a", newline="", buffering=1) as log:
                self.sock = sock
                self.writer = csv.writer(log)
                if log.tell() == 0:
                    self.writer.writerow([
                        "frame_id", "send_time", "latency_ms", "num_detections", "transport", "loss_pct",
                    ])

                reader = threading.Thread(target=self.receive, args=(sock,), daemon=True)
                reader.start()
                try:
                    self.send_frames(capture, sock)
                finally:
                    self.stop()
                    reader.join()
                    while self.pending:
                        self.log_missed_frame()
        except (OSError, cv2.error, ValueError) as exc:
            self.error = self.error or str(exc)
        finally:
            self.sock = None
            capture.release()

    def send_frames(self, capture, sock):
        while not self.stopped.is_set():
            ok, image = capture.read()
            if not ok:
                if isinstance(self.source, int):
                    raise OSError("Couldn't read from the webcam")
                self.finished_video = True
                self.stopped.wait(FRAME_TIMEOUT)  # let the last replies come back
                return

            captured = protocol.now()
            height, width = image.shape[:2]
            # Smaller images take fewer UDP packets.
            if max(height, width) > 640:
                scale = 640 / max(height, width)
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if self.stopped.is_set():
                return
            if ok:
                self.send_frame(sock, image, encoded.tobytes(), captured)
            self.stopped.wait(max(0, captured + 1 / self.fps - protocol.now()))

    def send_frame(self, sock, image, jpeg, captured):
        frame_id = self.sent
        send_time = protocol.now()
        with self.lock:
            # Save recent frames so replies can find the right image.
            while self.pending:
                oldest, _, _ = next(iter(self.pending.values()))
                if len(self.pending) < 60 and send_time - oldest < FRAME_TIMEOUT:
                    break
                self.log_missed_frame()
            self.pending[frame_id] = (captured, send_time, image)

        try:
            if self.transport == "tcp":
                protocol.send_msg(sock, protocol.pack_whole_frame(frame_id, jpeg, captured))
            else:
                for packet in protocol.chunk_frame(frame_id, jpeg, captured):
                    sock.send(packet)
        except OSError:
            with self.lock:
                self.pending.pop(frame_id, None)
            if not self.stopped.is_set():
                raise
            return

        with self.lock:
            self.preview = image
            self.sent += 1

    def receive(self, sock):
        read = protocol.recv_msg if self.transport == "tcp" else lambda s: s.recv(65535)
        while not self.stopped.is_set():
            try:
                message = read(sock)
                arrival = protocol.now()
                frame_id, captured, _, boxes = protocol.unpack_detections(message)
                self.record_reply(frame_id, captured, boxes, arrival)
            except (socket.timeout, ValueError):
                continue
            except OSError as exc:
                if not self.stopped.is_set():
                    self.error = str(exc)
                    self.stop()
                return

    def record_reply(self, frame_id, captured, boxes, arrival):
        with self.lock:
            pending = self.pending.get(frame_id)
            if pending is None or pending[0] != captured or arrival - captured >= FRAME_TIMEOUT:
                return

            # Drop older frames so the video keeps moving forward.
            while next(iter(self.pending)) < frame_id:
                self.log_missed_frame()
            _, send_time, image = self.pending.pop(frame_id)
            latency = (arrival - captured) * 1000
            self.writer.writerow([
                frame_id, f"{send_time:.6f}", f"{latency:.2f}", len(boxes), self.transport, self.loss,
            ])
            self.result = (image, boxes, arrival)
            self.replies += 1
            self.latency_ms = latency

    def log_missed_frame(self):
        # Blank fields mean we missed the reply. Zero boxes is a valid reply.
        frame_id, (_, send_time, _) = self.pending.popitem(last=False)
        self.writer.writerow([frame_id, f"{send_time:.6f}", "", "", self.transport, self.loss])
