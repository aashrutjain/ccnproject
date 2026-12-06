"""
Takes the newest frame, runs YOLO on it, and sends the detections back the
same way the frame came in (UDP or TCP).
"""

import time

from shared import protocol


class InferenceWorker:
    def __init__(self, latest_frame, detector, settings, udp_sock):
        self.latest_frame = latest_frame
        self.detector = detector
        self.settings = settings
        self.udp_sock = udp_sock

        # running totals; main.py turns these into per-second numbers
        self.frames_processed = 0
        self.total_server_ms = 0.0

    def run(self):
        while True:
            frame = self.latest_frame.get(timeout=0.5)
            if frame is None:
                continue  # nothing arrived, check again

            conf, classes = self.settings.get()

            start = time.perf_counter()
            try:
                boxes = self.detector.detect(frame.jpeg, conf, classes)
            except ValueError as e:
                print(f"frame {frame.frame_id}: {e}", flush=True)
                continue
            server_ms = (time.perf_counter() - start) * 1000  # decode + inference time

            # Echo frame_id and capture_time so the client can match the reply
            # to its frame and compute latency.
            reply = protocol.pack_detections(frame.frame_id, frame.capture_time, server_ms, boxes)

            try:
                if frame.tcp_conn is None:
                    self.udp_sock.sendto(reply, frame.client_addr)
                else:
                    protocol.send_msg(frame.tcp_conn, reply)
            except OSError as e:
                print(f"frame {frame.frame_id}: couldn't send reply ({e})", flush=True)

            self.frames_processed += 1
            self.total_server_ms += server_ms
