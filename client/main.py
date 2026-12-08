"""Start server.main first, then run python -m client.main."""

import argparse
import threading
from collections import deque

import cv2
from PySide6 import QtCore, QtGui, QtWidgets as Qt
import pyqtgraph as pg

from client.coco_classes import class_name
from client.stream import Stream, set_confidence
from shared import protocol


def draw_boxes(image, boxes):
    image = image.copy()
    height, width = image.shape[:2]
    for class_id, confidence, x1, y1, x2, y2 in boxes:
        # Convert the server's box coordinates to pixels.
        left, top = int(x1 * (width - 1)), int(y1 * (height - 1))
        right, bottom = int(x2 * (width - 1)), int(y2 * (height - 1))
        color = (90, 240, 110)
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        cv2.putText(image, f"{class_name(int(class_id))} {confidence:.2f}", (left, max(14, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return image


class Window(Qt.QWidget):
    control_result = QtCore.Signal(str)

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.stream = None
        self.shown = None
        self.shown_size = None
        self.setWindowTitle("Edge Object Detection")
        self.resize(1050, 610)

        self.host = Qt.QLineEdit(args.host)
        self.transport = Qt.QComboBox()
        self.transport.addItems(["UDP", "TCP"])
        self.transport.setCurrentText(args.transport.upper())
        self.fps = Qt.QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(args.fps)
        self.quality = Qt.QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setValue(args.quality)
        self.conf = Qt.QDoubleSpinBox()
        self.conf.setRange(0.01, 1.0)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        self.apply = Qt.QPushButton("Apply threshold")
        self.apply.clicked.connect(self.apply_confidence)
        self.control_result.connect(self.show_control_result)

        self.start = Qt.QPushButton("Start")
        self.start.clicked.connect(self.start_stream)
        self.stop = Qt.QPushButton("Stop")
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.stop_stream)

        controls = Qt.QHBoxLayout()
        for label, widget in [("Server", self.host), ("Transport", self.transport),
                              ("FPS", self.fps), ("JPEG quality", self.quality),
                              ("Confidence", self.conf)]:
            controls.addWidget(Qt.QLabel(label))
            controls.addWidget(widget)
        for button in (self.apply, self.start, self.stop):
            controls.addWidget(button)

        self.video = Qt.QLabel("No video")
        self.video.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(320, 240)
        self.video.setSizePolicy(Qt.QSizePolicy.Policy.Ignored, Qt.QSizePolicy.Policy.Ignored)
        self.video.setStyleSheet("background: #222; color: white;")
        self.status = Qt.QLabel("Ready")
        self.control_status = Qt.QLabel()

        latency_plot = pg.PlotWidget(labels={"left": "Latency (ms)", "bottom": "Time (s)"})
        fps_plot = pg.PlotWidget(labels={"left": "Frames per second", "bottom": "Time (s)"})
        fps_plot.addLegend()
        self.latency_line = latency_plot.plot(pen="#f4b96a", symbol="o", symbolSize=4)
        self.sent_line = fps_plot.plot(pen="#78b9ff", name="Sent")
        self.reply_line = fps_plot.plot(pen="#74e39a", name="Replies")
        plots = Qt.QVBoxLayout()
        plots.addWidget(latency_plot)
        plots.addWidget(fps_plot)

        body = Qt.QHBoxLayout()
        body.addWidget(self.video, 3)
        body.addLayout(plots, 2)
        layout = Qt.QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(body, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.control_status)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def apply_confidence(self):
        host, confidence = self.host.text().strip(), self.conf.value()
        if not host:
            self.control_status.setText("Enter a server address")
            return
        self.apply.setEnabled(False)

        def update_server():
            try:
                applied = set_confidence(host, confidence)
                self.control_result.emit(f"Server confidence set to {applied:.2f}")
            except (OSError, ValueError, KeyError) as exc:
                self.control_result.emit(f"Threshold update failed: {exc}")

        # Keep the window responsive while the server replies.
        threading.Thread(target=update_server, daemon=True).start()

    @QtCore.Slot(str)
    def show_control_result(self, message):
        self.control_status.setText(message)
        self.apply.setEnabled(True)

    def start_stream(self):
        host = self.host.text().strip()
        if not host:
            self.status.setText("Enter a server address")
            return
        self.stream = Stream(self.args, host, self.transport.currentText().lower(),
                             self.fps.value(), self.quality.value())
        self.started = self.last_sample = protocol.now()
        self.last_sent = self.last_replies = self.plotted_replies = 0
        self.fps_points = deque(maxlen=60)
        self.latency_points = deque(maxlen=120)
        for line in (self.latency_line, self.sent_line, self.reply_line):
            line.setData([], [])
        self.shown = None
        self.video.setText("Waiting for video")
        self.host.setEnabled(False)
        self.transport.setEnabled(False)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.stream.start()

    def stop_stream(self):
        self.stop.setEnabled(False)
        self.stream.stop()

    def refresh(self):
        stream = self.stream
        if stream is None:
            return
        stream.fps = self.fps.value()
        stream.quality = self.quality.value()
        with stream.lock:
            preview, result = stream.preview, stream.result
            sent, replies, latency = stream.sent, stream.replies, stream.latency_ms

        now = protocol.now()
        running = stream.is_alive()
        if result is not None and (now - result[2] < 0.5 or stream.finished_video or not running):
            image, boxes, _ = result
            shown = result
        else:
            # Show the raw video while we wait for results.
            image, boxes = preview, []
            shown = preview
        size = self.video.size()
        if image is not None and (shown is not self.shown or size != self.shown_size):
            image = draw_boxes(image, boxes) if boxes else image
            height, width = image.shape[:2]
            qt_image = QtGui.QImage(image.data, width, height, image.strides[0],
                                    QtGui.QImage.Format.Format_BGR888)
            self.video.setPixmap(QtGui.QPixmap.fromImage(qt_image).scaled(
                size, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            ))
            self.shown, self.shown_size = shown, size

        if replies != self.plotted_replies:
            self.latency_points.append((result[2] - self.started, latency))
            self.latency_line.setData(*zip(*self.latency_points))
            self.plotted_replies = replies

        interval = now - self.last_sample
        if interval >= 1:
            self.fps_points.append((now - self.started, (sent - self.last_sent) / interval,
                                    (replies - self.last_replies) / interval))
            times, sent_fps, reply_fps = zip(*self.fps_points)
            self.sent_line.setData(times, sent_fps)
            self.reply_line.setData(times, reply_fps)
            self.last_sample, self.last_sent, self.last_replies = now, sent, replies

        summary = f"{stream.transport.upper()} | Sent {sent} | Replies {replies}"
        if latency is not None:
            summary += f" | {latency:.1f} ms"
        if not running:
            reason = stream.error or ("Video finished" if stream.finished_video else "Stopped")
            summary = f"{reason} | {summary}"
            self.stream = None
            self.host.setEnabled(True)
            self.transport.setEnabled(True)
            self.start.setEnabled(True)
            self.stop.setEnabled(False)
        self.status.setText(summary)

    def closeEvent(self, event):
        if self.stream is not None:
            self.stream.stop()
            self.stream.join(timeout=2.5)
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="Live edge detection client")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--webcam", type=int, default=0, help="camera index (default 0)")
    source.add_argument("--video", help="use a video file instead of the webcam")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--transport", choices=["udp", "tcp"], default="udp")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality (1-100)")
    parser.add_argument("--csv", default="experiments/results/client_frames.csv", help="append per-frame data here")
    parser.add_argument("--loss", type=float, default=0, help="packet-loss label for the CSV")
    args = parser.parse_args()
    if not 1 <= args.fps <= 60 or not 1 <= args.quality <= 100 or not 0 <= args.loss <= 100:
        parser.error("use FPS 1-60, JPEG quality 1-100, and loss 0-100")

    app = Qt.QApplication([])
    window = Window(args)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
