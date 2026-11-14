import threading

import cv2
import numpy as np


class Settings:
    def __init__(self, conf_threshold=0.25, classes=None):
        self.lock = threading.Lock()
        self.conf_threshold = conf_threshold
        self.classes = classes

    def update(self, changes):
        with self.lock:
            if "conf_threshold" in changes:
                self.conf_threshold = float(changes["conf_threshold"])
            if "classes" in changes:
                c = changes["classes"]
                self.classes = [int(x) for x in c] if c else None

    def get(self):
        with self.lock:
            return self.conf_threshold, self.classes


class Detector:
    def __init__(self, model_path="yolov8n.pt"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.names = self.model.names
        # warm up so the first real frame isn't slow
        self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)

    def detect(self, jpeg_bytes, conf_threshold=0.25, classes=None):
        img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("couldn't decode jpeg")
        result = self.model.predict(img, conf=conf_threshold, classes=classes, verbose=False)[0]
        cls = result.boxes.cls.cpu().numpy().astype(int)
        conf = result.boxes.conf.cpu().numpy()
        boxes = result.boxes.xyxyn.cpu().numpy()
        return [(int(c), float(p), *map(float, b)) for c, p, b in zip(cls, conf, boxes)]
