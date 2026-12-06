"""
Runs YOLOv8 on a JPEG and returns boxes in the format the protocol expects.
"""

import cv2
import numpy as np
from ultralytics import YOLO


class Detector:
    def __init__(self, model_path="yolov8n.pt", image_size=320):
        self.model = YOLO(model_path)  # downloads yolov8n.pt the first time
        self.image_size = image_size   # YOLO resizes frames to this before running

        # The first prediction is slow (setup work), so do it now on a blank image
        # instead of on the first real frame.
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.model.predict(blank, imgsz=self.image_size, verbose=False)

    def detect(self, jpeg, conf_threshold, classes):
        """Returns a list of (class_id, confidence, x1, y1, x2, y2).

        Box corners are fractions of the image size (0 to 1), so the client
        can draw them at whatever resolution it displays.
        """
        # JPEG bytes -> numpy array of pixels
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("couldn't decode JPEG")

        result = self.model.predict(
            image,
            imgsz=self.image_size,
            conf=conf_threshold,
            classes=classes,
            verbose=False,
        )[0]  # predict returns one result per image; we sent one image

        boxes = []
        for box in result.boxes:
            class_id = int(box.cls)
            confidence = float(box.conf)
            x1, y1, x2, y2 = box.xyxyn[0].tolist()  # xyxyn = corners, normalized
            boxes.append((class_id, confidence, x1, y1, x2, y2))
        return boxes
