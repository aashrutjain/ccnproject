"""
Detection settings the client can change while the server is running.

Two threads touch this object: the control server writes it when a control
message arrives, and the inference worker reads it before every frame. The
lock makes sure the reader never sees a half-finished update.
"""

import threading


class Settings:
    def __init__(self, conf_threshold=0.25, classes=None):
        self.lock = threading.Lock()
        self.conf_threshold = conf_threshold  # boxes below this confidence are dropped
        self.classes = classes                # list of COCO class ids to keep, or None for all

    def update(self, changes):
        """changes is the dict from a control message, e.g. {"conf_threshold": 0.5}."""
        with self.lock:
            if "conf_threshold" in changes:
                self.conf_threshold = float(changes["conf_threshold"])
            if "classes" in changes:
                if changes["classes"]:
                    self.classes = [int(c) for c in changes["classes"]]
                else:
                    self.classes = None  # empty list or null means "all classes"

    def get(self):
        with self.lock:
            return self.conf_threshold, self.classes
