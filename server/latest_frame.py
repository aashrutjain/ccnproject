"""
A one-slot mailbox between the receiver threads and the inference worker.

Frames arrive at ~15 fps, but inference may only manage a few fps. A normal
queue would fill up and every reply would be later than the last. Instead
this holds at most one frame: a new frame replaces the one waiting, so the
worker always processes the most recent frame. We trade skipped frames for
low latency, the same trade UDP itself makes.
"""

import queue
import threading


class LatestFrame:
    def __init__(self):
        self.queue = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.replaced = 0  # frames thrown away because a newer one arrived

    def put(self, frame):
        # Several receiver threads (UDP and TCP) can call put() at once. The lock
        # makes "remove old, add new" happen as one step, so put_nowait never
        # finds the slot already full.
        with self.lock:
            try:
                self.queue.get_nowait()  # throw away the frame waiting, if any
                self.replaced += 1
            except queue.Empty:
                pass
            self.queue.put_nowait(frame)

    def get(self, timeout):
        """Wait up to `timeout` seconds for a frame. Returns None if none came."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None
