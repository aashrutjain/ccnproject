import os
import random
import unittest

from shared import protocol
from server.reassembler import Reassembler

A = ("10.0.0.1", 5000)
B = ("10.0.0.2", 5000)


def make(frame_id, size=10_000, ts=1.0):
    jpeg = os.urandom(size)
    return jpeg, protocol.chunk_frame(frame_id, jpeg, ts)


class ReassemblerTest(unittest.TestCase):
    def setUp(self):
        self.r = Reassembler(timeout=0.1)

    def test_shuffled(self):
        jpeg, pkts = make(1, size=20_000, ts=42.5)
        random.Random(0).shuffle(pkts)
        results = [self.r.add(A, p, now=0.0) for p in pkts]
        self.assertTrue(all(x is None for x in results[:-1]))
        frame = results[-1]
        self.assertEqual(frame.jpeg, jpeg)
        self.assertEqual((frame.addr, frame.frame_id, frame.capture_ts), (A, 1, 42.5))
        self.assertEqual(self.r.frames_completed, 1)
        self.assertEqual(self.r.chunks_received, len(pkts))
        self.assertEqual(self.r.partial, {})

    def test_duplicates(self):
        jpeg, pkts = make(1)
        dup = pkts[:2] + pkts[:2] + pkts[2:-1] + [pkts[0]]
        for p in dup:
            self.assertIsNone(self.r.add(A, p, now=0.0))
        self.assertEqual(self.r.chunks_duplicate, 3)
        self.assertEqual(self.r.add(A, pkts[-1], now=0.0).jpeg, jpeg)
        self.assertIsNone(self.r.add(A, pkts[-1], now=0.0))
        self.assertEqual(self.r.frames_completed, 1)

    def test_missing(self):
        _, pkts = make(1)
        for i, p in enumerate(pkts):
            if i not in (3, 5):
                self.assertIsNone(self.r.add(A, p, now=0.0))
        self.assertEqual(self.r.expire(now=0.05), 0)
        self.assertEqual(self.r.expire(now=0.15), 1)
        self.assertEqual(self.r.frames_expired, 1)
        self.assertEqual(self.r.chunks_missing, 2)
        self.assertEqual(self.r.frames_completed, 0)

    def test_late_frame_ignored(self):
        _, old = make(1)
        new_jpeg, new = make(2)
        self.r.add(A, old[0], now=0.0)
        for p in new:
            frame = self.r.add(A, p, now=0.0)
        self.assertEqual(frame.jpeg, new_jpeg)
        self.assertEqual(self.r.frames_expired, 1)
        for p in old:
            self.assertIsNone(self.r.add(A, p, now=0.0))
        self.assertEqual(self.r.chunks_late, len(old))
        self.assertEqual(self.r.partial, {})

    def test_two_clients(self):
        ja, pa = make(5)
        jb, pb = make(5)
        done = set()
        for p, q in zip(pa, pb):
            for addr, pkt in ((A, p), (B, q)):
                frame = self.r.add(addr, pkt, now=0.0)
                if frame:
                    done.add((frame.addr, frame.jpeg))
        self.assertEqual(done, {(A, ja), (B, jb)})

    def test_malformed(self):
        with self.assertRaises(ValueError):
            self.r.add(A, b"\x01\x02", now=0.0)


if __name__ == "__main__":
    unittest.main()
