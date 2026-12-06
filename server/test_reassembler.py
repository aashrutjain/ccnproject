"""
Unit tests for the reassembler. No network needed: we build chunk packets
with protocol.chunk_frame and feed them in directly, in whatever order we want.

Run: python -m unittest server.test_reassembler -v
"""

import os
import random
import unittest

from shared import protocol
from server.reassembler import Reassembler

CLIENT_A = ("10.0.0.1", 5000)
CLIENT_B = ("10.0.0.2", 5000)


def make_frame(frame_id, size=10_000, capture_time=1.0):
    """Random bytes standing in for a JPEG, plus the packets it chunks into."""
    jpeg = os.urandom(size)
    packets = protocol.chunk_frame(frame_id, jpeg, capture_time)
    return jpeg, packets


class ReassemblerTest(unittest.TestCase):
    def setUp(self):
        self.r = Reassembler(timeout=0.1)

    def test_out_of_order(self):
        """Chunks arriving in random order still rebuild the exact frame."""
        jpeg, packets = make_frame(1, size=20_000, capture_time=42.5)
        random.Random(0).shuffle(packets)

        for p in packets[:-1]:
            self.assertIsNone(self.r.add(CLIENT_A, p, now=0.0))
        frame = self.r.add(CLIENT_A, packets[-1], now=0.0)

        self.assertEqual(frame.jpeg, jpeg)
        self.assertEqual(frame.client_addr, CLIENT_A)
        self.assertEqual(frame.frame_id, 1)
        self.assertEqual(frame.capture_time, 42.5)
        self.assertEqual(self.r.partial_frames, {})

    def test_duplicates(self):
        """Repeated chunks are counted and ignored."""
        jpeg, packets = make_frame(1)
        with_dups = packets[:2] + packets[:2] + packets[2:-1] + [packets[0]]

        for p in with_dups:
            self.assertIsNone(self.r.add(CLIENT_A, p, now=0.0))
        self.assertEqual(self.r.chunks_duplicate, 3)

        frame = self.r.add(CLIENT_A, packets[-1], now=0.0)
        self.assertEqual(frame.jpeg, jpeg)
        self.assertEqual(self.r.frames_completed, 1)

    def test_missing_chunks_expire(self):
        """A frame with lost chunks is dropped once it's older than the timeout."""
        _, packets = make_frame(1)
        for i, p in enumerate(packets):
            if i not in (3, 5):  # pretend chunks 3 and 5 were lost
                self.r.add(CLIENT_A, p, now=0.0)

        self.assertEqual(self.r.expire(now=0.05), 0)  # 50 ms: still waiting
        self.assertEqual(self.r.expire(now=0.15), 1)  # 150 ms: dropped
        self.assertEqual(self.r.chunks_missing, 2)
        self.assertEqual(self.r.frames_completed, 0)

    def test_late_frame_ignored(self):
        """Once frame 2 is done, leftover and new chunks of frame 1 are useless."""
        _, old_packets = make_frame(1)
        new_jpeg, new_packets = make_frame(2)

        self.r.add(CLIENT_A, old_packets[0], now=0.0)  # frame 1 starts...
        for p in new_packets:                           # ...but frame 2 finishes first
            frame = self.r.add(CLIENT_A, p, now=0.0)
        self.assertEqual(frame.jpeg, new_jpeg)
        self.assertEqual(self.r.frames_expired, 1)      # frame 1 was dropped

        for p in old_packets:
            self.assertIsNone(self.r.add(CLIENT_A, p, now=0.0))
        self.assertEqual(self.r.chunks_late, len(old_packets))
        self.assertEqual(self.r.partial_frames, {})

    def test_two_clients(self):
        """Two clients using the same frame_id don't get mixed up."""
        jpeg_a, packets_a = make_frame(5)
        jpeg_b, packets_b = make_frame(5)

        finished = {}
        for pa, pb in zip(packets_a, packets_b):  # interleave the two clients
            for addr, packet in [(CLIENT_A, pa), (CLIENT_B, pb)]:
                frame = self.r.add(addr, packet, now=0.0)
                if frame:
                    finished[addr] = frame.jpeg

        self.assertEqual(finished, {CLIENT_A: jpeg_a, CLIENT_B: jpeg_b})

    def test_malformed(self):
        """Garbage raises ValueError instead of crashing somewhere deeper."""
        with self.assertRaises(ValueError):
            self.r.add(CLIENT_A, b"\x01\x02", now=0.0)


if __name__ == "__main__":
    unittest.main()
