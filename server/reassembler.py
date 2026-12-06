"""
Rebuilds whole JPEG frames from UDP chunks.

UDP gives no guarantees: chunks can arrive out of order, twice, or never.
This class handles all three:
  - out of order: chunks are stored by index, then joined in index order
  - duplicates:   a chunk index we already have is ignored
  - lost chunks:  a frame still incomplete after `timeout` seconds is dropped

It also ignores chunks for frames older than the newest frame it already
finished for that client. For live video an old frame is useless.

This file only does bookkeeping. It never touches a socket, which is what
makes it easy to unit test (see test_reassembler.py).
"""

from dataclasses import dataclass, field

from shared import protocol


@dataclass
class Frame:
    """A finished frame, ready for inference."""
    client_addr: tuple      # (ip, port) of whoever sent it, so we know where to reply
    frame_id: int
    capture_time: float     # echoed back to the client in the reply
    jpeg: bytes
    tcp_conn: object = None # set only for frames that came in over TCP


@dataclass
class PartialFrame:
    """A frame we've received some, but not all, chunks of."""
    chunk_count: int
    capture_time: float
    first_seen: float                            # when its first chunk arrived
    chunks: dict = field(default_factory=dict)   # chunk_index -> bytes


class Reassembler:
    def __init__(self, timeout=0.1):
        self.timeout = timeout

        # (client_addr, frame_id) -> PartialFrame
        self.partial_frames = {}

        # client_addr -> frame_id of the newest frame finished for that client
        self.newest_finished = {}

        # counters for the stats log
        self.frames_completed = 0
        self.frames_expired = 0
        self.chunks_received = 0
        self.chunks_missing = 0
        self.chunks_duplicate = 0
        self.chunks_late = 0

    def add(self, client_addr, packet, now=None):
        """Feed in one UDP packet.

        Returns a Frame if this packet was the last missing chunk,
        otherwise None. Raises ValueError for malformed packets.
        """
        frame_id, chunk_index, chunk_count, capture_time, piece = protocol.parse_chunk(packet)

        # 1. Late chunk: we already finished a newer frame from this client.
        newest = self.newest_finished.get(client_addr)
        if newest is not None and frame_id <= newest:
            self.chunks_late += 1
            return None

        # 2. Find this frame's partial entry, or start one.
        key = (client_addr, frame_id)
        if key not in self.partial_frames:
            if now is None:
                now = protocol.now()
            self.partial_frames[key] = PartialFrame(chunk_count, capture_time, now)
        partial = self.partial_frames[key]

        if chunk_count != partial.chunk_count:
            raise ValueError("chunk_count doesn't match earlier chunks of this frame")

        # 3. Duplicate chunk: ignore it.
        if chunk_index in partial.chunks:
            self.chunks_duplicate += 1
            return None

        # 4. Store the chunk. If the frame still has gaps, we're done for now.
        partial.chunks[chunk_index] = piece
        self.chunks_received += 1
        if len(partial.chunks) < chunk_count:
            return None

        # 5. Frame complete.
        del self.partial_frames[key]
        self.frames_completed += 1
        self.newest_finished[client_addr] = frame_id

        # Any older unfinished frames from this client can never be used now.
        for old_key in list(self.partial_frames):
            old_addr, old_frame_id = old_key
            if old_addr == client_addr and old_frame_id < frame_id:
                self.drop(old_key)

        # Join the pieces in index order (they may have arrived in any order).
        jpeg = b""
        for i in range(chunk_count):
            jpeg += partial.chunks[i]
        return Frame(client_addr, frame_id, partial.capture_time, jpeg)

    def expire(self, now=None):
        """Drop frames that have been incomplete for longer than the timeout.

        Called regularly by the receive loop. Returns how many were dropped.
        """
        if now is None:
            now = protocol.now()

        too_old = []
        for key, partial in self.partial_frames.items():
            if now - partial.first_seen > self.timeout:
                too_old.append(key)

        for key in too_old:
            self.drop(key)
        return len(too_old)

    def drop(self, key):
        """Remove an unfinished frame and count how many chunks it was missing."""
        partial = self.partial_frames.pop(key)
        self.frames_expired += 1
        self.chunks_missing += partial.chunk_count - len(partial.chunks)
