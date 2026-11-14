from collections import namedtuple

from shared import protocol

Frame = namedtuple("Frame", "addr frame_id capture_ts jpeg")


class Partial:
    def __init__(self, chunk_count, capture_ts, first_seen):
        self.chunk_count = chunk_count
        self.capture_ts = capture_ts
        self.chunks = {}
        self.first_seen = first_seen


class Reassembler:
    def __init__(self, timeout=0.1):
        self.timeout = timeout
        self.partial = {}
        self.newest_done = {}
        self.frames_completed = 0
        self.frames_expired = 0
        self.chunks_received = 0
        self.chunks_missing = 0
        self.chunks_duplicate = 0
        self.chunks_late = 0

    def add(self, addr, packet, now=None):
        frame_id, idx, count, capture_ts, payload = protocol.parse_chunk(packet)
        newest = self.newest_done.get(addr)
        if newest is not None and frame_id <= newest:
            self.chunks_late += 1
            return None

        key = (addr, frame_id)
        part = self.partial.get(key)
        if part is None:
            if now is None:
                now = protocol.now()
            part = self.partial[key] = Partial(count, capture_ts, now)
        elif count != part.chunk_count:
            raise ValueError("chunk count mismatch")

        if idx in part.chunks:
            self.chunks_duplicate += 1
            return None
        part.chunks[idx] = payload
        self.chunks_received += 1
        if len(part.chunks) < count:
            return None

        del self.partial[key]
        self.frames_completed += 1
        self.newest_done[addr] = frame_id
        # older partial frames from this client can never be used now
        for k in [k for k in self.partial if k[0] == addr and k[1] < frame_id]:
            self.drop(k)
        jpeg = b"".join(part.chunks[i] for i in range(count))
        return Frame(addr, frame_id, part.capture_ts, jpeg)

    def expire(self, now=None):
        if now is None:
            now = protocol.now()
        old = [k for k, p in self.partial.items() if now - p.first_seen > self.timeout]
        for k in old:
            self.drop(k)
        return len(old)

    def drop(self, key):
        part = self.partial.pop(key)
        self.frames_expired += 1
        self.chunks_missing += part.chunk_count - len(part.chunks)

    def stats(self):
        return {
            "frames_completed": self.frames_completed,
            "frames_expired": self.frames_expired,
            "chunks_received": self.chunks_received,
            "chunks_missing": self.chunks_missing,
            "chunks_duplicate": self.chunks_duplicate,
            "chunks_late": self.chunks_late,
        }
