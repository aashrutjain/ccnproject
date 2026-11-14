import json
import struct
import time

MSG_FRAME_CHUNK = 1
MSG_DETECTIONS = 2
MSG_CONTROL = 3
MSG_FEEDBACK = 4

UDP_PORT = 9000
TCP_DATA_PORT = 9001
TCP_CONTROL_PORT = 9002

# 1400 + 17 header + 8 UDP + 20 IP stays under a 1500 byte MTU, so no IP fragmentation
CHUNK_PAYLOAD = 1400

# type, frame_id, chunk_idx, chunk_count, capture_ts
CHUNK_HDR = struct.Struct("!BIHHd")
# type, frame_id, capture_ts, server_ms, num_dets
DET_HDR = struct.Struct("!BIdfH")
# class_id, conf, x1, y1, x2, y2 (normalized 0-1)
DET = struct.Struct("!Hfffff")
MAX_DETS = 50

LEN_PREFIX = struct.Struct("!I")


def now() -> float:
    # monotonic, so only compare timestamps on the machine that made them
    return time.monotonic()


def chunk_frame(frame_id: int, jpeg: bytes, capture_ts: float) -> list[bytes]:
    count = max(1, -(-len(jpeg) // CHUNK_PAYLOAD))
    if count > 0xFFFF:
        raise ValueError("frame too large")
    fid = frame_id & 0xFFFFFFFF
    return [
        CHUNK_HDR.pack(MSG_FRAME_CHUNK, fid, i, count, capture_ts)
        + jpeg[i * CHUNK_PAYLOAD:(i + 1) * CHUNK_PAYLOAD]
        for i in range(count)
    ]


def pack_whole_frame(frame_id: int, jpeg: bytes, capture_ts: float) -> bytes:
    return CHUNK_HDR.pack(MSG_FRAME_CHUNK, frame_id & 0xFFFFFFFF, 0, 1, capture_ts) + jpeg


def parse_chunk(packet: bytes):
    if len(packet) < CHUNK_HDR.size:
        raise ValueError("short packet")
    msg_type, frame_id, idx, count, ts = CHUNK_HDR.unpack_from(packet)
    if msg_type != MSG_FRAME_CHUNK or count == 0 or idx >= count:
        raise ValueError("bad chunk header")
    return frame_id, idx, count, ts, packet[CHUNK_HDR.size:]


def pack_detections(frame_id: int, capture_ts: float, server_ms: float, dets) -> bytes:
    dets = sorted(dets, key=lambda d: d[1], reverse=True)[:MAX_DETS]
    parts = [DET_HDR.pack(MSG_DETECTIONS, frame_id & 0xFFFFFFFF, capture_ts, server_ms, len(dets))]
    parts += [DET.pack(int(d[0]), *(float(v) for v in d[1:])) for d in dets]
    return b"".join(parts)


def unpack_detections(packet: bytes):
    if len(packet) < DET_HDR.size:
        raise ValueError("short packet")
    msg_type, frame_id, ts, server_ms, n = DET_HDR.unpack_from(packet)
    if msg_type != MSG_DETECTIONS or len(packet) != DET_HDR.size + n * DET.size:
        raise ValueError("bad detection message")
    dets = [DET.unpack_from(packet, DET_HDR.size + i * DET.size) for i in range(n)]
    return frame_id, ts, server_ms, dets


def pack_control(settings: dict) -> bytes:
    return bytes([MSG_CONTROL]) + json.dumps(settings).encode()


def unpack_control(packet: bytes) -> dict:
    if not packet or packet[0] != MSG_CONTROL:
        raise ValueError("bad control message")
    return json.loads(packet[1:].decode())


def send_msg(sock, payload: bytes) -> None:
    sock.sendall(LEN_PREFIX.pack(len(payload)) + payload)


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise ConnectionError("socket closed")
        buf += part
    return bytes(buf)


def recv_msg(sock) -> bytes:
    (length,) = LEN_PREFIX.unpack(_recv_exact(sock, LEN_PREFIX.size))
    return _recv_exact(sock, length)


if __name__ == "__main__":
    import os
    import random

    jpeg = os.urandom(50_000)
    pkts = chunk_frame(7, jpeg, 123.5)
    random.shuffle(pkts)
    parsed = sorted((parse_chunk(p) for p in pkts), key=lambda c: c[1])
    assert b"".join(c[4] for c in parsed) == jpeg
    assert max(len(p) for p in pkts) <= CHUNK_HDR.size + CHUNK_PAYLOAD
    print(f"chunking ok: {len(jpeg)} bytes -> {len(pkts)} packets")

    dets = [(0, 0.91, 0.1, 0.2, 0.4, 0.8), (2, 0.55, 0.5, 0.5, 0.9, 0.9)]
    msg = pack_detections(7, 123.5, 18.2, dets)
    fid, ts, ms, out = unpack_detections(msg)
    assert fid == 7 and ts == 123.5 and len(out) == 2 and out[0][0] == 0
    print(f"detections ok: {len(msg)} bytes for {len(out)} boxes")

    assert unpack_control(pack_control({"conf_threshold": 0.4})) == {"conf_threshold": 0.4}
    print("control ok")
