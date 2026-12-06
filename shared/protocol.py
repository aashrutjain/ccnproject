"""
The wire format: exactly what bytes go over the network.

Both the client and the server import this file, so the packet layout is
defined in one place only.

There are three kinds of messages:

1. FRAME CHUNK (client -> server)
   A JPEG frame is ~50 KB, too big for one UDP packet, so the client cuts it
   into pieces. Every piece gets this 17-byte header in front of it:

       | type | frame_id | chunk_index | chunk_count | capture_time | JPEG bytes...
         1 B     4 B        2 B           2 B           8 B           up to 1400 B

2. DETECTIONS (server -> client)
   One reply per processed frame: a 19-byte header, then 22 bytes per box.

       | type | frame_id | capture_time | server_ms | num_boxes | box | box | ...
         1 B     4 B        8 B            4 B         2 B

       each box: | class_id | confidence | x1 | y1 | x2 | y2 |
                     2 B        4 B        4 B each (0 to 1, fraction of image size)

   The server copies frame_id and capture_time from the frame it processed.
   That echo is what lets the client match a reply to its frame and compute
   latency = now - capture_time using only its own clock.

3. CONTROL (client -> server, over TCP)
   One type byte, then a JSON settings dict, e.g. {"conf_threshold": 0.5}.

TCP is a byte stream with no message boundaries, so on TCP every message is
sent with a 4-byte length in front of it (send_msg / recv_msg below).
"""

import json
import math
import struct
import time

# ---------------------------------------------------------------------------
# Message type codes (the first byte of every message)
# ---------------------------------------------------------------------------
MSG_FRAME_CHUNK = 1
MSG_DETECTIONS = 2
MSG_CONTROL = 3

# ---------------------------------------------------------------------------
# Ports: each kind of traffic gets its own port so the OS can deliver it to
# the right socket (transport-layer multiplexing).
# ---------------------------------------------------------------------------
UDP_PORT = 9000          # frames and detections over UDP
TCP_DATA_PORT = 9001     # frames and detections over TCP (the baseline)
TCP_CONTROL_PORT = 9002  # settings changes

# ---------------------------------------------------------------------------
# Chunk size
# 1400 data + 17 our header + 8 UDP header + 20 IP header = 1445 bytes,
# which fits in a 1500-byte Ethernet MTU, so IP never has to fragment it.
# ---------------------------------------------------------------------------
CHUNK_PAYLOAD = 1400

MAX_DETS = 50  # cap on boxes per reply, keeps a reply around 1.1 KB

# ---------------------------------------------------------------------------
# Header layouts for the struct module.
# "!" means network byte order (big-endian), which is the standard for
# anything sent over a network. Letter codes:
#   B = 1-byte unsigned int   H = 2-byte unsigned int   I = 4-byte unsigned int
#   f = 4-byte float          d = 8-byte float (double)
# ---------------------------------------------------------------------------
CHUNK_HEADER = struct.Struct("!BIHHd")   # type, frame_id, chunk_index, chunk_count, capture_time
DET_HEADER = struct.Struct("!BIdfH")     # type, frame_id, capture_time, server_ms, num_boxes
BOX = struct.Struct("!Hfffff")           # class_id, confidence, x1, y1, x2, y2
LENGTH_PREFIX = struct.Struct("!I")      # 4-byte length used for TCP framing


def now():
    """Timestamp used for capture_time.

    time.monotonic() never jumps backwards (unlike wall-clock time), but its
    value only means something on the machine that produced it. That's fine:
    the client stamps the frame and the client does the subtraction.
    """
    return time.monotonic()


# ---------------------------------------------------------------------------
# Frame chunks
# ---------------------------------------------------------------------------
def chunk_frame(frame_id, jpeg, capture_time):
    """Cut one JPEG into a list of UDP packets, each with a chunk header."""
    chunk_count = math.ceil(len(jpeg) / CHUNK_PAYLOAD)
    if chunk_count > 65535:  # chunk_count is a 2-byte field
        raise ValueError("frame too large")

    packets = []
    for i in range(chunk_count):
        start = i * CHUNK_PAYLOAD
        piece = jpeg[start : start + CHUNK_PAYLOAD]
        header = CHUNK_HEADER.pack(MSG_FRAME_CHUNK, frame_id, i, chunk_count, capture_time)
        packets.append(header + piece)
    return packets


def pack_whole_frame(frame_id, jpeg, capture_time):
    """The TCP version of a frame: one message, chunk 0 of 1.

    TCP splits and reassembles the byte stream itself, so we don't chunk.
    Reusing the same header means the server parses both the same way.
    """
    header = CHUNK_HEADER.pack(MSG_FRAME_CHUNK, frame_id, 0, 1, capture_time)
    return header + jpeg


def parse_chunk(packet):
    """Split a chunk packet into its header fields and JPEG piece.

    Raises ValueError for anything malformed, so the server can just count
    it and move on instead of crashing on a bad packet.
    """
    if len(packet) < CHUNK_HEADER.size:
        raise ValueError("packet shorter than a chunk header")

    msg_type, frame_id, chunk_index, chunk_count, capture_time = CHUNK_HEADER.unpack_from(packet)

    if msg_type != MSG_FRAME_CHUNK:
        raise ValueError("not a frame chunk")
    if chunk_count == 0 or chunk_index >= chunk_count:
        raise ValueError("chunk index out of range")

    piece = packet[CHUNK_HEADER.size:]
    return frame_id, chunk_index, chunk_count, capture_time, piece


# ---------------------------------------------------------------------------
# Detections
# ---------------------------------------------------------------------------
def pack_detections(frame_id, capture_time, server_ms, boxes):
    """Build a reply. boxes is a list of (class_id, conf, x1, y1, x2, y2)."""
    # keep the most confident boxes if there are more than MAX_DETS
    boxes = sorted(boxes, key=lambda box: box[1], reverse=True)
    boxes = boxes[:MAX_DETS]

    message = DET_HEADER.pack(MSG_DETECTIONS, frame_id, capture_time, server_ms, len(boxes))
    for class_id, conf, x1, y1, x2, y2 in boxes:
        message += BOX.pack(class_id, conf, x1, y1, x2, y2)
    return message


def unpack_detections(message):
    """Returns (frame_id, capture_time, server_ms, boxes)."""
    if len(message) < DET_HEADER.size:
        raise ValueError("message shorter than a detection header")

    msg_type, frame_id, capture_time, server_ms, num_boxes = DET_HEADER.unpack_from(message)

    if msg_type != MSG_DETECTIONS:
        raise ValueError("not a detection message")
    if len(message) != DET_HEADER.size + num_boxes * BOX.size:
        raise ValueError("length doesn't match number of boxes")

    boxes = []
    for i in range(num_boxes):
        offset = DET_HEADER.size + i * BOX.size
        boxes.append(BOX.unpack_from(message, offset))
    return frame_id, capture_time, server_ms, boxes


# ---------------------------------------------------------------------------
# Control
# ---------------------------------------------------------------------------
def pack_control(settings):
    """settings is a dict like {"conf_threshold": 0.5, "classes": [0, 2]}."""
    return bytes([MSG_CONTROL]) + json.dumps(settings).encode()


def unpack_control(message):
    if len(message) == 0 or message[0] != MSG_CONTROL:
        raise ValueError("not a control message")
    return json.loads(message[1:].decode())


# ---------------------------------------------------------------------------
# TCP framing
# TCP delivers a stream of bytes, not separate messages. One recv() might
# return half a message, or one and a half. So each message is sent as
# [4-byte length][message], and the receiver reads exactly that many bytes.
# ---------------------------------------------------------------------------
def send_msg(sock, message):
    sock.sendall(LENGTH_PREFIX.pack(len(message)) + message)


def recv_exactly(sock, n):
    """Keep calling recv() until we have exactly n bytes."""
    data = b""
    while len(data) < n:
        more = sock.recv(n - len(data))
        if more == b"":  # recv returns empty bytes when the other side closed
            raise ConnectionError("connection closed")
        data += more
    return data


def recv_msg(sock):
    (length,) = LENGTH_PREFIX.unpack(recv_exactly(sock, LENGTH_PREFIX.size))
    return recv_exactly(sock, length)


# ---------------------------------------------------------------------------
# Self-test: python -m shared.protocol
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import random

    jpeg = os.urandom(50_000)
    packets = chunk_frame(7, jpeg, 123.5)
    random.shuffle(packets)  # UDP can deliver out of order
    pieces = {}
    for p in packets:
        _, index, _, _, piece = parse_chunk(p)
        pieces[index] = piece
    rebuilt = b"".join(pieces[i] for i in range(len(packets)))
    assert rebuilt == jpeg
    assert max(len(p) for p in packets) <= CHUNK_HEADER.size + CHUNK_PAYLOAD
    print(f"chunking ok: {len(jpeg)} bytes -> {len(packets)} packets")

    boxes = [(0, 0.91, 0.1, 0.2, 0.4, 0.8), (2, 0.55, 0.5, 0.5, 0.9, 0.9)]
    message = pack_detections(7, 123.5, 18.2, boxes)
    frame_id, capture_time, _, out = unpack_detections(message)
    assert frame_id == 7 and capture_time == 123.5 and len(out) == 2
    print(f"detections ok: {len(message)} bytes for {len(out)} boxes")

    assert unpack_control(pack_control({"conf_threshold": 0.4})) == {"conf_threshold": 0.4}
    print("control ok")
