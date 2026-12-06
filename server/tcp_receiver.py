"""
The TCP baseline: same job as the UDP receiver, but frames arrive over TCP.

TCP is reliable and in order, so there is no chunking or reassembly here.
Each frame arrives as one length-prefixed message. The cost is that a lost
packet makes TCP stop and retransmit, and every byte behind it waits
(head-of-line blocking). Measuring that cost is the point of the baseline.
"""

import socket
import threading

from shared import protocol
from server.reassembler import Frame


class TcpReceiver:
    def __init__(self, latest_frame):
        self.latest_frame = latest_frame
        self.frames_received = 0

        # SOCK_STREAM = TCP. This socket only accepts new connections.
        self.listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # lets us restart the server right away without "address already in use"
        self.listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listen_sock.bind(("0.0.0.0", protocol.TCP_DATA_PORT))
        self.listen_sock.listen()

    def run(self):
        """Accept clients forever. Each client gets its own reader thread."""
        while True:
            conn, client_addr = self.listen_sock.accept()  # blocks until a client connects
            print(f"tcp client connected: {client_addr}", flush=True)

            # Turn off Nagle's algorithm. Nagle holds small writes back to batch
            # them, which would delay our small detection replies.
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            reader = threading.Thread(target=self.read_frames, args=(conn, client_addr), daemon=True)
            reader.start()

    def read_frames(self, conn, client_addr):
        """Read frames from one client until it disconnects."""
        try:
            while True:
                message = protocol.recv_msg(conn)
                frame_id, _, _, capture_time, jpeg = protocol.parse_chunk(message)
                self.frames_received += 1
                # tcp_conn tells the inference worker to reply on this connection
                frame = Frame(client_addr, frame_id, capture_time, jpeg, tcp_conn=conn)
                self.latest_frame.put(frame)
        except (ConnectionError, OSError, ValueError) as e:
            print(f"tcp client {client_addr} disconnected ({e})", flush=True)
        finally:
            conn.close()
