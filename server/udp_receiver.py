"""
Receives frame chunks over UDP, rebuilds frames, and hands them to inference.

Runs in its own thread. The same socket is also used by the inference worker
to send replies, so replies come from port 9000, the port the client sent to.
"""

import socket

from shared import protocol
from server.reassembler import Reassembler


class UdpReceiver:
    def __init__(self, latest_frame, timeout):
        self.latest_frame = latest_frame
        self.reassembler = Reassembler(timeout)
        self.malformed = 0

        # SOCK_DGRAM = UDP. No connection: one socket talks to every client.
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # A frame is ~36 packets sent back to back. Make the OS receive buffer
        # big (4 MB) so a burst isn't dropped while this thread is busy.
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)

        # 0.0.0.0 = accept packets arriving on any network interface
        self.sock.bind(("0.0.0.0", protocol.UDP_PORT))

        # recvfrom() gives up after 20 ms, so the loop still gets to call
        # expire() regularly even when no packets are arriving.
        self.sock.settimeout(0.02)

    def run(self):
        while True:
            try:
                # 65535 is the largest possible UDP packet, so nothing gets cut off
                packet, client_addr = self.sock.recvfrom(65535)
                frame = self.reassembler.add(client_addr, packet)
                if frame is not None:
                    self.latest_frame.put(frame)
            except socket.timeout:
                pass  # no packet in the last 20 ms, that's fine
            except ValueError:
                self.malformed += 1  # bad packet: count it and keep going

            self.reassembler.expire()
