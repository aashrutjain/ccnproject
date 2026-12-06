"""
The control channel: lets the client change detection settings mid-session.

This runs over TCP because a settings change must arrive, and arrive once.
Speed doesn't matter here, reliability does. The server answers each change
with the settings now in effect, so the client knows it was applied.
"""

import socket

from shared import protocol


class ControlServer:
    def __init__(self, settings):
        self.settings = settings

        self.listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listen_sock.bind(("0.0.0.0", protocol.TCP_CONTROL_PORT))
        self.listen_sock.listen()

    def run(self):
        # Control traffic is rare, so we handle one client at a time.
        while True:
            conn, client_addr = self.listen_sock.accept()
            print(f"control client connected: {client_addr}", flush=True)
            try:
                while True:
                    changes = protocol.unpack_control(protocol.recv_msg(conn))
                    self.settings.update(changes)

                    conf, classes = self.settings.get()
                    print(f"settings updated: conf={conf} classes={classes}", flush=True)
                    ack = {"conf_threshold": conf, "classes": classes}
                    protocol.send_msg(conn, protocol.pack_control(ack))
            except (ConnectionError, OSError, ValueError) as e:
                print(f"control client {client_addr} disconnected ({e})", flush=True)
            finally:
                conn.close()
