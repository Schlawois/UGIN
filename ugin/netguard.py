"""Connection limits for UGIN's HTTP(S) servers (stick gateway, owner portal).

Per-read socket timeouts alone let a client trickle one byte at a time and
keep a connection slot forever. These helpers add a cap per client address
next to the global cap, and a total deadline for the TLS handshake and for
every request head (request line and headers). Bodies read before
authentication need their own deadline (the portal's login form); the
gateway reads uploads only after authentication.
"""

import contextlib
import socket
import threading

HEAD_SECONDS = 20
MAX_PER_CLIENT = 8


def _abort(connection):
    with contextlib.suppress(OSError):
        connection.shutdown(socket.SHUT_RDWR)


def deadline(connection, seconds=HEAD_SECONDS):
    """Close ``connection`` unless the returned timer is cancelled in time."""
    timer = threading.Timer(seconds, _abort, (connection,))
    timer.daemon = True
    timer.start()
    return timer


class GuardedServer:
    """Mixin before a ThreadingHTTPServer class: at most ``max_connections``
    connections, at most ``max_per_client`` from one address; excess ones are
    dropped without a thread."""

    max_connections = 32
    max_per_client = MAX_PER_CLIENT
    # Behind a local tunnel (Tailscale Funnel) every remote client arrives as
    # loopback; then only the total cap can apply to it.
    exempt_loopback = False

    def __init__(self, *args, **kwargs):
        self.slot_lock = threading.Lock()
        self.open_total, self.open_by_client = 0, {}
        super().__init__(*args, **kwargs)

    def _take(self, client):
        with self.slot_lock:
            per_client = not (self.exempt_loopback and client in ("127.0.0.1", "::1"))
            if self.open_total >= self.max_connections or (
                per_client and self.open_by_client.get(client, 0) >= self.max_per_client
            ):
                return False
            self.open_total += 1
            self.open_by_client[client] = self.open_by_client.get(client, 0) + 1
            return True

    def _give(self, client):
        with self.slot_lock:
            self.open_total -= 1
            self.open_by_client[client] -= 1
            if not self.open_by_client[client]:
                del self.open_by_client[client]

    def process_request(self, request, client_address):
        if not self._take(client_address[0]):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._give(client_address[0])
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._give(client_address[0])


class GuardedHandler:
    """Mixin before BaseHTTPRequestHandler: each request head must arrive
    within ``head_seconds`` (the body is read later, after authentication)."""

    head_seconds = HEAD_SECONDS

    def handle_one_request(self):
        self.head_timer = deadline(self.request, self.head_seconds)
        try:
            super().handle_one_request()
        finally:
            self.head_timer.cancel()

    def parse_request(self):
        try:
            return super().parse_request()  # also reads the headers
        finally:
            self.head_timer.cancel()
