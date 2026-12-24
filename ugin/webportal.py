"""Password + authenticator protected HTTPS portal for UGIN (e.g. from an iPad).

Login: password, then a 6-digit code from an authenticator app (TOTP, RFC
6238; standard) or, as a second option, a one-time code sent by e-mail. The
portal grants no new authority: chat, status and training controls go through
the existing App API on the brain socket (the same calls as the desktop), or
the existing supervisor controls. Security services, permissions and limits
are not reachable from here.
"""

import argparse
import base64
import getpass
import hashlib
import hmac
import html
import http.server
import ipaddress
import json
import math
import os
import secrets
import socket
import ssl
import struct
import subprocess
import threading
import time
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import appui
from .appui import plain_page
from .common import Denied, atomic_write, rpc
from .netguard import GuardedHandler, GuardedServer, deadline

PROJECT = Path(__file__).resolve().parent.parent
TOTP_STEP, TOTP_DIGITS = 30, 6
SESSION_IDLE, SESSION_MAX = 1800, 12 * 3600
PENDING_SECONDS = 300
LOCKOUT_FAILURES, LOCKOUT_SECONDS = 5, 900
EMAIL_CODE_SECONDS = 600
MIN_PASSWORD = 12
MAX_BODY = 16384
HANDSHAKE_SECONDS, REQUEST_SECONDS = 15, 30
MAX_CONNECTIONS = 32


# ------------------------------------------------------------------ crypto


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=2**14, r=8, p=1, maxmem=64 * 1024**2
    )
    return "scrypt$16384$8$1$%s$%s" % (
        base64.b64encode(salt).decode(),
        base64.b64encode(digest).decode(),
    )


def check_password(stored, password):
    try:
        kind, n, r, p, salt, expected = stored.split("$")
        if kind != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode(),
            salt=base64.b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            maxmem=64 * 1024**2,
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, base64.b64decode(expected))


def hotp(secret, counter):
    key = base64.b32decode(secret, casefold=True)
    mac = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = mac[-1] & 0x0F
    value = struct.unpack(">I", mac[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(value % 10**TOTP_DIGITS).zfill(TOTP_DIGITS)


def totp_step(secret, code, now, last_step):
    """Matching time step (±1 for clock drift) newer than ``last_step``."""
    if not isinstance(code, str) or len(code) != TOTP_DIGITS or not code.isdigit():
        return None
    current = int(now // TOTP_STEP)
    for step in (current - 1, current, current + 1):
        if step > last_step and hmac.compare_digest(hotp(secret, step), code):
            return step
    return None


def provisioning_uri(secret, account="owner"):
    return (
        f"otpauth://totp/UGIN:{account}?secret={secret}&issuer=UGIN"
        f"&algorithm=SHA1&digits={TOTP_DIGITS}&period={TOTP_STEP}"
    )


# ------------------------------------------------------------------ storage


def portal_home(base=None):
    root = Path(base or os.environ.get("UGIN_HOME") or PROJECT / "UGINDATA") / "web"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(root, 0o700)
    return root


def read_private(path):
    path = Path(path)
    if path.stat().st_mode & 0o077:
        raise PermissionError(f"{path} must be private (0600)")
    return json.loads(path.read_text())


def write_private(path, value):
    atomic_write(path, json.dumps(value, indent=2).encode(), mode=0o600)


# ------------------------------------------------------------------ portal


class Portal:
    """Authentication state and the bounded set of portal actions."""

    def __init__(self, home, brain_socket=None, learning_home=None,
                 selfimprove_home=None, clock=time.time, mailer=None):
        self.home = Path(home)
        self.config = read_private(self.home / "portal.json")
        self.brain_socket = Path(brain_socket) if brain_socket else None
        self.learning_home = learning_home
        self.selfimprove_home = selfimprove_home
        self.clock = clock
        self.mailer = mailer or send_mail
        self.lock = threading.Lock()
        self.pending = {}   # token -> {"ip", "created", "until", "email_code", "email_until"}
        self.sessions = {}  # token -> {"ip", "created", "seen", "csrf", "method"}
        self.failures = {}  # ip or ("step_up", ip) -> [timestamps]
        self.lockout_audited = {}  # ip -> failure that started the audited lockout
        self.last_step = int(self.config.get("last_totp_step", 0))
        self.sticks = None  # optional provider set by the worker gateway

    # audit -------------------------------------------------------------
    def audit(self, event, ip, **extra):
        record = {"at": self.clock(), "event": event, "ip": ip, **extra}
        with (self.home / "audit.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        os.chmod(self.home / "audit.jsonl", 0o600)

    # rate limiting -----------------------------------------------------
    def locked(self, ip):
        now = self.clock()
        recent = [t for t in self.failures.get(ip, []) if now - t < LOCKOUT_SECONDS]
        self.failures[ip] = recent
        return len(recent) >= LOCKOUT_FAILURES

    def fail(self, ip, stage):
        self.failures.setdefault(ip, []).append(self.clock())
        self.audit("login_failed", ip, stage=stage)

    def audit_lockout(self, ip):
        # Once per lockout, not per refused request: while locked no failure is
        # recorded, so the newest one identifies the lockout.
        started = self.failures[ip][-1]
        if self.lockout_audited.get(ip) != started:
            self.lockout_audited[ip] = started
            self.audit("login_locked", ip)

    # login -------------------------------------------------------------
    def login_password(self, ip, password):
        with self.lock:
            if self.locked(ip):
                self.audit_lockout(ip)
                raise Denied("Zu viele Fehlversuche. Bitte später erneut versuchen.")
            if not check_password(self.config["password"], password or ""):
                self.fail(ip, "password")
                raise Denied("Anmeldung fehlgeschlagen.")
            token = secrets.token_urlsafe(32)
            now = self.clock()
            self.pending[token] = {"ip": ip, "created": now, "until": now + PENDING_SECONDS}
            self.audit("password_ok", ip)
            return token

    def _pending(self, token, ip):
        item = self.pending.get(token or "")
        if not item or item["ip"] != ip or self.clock() > item["until"]:
            self.pending.pop(token or "", None)
            raise Denied("Anmeldung abgelaufen. Bitte neu beginnen.")
        return item

    def email_available(self):
        return (self.home / "email.json").exists()

    def send_email_code(self, token, ip):
        """Mail a one-time code; returns the pending login's remaining seconds."""
        with self.lock:
            item = self._pending(token, ip)
            if not self.email_available():
                raise Denied("E-Mail-Bestätigung ist nicht eingerichtet.")
            code = f"{secrets.randbelow(10**6):06d}"
            now = self.clock()
            item["email_code"] = hashlib.sha256(code.encode()).hexdigest()
            item["email_until"] = now + EMAIL_CODE_SECONDS
            item["email_tries"] = 0
            # The pending login lives as long as the code the mail promises.
            item["until"] = max(item["until"], item["email_until"])
            lifetime = math.ceil(item["until"] - now)
        self.mailer(self.home, "UGIN-Anmeldecode",
                    f"Dein UGIN-Anmeldecode: {code}\nGültig 10 Minuten. "
                    "Wenn du dich nicht anmeldest, ignoriere diese E-Mail.")
        self.audit("email_code_sent", ip)
        return lifetime

    def second_factor(self, token, ip, code, method):
        with self.lock:
            if self.locked(ip):
                raise Denied("Zu viele Fehlversuche. Bitte später erneut versuchen.")
            item = self._pending(token, ip)
            ok = False
            if method == "totp":
                step = totp_step(self.config["totp_secret"], code, self.clock(),
                                 self.last_step)
                if step is not None:
                    # A code is valid once only (replay protection).
                    self.last_step = step
                    self.config["last_totp_step"] = step
                    write_private(self.home / "portal.json", self.config)
                    ok = True
            elif method == "email" and item.get("email_code"):
                item["email_tries"] += 1
                ok = (
                    self.clock() <= item["email_until"]
                    and item["email_tries"] <= 3
                    and hmac.compare_digest(
                        item["email_code"],
                        hashlib.sha256((code or "").encode()).hexdigest(),
                    )
                )
            if not ok:
                self.fail(ip, method)
                raise Denied("Code ungültig.")
            del self.pending[token]
            session = secrets.token_urlsafe(32)
            now = self.clock()
            self.sessions[session] = {"ip": ip, "created": now, "seen": now,
                                      "csrf": secrets.token_urlsafe(24), "method": method}
            self.failures.pop(ip, None)
            self.audit("login_ok", ip, method=method)
            return session

    def session(self, token, ip):
        with self.lock:
            item = self.sessions.get(token or "")
            now = self.clock()
            if (
                not item
                or item["ip"] != ip
                or now - item["seen"] > SESSION_IDLE
                or now - item["created"] > SESSION_MAX
            ):
                self.sessions.pop(token or "", None)
                return None
            item["seen"] = now
            return item

    def logout(self, token, ip):
        with self.lock:
            if self.sessions.pop(token or "", None):
                self.audit("logout", ip)

    def step_up(self, code, ip=None):
        """Fresh authenticator code for sensitive actions (stick approval).

        Failures count per ``ip`` (one shared counter without it) under the
        login lockout rules; while locked even a correct code is refused.
        """
        key = ("step_up", ip)
        with self.lock:
            if self.locked(key):
                return False
            step = totp_step(self.config["totp_secret"], code, self.clock(), self.last_step)
            if step is None:
                self.failures.setdefault(key, []).append(self.clock())
                return False
            self.last_step = step
            self.config["last_totp_step"] = step
            write_private(self.home / "portal.json", self.config)
            self.failures.pop(key, None)
            return True

    # actions -----------------------------------------------------------
    def _brain(self, op, params=None):
        try:
            if self.brain_socket:
                return rpc(self.brain_socket, op, params or {})
        except (FileNotFoundError, ConnectionRefusedError):
            pass  # no service listens there
        raise appui.NotRunning("UGIN läuft auf dem PC gerade nicht. Starte es dort mit ./start.sh.")

    def _trainers(self):
        """(curriculum, continuous run beside it), each None if it is not set up."""
        from .continuous import ContinuousRun
        from .supervisorctl import Supervisor

        supervisor = Supervisor.discover(self.learning_home) if self.learning_home else None
        return supervisor, supervisor and ContinuousRun.discover(Path(self.learning_home).resolve().parent / "continuous")

    def call(self, op, params=None):
        """The page's calls reach the brain. While it does not run, the training state and its
        buttons go straight to the training; a refusal of the brain stands. A brain that hangs
        must not keep the owner from pausing or stopping, but a start needs its word."""
        try:
            return self._brain(op, params)
        except OSError as exc:
            supervisor, run = self._trainers()
            if op == "status":
                from .trainservice import cpu_temperature

                reason = str(exc) if isinstance(exc, appui.NotRunning) else "UGIN antwortet auf dem PC gerade nicht."
                return {"supervisor": supervisor and supervisor.status(), "continuous": run and run.status(),
                        "temperature": cpu_temperature(), "safety": {"reason": reason}}
            if supervisor is None or op not in ("learning.start", "learning.pause", "learning.stop"):
                raise
            if op == "learning.pause":
                from .continuous import pause_training

                return pause_training(supervisor, run)
            if op == "learning.stop":
                if run:
                    run.stop()
                return supervisor.stop()
            if not isinstance(exc, appui.NotRunning):
                raise
            return (run or supervisor).start()

    def stick_count(self):
        if not self.sticks:
            return None
        hosts = self.sticks.overview()["hosts"]
        return {"online": sum(bool(h["online"]) for h in hosts), "total": len(hosts)}

    def machine_rows(self):
        """More rows for "Technik": graphics card and self-improvement."""
        from .resourceguard import gpu_status

        rows = [["Grafikkarte", f"{d['temperature_c']:.0f} °C, {d['used_mib']:.0f} von {d['total_mib']:.0f} MB belegt"]
                for d in gpu_status().get("devices", [])]
        if self.selfimprove_home and Path(self.selfimprove_home, "champion.json").exists():
            from . import selfimprove

            si = selfimprove.status(self.selfimprove_home)
            rows.append(["Selbstverbesserung", f"Version {si['champion']} ({si['champion_status']})"])
        return rows


def send_mail(home, subject, body):
    """SMTP with the owner's own account from email.json (entered by the owner)."""
    import smtplib

    config = read_private(Path(home) / "email.json")
    message = EmailMessage()
    message["From"], message["To"] = config["sender"], config["recipient"]
    message["Subject"] = subject
    message.set_content(body)
    context = ssl.create_default_context()
    if config.get("security", "starttls") == "ssl":
        with smtplib.SMTP_SSL(config["host"], int(config["port"]), context=context,
                              timeout=20) as smtp:
            smtp.login(config["username"], config["password"])
            smtp.send_message(message)
    else:
        with smtplib.SMTP(config["host"], int(config["port"]), timeout=20) as smtp:
            smtp.starttls(context=context)
            smtp.login(config["username"], config["password"])
            smtp.send_message(message)


# ------------------------------------------------------------------ HTTP

MAX_CHAT = 4000
BACK = '<p><a href="/">Zurück zu UGIN</a></p>'


def form(action, fields, button, csrf=None):
    hidden = f'<input type="hidden" name="csrf" value="{html.escape(csrf)}">' if csrf else ""
    return f'<form method="post" action="{action}">{hidden}{fields}<p><button>{html.escape(button)}</button></p></form>'


def make_handler(portal):
    api = appui.Api(portal.call, sticks=portal.stick_count, extra=portal.machine_rows, max_message=MAX_CHAT)

    class Handler(GuardedHandler, http.server.BaseHTTPRequestHandler):
        server_version = "UGIN"
        sys_version = ""

        def log_message(self, *args):
            pass  # no tokens or codes in logs; the audit log records events

        timeout = REQUEST_SECONDS  # idle or slow connections are closed

        def setup(self):
            # TLS handshake on this connection's thread under a deadline, never
            # in the accept loop: a silent client must not block the portal.
            if not home_network(self.client_address[0]):
                raise ConnectionRefusedError("Portal nur im Heimnetz")
            self.request.settimeout(HANDSHAKE_SECONDS)
            if isinstance(self.request, ssl.SSLSocket):
                timer = deadline(self.request, HANDSHAKE_SECONDS)  # also against trickling
                try:
                    self.request.do_handshake()
                finally:
                    timer.cancel()
            super().setup()

        @property
        def ip(self):
            return self.client_address[0]

        def cookie(self, name):
            for part in (self.headers.get("Cookie") or "").split(";"):
                key, _, value = part.strip().partition("=")
                if key == name:
                    return value
            return None

        def send(self, status, body, kind="text/html; charset=utf-8", cookies=(), location=None):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Strict-Transport-Security", "max-age=31536000")
            for name, value in appui.SECURITY_HEADERS:
                self.send_header(name, value)
            for name, value, age in cookies:
                self.send_header("Set-Cookie", f"{name}={value}; Max-Age={age}; Path=/; "
                                 "Secure; HttpOnly; SameSite=Strict")
            if location:
                self.send_header("Location", location)
            self.end_headers()
            self.wfile.write(body)

        def redirect(self, location, cookies=()):
            self.send(303, b"", cookies=cookies, location=location)

        def json(self, status, value):
            self.send(status, json.dumps(value, ensure_ascii=False, default=str).encode(),
                      "application/json; charset=utf-8")

        def form_data(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 <= size <= MAX_BODY:
                raise Denied("Anfrage zu groß.")
            # Read before login: a total deadline, not only per read (slow bodies).
            timer = deadline(self.request, REQUEST_SECONDS)
            try:
                body = self.rfile.read(size)
            finally:
                timer.cancel()
            data = parse_qs(body.decode("utf-8", "replace"))
            return {k: v[0] for k, v in data.items()}

        def authed(self, data=None):
            session = portal.session(self.cookie("ugin_session"), self.ip)
            if session is None:
                self.redirect("/login")
                return None
            if data is not None and not hmac.compare_digest(
                data.get("csrf", ""), session["csrf"]
            ):
                self.send(403, plain_page("Abgelehnt", '<p class="error">Ungültiges Formular.</p>'))
                return None
            return session

        # GET ---------------------------------------------------------
        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            if path == "/static/app.css":
                return self.send(200, appui.CSS.encode(), "text/css; charset=utf-8")
            if path == "/static/app.js":
                return self.send(200, appui.JS.encode(), "text/javascript; charset=utf-8")
            if path == "/login":
                return self.send(200, plain_page("Anmeldung", form(
                    "/login", '<p><input type="password" name="password" autocomplete="current-password" placeholder="Passwort" aria-label="Passwort" required></p>',
                    "Weiter")))
            if path == "/2fa":
                email = form("/2fa/email", "", "Code per E-Mail senden") if portal.email_available() else ""
                return self.send(200, plain_page("Bestätigung", form(
                    "/2fa", '<input type="hidden" name="method" value="totp"><p>Code aus der Authenticator-App:</p>'
                    '<p><input name="code" inputmode="numeric" autocomplete="one-time-code" pattern="[0-9]{6}" aria-label="Code" required></p>',
                    "Anmelden") + email))
            if path == "/2fa/email-code":
                return self.send(200, plain_page("E-Mail-Code", form(
                    "/2fa", '<input type="hidden" name="method" value="email"><p>Code aus der E-Mail:</p>'
                    '<p><input name="code" inputmode="numeric" pattern="[0-9]{6}" aria-label="Code" required></p>', "Anmelden")))
            session = self.authed()
            if session is None:
                return None
            if path == "/":
                return self.send(200, appui.app_page(session["csrf"], api, portal=True))
            if path == "/workers":
                body = (portal.sticks.render(session["csrf"]) if portal.sticks
                        else '<div class="card"><p class="muted">Die Sticks sind gerade nicht eingeschaltet.</p></div>')
                return self.send(200, plain_page("USB-Sticks", body, BACK))
            if path.startswith("/api/"):
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                return appui.answer_json(self, lambda: api.get(path, query))
            return self.send(404, plain_page("Nicht gefunden", BACK))

        # POST --------------------------------------------------------
        def do_POST(self):
            path = urlsplit(self.path).path
            if path.startswith("/api/"):
                if self.authed({"csrf": self.headers.get("X-UGIN") or ""}) is None:
                    return None
                return appui.answer_json(self, lambda: self.api_post(path))
            try:
                data = self.form_data()
                if path == "/login":
                    token = portal.login_password(self.ip, data.get("password", ""))
                    return self.redirect("/2fa", [("ugin_pending", token, PENDING_SECONDS)])
                if path == "/2fa/email":
                    token = self.cookie("ugin_pending")
                    lifetime = portal.send_email_code(token, self.ip)
                    # The token passed _pending(); the cookie now lasts as long as the code.
                    return self.redirect("/2fa/email-code", [("ugin_pending", token, lifetime)])
                if path == "/2fa":
                    session = portal.second_factor(self.cookie("ugin_pending"), self.ip,
                                                   data.get("code", ""), data.get("method", "totp"))
                    return self.redirect("/", [("ugin_pending", "", 0),
                                               ("ugin_session", session, SESSION_MAX)])
                session = self.authed(data)
                if session is None:
                    return None
                if path == "/logout":
                    portal.logout(self.cookie("ugin_session"), self.ip)
                    return self.redirect("/login", [("ugin_session", "", 0)])
                if path.startswith("/workers/") and portal.sticks:
                    portal.sticks.action(path, data, portal, self.ip)
                    return self.redirect("/workers")
                return self.send(404, plain_page("Nicht gefunden", BACK))
            except Denied as exc:
                login = path in ("/login", "/2fa", "/2fa/email")
                target = "/2fa" if self.cookie("ugin_pending") in portal.pending else "/login"  # after 5 minutes only the password helps
                body = f'<div class="card"><p class="error">{html.escape(str(exc))}</p><p><a href="{target if login else "/"}">Zurück</a></p></div>'
                return self.send(400, plain_page("Hinweis", body))

        def api_post(self, path):
            data = appui.read_json_body(self)
            value = api.post(path, data)
            if value is not None:
                portal.audit(path.removeprefix("/api/"), self.ip, **({"op": data["op"]} if path == "/api/action" else {}))
            return value

    return Handler


def serve(portal, host, port, cert, key, stop=None):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)

    class Server(GuardedServer, http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def __init__(self, *args):
            # Over the caps (total, per address): dropped, no thread.
            self.max_connections = MAX_CONNECTIONS
            super().__init__(*args)

        def handle_error(self, request, client_address):
            # Failed or abandoned TLS handshakes were dropped quietly in accept()
            # before; keep it so. Errors on established connections still print.
            if request.version() is not None:
                super().handle_error(request, client_address)

    server = Server((host, port), make_handler(portal))
    server.socket = context.wrap_socket(server.socket, server_side=True,
                                        do_handshake_on_connect=False)
    if stop is not None:
        threading.Thread(target=lambda: (stop.wait(), server.shutdown()), daemon=True).start()
    return server


# ------------------------------------------------------------------ setup


# Tailscale (CGNAT range and its IPv6 prefix): another network, not the home.
TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))


def home_network(address):
    """Decision 12: the portal answers only the home network (private,
    link-local, loopback), never tailnet or internet peers."""
    ip = ipaddress.ip_address(address.split("%")[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return (ip.is_private or ip.is_link_local or ip.is_loopback) and not any(
        ip in net for net in TAILNET if net.version == ip.version)


def lan_addresses():
    addresses = {"127.0.0.1"}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # no packet is sent for UDP connect
            addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(addresses)


def make_certificate(home):
    cert, key = home / "cert.pem", home / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    host = socket.gethostname()
    names = [f"DNS:{host}", f"DNS:{host}.local", "DNS:localhost"] + [
        f"IP:{a}" for a in lan_addresses()]
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
         "-nodes", "-days", "825", "-subj", "/CN=UGIN", "-addext",
         "subjectAltName=" + ",".join(names), "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True)
    os.chmod(key, 0o600)
    return cert, key


def certificate_fingerprint(cert):
    out = subprocess.run(["openssl", "x509", "-in", str(cert), "-noout", "-fingerprint",
                          "-sha256"], check=True, capture_output=True, text=True).stdout
    return out.strip().split("=", 1)[-1]


def setup(home, password=None, secret=None, confirm=None, now=None):
    """Owner-only: set password and authenticator; refuses to overwrite."""
    home = Path(home)
    if (home / "portal.json").exists():
        raise SystemExit("Portal ist schon eingerichtet (zum Zurücksetzen portal.json löschen).")
    if password is None:
        password = getpass.getpass("Neues Website-Passwort (mind. 12 Zeichen): ")
        if password != getpass.getpass("Passwort wiederholen: "):
            raise SystemExit("Passwörter stimmen nicht überein.")
    if len(password) < MIN_PASSWORD:
        raise SystemExit(f"Passwort zu kurz (mindestens {MIN_PASSWORD} Zeichen).")
    secret = secret or base64.b32encode(secrets.token_bytes(20)).decode()
    uri = provisioning_uri(secret)
    if confirm is None:
        try:
            import qrcode

            qr = qrcode.QRCode(border=1)
            qr.add_data(uri)
            qr.print_ascii(invert=True)
        except ImportError:
            pass
        print("In Google Authenticator: + → QR-Code scannen, oder Schlüssel eingeben:")
        print(" ".join(secret[i:i + 4] for i in range(0, len(secret), 4)))
        confirm = input("Aktuellen 6-stelligen Code aus der App zur Bestätigung: ").strip()
    step = totp_step(secret, confirm, time.time() if now is None else now, 0)
    if step is None:
        raise SystemExit("Code passt nicht – Einrichtung abgebrochen, nichts gespeichert.")
    write_private(home / "portal.json", {
        "schema": 1, "password": hash_password(password), "totp_secret": secret,
        "last_totp_step": step, "created": time.time()})
    cert, _ = make_certificate(home)
    return {"portal": str(home), "certificate_sha256": certificate_fingerprint(cert),
            "addresses": lan_addresses()}


def email_setup(home):
    """Owner enters their own SMTP account; the password never leaves email.json."""
    home = Path(home)
    value = {
        "host": input("SMTP-Server (z. B. smtp.gmail.com): ").strip(),
        "port": int(input("Port (465 für SSL, 587 für STARTTLS): ").strip() or "587"),
        "username": input("Benutzername/E-Mail-Adresse: ").strip(),
    }
    value["security"] = "ssl" if value["port"] == 465 else "starttls"
    value["sender"] = value["username"]
    value["recipient"] = input(f"Empfänger der Codes [{value['username']}]: ").strip() or value["username"]
    value["password"] = getpass.getpass("App-Passwort des E-Mail-Kontos: ")
    write_private(home / "email.json", value)
    return {"email": "eingerichtet", "recipient": value["recipient"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", help="UGIN data folder (default UGIN_HOME or UGINDATA)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    sub.add_parser("email-setup")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 makes the portal reachable in the home network")
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--brain-socket")
    p.add_argument("--learning-home")
    p.add_argument("--selfimprove-home")
    args = parser.parse_args()
    base = Path(args.home or os.environ.get("UGIN_HOME") or PROJECT / "UGINDATA")
    home = portal_home(base)
    if args.command == "setup":
        print(json.dumps(setup(home), indent=2, ensure_ascii=False))
        return
    if args.command == "email-setup":
        print(json.dumps(email_setup(home), indent=2, ensure_ascii=False))
        return
    brain = args.brain_socket or (
        "/run/ugin-brain/api.sock" if Path("/run/ugin-brain/api.sock").exists()
        else str(base / "state" / "brain.sock"))
    portal = Portal(home, brain, args.learning_home or os.environ.get("UGIN_LEARNING_HOME")
                    or base / "learning", args.selfimprove_home or base / "selfimprove")
    try:
        from .workergateway import attach_portal
    except ImportError:  # gateway not installed: portal works without it
        pass
    else:
        attach_portal(portal, base)
    cert, key = make_certificate(home)
    server = serve(portal, args.host, args.port, cert, key)
    shown = lan_addresses() if args.host in ("0.0.0.0", "::") else [args.host]
    for address in shown:
        print(f"UGIN-Portal: https://{address}:{args.port}", flush=True)
    print(f"Zertifikat SHA-256 {certificate_fingerprint(cert)}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
