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
        if not self.brain_socket or not self.brain_socket.exists():
            raise Denied("UGIN-Dienst läuft nicht (kein brain-Socket).")
        return rpc(self.brain_socket, op, params or {})

    def status(self):
        from .resourceguard import gpu_status
        from .trainservice import cpu_temperature

        value = {"time": self.clock(), "cpu_temperature_c": cpu_temperature(),
                 "gpu": gpu_status()}
        try:
            brain = self._brain("status")
            value["learning"] = brain.get("learning")
            value["supervisor"] = brain.get("supervisor")
            value["resource"] = brain.get("resource")
            value["memory"] = brain.get("memory")
            value["brain"] = "verbunden"
        except (Denied, OSError) as exc:
            value["brain"] = str(exc)[:200]
            if self.learning_home:
                from .supervisorctl import Supervisor

                supervisor = Supervisor.discover(self.learning_home)
                value["supervisor"] = supervisor.status() if supervisor else None
        if self.selfimprove_home and Path(self.selfimprove_home, "champion.json").exists():
            from . import selfimprove

            si = selfimprove.status(self.selfimprove_home)
            value["selfimprove"] = {k: si[k] for k in
                                    ("champion", "champion_status", "procedure_id",
                                     "knowledge_records")}
        if self.sticks:
            value["workers"] = self.sticks.overview()
        return value

    def training(self, desired):
        op = {"start": "learning.start", "pause": "learning.pause",
              "stop": "learning.stop"}.get(desired)
        if not op:
            raise Denied("Unbekannte Trainingsaktion.")
        try:
            return self._brain(op)
        except Denied:
            if not self.learning_home:
                raise
            from .supervisorctl import Supervisor

            supervisor = Supervisor.discover(self.learning_home)
            if supervisor is None:
                raise
            return {"start": supervisor.start, "pause": supervisor.pause,
                    "stop": supervisor.stop}[desired]()

    def chat(self, message):
        if not isinstance(message, str) or not 1 <= len(message) <= 4000:
            raise Denied("Nachricht muss 1–4000 Zeichen haben.")
        return self._brain("chat.submit", {"message": message})

    def chat_job(self, job):
        return self._brain("chat.job", {"job": job})

    def history(self):
        return self._brain("chat.history")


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

CSS = """
:root{--bg:#f6f7f9;--fg:#15181d;--muted:#5d6673;--card:#fff;--line:#d9dee5;--accent:#2457c5;--bad:#b42318;--ok:#137333}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--fg:#e8ebef;--muted:#9aa4b1;--card:#1a1f25;--line:#2c333c;--accent:#7aa2ff;--bad:#ff8a80;--ok:#7ddc9a}}
*{box-sizing:border-box}body{margin:0;font:16px/1.45 -apple-system,system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:860px;margin:0 auto;padding:16px}h1{font-size:1.4rem;margin:.2rem 0 1rem}h2{font-size:1.05rem;margin:0 0 .6rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:0 0 14px}
nav{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px}nav a{color:var(--accent);text-decoration:none}
input,textarea,button{font:inherit;padding:10px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);width:100%}
button{background:var(--accent);color:#fff;border:0;cursor:pointer;width:auto;min-width:120px}
.row{display:flex;gap:8px;flex-wrap:wrap}.row form{margin:0}.muted{color:var(--muted)}.error{color:var(--bad)}.ok{color:var(--ok)}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;margin:0}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
.msg{border-top:1px solid var(--line);padding:8px 0}.msg b{display:block;color:var(--muted);font-size:.85rem}
"""

JS = """
async function refresh(){const el=document.getElementById('live');if(!el)return;
try{const r=await fetch('/api/status',{credentials:'same-origin'});if(!r.ok)return;const s=await r.json();
el.textContent=JSON.stringify({temperatur_cpu:s.cpu_temperature_c,gpu:s.gpu,lehrplan:s.supervisor&&s.supervisor.effective,selbstverbesserung:s.selfimprove,worker:s.workers},null,1);}catch(e){}}
setInterval(refresh,5000);
"""


def page(title, body, csrf=None, nav=True):
    links = ('<nav><a href="/">Übersicht</a><a href="/chat">Chat</a>'
             '<a href="/workers">Worker &amp; Sticks</a>'
             f'<form method="post" action="/logout"><input type="hidden" name="csrf" value="{html.escape(csrf or "")}">'
             '<button>Abmelden</button></form></nav>') if nav else ""
    return (
        "<!doctype html><html lang=de><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)} – UGIN</title>"
        '<link rel=stylesheet href="/static/app.css"><script src="/static/app.js" defer></script>'
        f"</head><body><main><h1>{html.escape(title)}</h1>{links}{body}</main></body></html>"
    ).encode()


def form(action, fields, button, csrf=None):
    hidden = f'<input type="hidden" name="csrf" value="{html.escape(csrf)}">' if csrf else ""
    return f'<form method="post" action="{action}">{hidden}{fields}<p><button>{html.escape(button)}</button></p></form>'


def make_handler(portal):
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
            self.send_header("Cache-Control", "no-store")
            self.send_header("Strict-Transport-Security", "max-age=31536000")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; frame-ancestors 'none'; form-action 'self'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for name, value, age in cookies:
                self.send_header("Set-Cookie", f"{name}={value}; Max-Age={age}; Path=/; "
                                 "Secure; HttpOnly; SameSite=Strict")
            if location:
                self.send_header("Location", location)
            self.end_headers()
            self.wfile.write(body)

        def redirect(self, location, cookies=()):
            self.send(303, b"", cookies=cookies, location=location)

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
                self.send(403, page("Abgelehnt", "<p class=error>Ungültiges Formular.</p>", nav=False))
                return None
            return session

        # GET ---------------------------------------------------------
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/static/app.css":
                return self.send(200, CSS.encode(), "text/css; charset=utf-8")
            if path == "/static/app.js":
                return self.send(200, JS.encode(), "text/javascript; charset=utf-8")
            if path == "/login":
                return self.send(200, page("Anmeldung", form(
                    "/login", '<p><input type="password" name="password" autocomplete="current-password" placeholder="Passwort" required></p>',
                    "Weiter"), nav=False))
            if path == "/2fa":
                email = form("/2fa/email", "", "Code per E-Mail senden") if portal.email_available() else ""
                return self.send(200, page("Bestätigung", form(
                    "/2fa", '<input type="hidden" name="method" value="totp"><p>Code aus der Authenticator-App:</p>'
                    '<p><input name="code" inputmode="numeric" autocomplete="one-time-code" pattern="[0-9]{6}" required></p>',
                    "Anmelden") + email, nav=False))
            if path == "/2fa/email-code":
                return self.send(200, page("E-Mail-Code", form(
                    "/2fa", '<input type="hidden" name="method" value="email"><p>Code aus der E-Mail:</p>'
                    '<p><input name="code" inputmode="numeric" pattern="[0-9]{6}" required></p>', "Anmelden"), nav=False))
            session = self.authed()
            if session is None:
                return None
            if path == "/api/status":
                return self.send(200, json.dumps(portal.status(), default=str).encode(),
                                 "application/json")
            if path == "/":
                status = portal.status()
                sup = status.get("supervisor") or {}
                si = status.get("selfimprove") or {}
                controls = "".join(
                    form("/training", f'<input type="hidden" name="desired" value="{d}">', label, session["csrf"])
                    for d, label in (("start", "Training starten / fortsetzen"), ("pause", "Pause"), ("stop", "Stopp")))
                body = (
                    '<div class=card><h2>Training</h2><dl>'
                    f"<dt>UGIN-Dienst</dt><dd>{html.escape(str(status.get('brain')))}</dd>"
                    f"<dt>Lehrplan</dt><dd>{html.escape(str(sup.get('effective', '–')))} · Runden {sup.get('rounds_done', '–')}/{sup.get('rounds_planned', '–')}</dd>"
                    f"<dt>Selbstverbesserung</dt><dd>Champion v{html.escape(str(si.get('champion', '–')))} ({html.escape(str(si.get('champion_status', '–')))})</dd>"
                    f"<dt>CPU-Temperatur</dt><dd>{html.escape(str(status.get('cpu_temperature_c')))} °C</dd>"
                    f"</dl><div class=row>{controls}</div></div>"
                    '<div class=card><h2>Live</h2><pre id=live class=muted>lädt …</pre></div>'
                )
                return self.send(200, page("UGIN", body, session["csrf"]))
            if path == "/chat":
                query = parse_qs(urlsplit(self.path).query)
                answer = ""
                if "job" in query:
                    job = portal.chat_job(query["job"][0][:64])
                    answer = ('<p class=muted>UGIN denkt … Seite neu laden.</p>' if job.get("status") == "running"
                              else f'<div class=msg><b>UGIN</b>{html.escape(str(job.get("answer", "")))}</div>')
                try:
                    history = portal.history()
                except Denied as exc:
                    history, answer = [], f"<p class=error>{html.escape(str(exc))}</p>"
                messages = "".join(
                    f'<div class=msg><b>{html.escape(str(m[0] if isinstance(m, (list, tuple)) else m.get("role", "")))}</b>'
                    f'{html.escape(str(m[1] if isinstance(m, (list, tuple)) else m.get("text", m)))}</div>'
                    for m in (history or [])[-20:])
                body = ('<div class=card>' + form("/chat", '<p><textarea name="message" rows="3" maxlength="4000" required></textarea></p>',
                        "Senden", session["csrf"]) + answer + "</div>"
                        f"<div class=card><h2>Verlauf</h2>{messages or '<p class=muted>leer</p>'}</div>")
                return self.send(200, page("Chat", body, session["csrf"]))
            if path == "/workers":
                body = (portal.sticks.render(session["csrf"]) if portal.sticks
                        else "<div class=card><p class=muted>Worker-Gateway ist nicht verbunden.</p></div>")
                return self.send(200, page("Worker & Sticks", body, session["csrf"]))
            return self.send(404, page("Nicht gefunden", "", session["csrf"]))

        # POST --------------------------------------------------------
        def do_POST(self):
            path = urlsplit(self.path).path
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
                if path == "/training":
                    portal.training(data.get("desired", ""))
                    portal.audit("training", self.ip, desired=data.get("desired"))
                    return self.redirect("/")
                if path == "/chat":
                    job = portal.chat(data.get("message", ""))["job"]
                    portal.audit("chat", self.ip)
                    return self.redirect(f"/chat?job={job}")
                if path.startswith("/workers/") and portal.sticks:
                    portal.sticks.action(path, data, portal, self.ip)
                    return self.redirect("/workers")
                return self.send(404, page("Nicht gefunden", "", session["csrf"]))
            except Denied as exc:
                login = path in ("/login", "/2fa", "/2fa/email")
                target = "/login" if path == "/login" else "/2fa"
                body = f'<div class=card><p class=error>{html.escape(str(exc))}</p><p><a href="{target if login else "/"}">Zurück</a></p></div>'
                return self.send(400, page("Hinweis", body, nav=False))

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
