"""HTTPS portal: password + authenticator (standard) or e-mail code (option)."""

import base64
import http.client
import json
import os
import shutil
import socket
import ssl
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlencode

from test_dispatch_staging020 import wait_until_accepting
from ugin import webportal as wp
from ugin.common import Denied, serve

RFC_SECRET = base64.b32encode(b"12345678901234567890").decode()
SECRET = base64.b32encode(b"0123456789abcdefghij").decode()
PASSWORD = "korrekt-pferd-batterie"


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class CryptoTests(unittest.TestCase):
    def test_rfc4226_hotp_vectors(self):
        expected = ["755224", "287082", "359152", "969429", "338314",
                    "254676", "287922", "162583", "399871", "520489"]
        self.assertEqual([wp.hotp(RFC_SECRET, c) for c in range(10)], expected)

    def test_totp_window_and_replay(self):
        now = 1_800_000_000
        step = now // 30
        code = wp.hotp(SECRET, step)
        self.assertEqual(wp.totp_step(SECRET, code, now, 0), step)
        self.assertIsNone(wp.totp_step(SECRET, code, now, step))  # already used
        self.assertEqual(wp.totp_step(SECRET, wp.hotp(SECRET, step - 1), now, 0), step - 1)
        self.assertIsNone(wp.totp_step(SECRET, wp.hotp(SECRET, step - 3), now, 0))
        self.assertIsNone(wp.totp_step(SECRET, "12a456", now, 0))

    def test_password_hash(self):
        stored = wp.hash_password(PASSWORD)
        self.assertTrue(stored.startswith("scrypt$"))
        self.assertTrue(wp.check_password(stored, PASSWORD))
        self.assertFalse(wp.check_password(stored, PASSWORD + "x"))
        self.assertFalse(wp.check_password("garbage", PASSWORD))


@unittest.skipUnless(shutil.which("openssl"), "openssl required")
class HomeNetworkTests(unittest.TestCase):
    def test_only_home_network_clients_are_served(self):
        from ugin.webportal import home_network

        for address in ("127.0.0.1", "192.168.1.20", "10.0.0.5", "fe80::1%eth0",
                        "::ffff:192.168.1.20", "fd12:3456::1"):
            self.assertTrue(home_network(address), address)
        for address in ("100.101.102.103", "fd7a:115c:a1e0::5", "8.8.8.8",
                        "2a00:1450::1"):
            self.assertFalse(home_network(address), address)


class PortalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "web"
        self.home.mkdir(mode=0o700)
        self.clock = Clock()
        step = int(self.clock() // 30)
        wp.setup(self.home, PASSWORD, SECRET, wp.hotp(SECRET, step - 1), self.clock())
        self.mails = []
        self.portal = wp.Portal(self.home, clock=self.clock,
                                mailer=lambda home, subject, body: self.mails.append(body))

    def tearDown(self):
        self.temp.cleanup()

    def code(self, offset=0):
        return wp.hotp(SECRET, int(self.clock() // 30) + offset)

    def events(self):
        log = (self.home / "audit.jsonl").read_text().splitlines()
        return [json.loads(line)["event"] for line in log]

    def test_setup_refuses_overwrite_and_files_are_private(self):
        with self.assertRaises(SystemExit):
            wp.setup(self.home, PASSWORD, SECRET, self.code(), self.clock())
        self.assertEqual((self.home / "portal.json").stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.home / "key.pem").stat().st_mode & 0o777, 0o600)
        self.assertNotIn(PASSWORD, (self.home / "portal.json").read_text())

    def test_setup_requires_a_working_authenticator_code(self):
        other = Path(self.temp.name) / "other"
        other.mkdir(mode=0o700)
        with self.assertRaises(SystemExit):
            wp.setup(other, PASSWORD, SECRET, "000000", self.clock())
        self.assertFalse((other / "portal.json").exists())

    def test_password_then_totp_and_code_replay_refused(self):
        token = self.portal.login_password("10.0.0.2", PASSWORD)
        session = self.portal.second_factor(token, "10.0.0.2", self.code(), "totp")
        self.assertIsNotNone(self.portal.session(session, "10.0.0.2"))
        self.assertIsNone(self.portal.session(session, "10.0.0.9"))  # bound to IP
        token = self.portal.login_password("10.0.0.2", PASSWORD)
        with self.assertRaises(Denied):  # same code again
            self.portal.second_factor(token, "10.0.0.2", self.code(), "totp")

    def test_lockout_after_failures(self):
        for _ in range(wp.LOCKOUT_FAILURES):
            with self.assertRaises(Denied):
                self.portal.login_password("10.0.0.3", "falsch")
        with self.assertRaisesRegex(Denied, "Fehlversuche"):
            self.portal.login_password("10.0.0.3", PASSWORD)
        self.clock.now += wp.LOCKOUT_SECONDS + 1
        self.portal.login_password("10.0.0.3", PASSWORD)

    def test_lockout_is_audited_once_per_lockout(self):
        def lock_out():
            for _ in range(wp.LOCKOUT_FAILURES):
                with self.assertRaises(Denied):
                    self.portal.login_password("10.0.0.3", "falsch")
            for _ in range(20):  # hammering a locked IP must not grow the log
                with self.assertRaisesRegex(Denied, "Fehlversuche"):
                    self.portal.login_password("10.0.0.3", PASSWORD)

        lock_out()
        self.assertEqual(self.events().count("login_locked"), 1)
        self.clock.now += wp.LOCKOUT_SECONDS + 1
        lock_out()  # a new lockout is audited again
        self.assertEqual(self.events().count("login_locked"), 2)

    def test_pending_login_and_session_expire(self):
        token = self.portal.login_password("10.0.0.4", PASSWORD)
        self.clock.now += wp.PENDING_SECONDS + 1
        with self.assertRaises(Denied):
            self.portal.second_factor(token, "10.0.0.4", self.code(), "totp")
        token = self.portal.login_password("10.0.0.4", PASSWORD)
        session = self.portal.second_factor(token, "10.0.0.4", self.code(), "totp")
        self.clock.now += wp.SESSION_IDLE + 1
        self.assertIsNone(self.portal.session(session, "10.0.0.4"))

    def test_email_code_option(self):
        token = self.portal.login_password("10.0.0.5", PASSWORD)
        with self.assertRaises(Denied):  # not configured yet
            self.portal.send_email_code(token, "10.0.0.5")
        wp.write_private(self.home / "email.json", {"host": "x"})
        self.portal.send_email_code(token, "10.0.0.5")
        code = self.mails[-1].split(": ")[1][:6]
        with self.assertRaises(Denied):
            self.portal.second_factor(token, "10.0.0.5", "000000", "email")
        session = self.portal.second_factor(token, "10.0.0.5", code, "email")
        self.assertEqual(self.portal.session(session, "10.0.0.5")["method"], "email")

    def test_email_code_keeps_the_pending_login_alive_for_its_lifetime(self):
        wp.write_private(self.home / "email.json", {"host": "x"})
        token = self.portal.login_password("10.0.0.7", PASSWORD)
        self.clock.now += 4 * 60
        self.assertEqual(self.portal.send_email_code(token, "10.0.0.7"),
                         wp.EMAIL_CODE_SECONDS)
        code = self.mails[-1].split(": ")[1][:6]
        self.clock.now += 4 * 60  # 8 minutes after the password step
        self.assertGreater(8 * 60, wp.PENDING_SECONDS)
        session = self.portal.second_factor(token, "10.0.0.7", code, "email")
        self.assertEqual(self.portal.session(session, "10.0.0.7")["method"], "email")
        # The code itself still expires after 10 minutes.
        token = self.portal.login_password("10.0.0.7", PASSWORD)
        self.clock.now += 4 * 60
        self.portal.send_email_code(token, "10.0.0.7")
        code = self.mails[-1].split(": ")[1][:6]
        self.clock.now += wp.EMAIL_CODE_SECONDS + 1
        with self.assertRaises(Denied):
            self.portal.second_factor(token, "10.0.0.7", code, "email")

    def test_email_code_expires_and_has_limited_tries(self):
        wp.write_private(self.home / "email.json", {"host": "x"})
        token = self.portal.login_password("10.0.0.6", PASSWORD)
        self.portal.send_email_code(token, "10.0.0.6")
        code = self.mails[-1].split(": ")[1][:6]
        for _ in range(3):
            with self.assertRaises(Denied):
                self.portal.second_factor(token, "10.0.0.6", "999999", "email")
        with self.assertRaises(Denied):  # correct code, but too many tries
            self.portal.second_factor(token, "10.0.0.6", code, "email")

    def test_step_up_for_sensitive_actions(self):
        self.assertTrue(self.portal.step_up(self.code()))
        self.assertFalse(self.portal.step_up(self.code()))  # one use only
        self.assertFalse(self.portal.step_up("123456"))

    def test_step_up_failures_lock_out_even_a_correct_code(self):
        for _ in range(wp.LOCKOUT_FAILURES):
            self.assertFalse(self.portal.step_up("000000", "10.0.0.8"))
        self.assertFalse(self.portal.step_up(self.code(), "10.0.0.8"))  # locked
        self.assertTrue(self.portal.step_up(self.code(), "10.0.0.9"))  # per IP
        self.clock.now += wp.LOCKOUT_SECONDS + 1
        self.assertTrue(self.portal.step_up(self.code(), "10.0.0.8"))
        # Without an IP all callers share one counter.
        for _ in range(wp.LOCKOUT_FAILURES):
            self.assertFalse(self.portal.step_up("000000"))
        self.clock.now += 30
        self.assertFalse(self.portal.step_up(self.code()))
        self.clock.now += wp.LOCKOUT_SECONDS + 1
        self.assertTrue(self.portal.step_up(self.code()))


@unittest.skipUnless(shutil.which("openssl"), "openssl required")
class HttpsEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.home = root / "web"
        self.home.mkdir(mode=0o700)
        self.clock = Clock()
        wp.setup(self.home, PASSWORD, SECRET, wp.hotp(SECRET, int(self.clock() // 30) - 1),
                 self.clock())
        # Fake UGIN brain on a real unix socket (same rpc protocol as the App).
        self.calls = []

        def brain(uid, message):
            self.calls.append(message["op"])
            return {
                "status": {"learning": {"state": "idle"}, "supervisor": {"effective": "ready"}},
                "chat.submit": {"job": "abc123"},
                "chat.job": {"status": "done", "answer": "Hallo <b>Welt</b>"},
                "chat.history": [["user", "Hi"], ["assistant", "Hallo"]],
                "learning.start": {"status": "started"},
            }[message["op"]]

        self.stop = threading.Event()
        self.socket = root / "brain.sock"
        threading.Thread(target=serve, args=(self.socket, brain, self.stop),
                         daemon=True).start()
        self.assertTrue(wait_until_accepting(self.socket))
        self.portal = wp.Portal(self.home, self.socket, clock=self.clock)
        cert, key = wp.make_certificate(self.home)
        self.server = wp.serve(self.portal, "127.0.0.1", 0, cert, key)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.context = ssl.create_default_context(cafile=str(cert))
        self.context.check_hostname = False  # cert names the LAN host, not 127.0.0.1 alias

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.stop.set()
        self.temp.cleanup()

    def request(self, method, path, form=None, cookies=None, port=None, data=None, csrf=None):
        conn = http.client.HTTPSConnection("127.0.0.1", port or self.server.server_address[1],
                                           context=self.context, timeout=10)
        headers = {"X-UGIN": csrf} if csrf else {}
        body = json.dumps(data) if data is not None else None
        if form is not None:
            body = urlencode(form)
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        if cookies:
            headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in cookies.items())
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response, data

    def login(self):
        response, _ = self.request("POST", "/login", {"password": PASSWORD})
        pending = response.getheader("Set-Cookie").split(";")[0].split("=", 1)[1]
        code = wp.hotp(SECRET, int(self.clock() // 30))
        response, _ = self.request("POST", "/2fa", {"code": code, "method": "totp"},
                                   {"ugin_pending": pending})
        cookie = [c for c in response.msg.get_all("Set-Cookie") if c.startswith("ugin_session=")][0]
        self.assertIn("Secure", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        return {"ugin_session": cookie.split(";")[0].split("=", 1)[1]}

    def test_unauthenticated_requests_go_to_login(self):
        response, _ = self.request("GET", "/")
        self.assertEqual((response.status, response.getheader("Location")), (303, "/login"))
        for method, path in (("GET", "/api/view"), ("GET", "/api/history"), ("GET", "/workers"),
                             ("POST", "/api/message"), ("POST", "/api/action")):
            response, _ = self.request(method, path, data={} if method == "POST" else None)
            self.assertEqual((response.status, response.getheader("Location")), (303, "/login"), path)
        self.assertEqual(self.calls, [])
        response, body = self.request("GET", "/login")
        self.assertEqual(response.status, 200)
        self.assertIn("default-src 'self'", response.getheader("Content-Security-Policy"))
        self.assertIn("max-age", response.getheader("Strict-Transport-Security"))

    def test_idle_connection_does_not_block_the_portal(self):
        idle = socket.create_connection(("127.0.0.1", self.server.server_address[1]))
        try:  # connected, but never sends a TLS ClientHello
            started = time.monotonic()
            response, _ = self.request("GET", "/login")
            self.assertEqual(response.status, 200)
            self.assertLess(time.monotonic() - started, 5)
        finally:
            idle.close()

    def test_connection_cap_and_deadlines(self):
        cert, key = self.home / "cert.pem", self.home / "key.pem"
        with mock.patch.multiple(wp, MAX_CONNECTIONS=1, HANDSHAKE_SECONDS=1,
                                 REQUEST_SECONDS=1):
            server = wp.serve(self.portal, "127.0.0.1", 0, cert, key)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            port = server.server_address[1]
            try:
                idle = socket.create_connection(("127.0.0.1", port))
                with idle:
                    with self.assertRaises(OSError):  # only slot taken: dropped
                        self.request("GET", "/login", port=port)
                    idle.settimeout(5)
                    self.assertEqual(idle.recv(1), b"")  # handshake deadline
                for _ in range(50):  # the slot is free again
                    try:
                        response, _ = self.request("GET", "/login", port=port)
                        break
                    except OSError:
                        time.sleep(0.1)
                self.assertEqual(response.status, 200)
                quiet = self.context.wrap_socket(socket.create_connection(("127.0.0.1", port)))
                with quiet:  # TLS up, but no request: closed after the deadline
                    quiet.settimeout(5)
                    self.assertEqual(quiet.recv(1), b"")
                time.sleep(0.5)
                slow = self.context.wrap_socket(socket.create_connection(("127.0.0.1", port)))
                with slow:  # login form announced, body trickles: cut after the deadline
                    slow.settimeout(5)
                    slow.sendall(b"POST /login HTTP/1.0\r\nContent-Length: 100\r\n\r\npass")
                    started = time.monotonic()
                    try:
                        while slow.recv(100):
                            pass
                    except (ConnectionResetError, ssl.SSLError):
                        pass
                    self.assertLess(time.monotonic() - started, 4)
            finally:
                server.shutdown()
                server.server_close()

    def test_email_code_reissues_pending_cookie_for_code_lifetime(self):
        wp.write_private(self.home / "email.json", {"host": "x"})
        mails = []
        self.portal.mailer = lambda home, subject, body: mails.append(body)
        response, _ = self.request("POST", "/login", {"password": PASSWORD})
        pending = response.getheader("Set-Cookie").split(";")[0].split("=", 1)[1]
        self.clock.now += 4 * 60
        response, _ = self.request("POST", "/2fa/email", {}, {"ugin_pending": pending})
        self.assertEqual((response.status, response.getheader("Location")),
                         (303, "/2fa/email-code"))
        cookie = response.getheader("Set-Cookie")
        self.assertTrue(cookie.startswith(f"ugin_pending={pending}; "
                                          f"Max-Age={wp.EMAIL_CODE_SECONDS};"), cookie)
        self.clock.now += 4 * 60
        code = mails[-1].split(": ")[1][:6]
        response, _ = self.request("POST", "/2fa", {"code": code, "method": "email"},
                                   {"ugin_pending": pending})
        self.assertEqual((response.status, response.getheader("Location")), (303, "/"))

    def test_wrong_password_and_code(self):
        response, body = self.request("POST", "/login", {"password": "falsch"})
        self.assertEqual(response.status, 400)
        response, _ = self.request("POST", "/login", {"password": PASSWORD})
        pending = response.getheader("Set-Cookie").split(";")[0].split("=", 1)[1]
        response, _ = self.request("POST", "/2fa", {"code": "000000", "method": "totp"},
                                   {"ugin_pending": pending})
        self.assertEqual(response.status, 400)

    def test_dashboard_chat_and_csrf(self):
        cookies = self.login()
        response, body = self.request("GET", "/", cookies=cookies)
        self.assertEqual(response.status, 200)
        csrf = body.split(b'name="csrf" value="')[1].split(b'"')[0].decode()
        response, body = self.request("GET", "/api/view", cookies=cookies)
        view = json.loads(body)
        self.assertEqual((view["learning"]["mode"], view["sticks"]), ("stopped", None))
        start = {"op": "learning.start"}
        response, _ = self.request("POST", "/api/action", cookies=cookies, data=start)
        self.assertEqual(response.status, 403)  # missing CSRF token
        self.assertNotIn("learning.start", self.calls)
        response, _ = self.request("POST", "/api/action", cookies=cookies, data=start, csrf=csrf)
        self.assertEqual(response.status, 200)
        self.assertIn("learning.start", self.calls)
        response, body = self.request("POST", "/api/message", cookies=cookies, data={"text": "Hallo"}, csrf=csrf)
        self.assertEqual(json.loads(body), {"job": "abc123", "moved": True})  # the page had not loaded the conversation
        response, body = self.request("GET", "/api/job?id=abc123", cookies=cookies)
        # Data, never a page: the script inserts it as text, so no HTML injection.
        self.assertIn("application/json", response.getheader("Content-Type"))
        self.assertEqual(json.loads(body)["answer"]["shown"], [["text", "Hallo <b>Welt</b>"]])
        response, _ = self.request("POST", "/api/message", cookies=cookies, data={"text": "x" * 4001}, csrf=csrf)
        self.assertEqual(response.status, 400)
        response, _ = self.request("POST", "/api/quit", cookies=cookies, data={}, csrf=csrf)
        self.assertEqual(response.status, 404)  # ending UGIN is for the owner's own PC only
        response, _ = self.request("POST", "/logout", {"csrf": csrf}, cookies)
        response, _ = self.request("GET", "/", cookies=cookies)
        self.assertEqual(response.status, 303)
        log = (self.home / "audit.jsonl").read_text()
        self.assertIn("login_ok", log)
        self.assertIn('"op": "learning.start"', log)
        self.assertNotIn(PASSWORD, log)
        self.assertNotIn("Hallo", log)
        self.assertEqual(os.stat(self.home / "audit.jsonl").st_mode & 0o777, 0o600)

    def test_training_state_without_the_brain(self):
        cookies = self.login()
        self.portal.brain_socket = None
        response, body = self.request("GET", "/api/view", cookies=cookies)
        view = json.loads(body)
        self.assertEqual(response.status, 200)
        self.assertFalse(view["safety"]["fine"])
        self.assertIn("läuft auf dem PC gerade nicht", view["safety"]["note"])
        response, body = self.request("GET", "/api/history", cookies=cookies)
        self.assertEqual(response.status, 503)
        self.assertIn("./start.sh", json.loads(body)["error"])

    def test_the_buttons_without_the_brain_and_its_refusals(self):
        calls = []

        class Trainer:
            def __init__(self, name, running):
                self.name, self.on = name, running

            def running(self):
                return self.on

            def status(self):
                return {"effective": "running" if self.on else "stopped", "slot": None}

            def __getattr__(self, op):
                return lambda: calls.append((self.name, op)) or {}

        plan, run = Trainer("Lehrplan", True), Trainer("Dauerbetrieb", True)
        self.portal.brain_socket = None
        with mock.patch.object(wp.Portal, "_trainers", return_value=(plan, run)):
            self.assertEqual(self.portal.call("status")["continuous"]["effective"], "running")
            for op in ("start", "pause", "stop"):
                self.portal.call("learning." + op)
            run.on = False
            self.portal.call("learning.pause")  # only the curriculum runs
            self.assertEqual(calls, [("Dauerbetrieb", "start"), ("Dauerbetrieb", "pause"), ("Lehrplan", "pause"), ("Dauerbetrieb", "stop"),
                                     ("Lehrplan", "stop"), ("Lehrplan", "pause")])
            calls.clear()
            with mock.patch.object(wp.Portal, "_brain", side_effect=Denied("Weltlabor zuerst stoppen")), self.assertRaises(Denied):
                self.portal.call("learning.start")  # the running brain said no: nothing is started behind its back
            self.assertEqual(calls, [])
            with mock.patch.object(wp.Portal, "_brain", side_effect=TimeoutError("timed out")):  # it hangs
                self.portal.call("learning.pause")
                self.portal.call("learning.stop")
                self.assertEqual(self.portal.call("status")["safety"]["reason"], "UGIN antwortet auf dem PC gerade nicht.")
                with self.assertRaises(TimeoutError):  # a lab may be running: a start needs its word
                    self.portal.call("learning.start")
            self.assertEqual(calls, [("Lehrplan", "pause"), ("Dauerbetrieb", "stop"), ("Lehrplan", "stop")])

    def test_an_expired_sign_in_leads_back_to_the_password(self):
        response, _ = self.request("POST", "/login", {"password": PASSWORD})
        pending = dict([response.getheader("Set-Cookie").split(";")[0].split("=", 1)])
        self.clock.now += 3600
        response, body = self.request("POST", "/2fa", {"code": "000000", "method": "totp"}, pending)
        self.assertEqual(response.status, 400)
        self.assertIn(b'href="/login"', body)

    def test_workers_page_lists_sticks_and_revokes_with_fresh_code(self):
        from ugin import workergateway

        base = Path(self.temp.name) / "base"
        credential = workergateway.create_stick(base, "freund-1")
        workergateway.queue(base).hello("freund-1", {"system": "Windows", "machine": "AMD64",
                                                     "cpus": 8, "ram_bytes": 16 * 1024**3})
        workergateway.attach_portal(self.portal, base)
        cookies = self.login()
        response, body = self.request("GET", "/workers", cookies=cookies)
        self.assertEqual(response.status, 200)
        self.assertIn(b"freund-1", body)
        self.assertIn(b"online", body)
        self.assertIn(b"Windows AMD64, 8 Kerne, 16.0 GB", body)
        csrf = body.split(b'name="csrf" value="')[1].split(b'"')[0].decode()
        form = {"csrf": csrf, "stick": "freund-1", "code": "000000"}
        response, _ = self.request("POST", "/workers/revoke", form, cookies)
        self.assertEqual(response.status, 400)
        self.clock.now += 30  # the login code is used up; the next one is fresh
        form["code"] = wp.hotp(SECRET, int(self.clock() // 30))
        response, _ = self.request("POST", "/workers/revoke", form, cookies)
        self.assertEqual((response.status, response.getheader("Location")), (303, "/workers"))
        self.assertFalse(workergateway.queue(base).authenticate("freund-1", credential["token"]))
        self.assertIn("stick_revoked", (self.home / "audit.jsonl").read_text())
