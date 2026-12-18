"""Begrenzte JSON-IPC, atomare Dateien und authentisierte lokale Peer-Identität."""

import hashlib
import json
import os
import socket
import struct
import tempfile
import time
from pathlib import Path

MAX_MESSAGE = 65536


class Denied(Exception):
    pass


class SandboxUnavailable(Denied):
    """Nur fehlende technische Isolation, kein Ersatz für fehlgeschlagene Tests."""

    pass


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def atomic_write(path, data, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ugin-", dir=path.parent)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise Denied("Dateipfad außerhalb des Arbeitsbereichs.")
    return path


def peer_uid(conn):
    _, uid, _ = struct.unpack(
        "3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    return uid


def recv_json(conn, timeout=None):
    data = bytearray()
    deadline = time.monotonic() + timeout if timeout is not None else None
    while b"\n" not in data:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Denied("Gesamtzeitlimit für IPC-Nachricht erreicht.")
            conn.settimeout(min(conn.gettimeout() or remaining, remaining))
        chunk = conn.recv(min(4096, MAX_MESSAGE + 1 - len(data)))
        if not chunk:
            raise Denied("Unvollständige Nachricht.")
        data.extend(chunk)
        if len(data) > MAX_MESSAGE:
            raise Denied("Nachricht zu groß.")
    line, rest = bytes(data).split(b"\n", 1)
    if rest:
        raise Denied("Nur eine Nachricht pro Verbindung erlaubt.")

    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise Denied("Doppelter JSON-Schlüssel.")
            result[k] = v
        return result

    try:
        value = json.loads(
            line,
            object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError()),
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise Denied("Ungültiges JSON.") from exc
    if not isinstance(value, dict):
        raise Denied("JSON-Objekt erwartet.")
    return value


def send_json(conn, value):
    payload = canonical(value)
    if len(payload) > MAX_MESSAGE - 1:
        raise Denied("Antwort zu groß.")
    conn.sendall(payload + b"\n")


def rpc(path, op, params=None):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(20)
        conn.connect(str(path))
        send_json(
            conn, {"v": 1, "id": os.urandom(12).hex(), "op": op, "params": params or {}}
        )
        answer = recv_json(conn)
    if not answer.get("ok"):
        raise Denied(answer.get("error", "Aktion verweigert."))
    return answer["result"]


def serve(path, handler, stop, mode=0o660):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Nie einen erreichbaren Dienst durch einen zweiten Prozess verdrängen.
    if path.exists():
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                path.unlink()
            else:
                raise RuntimeError("Socket wird bereits verwendet.")
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        os.chmod(path, mode)
        server.listen(8)
        server.settimeout(0.3)
        try:
            while not stop.is_set():
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(2)
                    try:
                        msg = recv_json(conn, timeout=2)
                        if (
                            set(msg) != {"v", "id", "op", "params"}
                            or type(msg["v"]) is not int
                            or msg["v"] != 1
                        ):
                            raise Denied("Ungültiges API-Schema.")
                        if (
                            not isinstance(msg["id"], str)
                            or not 1 <= len(msg["id"]) <= 64
                        ):
                            raise Denied("Ungültige Request-ID.")
                        if not isinstance(msg["op"], str) or not isinstance(
                            msg["params"], dict
                        ):
                            raise Denied("Ungültige Operation.")
                        result = handler(peer_uid(conn), msg)
                        send_json(conn, {"ok": True, "result": result})
                    except (Denied, ValueError, KeyError, TypeError, OSError) as exc:
                        try:
                            send_json(conn, {"ok": False, "error": str(exc)[:300]})
                        except OSError:
                            pass
        finally:
            path.unlink(missing_ok=True)


def now():
    return time.time()
