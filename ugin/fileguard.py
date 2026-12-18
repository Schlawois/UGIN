"""Geschützte, begrenzte Dateitriage. Keine Ausführung, Extraktion oder Freigabe.

Heuristische Befunde sind keine Malwarediagnose; fehlende Befunde bedeuten nicht
Unbedenklichkeit. Bleibt unabhängig vom veränderlichen Modellcode und NumPy.
"""

import hashlib
import io
import os
import stat
import zipfile
from pathlib import PurePosixPath

from .common import Denied

MAX_BYTES = 262144
EXECUTABLE_SUFFIXES = {
    ".exe",
    ".dll",
    ".com",
    ".bat",
    ".cmd",
    ".ps1",
    ".sh",
    ".py",
    ".js",
    ".vbs",
    ".scr",
    ".msi",
    ".desktop",
}


def assess(payload):
    if not isinstance(payload, bytes) or len(payload) > MAX_BYTES:
        raise Denied("Dateitriage: höchstens 256 KiB.")
    findings = []
    kind = "unknown"
    if payload.startswith(b"\x7fELF"):
        kind = "elf"
        findings.append("native_executable")
    elif payload.startswith(b"MZ"):
        kind = "pe_candidate"
        findings.append("executable_header")
    elif payload.startswith(b"#!"):
        kind = "script"
        findings.append("script_header")
    elif payload.startswith(b"%PDF-"):
        kind = "pdf"
        if any(
            token in payload
            for token in (b"/JavaScript", b"/JS", b"/Launch", b"/EmbeddedFile")
        ):
            findings.append("pdf_active_content_marker")
    elif payload.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        kind = "zip"
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = archive.infolist()
                if len(entries) > 256:
                    findings.append("archive_entry_budget")
                total = 0
                for entry in entries[:256]:
                    name = entry.filename.replace("\\", "/")
                    path = PurePosixPath(name)
                    total += entry.file_size
                    if (
                        path.is_absolute()
                        or ".." in path.parts
                        or ":" in name
                        or len(name) > 1000
                    ):
                        findings.append("archive_unsafe_path")
                    if stat.S_ISLNK(entry.external_attr >> 16):
                        findings.append("archive_symlink")
                    if entry.flag_bits & 1:
                        findings.append("archive_encrypted")
                    if entry.file_size > 64 * 1024**2 or entry.file_size > 100 * max(
                        1, entry.compress_size
                    ):
                        findings.append("archive_expansion_risk")
                    if path.suffix.casefold() in EXECUTABLE_SUFFIXES:
                        findings.append("archive_executable_member")
                    if name.casefold().endswith("vbaproject.bin"):
                        findings.append("office_macro_member")
                if total > 64 * 1024**2:
                    findings.append("archive_expansion_risk")
        except (
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            UnicodeError,
            ValueError,
            OverflowError,
        ):
            findings.append("archive_malformed")
    else:
        try:
            payload.decode("utf-8")
            kind = "utf8_text"
        except UnicodeDecodeError:
            pass
    return {
        "schema": 1,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size": len(payload),
        "kind": kind,
        "findings": sorted(set(findings)),
        "decision": "retain_quarantine",
        "executed": False,
        "extracted": False,
        "assessment": "Heuristische Triage, keine Unbedenklichkeits- oder Malwaregarantie. Keine Freigabe.",
    }


def inspect_file(path):
    # Kein Folgen von Symlinks oder Lesen von Geräten/FIFOs.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_BYTES:
            raise Denied("Nur reguläre Dateien bis 256 KiB.")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            payload = stream.read(MAX_BYTES + 1)
    finally:
        os.close(fd)
    return assess(payload)
