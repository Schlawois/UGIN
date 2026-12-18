"""Build a UGIN worker USB stick (Windows, Linux, macOS on one stick).

Owner-only, on the main PC. Creating a stick registers its own revocable
credential (the one-time approval). Runtimes (portable Python + CPU PyTorch per
OS) are copied from a local cache filled by ``fetch-runtimes``; downloading
them is a separate, explicit step.
"""

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from .modelnet import Client
from .workergateway import create_stick

PROJECT = Path(__file__).resolve().parent.parent

# Portable runtimes: folder name -> python executable inside it.
RUNTIMES = {
    "linux-x86_64": "python/bin/python3",
    "macos-arm64": "python/bin/python3",
    "macos-x86_64": "python/bin/python3",
    "windows-amd64": "python/python.exe",
}

README = """UGIN-Worker – Kurzanleitung
==========================

Dieser Stick leiht UGIN (einer privaten Lern-KI) freie Rechenleistung dieses
Computers – nur mit Erlaubnis des Besitzers dieses Computers.

Starten
  Windows:  Doppelklick auf  start-windows.bat
  macOS:    Rechtsklick auf  start-macos.command → Öffnen
  Linux:    Terminal im Stick-Ordner öffnen:  sh start-linux.sh

Was passiert
  - Es wird NICHTS installiert. Das Programm läuft vom Stick.
  - Arbeitsdateien liegen nur in einem eigenen Temp-Ordner und werden beim
    Beenden gelöscht. Andere Dateien werden weder gelesen noch verändert.
  - Höchstens etwa 50 % der CPU und 50 % des Arbeitsspeichers; Pause bei
    90 °C, wo ein Temperatursensor lesbar ist (nicht auf macOS).
  - Es wird nur über eine verschlüsselte Verbindung mit dem UGIN-Hauptrechner
    gesprochen. Übertragen werden Trainingsdaten (synthetische Aufgaben) und
    Zwischenstände des Trainings, sonst nichts.

Beenden
  Fenster schließen oder Strg+C. Der Stick darf auch einfach abgezogen
  werden: Zwischenstände werden laufend übertragen, nichts Wichtiges geht
  verloren.
"""

START_LINUX = """#!/bin/sh
# UGIN-Worker (Linux). Nichts wird installiert.
cd "$(dirname "$0")" || exit 1
PY="runtime/linux-x86_64/python/bin/python3"
if [ ! -x "$PY" ]; then
  # Without the stick runtime only a system Python with PyTorch will do.
  PY="$(command -v python3)"
  [ -n "$PY" ] && "$PY" -c "import torch" 2>/dev/null \
    || { echo "Python-Laufzeit fehlt auf dem Stick (exFAT formatieren, siehe Doku)."; exit 2; }
fi
PYTHONPATH="$PWD/app" PYTHONDONTWRITEBYTECODE=1 exec "$PY" -m ugin.stickworker --config config/stick.json
"""

START_MACOS = """#!/bin/sh
# UGIN-Worker (macOS). Nichts wird installiert.
cd "$(dirname "$0")" || exit 1
case "$(uname -m)" in arm64) ARCH=arm64 ;; *) ARCH=x86_64 ;; esac
PY="runtime/macos-$ARCH/python/bin/python3"
[ -x "$PY" ] || { echo "Python-Laufzeit für macOS-$ARCH fehlt auf dem Stick."; read -r _; exit 2; }
xattr -dr com.apple.quarantine runtime/macos-$ARCH 2>/dev/null
PYTHONPATH="$PWD/app" PYTHONDONTWRITEBYTECODE=1 "$PY" -m ugin.stickworker --config config/stick.json
echo "UGIN-Worker beendet. Fenster kann geschlossen werden."; read -r _
"""

START_WINDOWS = """@echo off
rem UGIN-Worker (Windows). Nichts wird installiert.
cd /d "%~dp0"
set PY=runtime\\windows-amd64\\python\\python.exe
if not exist "%PY%" (echo Python-Laufzeit fehlt auf dem Stick. & pause & exit /b 2)
set PYTHONDONTWRITEBYTECODE=1
"%PY%" -m ugin.stickworker --config config\\stick.json
echo UGIN-Worker beendet.
pause
"""


def copy_app(target):
    source = PROJECT / "ugin"
    destination = target / "app" / "ugin"
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.py")):
        shutil.copy2(path, destination / path.name)
    return destination


def default_coordinators(port=8444):
    """This PC in the home network: its LAN address, then its mDNS name."""
    import socket

    from .webportal import lan_addresses

    addresses = [a for a in lan_addresses() if a != "127.0.0.1"]
    return [f"https://{a}:{port}" for a in addresses] + [
        f"https://{socket.gethostname()}.local:{port}"]


def _stick_config(stick):
    path = Path(stick) / "config" / "stick.json"
    if not path.is_file():
        raise ValueError(f"{stick} is not a UGIN stick folder (config/stick.json missing)")
    return path, json.loads(path.read_text())


def add_address(stick, url):
    """Add a public address (e.g. https://<pc>.<tailnet>.ts.net) to a built stick."""
    if not str(url).startswith("https://"):
        raise ValueError("Public addresses must be https://")
    Client(url, {"worker": "x", "token": "x"})  # rejects paths, credentials in the URL
    path, config = _stick_config(stick)
    addresses = config.setdefault("public_coordinators", [])
    if url not in addresses:
        addresses.append(url)
    path.write_text(json.dumps(config, indent=2))
    return {"stick": str(stick), "public_coordinators": addresses}


def refresh_app(stick):
    """Copy the current UGIN code onto a built stick (same key and runtimes)."""
    _stick_config(stick)
    shutil.rmtree(Path(stick) / "app" / "ugin", ignore_errors=True)
    copy_app(Path(stick))
    from .modelnet import trainer_fingerprint

    return {"stick": str(stick), "trainer": trainer_fingerprint()}


def build(base, name, output, coordinators, runtime_cache=None, platforms=None):
    """Write a complete stick folder; returns a summary (no secrets)."""
    from .webportal import make_certificate, portal_home

    target = Path(output) / "UGIN-Worker"
    if target.exists():
        raise ValueError(f"{target} exists already; use an empty stick/folder")
    if not coordinators or any(not str(u).startswith("https://") for u in coordinators):
        raise ValueError("Coordinator URLs must be https://")
    credential = create_stick(base, name)
    (target / "config").mkdir(parents=True, mode=0o700)
    cert, _ = make_certificate(portal_home(base))
    shutil.copy2(cert, target / "config" / "coordinator.pem")
    config = {"worker": credential["worker"], "token": credential["token"],
              "coordinators": list(coordinators), "certificate": "coordinator.pem"}
    # The bearer token stays private where the file system has modes (ext4,
    # APFS); FAT/exFAT sticks ignore them.
    fd = os.open(target / "config" / "stick.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(config, stream, indent=2)
    copy_app(target)
    (target / "LIESMICH.txt").write_text(README)
    for file, text in (("start-linux.sh", START_LINUX), ("start-macos.command", START_MACOS)):
        (target / file).write_text(text)
        (target / file).chmod(0o755)
    (target / "start-windows.bat").write_text(START_WINDOWS.replace("\n", "\r\n"))
    copied = []
    if runtime_cache:
        for platform_name in platforms or RUNTIMES:
            source = Path(runtime_cache) / platform_name
            if not (source / RUNTIMES[platform_name]).exists():
                continue
            # FAT/exFAT sticks have no symlinks: copy the files they point to.
            shutil.copytree(source, target / "runtime" / platform_name, symlinks=False)
            copied.append(platform_name)
    return {"stick": str(target), "worker": name, "coordinators": list(coordinators),
            "runtimes": copied,
            "missing_runtimes": sorted(set(platforms or RUNTIMES) - set(copied))}


# Downloads happen only with this command and only after the owner agreed.
# The same PyTorch/numpy as the owner's training environment where wheels
# exist; "+cpu" pins the CPU-only wheels (the PyPI Linux/Windows wheels pull
# CUDA). Apple Silicon wheels of this PyTorch need macOS 14; Intel Macs end at
# PyTorch 2.2.2. Several platform tags: numpy and torch use different ones.
TORCH_DEPENDENCIES = ("filelock", "typing-extensions>=4.10.0", "setuptools>=77.0.3",
                      "sympy>=1.13.3", "mpmath", "networkx>=2.5.1", "jinja2", "markupsafe",
                      "fsspec>=0.8.5")
# Pinned digests: python-build-standalone's SHA256SUMS and python.org's
# release page (MD5 cross-checked) at download time; a changed file is refused.
SOURCES = {
    "linux-x86_64": {
        "sha256": "43576f7db1033dd57b900307f09c2e86f371152ac8a2607133afa51cbfc36064",
        "python": "https://github.com/astral-sh/python-build-standalone/releases/download/20241016/cpython-3.12.7+20241016-x86_64-unknown-linux-gnu-install_only.tar.gz",
        "pip_platform": ["manylinux_2_28_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64"],
        "torch": "torch==2.14.1+cpu"},
    "macos-arm64": {
        "sha256": "4c18852bf9c1a11b56f21bcf0df1946f7e98ee43e9e4c0c5374b2b3765cf9508",
        "python": "https://github.com/astral-sh/python-build-standalone/releases/download/20241016/cpython-3.12.7+20241016-aarch64-apple-darwin-install_only.tar.gz",
        "pip_platform": ["macosx_14_0_arm64", "macosx_11_0_arm64"], "torch": "torch==2.14.1"},
    "macos-x86_64": {
        "sha256": "60c5271e7edc3c2ab47440b7abf4ed50fbc693880b474f74f05768f5b657045a",
        "python": "https://github.com/astral-sh/python-build-standalone/releases/download/20241016/cpython-3.12.7+20241016-x86_64-apple-darwin-install_only.tar.gz",
        "pip_platform": ["macosx_10_9_x86_64"], "torch": "torch==2.2.2"},
    "windows-amd64": {
        "sha256": "0d57bb6cb078b74d23dbfe91f77d6780d45bed328911609f1f7ee2ba1606bf44",
        "python": "https://www.python.org/ftp/python/3.12.7/python-3.12.7-embed-amd64.zip",
        "pip_platform": ["win_amd64"], "torch": "torch==2.14.1+cpu"},
}


def fetch_runtimes(cache, platforms):
    """Download portable Python and CPU PyTorch for each requested OS."""
    import hashlib
    import tarfile
    import urllib.request
    import zipfile

    cache = Path(cache)
    for name in platforms:
        source = SOURCES[name]
        folder = cache / name
        if (folder / "complete.json").exists():
            continue
        shutil.rmtree(folder, ignore_errors=True)  # an interrupted attempt starts over
        folder.mkdir(parents=True)
        archive = cache / Path(source["python"]).name
        if not archive.exists():
            partial = archive.with_suffix(".part")
            urllib.request.urlretrieve(source["python"], partial)
            partial.rename(archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != source["sha256"]:
            archive.unlink()
            raise ValueError(f"Checksum mismatch for {archive.name}")
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder / "python")
            pth = next((folder / "python").glob("python3*._pth"))
            pth.write_text("python312.zip\n.\nLib\\site-packages\n..\\..\\..\\app\nimport site\n")
            site = folder / "python" / "Lib" / "site-packages"
        else:
            with tarfile.open(archive) as t:
                t.extractall(folder, filter="data")
            site = next((folder / "python" / "lib").glob("python3.*")) / "site-packages"
        platforms_args = [a for tag in source["pip_platform"] for a in ("--platform", tag)]
        # pip judges dependency markers by this (Linux) machine, not the target,
        # and would pull Linux CUDA packages for Mac/Windows; so no resolver:
        # torch's own runtime dependencies are listed explicitly.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", str(site), "--only-binary=:all:",
             "--no-deps", *platforms_args, "--python-version", "3.12",
             "--index-url", "https://download.pytorch.org/whl/cpu",
             "--extra-index-url", "https://pypi.org/simple", source["torch"], "numpy==1.26.4",
             "certifi",  # CA bundle: portable Pythons do not see the system store
             *TORCH_DEPENDENCIES],
            check=True)
        for leftover in site.glob("*.whl"):  # pip may leave wheel files with --target
            leftover.unlink()
        for script in (folder / "python" / "bin").glob("*") if (folder / "python" / "bin").exists() else []:
            script.chmod(script.stat().st_mode | stat.S_IXUSR)
        (folder / "complete.json").write_text(json.dumps(
            {"python": source["python"], "torch": source["torch"]}))
    return {name: (cache / name / "complete.json").exists() for name in platforms}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", help="UGIN data folder (default UGIN_HOME or UGINDATA)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--name", required=True)
    p.add_argument("--output", required=True, help="mounted stick or a folder")
    p.add_argument("--coordinator", action="append",
                   help="https://<main-pc-address>:8444 (repeatable; default: this "
                        "PC's home-network address and <hostname>.local)")
    p.add_argument("--runtime-cache")
    p.add_argument("--platform", action="append", choices=sorted(RUNTIMES))
    p = sub.add_parser("fetch-runtimes")
    p.add_argument("--cache", required=True)
    p.add_argument("--platform", action="append", choices=sorted(RUNTIMES))
    p = sub.add_parser("add-address", help="add a public address to a built stick")
    p.add_argument("--stick", required=True, help="the UGIN-Worker folder")
    p.add_argument("--url", required=True)
    p = sub.add_parser("refresh-app", help="copy the current UGIN code onto a built stick")
    p.add_argument("--stick", required=True, help="the UGIN-Worker folder")
    args = parser.parse_args()
    base = Path(args.home or os.environ.get("UGIN_HOME") or PROJECT / "UGINDATA")
    if args.command == "build":
        result = build(base, args.name, args.output, args.coordinator or default_coordinators(),
                       args.runtime_cache, args.platform)
    elif args.command == "add-address":
        result = add_address(args.stick, args.url)
    elif args.command == "refresh-app":
        result = refresh_app(args.stick)
    else:
        result = fetch_runtimes(args.cache, args.platform or sorted(RUNTIMES))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
