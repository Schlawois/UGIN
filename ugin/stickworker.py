"""UGIN USB-stick worker: lends this PC's spare capacity to UGIN.

Started by double-click on the stick (start-windows.bat, start-linux.sh,
start-macos.command). Nothing is installed: the runtime lives on the stick and
work files in a temporary folder of this PC. Limits: about 50 % CPU, at most
50 % RAM, pause at 90 °C where a sensor is readable. Only the fixed UGIN
trainer runs; no files outside its own temporary folder are read or changed.
Stop by closing the window or Ctrl+C. Pulling the stick is fine too: progress
is streamed to UGIN continuously and another PC continues the job.
"""

import argparse
import json
import os
import platform
import shutil
import ssl
import stat
import sys
import tempfile
import time
from pathlib import Path

from .modelnet import Client, work_once

STREAM_SECONDS = 20
HELLO_SECONDS = 60


def host_info():
    """What UGIN needs to plan work; no names, users or personal files."""
    from .resourceguard import hardware

    info = {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version()}
    try:
        host = hardware()
        info.update(cpus=host["cpu_capacity"], ram_bytes=host["ram_bytes"])
    except (OSError, ValueError, AttributeError):
        info.update(cpus=os.cpu_count(), ram_bytes=None)
    try:
        import torch

        info["torch"] = str(torch.__version__)
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["torch"] = None
    return info


def pinned_client(url, credentials, ca):
    """Trust exactly the owner's coordinator certificate (pinned file)."""
    client = Client(url, credentials, ca=str(ca))
    client.context.check_hostname = False  # the pinned self-signed cert is the trust anchor
    client.context.verify_mode = ssl.CERT_REQUIRED
    return client


def public_client(url, credentials):
    """A public address (e.g. Tailscale Funnel): its certificate must be valid
    for exactly that host name under the public CAs (certifi on the stick)."""
    try:
        import certifi

        ca = certifi.where()
    except ImportError:
        ca = None  # the system store
    return Client(url, credentials, ca=ca)


def connect(config, folder, prefer=None):
    """Home-network addresses (pinned certificate) and public addresses; the
    one that worked last is tried first."""
    credentials = {"worker": config["worker"], "token": config["token"]}
    targets = [(url, True) for url in config["coordinators"]] + [
        (url, False) for url in config.get("public_coordinators", [])]
    targets.sort(key=lambda target: target[0] != prefer)
    last = None
    for url, pinned in targets:
        client = (pinned_client(url, credentials, folder / config["certificate"]) if pinned
                  else public_client(url, credentials))
        try:
            client.request("/hello", body=json.dumps(host_info()).encode())
            return client, url
        except (OSError, PermissionError, ValueError) as exc:
            last = exc
    raise ConnectionError(f"UGIN nicht erreichbar ({last})")


def sandbox_usable():
    """Linux with bubblewrap: the trainer runs confined (resourcechild refuses
    otherwise), so bwrap must really work here. Elsewhere nothing to check."""
    tool = shutil.which("bwrap") if sys.platform == "linux" else None
    if not tool:
        return True
    import subprocess

    try:
        return subprocess.run([tool, "--unshare-user", "--unshare-net", "--ro-bind", "/", "/",
                               "true"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run(config_path, max_jobs=None, idle_seconds=None, device=None):
    config_path = Path(config_path).resolve()
    folder = config_path.parent
    config = json.loads(config_path.read_text())
    stream = float(config.get("stream_seconds", STREAM_SECONDS))
    idle_seconds = float(idle_seconds or config.get("idle_seconds", 15))
    if not 1 <= stream <= 300 or not 1 <= idle_seconds <= 300:
        raise ValueError("stream_seconds and idle_seconds must be 1 to 300")
    prefix = f"ugin-stick-{config['worker']}-"
    # Leftovers of an earlier run of this stick: only own directories, never
    # through a link (the temp folder may be shared with other users).
    for old in Path(tempfile.gettempdir()).glob(prefix + "*"):
        entry = old.lstat()
        # Windows has no uids; its temp folder is per user anyway.
        if stat.S_ISDIR(entry.st_mode) and entry.st_uid == getattr(os, "getuid", lambda: 0)():
            shutil.rmtree(old, ignore_errors=True)
    workspace = Path(tempfile.mkdtemp(prefix=prefix))  # fresh, private (0700)
    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    print(__doc__.split("\n\n")[1].strip(), flush=True)
    print(f"\nGerät: {device} · Arbeitsordner: {workspace}\n", flush=True)
    if not sandbox_usable():
        print("Auf diesem PC ist bubblewrap installiert, aber nicht nutzbar "
              "(Benutzer-Namensräume gesperrt). Ohne Abschottung rechnet der Stick "
              "hier nicht.", flush=True)
        shutil.rmtree(workspace, ignore_errors=True)
        return 0
    jobs, last_hello, client, url = 0, 0.0, None, None
    try:
        while max_jobs is None or jobs < max_jobs:
            try:
                if client is None or time.monotonic() - last_hello > HELLO_SECONDS:
                    client, url = connect(config, folder, prefer=url)
                    last_hello = time.monotonic()
                    print(f"Verbunden mit UGIN ({url}).", flush=True)
                try:
                    result = work_once(workspace, client, device=device,
                                       stream_seconds=stream, max_seconds=6 * 3600)
                finally:  # finished or handed back: its files are not needed here
                    for job in (workspace / "workers").glob("*"):
                        shutil.rmtree(job, ignore_errors=True)
                if result.get("status") == "idle":
                    time.sleep(idle_seconds)
                    continue
                jobs += 1
                print(f"Auftrag {jobs} fertig: {result.get('status')}", flush=True)
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # network gone, lease lost, job rejected …
                if "trainer differs" in str(exc):
                    print("Die Software auf diesem Stick ist älter als UGIN. Bitte den "
                          "Stick vom Besitzer neu erstellen lassen.", flush=True)
                else:
                    print(f"Pause wegen: {str(exc)[:200]}", flush=True)
                client = None
                time.sleep(idle_seconds)
    except KeyboardInterrupt:
        print("Beendet.", flush=True)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-jobs", type=int)
    args = parser.parse_args()
    run(args.config, args.max_jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
