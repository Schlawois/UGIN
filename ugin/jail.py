"""Fixed write and network boundary for UGIN's long-running processes.

Decision 16: UGIN reads everything but writes only in its own data folder,
reaches the network only where a role needs it (portal, stick gateway) and
never sets up services or autostart entries. Enforced by bubblewrap, not by
correct code: the host is read-only, the data folder is the only writable
place, /tmp and /dev/shm are private, the session's runtime folder (D-Bus,
the systemd user manager, Wayland) is hidden, and so are the USD's own state
and approval socket. ``offline`` roles (brain, learning) have no network.
Fails closed: without bubblewrap nothing starts.
"""

import os
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
ROLES = ("offline", "online")


def data_home():
    return Path(os.environ.get("UGIN_HOME") or PROJECT / "UGINDATA").resolve()


def lease_file():
    """The one-heavy-job lease (resourcechild) shared across all jails."""
    path = Path(f"/tmp/ugin-compute-{os.getuid()}.lock")
    os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600))
    return path


def prefix(role, writable=(), hidden=()):
    """bwrap arguments for ``role``; ``writable`` dirs besides the data folder,
    ``hidden`` dirs inside them that the role must not see (USD state)."""
    if role not in ROLES:
        raise ValueError("Unknown jail role")
    if os.environ.get("UGIN_JAIL") == role or os.environ.get("UGIN_JAIL") == "offline":
        return []  # already inside an equal or stricter jail
    tool = shutil.which("bwrap")
    if not tool:
        raise RuntimeError("bubblewrap (bwrap) fehlt: UGIN startet nur abgeschottet")
    lease = lease_file()
    command = [tool, "--ro-bind", "/", "/", "--dev", "/dev"]
    for node in sorted(Path("/dev").glob("nvidia*")):  # CUDA needs them read-write
        command += ["--dev-bind", str(node), str(node)]
    command += ["--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/dev/shm",
                "--bind", str(lease), str(lease)]
    runtime = Path(f"/run/user/{os.getuid()}")
    if runtime.is_dir():
        command += ["--tmpfs", str(runtime)]
    folders = sorted({data_home(), *(Path(p).resolve() for p in writable)})
    for folder in folders:
        if Path.home().resolve().is_relative_to(folder):
            raise ValueError("The jail may not write the home folder or above")
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        command += ["--bind", str(folder), str(folder)]
    for folder in hidden:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        command += ["--tmpfs", str(folder.resolve())]
    command += ["--unshare-ipc", "--die-with-parent", "--setenv", "UGIN_JAIL", role,
                "--unsetenv", "DBUS_SESSION_BUS_ADDRESS", "--unsetenv", "XDG_RUNTIME_DIR",
                "--unsetenv", "DISPLAY", "--unsetenv", "WAYLAND_DISPLAY",
                "--unsetenv", "SSH_AUTH_SOCK"]
    if role == "offline":
        command += ["--unshare-net"]
    return command + ["--"]


def guarded(state):
    """What no jailed role may see inside the demo state: USD keys and state,
    the owner's approval socket."""
    state = Path(state)
    return [state / "usd", state / "admin"]


def main():
    """``python -m ugin.jail ROLE -- COMMAND...`` for the shell starters."""
    args = sys.argv[1:]
    if len(args) < 3 or args[0] not in ROLES or args[1] != "--":
        raise SystemExit("Aufruf: python -m ugin.jail {offline|online} -- BEFEHL ...")
    from .appui import browser_folders

    # Portal and stick gateway share the network with the page on this PC: a browser's cookie would open it for them.
    hidden = guarded(data_home() / "state") + ([data_home() / "web"] if args[0] == "offline" else browser_folders())
    # An owner-chosen learning folder outside UGINDATA is UGIN data too.
    learning = os.environ.get("UGIN_LEARNING_HOME")
    # Only an existing one: "./train.sh init" must create a new home itself.
    extra = [learning] if learning and Path(learning).is_dir() else []
    command = prefix(args[0], writable=extra, hidden=hidden) + args[2:]
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
