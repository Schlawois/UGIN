"""Prepare an optional systemd user unit; never install, enable, or start it."""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def clean(value):
    value = str(value)
    if not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Paths must not contain control characters")
    return value


def quote(value, command=False):
    """systemd word syntax, with literal specifiers and command dollars."""
    value = clean(value).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    if command:
        value = value.replace("$", "$$")
    return '"' + value + '"'


def absolute(value, preserve_final_symlink=False):
    path = Path(clean(value)).expanduser()
    if not path.is_absolute():
        raise ValueError("Use absolute paths")
    if preserve_final_symlink:
        # Resolving a venv Python symlink would silently select system Python.
        path = path.parent.resolve() / path.name
    else:
        path = path.resolve()
    clean(path)
    return path


def render(project, learning_home, python, cpu_capacity):
    if type(cpu_capacity) is not int or not 1 <= cpu_capacity <= 4096:
        raise ValueError("Invalid detected CPU capacity")

    def command(parts):
        return " ".join(quote(part, command=True) for part in parts)

    start = command(
        [
            python,
            "-m",
            "ugin.jail",  # decision 16: no network, writes only UGIN's data
            "offline",
            "--",
            python,
            "-m",
            "ugin.learningplan",
            "run",
            "--home",
            learning_home,
            "--max-seconds",
            "86400",
        ]
    )
    stop = command([python, "-m", "ugin.serviceunit", "--stop-home", learning_home])
    # WorkingDirectory does not accept word quoting. A fixed root plus a quoted
    # PYTHONPATH avoids corrupting project paths containing spaces or backslashes.
    return (
        "# Prepared only. No learning permission is created by this unit.\n"
        "[Unit]\n"
        "Description=UGIN bounded owner learning\n"
        "StartLimitIntervalSec=300\n"
        "StartLimitBurst=3\n\n"
        "[Service]\n"
        "Type=exec\n"
        "WorkingDirectory=/\n"
        f"Environment={quote('PYTHONPATH=' + str(project))} "
        f"{quote('UGIN_LEARNING_HOME=' + str(learning_home))}\n"
        'Environment="PYTHONNOUSERSITE=1" "PYTHONUNBUFFERED=1"\n'
        f"ExecStart={start}\n"
        f"ExecStop={stop}\n"
        "Restart=on-failure\n"
        "RestartSec=10\n"
        "TimeoutStopSec=30\n"
        "KillMode=control-group\n"
        "Nice=5\n"
        "CPUAccounting=yes\n"
        f"CPUQuota={cpu_capacity * 50}%\n"
        "MemoryAccounting=yes\n"
        "MemoryHigh=45%\n"
        "MemoryMax=50%\n"
        "UMask=0077\n"
        # Learning needs no network (decision 16); netlink only for the
        # sandbox's own loopback setup.
        "RestrictAddressFamilies=AF_UNIX AF_NETLINK\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def generate(project, learning_home, python, output):
    if sys.platform != "linux":
        raise RuntimeError("This optional service unit targets the Linux supervisor")
    project = absolute(project)
    home = absolute(learning_home)
    python = absolute(python, preserve_final_symlink=True)
    output = absolute(output, preserve_final_symlink=True)
    if not project.is_dir() or any(
        not (project / "ugin" / name).is_file()
        for name in ("learningplan.py", "serviceunit.py")
    ):
        raise ValueError("Project must contain the fixed UGIN supervisor modules")
    if ":" in str(project):
        raise ValueError("Project path must not contain the PYTHONPATH separator ':'")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("Python must be an existing executable file")
    if any(char in str(python) for char in ('"', "'", "\\", "$")):
        raise ValueError(
            "systemd executable paths cannot contain quotes, backslashes or dollar signs"
        )
    if output.suffix != ".service" or not output.parent.is_dir():
        raise ValueError("Output must be a new .service file in an existing directory")
    from .learningplan import plan_at

    plan_at(home)
    requested = json.loads((home / "request.json").read_text())["desired"]
    if requested not in ("run", "pause", "stop"):
        raise ValueError("Learning home has an invalid owner request")
    capacity = len(os.sched_getaffinity(0))
    unit = render(project, home, python, capacity)
    # Exclusive creation also rejects an existing symlink without following it.
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(unit)
    return {
        "output": str(output),
        "cpu_quota_percent_of_one_core": capacity * 50,
        "detected_cpu_capacity": capacity,
        "memory_high_percent": 45,
        "memory_max_percent": 50,
        "owner_request": requested,
        "installed": False,
        "enabled": False,
        "training_started": False,
        "systemd_user_runtime": "not_tested",
        "scope": "Prepared unit only; cgroup controllers must be available to the user manager",
    }


def stop_hook(home, service_result=None, wait_seconds=20):
    """Normal stops withdraw permission; crashes retain the existing request."""
    from .learningplan import command, plan_at

    home = absolute(home)
    plan_at(home)
    result = (
        os.environ.get("SERVICE_RESULT") if service_result is None else service_result
    )
    failures = {
        "resources",
        "timeout",
        "exit-code",
        "signal",
        "core-dump",
        "watchdog",
        "start-limit-hit",
        "protocol",
        "oom-kill",
    }
    if result in failures:
        return {"owner_request_changed": False, "reason": "failed_service_cleanup"}
    # Missing or unrecognized manager metadata never grants/resumes permission.
    command(home, "stop")
    import fcntl

    lock_path = home / "learning.lock"
    deadline = time.monotonic() + wait_seconds
    if lock_path.exists():
        with lock_path.open("r") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.1)
    return {"owner_request_changed": True, "requested": "stop"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "learning-home", "python", "output"):
        parser.add_argument("--" + name)
    parser.add_argument("--stop-home", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.stop_home:
            if any((args.project, args.learning_home, args.python, args.output)):
                raise ValueError("Stop hook does not accept generator options")
            result = stop_hook(args.stop_home)
        else:
            if not all((args.project, args.learning_home, args.python, args.output)):
                raise ValueError(
                    "--project, --learning-home, --python and --output are required"
                )
            result = generate(
                args.project, args.learning_home, args.python, args.output
            )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
