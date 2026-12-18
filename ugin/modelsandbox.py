"""Fixed CPU model jobs in a real OS sandbox, without network or home access."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_model_job(
    request, files, output, seconds=60, memory_mib=4096, cancelled=lambda: False
):
    if request.get("operation") not in ("assess", "infer"):
        raise ValueError("Unknown isolated model job")
    if (
        type(seconds) is not int
        or not 1 <= seconds <= 3600
        or type(memory_mib) is not int
        or not 512 <= memory_mib <= 1048576
    ):
        raise ValueError("Invalid sandbox limits")
    if set(files) - {
        "candidate",
        "baseline",
        "dataset",
        "training",
        "initializer",
        *(f"prior{i}" for i in range(32)),
    }:
        raise ValueError("Unexpected sandbox input")
    if not shutil.which("bwrap") or not shutil.which("prlimit") or os.name != "posix":
        raise RuntimeError("Model sandbox unavailable; no host fallback")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Sandbox output must be a new directory")
    output.mkdir(parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="ugin-model-") as directory:
        request_path = Path(directory) / "request.json"
        request_path.write_text(json.dumps(request, allow_nan=False))
        cmd = [
            "bwrap",
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--unshare-user",
            "--disable-userns",  # no nested namespaces (kernel attack surface)
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
        ]
        if Path("/lib64").exists():
            cmd += ["--ro-bind", "/lib64", "/lib64"]
        cmd += ["--dir", "/etc", "--dir", "/etc/alternatives"]
        if Path("/etc/ld.so.cache").exists():
            cmd += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
        for pattern in ("libblas.so.*", "liblapack.so.*"):
            for link in Path("/etc/alternatives").glob(pattern):
                resolved = link.resolve()
                if not resolved.is_relative_to("/usr/lib"):
                    raise ValueError("Unexpected BLAS runtime path")
                cmd += ["--ro-bind", str(resolved), str(link)]
        executable = "/usr/bin/python3"
        if sys.prefix != sys.base_prefix:
            cmd += ["--ro-bind", sys.prefix, "/runtime"]
            executable = "/runtime/bin/python"
        cmd += [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            str(64 * 1024**2),  # RAM-backed: bounded, unlike the address space
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(Path(__file__).parent),
            "/app/ugin",
            "--ro-bind",
            str(request_path),
            "/input/request.json",
            "--bind",
            str(output),
            "/output",
        ]
        for key, path in files.items():
            path = Path(path)
            if path.is_symlink() or not path.is_file():
                raise ValueError("Only regular, non-symlink model inputs are accepted")
            cmd += ["--ro-bind", str(path.resolve()), "/input/" + key]
        # Only the sized /tmp and /output stay writable.
        cmd += ["--remount-ro", "/", "--chdir", "/app", executable, "-I", "-B",
                "/app/ugin/modelworker.py"]
        size_limit = memory_mib * 1024**2
        cmd = [
            "prlimit",
            f"--cpu={seconds}:{seconds}",
            f"--as={size_limit}:{size_limit}",
            f"--fsize={size_limit}:{size_limit}",
            "--nofile=128:128",
            "--core=0:0",
            "--",
        ] + cmd
        # A temporary file prevents attacker-controlled pipe output filling parent RAM.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            deadline = time.monotonic() + seconds + 10
            try:
                while process.poll() is None:
                    if cancelled() or time.monotonic() > deadline:
                        raise RuntimeError(
                            "Isolated model job cancelled or deadline exceeded"
                        )
                    try:
                        process.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
            if process.returncode:
                stderr.seek(0)
                detail = stderr.read(4000).decode(errors="replace")
                raise RuntimeError("Isolated model job rejected: " + detail)
        report = output / "report.json"
        if (
            report.is_symlink()
            or not report.is_file()
            or report.stat().st_size > 1024 * 1024
        ):
            raise ValueError("Missing/oversized isolated model report")
        return json.loads(report.read_text())
