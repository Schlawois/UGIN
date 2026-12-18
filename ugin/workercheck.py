"""Bounded local acceptance of the real worker trainer; no server or credentials."""

import argparse
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _limits(device, steps, max_seconds):
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    if type(steps) is not int or not 1 <= steps <= 10:
        raise ValueError("Acceptance uses 1 to 10 training steps")
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or not 10 <= max_seconds <= 600
    ):
        raise ValueError("Acceptance timeout must be 10 to 600 seconds")


def _stop_tree(process):
    """The probe only launches the fixed trainer, within this process group."""
    if os.name == "nt":
        # taskkill /T also stops the trainer descendant, unlike Popen.kill().
        killer = shutil.which("taskkill")
        if killer is None:
            process.kill()
            process.wait(timeout=10)
            raise RuntimeError("taskkill unavailable; descendant cleanup not verified")
        result = subprocess.run(
            [killer, "/PID", str(process.pid), "/T", "/F"],
            shell=False,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if result.returncode and process.poll() is None:
            process.kill()
            process.wait(timeout=10)
            raise RuntimeError("Process tree cleanup failed")
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=10)


class _LocalTransport:
    """Exercise work_once with fixed local files, not an HTTP simulation."""

    def __init__(self, root, spec):
        self.root = root
        self.spec = spec
        self.claimed = False
        self.received = None

    def request(self, route, method="POST", lease=None, upload=None, download=None):
        from .modeldata import file_digest

        if route == "/claim":
            if self.claimed:
                raise RuntimeError("Acceptance job already claimed")
            self.claimed = True
            return self.spec
        if lease != self.spec["lease"]:
            raise ValueError("Wrong local acceptance lease")
        prefix = "/jobs/" + self.spec["id"]
        if route == prefix + "/data" and method == "GET":
            shutil.copyfile(self.root / "data.sqlite", download)
            return {}
        if route == prefix + "/renew":
            return {"status": "renewed"}
        if route == prefix + "/result" and upload is not None:
            target = self.root / "worker-result.pt"
            with Path(upload).open("rb") as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            self.received = target
            return {"status": "completed", "sha256": file_digest(target)}
        if route == prefix + "/fail":
            return {"status": "failed"}
        raise ValueError("Unexpected local acceptance request")


def _probe(root, device, steps, max_seconds):
    """Run in its own process group so the owner can bound imports and children."""
    from dataclasses import asdict

    report_path = root / "probe-report.json"
    report = {
        "status": "running",
        "training": {"status": "not_tested"},
        "checkpoint_reload": {"status": "not_tested"},
        "resume": {"status": "not_tested"},
    }
    _write(report_path, report)
    started = time.monotonic()
    try:
        import torch

        from .modelcore import Model, ModelConfig
        from .modeldata import file_digest, prepare
        from .modelnet import work_once
        from .modeltrain import load_checkpoint

        torch.set_num_threads(1)
        cuda_available = torch.cuda.is_available()
        report["runtime"] = {
            "torch": str(torch.__version__),
            "cuda_build": torch.version.cuda,
            "cuda_available": cuda_available,
            "cuda_architectures": torch.cuda.get_arch_list(),
        }
        if cuda_available:
            report["runtime"]["cuda_device"] = {
                "name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            }
        if device == "cuda" and not cuda_available:
            report.update(
                status="not_tested",
                reason="CUDA unavailable in this Python environment",
            )
            return report
        config = ModelConfig(width=16, layers=1, heads=2, context=96)
        config_path = root / "config.json"
        config_path.write_text(json.dumps(asdict(config)), encoding="utf-8")
        source = root / "source.jsonl"
        rows = [
            {
                "domain": "Mathematik",
                "question": f"{n}+1?",
                "answer": str(n + 1),
                "family": f"workercheck019-{n}",
                "provenance": "UGIN deterministic acceptance fixture",
                "license": "project-owned synthetic fixture",
            }
            for n in range(36)
        ]
        source.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        counts = prepare(source, root / "data.sqlite", config.context)
        data_sha = file_digest(root / "data.sqlite")
        spec = {
            "id": "019" + "0" * 29,
            "lease": "local-acceptance-only",
            "config": asdict(config),
            "data_sha256": data_sha,
            "steps": steps,
            "batch": 2,
            "accumulate": 1,
        }
        transport = _LocalTransport(root, spec)
        report["training"] = {
            "status": "running",
            "steps": steps,
            "split_counts": counts,
        }
        _write(report_path, report)
        result = work_once(
            root / "worker-home",
            transport,
            device=device,
            max_steps=10,
            max_parameters=100000,
            max_context=96,
            max_seconds=max(1, max_seconds - (time.monotonic() - started)),
        )
        if result["status"] != "completed" or transport.received is None:
            raise RuntimeError("Worker did not return a checkpoint")
        report["training"].update(status="passed", data_sha256=data_sha)
        checkpoint = transport.received
        report["checkpoint_reload"] = {"status": "running"}
        trained, state = load_checkpoint(checkpoint, torch.device("cpu"))
        torch.manual_seed(271)
        initial = Model(config)
        changed = any(
            not torch.equal(value, initial.state_dict()[name])
            for name, value in trained.state_dict().items()
        )
        if not changed or state["step"] != steps or state["data_sha256"] != data_sha:
            raise RuntimeError("Checkpoint does not prove a completed weight update")
        report["checkpoint_reload"] = {
            "status": "passed",
            "device": "cpu",
            "weights_changed": changed,
            "finite_weights": True,
            "step": state["step"],
            "path": checkpoint.name,
            "sha256": file_digest(checkpoint),
        }
        report["resume"] = {"status": "running", "target_step": steps + 1}
        _write(report_path, report)
        command = [
            sys.executable,
            "-m",
            "ugin.modeltrain",
            "train",
            "--data",
            str(root / "data.sqlite"),
            "--config",
            str(config_path),
            "--output",
            str(root / "resumed"),
            "--resume",
            str(checkpoint),
            "--steps",
            str(steps + 1),
            "--batch",
            "2",
            "--accumulate",
            "1",
            "--device",
            device,
        ]
        with (root / "resume.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, shell=False, check=True
            )
        resumed_path = root / "resumed" / f"step-{steps + 1:09d}.pt"
        resumed, resumed_state = load_checkpoint(resumed_path, torch.device("cpu"))
        resumed_changed = any(
            not torch.equal(value, trained.state_dict()[name])
            for name, value in resumed.state_dict().items()
        )
        if not resumed_changed or resumed_state["step"] != steps + 1:
            raise RuntimeError("Resume did not advance weights and training step")
        report["resume"].update(
            status="passed",
            weights_changed=True,
            finite_weights=True,
            sha256=file_digest(resumed_path),
            path=str(resumed_path.relative_to(root)),
        )
        report["status"] = "passed"
    except Exception as exc:  # noqa: BLE001 - report any training/runtime failure
        for name in ("training", "checkpoint_reload", "resume"):
            if report[name]["status"] == "running":
                report[name]["status"] = "failed"
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        _write(report_path, report)
    return report


def check(output, device="cpu", steps=2, max_seconds=180):
    _limits(device, steps, max_seconds)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {
        "schema": 1,
        "status": "running",
        "os": platform.system(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "device_requested": device,
        "limits": {"initial_steps": steps, "resume_steps": 1, "seconds": max_seconds},
        "scope": "Fixed worker trainer with local file transport, on this device only",
        "network_transport": "not_tested",
        "usd_authorization": "not_tested",
        "multiple_physical_computers": "not_tested",
        "windows": "this_device_only"
        if platform.system() == "Windows"
        else "not_tested",
        "model_quality": "not_tested",
        "production_services": "not_tested",
    }
    command = [
        sys.executable,
        "-m",
        "ugin.workercheck",
        "--_probe",
        "--output",
        str(root),
        "--device",
        device,
        "--steps",
        str(steps),
        "--max-seconds",
        str(max_seconds),
    ]
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    with (root / "probe.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            shell=False,
            **options,
        )
        timed_out = False
        cleanup_error = None
        try:
            process.wait(timeout=max_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                _stop_tree(process)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                cleanup_error = str(exc)
        except BaseException:
            _stop_tree(process)
            raise
    try:
        report.update(
            json.loads((root / "probe-report.json").read_text(encoding="utf-8"))
        )
    except (OSError, ValueError):
        report.update(
            status="failed", error="Probe did not produce a valid report; see probe.log"
        )
    if timed_out:
        report.update(
            status="failed", error="Acceptance time budget exhausted", timed_out=True
        )
        for name in ("training", "checkpoint_reload", "resume"):
            if report.get(name, {}).get("status") == "running":
                report[name]["status"] = "failed"
    elif process.returncode:
        report.update(
            status="failed",
            error=f"Probe exited with code {process.returncode}; see probe.log",
        )
    if cleanup_error:
        report["cleanup_error"] = cleanup_error
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    _write(root / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, help="New dedicated acceptance folder"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=180)
    parser.add_argument("--_probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        _limits(args.device, args.steps, args.max_seconds)
        report = (
            _probe(Path(args.output), args.device, args.steps, args.max_seconds)
            if args._probe
            else check(args.output, args.device, args.steps, args.max_seconds)
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # Probe result is evaluated by the parent, preserving not_tested on missing CUDA.
    if not args._probe:
        raise SystemExit({"passed": 0, "failed": 1, "not_tested": 2}[report["status"]])


if __name__ == "__main__":
    main()
