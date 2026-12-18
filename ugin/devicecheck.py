"""Read-only device inventory plus a tiny local training smoke test. No installs."""

import argparse
import json
import platform
import shutil
import subprocess
from pathlib import Path


def external(args):
    if not shutil.which(args[0]):
        return {"status": "unavailable"}
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=15, check=False
        )
        return {
            "exit_code": result.returncode,
            "stdout": result.stdout[:4000],
            "stderr": result.stderr[:4000],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "failed", "error": str(exc)}


def check():
    result = {
        "os": platform.system(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "nvidia_driver": external(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "windows": "not_tested"
        if platform.system() != "Windows"
        else "this_device_only",
        "multiple_physical_computers": "not_tested",
        "production_services": "not_installed_by_this_probe",
    }
    result["nvidia_settings_version"] = external(["nvidia-settings", "--version"])
    result["nvidia_settings_query"] = external(
        ["nvidia-settings", "-q", "NvidiaDriverVersion", "-t"]
    )
    try:
        result["nvidia_loaded_module"] = Path(
            "/proc/driver/nvidia/version"
        ).read_text()[:4000]
    except OSError as exc:
        result["nvidia_loaded_module"] = {"status": "not_visible", "error": str(exc)}
    result["nvidia_device_nodes_visible"] = {
        name: Path(name).exists() for name in ("/dev/nvidia0", "/dev/nvidiactl")
    }
    result["probe_scope"] = (
        "Current execution environment; device/display restrictions may differ from the desktop session."
    )
    try:
        import torch

        from .modelcore import Model, ModelConfig

        torch.set_num_threads(1)
        result.update(
            torch=str(torch.__version__),
            torch_cuda_build=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
            cuda_architectures=torch.cuda.get_arch_list(),
        )
        if result["cuda_available"]:
            result["cuda_device"] = {
                "name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            }
        for device in ("cpu", "cuda"):
            if device == "cuda" and not result["cuda_available"]:
                result[device] = {"status": "unavailable", "training_tested": False}
                continue
            from .resourceguard import ThermalGuard

            # Same 90/75 degC rule as every trainer, even for this single step.
            try:
                thermal_wait = ThermalGuard(gpu=device == "cuda").hold()
            except InterruptedError as exc:  # sensors lost during a heat pause
                result[device] = {
                    "status": "thermal_wait",
                    "training_tested": False,
                    "error": str(exc),
                }
                continue
            try:
                with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                    torch.manual_seed(16)
                    model = Model(
                        ModelConfig(width=16, layers=1, heads=2, context=32)
                    ).to(device)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                    tokens = torch.tensor([[256, 65, 66]], device=device)
                    labels = torch.tensor([[65, 66, 257]], device=device)
                    before = model.embedding.weight.detach().clone()
                    loss = torch.nn.functional.cross_entropy(
                        model(tokens).reshape(-1, 259), labels.reshape(-1)
                    )
                    loss.backward()
                    optimizer.step()
                    changed = not torch.equal(before, model.embedding.weight)
                    finite = all(
                        torch.isfinite(p).all().item() for p in model.parameters()
                    )
                    result[device] = {
                        "status": "passed" if changed and finite else "failed",
                        "training_tested": True,
                        "loss": float(loss.detach()),
                        "finite_weights": finite,
                        "weights_changed": changed,
                        "thermal_wait_seconds": round(thermal_wait, 3),
                    }
            except Exception as exc:
                result[device] = {
                    "status": "failed",
                    "training_tested": True,
                    "error": str(exc),
                }
    except ImportError as exc:
        result["training_dependencies"] = {"status": "unavailable", "error": str(exc)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = check()
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
