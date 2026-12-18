"""Windows-only fixed trainer bootstrap with native CPU and job-memory limits."""

import ctypes
import os
import runpy
import sys
from pathlib import Path

from .common import atomic_write, canonical

DWORD = ctypes.c_uint32
SIZE_T = ctypes.c_size_t
HANDLE = ctypes.c_void_p


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", DWORD), ("load", DWORD)] + [
        (name, ctypes.c_uint64)
        for name in (
            "total",
            "available",
            "page_total",
            "page_available",
            "virtual_total",
            "virtual_available",
            "extended_available",
        )
    ]


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", DWORD),
        ("working_min", SIZE_T),
        ("working_max", SIZE_T),
        ("active_processes", DWORD),
        ("affinity", SIZE_T),
        ("priority", DWORD),
        ("scheduling", DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", BasicLimits),
        ("io", ctypes.c_uint64 * 6),
        ("process_memory", SIZE_T),
        ("job_memory", SIZE_T),
        ("peak_process_memory", SIZE_T),
        ("peak_job_memory", SIZE_T),
    ]


class CPUControl(ctypes.Structure):
    _fields_ = [("flags", DWORD), ("rate", DWORD)]


def native_api():
    if sys.platform != "win32":
        raise RuntimeError("Native Windows worker limits require Windows")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": ([HANDLE, ctypes.c_wchar_p], HANDLE),
        "CreateMutexW": ([HANDLE, ctypes.c_int, ctypes.c_wchar_p], HANDLE),
        "WaitForSingleObject": ([HANDLE, DWORD], DWORD),
        "GlobalMemoryStatusEx": ([ctypes.POINTER(MemoryStatus)], ctypes.c_int),
        "SetInformationJobObject": (
            [HANDLE, ctypes.c_int, HANDLE, DWORD],
            ctypes.c_int,
        ),
        "AssignProcessToJobObject": ([HANDLE, HANDLE], ctypes.c_int),
        "GetCurrentProcess": ([], HANDLE),
        "CloseHandle": ([HANDLE], ctypes.c_int),
    }
    for name, (args, result) in signatures.items():
        function = getattr(api, name)
        function.argtypes, function.restype = args, result
    return api


def establish(api):
    """Assign this process before importing Torch; errors never bypass limits."""
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not api.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Cannot measure Windows physical memory")
    limit = int(memory.total * 0.5) - 64 * 1024**2
    if limit < 512 * 1024**2:
        raise RuntimeError("Not enough RAM for a bounded Windows worker")
    mutex = api.CreateMutexW(None, False, "Local\\UGIN-Worker-Compute-v020")
    if not mutex:
        raise OSError("Cannot acquire Windows worker compute mutex")
    job = None
    try:
        # The owner monitor enforces the overall deadline while this waits.
        if api.WaitForSingleObject(mutex, 0xFFFFFFFF) not in (0, 0x80):
            raise OSError("Cannot wait for Windows worker compute mutex")
        job = api.CreateJobObjectW(None, None)
        if not job:
            raise OSError("Cannot create Windows worker job")
        limits = ExtendedLimits()
        limits.basic.flags = 0x200 | 0x2000  # JOB_MEMORY | KILL_ON_JOB_CLOSE
        limits.job_memory = limit
        cpu = CPUControl(0x1 | 0x4, 5000)  # ENABLE | HARD_CAP, hundredths of percent
        for kind, settings in ((9, limits), (15, cpu)):
            if not api.SetInformationJobObject(
                job, kind, ctypes.byref(settings), ctypes.sizeof(settings)
            ):
                raise OSError("Windows refused the required worker resource limits")
        if not api.AssignProcessToJobObject(job, api.GetCurrentProcess()):
            raise OSError("Windows refused assignment to the bounded worker job")
    except BaseException:
        if job:
            api.CloseHandle(job)
        api.CloseHandle(mutex)
        raise
    # Keep both noninherited handles open until process exit. Closing the job
    # would terminate this very process; process exit also kills descendants.
    return (job, mutex), {
        "cpu_fraction": 0.5,
        "ram_fraction": 0.5,
        "ram_limit_bytes": limit,
        "memory_accounting": "job_committed_memory",
        "cpu_hard_cap": True,
        "descendants_included": True,
        "kill_on_close": True,
    }


def main():
    args = sys.argv[1:]
    if args.count("--control-dir") != 1:
        raise ValueError("A single worker control directory is required")
    index = args.index("--control-dir")
    if index + 1 >= len(args):
        raise ValueError("Missing worker control directory")
    control = Path(args[index + 1])
    api = native_api()
    handles, limits = establish(api)
    atomic_write(control / "windows-limits.json", canonical(limits))
    threads = max(1, (os.cpu_count() or 1) // 2)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(threads)
    sys.argv = ["ugin.modeltrain", "train", *args]
    runpy.run_module("ugin.modeltrain", run_name="__main__")
    # Keep handles referenced through the complete training call.
    if not handles:
        raise RuntimeError("Windows worker limits lost")


if __name__ == "__main__":
    main()
