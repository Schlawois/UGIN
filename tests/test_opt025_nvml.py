"""Pass 2 (P2-B2): the trainer reads its GPU temperature in-process through
NVML instead of spawning nvidia-smi; any NVML failure falls back to
nvidia-smi, and supervisors keep nvidia-smi with its timeout."""

import ctypes
import math
import unittest
from pathlib import Path
from unittest import mock

from ugin import resourceguard
from ugin.resourceguard import ThermalGuard, nvml_gpu_status
from ugin.traincontrol import TrainingControl

PROJECT = Path(__file__).resolve().parent.parent
MIB = 1 << 20
FALLBACK = {"status": "measured", "devices": [{"temperature_c": 64.0, "used_mib": 1.0,
                                                "total_mib": 2.0, "utilization_percent": 3.0}]}


class FakeNVML:
    """Stands in for the ctypes library: fills the out-parameters it is given."""

    def __init__(self, temperatures=(71,), devices=1, fail=None, used=1161.125 * MIB,
                 total=4096 * MIB):
        self.temperatures, self.devices, self.fail = iter(temperatures), devices, fail
        self.used, self.total, self.calls = int(used), int(total), []

    def _done(self, name):
        self.calls.append(name)
        return 999 if name == self.fail else 0  # NVML_ERROR_UNKNOWN

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = self.devices
        return self._done("nvmlDeviceGetCount_v2")

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = 0x1000 + index
        return self._done("nvmlDeviceGetHandleByIndex_v2")

    def nvmlDeviceGetTemperature(self, handle, sensor, temperature):
        assert sensor == 0 and handle.value >= 0x1000  # NVML_TEMPERATURE_GPU
        temperature._obj.value = next(self.temperatures)
        return self._done("nvmlDeviceGetTemperature")

    def nvmlDeviceGetMemoryInfo_v2(self, handle, memory):
        memory = memory._obj
        assert memory.version == ctypes.sizeof(memory) | 2 << 24  # nvmlMemory_v2
        memory.total, memory.used = self.total, self.used
        memory.reserved = 58 * MIB + MIB // 2
        memory.free = self.total - self.used - memory.reserved
        return self._done("nvmlDeviceGetMemoryInfo_v2")

    def nvmlDeviceGetUtilizationRates(self, handle, rates):
        rates._obj.gpu, rates._obj.memory = 98, 40
        return self._done("nvmlDeviceGetUtilizationRates")


class NVMLCase(unittest.TestCase):
    def setUp(self):
        self.smi = mock.Mock(return_value=FALLBACK)
        for patch in (
            mock.patch.object(resourceguard, "gpu_status", self.smi),
            mock.patch.object(resourceguard.subprocess, "run",
                              side_effect=AssertionError("no process spawn")),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def library(self, fake):
        patch = mock.patch.object(resourceguard, "_nvml_library", return_value=fake)
        patch.start()
        self.addCleanup(patch.stop)
        return fake


class ReadingTests(NVMLCase):
    def test_same_dict_as_nvidia_smi_without_a_process_spawn(self):
        self.library(FakeNVML(temperatures=(71,)))
        status = nvml_gpu_status()
        # nvidia-smi rounds MiB up and reports used memory without the reserve
        self.assertEqual(status, {"status": "measured", "devices": [
            {"temperature_c": 71.0, "used_mib": 1162.0, "total_mib": 4096.0,
             "utilization_percent": 98.0}]})
        for value in status["devices"][0].values():
            self.assertIs(type(value), float)
        self.smi.assert_not_called()

    def test_every_device_is_read(self):
        fake = self.library(FakeNVML(temperatures=(60, 91), devices=2, used=2 * MIB))
        status = nvml_gpu_status()
        self.assertEqual([d["temperature_c"] for d in status["devices"]], [60.0, 91.0])
        self.assertEqual([d["used_mib"] for d in status["devices"]], [2.0, 2.0])
        self.assertEqual(fake.calls.count("nvmlDeviceGetTemperature"), 2)
        self.smi.assert_not_called()

    def test_any_nvml_error_gives_nvidia_smi_unchanged(self):
        for name in ("nvmlDeviceGetCount_v2", "nvmlDeviceGetHandleByIndex_v2",
                     "nvmlDeviceGetTemperature", "nvmlDeviceGetMemoryInfo_v2",
                     "nvmlDeviceGetUtilizationRates"):
            with self.subTest(failing=name):
                self.library(FakeNVML(fail=name))
                self.assertIs(nvml_gpu_status(), FALLBACK)
        for fake in (FakeNVML(devices=0), FakeNVML(total=0)):
            with self.subTest(devices=fake.devices, total=fake.total):
                self.library(fake)
                self.assertIs(nvml_gpu_status(), FALLBACK)

        class Old(FakeNVML):  # a driver without the _v2 memory call
            nvmlDeviceGetMemoryInfo_v2 = property()

        self.library(Old())
        self.assertIs(nvml_gpu_status(), FALLBACK)
        self.library(None)
        self.assertIs(nvml_gpu_status(), FALLBACK)


class BrokenLibraryTests(NVMLCase):
    def setUp(self):
        super().setUp()
        resourceguard._nvml_library.cache_clear()
        self.addCleanup(resourceguard._nvml_library.cache_clear)

    def test_missing_library_falls_back_and_is_loaded_once(self):
        with mock.patch.object(resourceguard.ctypes, "CDLL",
                               side_effect=OSError("cannot open")) as load:
            self.assertIs(nvml_gpu_status(), FALLBACK)
            self.assertIs(nvml_gpu_status(), FALLBACK)
        load.assert_called_once_with("libnvidia-ml.so.1")
        self.assertEqual(self.smi.call_count, 2)

    def test_library_without_nvml_falls_back(self):
        with mock.patch.object(resourceguard, "NVML_LIBRARY", "libc.so.6"):
            self.assertIs(nvml_gpu_status(), FALLBACK)  # no nvmlInit_v2 symbol

    def test_failed_init_falls_back(self):
        library = mock.Mock()
        library.nvmlInit_v2.return_value = 9  # NVML_ERROR_DRIVER_NOT_LOADED
        with mock.patch.object(resourceguard.ctypes, "CDLL", return_value=library):
            self.assertIs(nvml_gpu_status(), FALLBACK)
            self.assertIs(nvml_gpu_status(), FALLBACK)
        library.nvmlInit_v2.assert_called_once_with()
        library.nvmlDeviceGetCount_v2.assert_not_called()


class TrainerGuardTests(NVMLCase):
    def trainer_guard(self):
        control = TrainingControl(None, gpu=True)
        self.assertIs(control.thermal.gpu_sensor, nvml_gpu_status)
        control.thermal.cpu_sensor, control.thermal.interval = (lambda: None), 0
        return control

    def test_90_pauses_and_75_resumes_through_nvml(self):
        control = self.trainer_guard()
        self.library(FakeNVML(temperatures=(89, 90, 80, 76, 75, 89)))
        states = [control.thermal.update(now)[0] for now in range(6)]
        self.assertEqual(states, [False, True, True, True, False, False])
        self.assertEqual(control.thermal.pauses, 1)
        self.smi.assert_not_called()

    def test_trainer_boundary_checkpoints_and_waits_through_nvml(self):
        control = self.trainer_guard()
        fake = self.library(FakeNVML(temperatures=(91, 85, 76, 75)))
        saved = []
        with mock.patch("ugin.traincontrol.time.sleep"):
            self.assertFalse(control.boundary(7, lambda: saved.append(7) or "ck"))
        self.assertEqual(saved, [7])
        self.assertEqual(fake.calls.count("nvmlDeviceGetTemperature"), 4)
        self.smi.assert_not_called()

    def test_90_pauses_and_75_resumes_on_the_forced_fallback(self):
        control = self.trainer_guard()
        self.library(FakeNVML(fail="nvmlDeviceGetTemperature",
                              temperatures=(20,) * 6))
        self.smi.side_effect = [
            {"status": "measured", "devices": [dict(FALLBACK["devices"][0],
                                                    temperature_c=float(t))]}
            for t in (89, 90, 80, 76, 75)
        ] + [{"status": "unavailable"}]
        states = [control.thermal.update(now)[0] for now in range(6)]
        self.assertEqual(states, [False, True, True, True, False, False])
        self.assertEqual(self.smi.call_count, 6)

    def test_cpu_trainers_and_supervisors_never_use_nvml(self):
        self.library(FakeNVML())
        nvml = mock.Mock(side_effect=AssertionError("NVML outside the trainer"))
        with mock.patch.object(resourceguard, "nvml_gpu_status", nvml):
            guard = ThermalGuard(gpu=True, cpu_sensor=lambda: None)
            guard.update(0)
        self.smi.assert_called_once_with()
        self.assertFalse(TrainingControl(None).thermal.gpu)
        # An NVML call has no timeout: a supervisor loop also enforces the
        # hard RAM limit, so only the trainer's own guard may use it.
        users = sorted(p.name for p in (PROJECT / "ugin").glob("*.py")
                       if "nvml_gpu_status" in p.read_text(encoding="utf-8"))
        self.assertEqual(users, ["resourceguard.py", "traincontrol.py"])


class HostTests(unittest.TestCase):
    def test_nvml_agrees_with_nvidia_smi_on_this_host(self):
        smi = resourceguard.gpu_status()
        if resourceguard._nvml_library() is None or smi["status"] != "measured":
            self.skipTest("no NVML or nvidia-smi reading on this host")
        with mock.patch.object(resourceguard.subprocess, "run",
                               side_effect=AssertionError("NVML did not answer")):
            nvml = nvml_gpu_status()
        self.assertEqual(len(nvml["devices"]), len(smi["devices"]))
        for ours, theirs in zip(nvml["devices"], smi["devices"]):
            self.assertEqual(ours["total_mib"], theirs["total_mib"])
            self.assertLessEqual(abs(ours["temperature_c"] - theirs["temperature_c"]), 2)
            self.assertTrue(all(math.isfinite(v) for v in ours.values()))


if __name__ == "__main__":
    unittest.main()
