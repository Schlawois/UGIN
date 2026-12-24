"""P1.1 GUI: Tk clicks on the desktop drive the modern supervisor.

The Tk desktop (ugin.desktop.Desktop) talks to a real App (ugin.app.App)
that is served over the real unix-socket IPC (ugin.common.serve/rpc) in a
thread, exactly like the ``brain`` command serves it. The training buttons
are found by their visible text and clicked with real Tk events: the window
is raised, the button gets focus_force(), then ``<Enter>``,
``<ButtonPress-1>`` and ``<ButtonRelease-1>`` are generated on the widget
(event_generate), so the ttk class bindings (state pressed -> invoke) run
as for a mouse click. These are synthetic Tk events, not X server pointer
events. If press/release are not delivered to the widget, the test skips
instead of calling ``.invoke()``. Reference run 2026-10-26 (X DISPLAY :0,
Tk 8.6): all clicks were delivered.

The test skips cleanly without DISPLAY, when Tk cannot open a window,
without Torch, or while the owner-set CPU thermal pause holds training.
"""

import importlib.util
import json
import os
import re
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_dispatch_staging020 import wait_until_accepting
from ugin.learning import temperature
from ugin.learningplan import initialize, read
from ugin.resourceguard import THERMAL_PAUSE_C

START = "Dauertraining starten / fortsetzen"
PAUSE = "Pause"
STOP = "Stopp"
# Before the first start only the plan exists; the buttons then drive the
# continuous run (decision 15), whose headline replaces it.
HEADLINE = re.compile(r"^(Lehrplan \d+/\d+|Dauerbetrieb) · ")


@unittest.skipUnless(importlib.util.find_spec("tkinter"), "Tk")
class ModeTests(unittest.TestCase):
    def test_the_current_mode_picks_one_button(self):
        from ugin.desktop import learning_mode

        for effective, mode in [("running", "running"), ("pausing", "paused"),
                                ("paused", "paused"), ("stopped", "stopped"),
                                ("budget_complete", "stopped"), ("ready", "stopped")]:
            self.assertEqual(learning_mode({"supervisor": {"effective": effective}}), mode)
        for state, mode in [("training", "running"), ("measuring", "running"),
                            ("paused", "paused"), ("idle", "stopped"), (None, "stopped")]:
            self.assertEqual(learning_mode({"learning": {"state": state}}), mode)
        # The continuous run, when set up, decides (it drives the buttons), unless it is off
        # and the curriculum was started on its own (./train.sh start): that must stay stoppable.
        for effective, mode in [("running", "running"), ("resting", "running"),
                                ("thermal_wait", "running"), ("pausing", "paused"),
                                ("stopping", "stopped"), ("stopped", "running"), ("error", "running")]:
            self.assertEqual(learning_mode({"continuous": {"effective": effective},
                                            "supervisor": {"effective": "running", "running": True}}), mode)
        self.assertEqual(learning_mode({"continuous": {"effective": "stopped"}, "supervisor": {"effective": "ready"}}), "stopped")

    def test_buttons_of_the_current_mode_turn_blue(self):
        if not os.environ.get("DISPLAY"):
            self.skipTest("No X DISPLAY for a real Tk window")
        import tkinter as tk

        from ugin.desktop import Desktop

        try:
            desktop = Desktop("/nonexistent/brain.sock")
        except tk.TclError as exc:
            self.skipTest("Tk cannot open a window: " + str(exc)[:200])
        self.addCleanup(desktop.close)
        # No brain behind it: its failing polls must not overwrite what is checked.
        desktop.call = lambda *a, **kw: None
        while not desktop.queue.empty():
            desktop.queue.get()

        def show(effective, lab):
            desktop.update_status({
                "learning": {"cycle": 0, "state": "idle", "goal": ""},
                "supervisor": {"effective": effective, "running": effective in ("running", "pausing"),  # as supervisorctl reports it
                               "rounds_done": 1, "rounds_planned": 2, "phase": effective},
                "worldlab": {"state": lab}, "temperature": None, "events": [],
                "resource": {"max_rss_mb": 1, "cpu_seconds": 1}, "domains": [],
                "suggestion": {"domain": "Sprache", "reason": "-", "test": "-"}})
            desktop.root.update()
            blue = [b.cget("text") for b in (*desktop.mode_buttons.values(),
                                             *desktop.lab_buttons.values())
                    if str(b.cget("style")) == "Mode.TButton"]
            return blue

        self.assertEqual(show("running", "running"),
                         ["Dauertraining starten / fortsetzen", "Weltlabor starten"])
        self.assertEqual(show("pausing", "idle"), ["Pause", "Weltlabor stoppen"])
        self.assertEqual(show("budget_complete", "idle"), ["Stopp", "Weltlabor stoppen"])
        desktop.update_status({
            "learning": {"cycle": 0, "state": "idle", "goal": ""},
            "supervisor": {"effective": "budget_complete", "running": False},
            "continuous": {"effective": "running", "slot": "learning",
                           "learning": {"rounds_done": 353, "rounds_planned": 360}},
            "worldlab": {"state": "idle"}, "temperature": 56.0, "events": [],
            "resource": {"max_rss_mb": 1, "cpu_seconds": 1}, "domains": [],
            "suggestion": {"domain": "Sprache", "reason": "-", "test": "-"}})
        desktop.root.update()
        self.assertEqual(str(desktop.mode_buttons["running"].cget("style")), "Mode.TButton")
        self.assertTrue(desktop.status_label.cget("text").startswith(
            "Dauerbetrieb · läuft · gerade Lernen (Runde 353/360) · 56.0 °C"))
        # Annehmen sends the subject shown and its answer stays visible.
        sent = []
        desktop.call = lambda op, params=None, callback=None, **kw: sent.append((op, params))
        desktop.suggested = "Sprache"
        desktop.decide(True)
        self.assertEqual(sent, [("suggestion.decide", {"accept": True, "domain": "Sprache"})])
        desktop.call = lambda *a, **kw: None
        desktop.decided({"status": "angenommen", "message": "Sprache ist jetzt Lernwunsch."})
        show("running", "idle")
        self.assertIn("✓ Sprache ist jetzt Lernwunsch.", desktop.suggestion.cget("text"))


@unittest.skipUnless(
    sys.platform == "linux"
    and importlib.util.find_spec("torch")
    and importlib.util.find_spec("tkinter"),
    "Linux Tk desktop with the optional Torch supervisor",
)
class DesktopClickTests(unittest.TestCase):
    def setUp(self):
        if not os.environ.get("DISPLAY"):
            self.skipTest("No X DISPLAY for a real Tk window")
        cpu = temperature()
        if cpu is not None and cpu >= THERMAL_PAUSE_C:
            # The owner-set 90/75 degC guard would hold training anyway.
            self.skipTest(f"CPU thermal pause active: {cpu:.1f} degC")
        self.desktop = None
        temp = tempfile.TemporaryDirectory(prefix="ugin-gui021-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        config = self.root / "config.json"
        config.write_text(json.dumps({
            "width": 16, "layers": 1, "heads": 2, "context": 192,
            "expansion": 3, "checkpoint_blocks": False,
        }))
        self.home = self.root / "learning"
        initialize(self.home, rounds=1, steps=4000, max_level=1, config=config,
                   meta_steps=1)
        env = patch.dict(os.environ, {"UGIN_TRAINING_PYTHON": sys.executable})
        env.start()
        self.addCleanup(env.stop)

        from ugin.app import App
        from ugin.common import serve

        self.app = App(self.root / "app", learning_home=self.home)
        self.addCleanup(self.app.close)
        self.assertIsNotNone(self.app.supervisor)
        # Same wiring as ``python -m ugin brain``: one shared stop event.
        stop = threading.Event()
        self.app.stop_event = stop
        self.socket = self.root / "brain.sock"
        server = threading.Thread(
            target=serve, args=(self.socket, self.app.handle, stop), daemon=True
        )
        server.start()

        def halt_server():
            stop.set()
            server.join(timeout=5)

        self.addCleanup(halt_server)
        if not wait_until_accepting(self.socket, timeout=10):
            self.fail("App socket did not appear")

        import tkinter as tk

        from ugin.desktop import Desktop

        try:
            self.desktop = Desktop(self.socket)
        except tk.TclError as exc:
            self.skipTest("Tk cannot open a window: " + str(exc)[:200])
        self.desktop.root.update()

    def tearDown(self):
        supervisor = self.app.supervisor
        try:
            if supervisor.running():
                supervisor.stop()
        finally:
            try:
                if self.desktop is not None and not self.desktop.closed:
                    self.desktop.close()
            finally:
                until = time.monotonic() + 120
                while supervisor.running() and time.monotonic() < until:
                    time.sleep(0.2)
                # Never leave a training tree behind on an overheating laptop.
                self.kill_leftovers()

    # -- helpers ----------------------------------------------------------

    def processes(self, needle):
        found = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) == os.getpid():
                continue
            try:
                args = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if needle in " ".join(a.decode(errors="replace") for a in args):
                found.append(int(entry.name))
        return found

    def supervisors(self):
        # The jail's bwrap process carries the same command line: count payloads.
        return [pid for pid in self.processes(f"ugin.learningplan run --home {self.home}")
                if not Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[0].endswith(b"bwrap")]

    def kill_leftovers(self):
        for pid in self.processes(str(self.root)):
            try:
                if os.getpgid(pid) == pid:  # started with start_new_session
                    os.killpg(pid, signal.SIGKILL)
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def button(self, text):
        found, stack = [], [self.desktop.root]
        while stack:
            widget = stack.pop()
            stack.extend(widget.winfo_children())
            if widget.winfo_class() in ("TButton", "Button") and widget.cget("text") == text:
                found.append(widget)
        self.assertEqual(len(found), 1, f"exactly one button {text!r}")
        return found[0]

    def click(self, button):
        """Tk pointer events on the ttk button; skips if they are not delivered."""
        root = self.desktop.root
        seen = []
        bindings = [
            (sequence, button.bind(sequence, lambda e, s=sequence: seen.append(s), add="+"))
            for sequence in ("<ButtonPress-1>", "<ButtonRelease-1>")
        ]
        pressed = None
        try:
            root.deiconify()
            root.lift()
            button.focus_force()
            root.update()
            x, y = max(1, button.winfo_width() // 2), max(1, button.winfo_height() // 2)
            button.event_generate("<Enter>", x=x, y=y)
            button.event_generate("<ButtonPress-1>", x=x, y=y)
            root.update()
            pressed = button.instate(["pressed"])
            button.event_generate("<ButtonRelease-1>", x=x, y=y)
            root.update()
        finally:
            for sequence, funcid in bindings:
                button.unbind(sequence, funcid)
        if seen != ["<ButtonPress-1>", "<ButtonRelease-1>"]:
            # Without delivered pointer events this would not be a click test.
            self.skipTest(f"Tk event delivery failed for {button.cget('text')!r} ({seen})")
        # Delivered: the ttk class binding must have pressed and released it.
        self.assertTrue(pressed, "ButtonPress-1 did not put the button in 'pressed'")
        self.assertFalse(button.instate(["pressed"]))

    def label(self):
        return self.desktop.status_label.cget("text")

    def blue(self):
        """Texts of the training buttons currently shown in the mode colour."""
        return [text for text in (START, PAUSE, STOP)
                if str(self.button(text).cget("style")) == "Mode.TButton"]

    def desired(self):
        return read(self.home / "request.json")["desired"]

    def effective(self):
        return self.app.supervisor.status()["effective"]

    def pump_until(self, predicate, seconds, what):
        """Run the Tk event loop (drain/poll callbacks) until predicate holds."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.desktop.root.update()
            value = predicate()
            if value:
                return value
            time.sleep(0.05)
        status = self.app.supervisor.status()
        training = status.get("training") or {}
        cpu = temperature()
        def still_paused(text):  # last thermal event is a pause, not a resume
            return text.rfind("[ugin thermal] pause") > text.rfind("[ugin thermal] resume")

        thermal_logs = [
            p.name for p in self.home.rglob("*.log")
            if still_paused(p.read_text(errors="replace"))
        ]
        # The trainer's own guard may hold a pause that the service's sampler missed.
        if training.get("thermal_pause") or training.get("state") == "thermal_pause" \
                or thermal_logs or (
            cpu is not None and cpu >= THERMAL_PAUSE_C
        ):
            # The owner-set 90/75 degC guard holds training; nothing to prove here.
            self.skipTest(f"CPU thermal pause active: {training.get('cpu_temperature_c', cpu)}"
                          f" {thermal_logs}")
        log = self.home / "supervisor.log"
        self.fail(f"Timed out waiting for {what}; label: {self.label()!r}; "
                  f"status: {status}; log: "
                  + (log.read_text()[-1500:] if log.exists() else "none"))

    # -- test -------------------------------------------------------------

    def test_start_pause_resume_stop_by_clicks(self):
        supervisor = self.app.supervisor
        start, pause, stop = self.button(START), self.button(PAUSE), self.button(STOP)
        self.assertFalse(supervisor.running())
        self.assertEqual(self.desired(), "stop")
        # The first status poll (after 500 ms) shows the curriculum headline.
        self.pump_until(lambda: HEADLINE.match(self.label()), 30, "Lehrplan headline")
        self.assertEqual(self.blue(), [STOP])  # at rest: Stopp is the blue one
        self.assertIn("ruht", self.label().splitlines()[0])

        self.click(start)
        self.pump_until(lambda: self.desired() == "run", 30, "run request after start")
        self.pump_until(supervisor.running, 60, "supervisor start")
        self.assertEqual(len(self.supervisors()), 1)
        self.pump_until(
            lambda: HEADLINE.match(self.label()) and "läuft" in self.label().splitlines()[0],
            30,
            "running headline",
        )
        # Pause only proves something once the round's trainer really steps.
        self.pump_until(
            lambda: (s := self.app.supervisor.status())["phase"] == "training"
            and (s.get("training") or {}).get("state") in ("running", "paused")
            and s["training"].get("step", 0) >= 1,
            300,
            "main training steps",
        )

        self.click(pause)
        self.pump_until(lambda: self.desired() == "pause", 30, "pause request")
        # "pausing" only means requested; wait until training really paused.
        self.pump_until(lambda: self.effective() == "paused", 120, "effective pause")
        self.pump_until(lambda: self.blue() == [PAUSE], 10, "blue pause button")
        self.assertTrue(supervisor.running())

        self.click(start)
        self.pump_until(lambda: self.desired() == "run", 30, "run request after resume")
        # Resumed in place: still exactly one supervisor, no second launch.
        self.assertTrue(supervisor.running())
        self.assertEqual(len(self.supervisors()), 1)
        self.pump_until(lambda: self.effective() == "running", 120, "effective resume")
        self.pump_until(lambda: self.blue() == [START], 10, "blue start button")
        log = self.home / "supervisor.log"
        self.assertNotIn("already running", log.read_text() if log.exists() else "")

        self.click(stop)
        self.pump_until(lambda: self.desired() == "stop", 30, "stop request")
        self.pump_until(lambda: not supervisor.running(), 120, "supervisor end")
        final = supervisor.status()
        self.assertFalse(final["running"])
        self.assertEqual(final["desired"], "stop")
        self.assertIn(read(self.home / "state.json")["phase"], ("stopped", "error", "ready"))
        # The lock is released before the interpreter (with torch) has exited.
        self.pump_until(lambda: not self.supervisors(), 30, "supervisor process exit")
        self.pump_until(
            lambda: self.label().startswith("Dauerbetrieb · aus"),
            30,
            "resting headline after stop",
        )
        self.pump_until(lambda: self.blue() == [STOP], 10, "blue stop button")



if __name__ == "__main__":
    unittest.main()
