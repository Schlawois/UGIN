import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .common import Denied, rpc, serve
from .portable import state_default

# Vor NumPy-Import setzen; konservativer CPU-Betrieb ist Standard.
for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"


def main():
    parser = argparse.ArgumentParser(
        description="UGIN · eigene Gewichte, überprüfbare Starterversion"
    )
    parser.add_argument(
        "command",
        choices=[
            "desktop",
            "demo",
            "brain",
            "usd",
            "suu",
            "admin",
            "chat",
            "train",
            "evaluate",
            "probes",
            "doctor",
            "defender",
            "experiment",
            "worldlab",
            "filecheck",
        ],
    )
    parser.add_argument(
        "--state", default=state_default()
    )
    parser.add_argument(
        "--config", default=str(Path(__file__).resolve().parent.parent / "config")
    )
    parser.add_argument("--socket")
    parser.add_argument("--usd-socket")
    parser.add_argument("--suu-socket")
    parser.add_argument("--brain-uid", type=int, default=os.getuid())
    parser.add_argument("--admin-uid", type=int, default=os.getuid())
    parser.add_argument("--owner-uid", type=int, default=os.getuid())
    parser.add_argument("--system", action="store_true")
    parser.add_argument("--window", action="store_true",
                        help="admin: Freigabefenster; demo/desktop: altes Fenster statt der Seite im Browser")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--from-zero",
        action="store_true",
        help="Nur neuer Zustand: eigene zufällige Anfangsgewichte statt mitgeliefertem eigenem Modell.",
    )
    parser.add_argument("--message", default="Hilfe")
    parser.add_argument(
        "--dataset",
        help="Nur Admin: JSON-Datei mit title und examples als konkreten Freigabeantrag einreichen.",
    )
    parser.add_argument(
        "--request",
        help="Nur Admin: JSON-Datei mit action und params vor dem separaten Freigabedialog einreichen.",
    )
    parser.add_argument(
        "--source", help="Lokale Quellcodedatei für isoliertes Experiment."
    )
    parser.add_argument(
        "--module",
        help="Nur bei Frameworkexperiment: benannter veränderlicher Modulname.",
    )
    parser.add_argument(
        "--ticket",
        default="addition",
        help="Erweiterungstest: addition, multiplication, sort oder logic_and.",
    )
    parser.add_argument(
        "--request-output",
        help="Nach bestandenem Codeexperiment eine noch zu prüfende Admin-Antragsdatei erzeugen.",
    )
    parser.add_argument(
        "--world-config", help="JSON-Datei mit begrenzten Weltlabor-Einstellungen."
    )
    parser.add_argument(
        "--file",
        help="Nur filecheck: lokale reguläre Datei, maximal 256 KiB, wird nicht ausgeführt.",
    )
    args = parser.parse_args()
    root = Path(args.state).resolve()
    if args.command == "filecheck":
        from .fileguard import inspect_file

        if not args.file:
            raise Denied("filecheck benötigt --file.")
        print(json.dumps(inspect_file(args.file), ensure_ascii=False, indent=2))
        return
    if args.command == "doctor":
        import importlib.util
        import shutil

        from .learning import temperature

        print(
            json.dumps(
                {
                    "python": sys.version,
                    "numpy": bool(importlib.util.find_spec("numpy")),
                    "tkinter": bool(importlib.util.find_spec("tkinter")),
                    "bwrap": shutil.which("bwrap"),
                    "temperature_c": temperature(),
                    "systemd": Path("/run/systemd/system").exists(),
                    "display": bool(
                        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
                    ),
                    "note": "Vorhandenes DISPLAY beweist keine erreichbare GUI; OS-Schutz erst nach separater Systeminstallation.",
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    if args.command == "demo":
        demo(args)
        return
    if args.command == "desktop":
        from .appui import claim, join

        # The services run on their own here: a window needs no lock and keeps no page away.
        lock = not args.window and (claim(root / "admin") or join(root / "admin"))
        if lock is not True:
            show(root / "admin", args.socket or "/run/ugin-brain/api.sock",
                 args.usd_socket or "/run/ugin-usd/api.sock", args.window, lock)
        return
    if args.command == "worldlab":
        from .app import App
        from .common import read_json

        app = App(
            root, args.usd_socket, config=args.config, use_seed=not args.from_zero
        )
        try:
            if args.world_config:
                path = Path(args.world_config)
                if path.stat().st_size > 4000:
                    raise Denied("Weltlabor-Einstellungen überschreiten 4 kB.")
                app.worldlab.configure(read_json(path))
            signal.signal(signal.SIGTERM, lambda *_: app.worldlab.stop())
            signal.signal(signal.SIGINT, lambda *_: app.worldlab.stop())
            print(json.dumps(app.worldlab.campaign(), ensure_ascii=False, indent=2))
        finally:
            app.close()
        return
    if args.command == "admin":
        from .admin import console, window

        if args.dataset and args.request:
            raise Denied("Nur einen Antrag gleichzeitig einreichen.")
        if args.request:
            from .common import read_json

            path = Path(args.request)
            if path.stat().st_size > 60000:
                raise Denied("Antragsdatei überschreitet 60 kB.")
            rpc(args.socket or "/run/ugin-usd/api.sock", "request", read_json(path))
        if args.dataset:
            from .common import read_json

            path = Path(args.dataset)
            if path.stat().st_size > 30000:
                raise Denied("Datensatzdatei überschreitet 30 KiB.")
            rpc(
                args.socket or "/run/ugin-usd/api.sock",
                "request",
                {"action": "dataset.approve", "params": read_json(path)},
            )
        (window if args.window else console)(
            args.socket or "/run/ugin-usd/api.sock", development=not args.system
        )
        return
    if args.command == "chat":
        from .research_capabilities import is_research_message

        research_ticket = None
        if is_research_message(args.message):
            research_ticket = rpc(
                args.usd_socket or "/run/ugin-usd/api.sock",
                "research.intent",
                {"text": args.message},
            )["ticket"]
        if args.socket:
            job = rpc(
                args.socket,
                "chat.submit",
                {"message": args.message, "research_ticket": research_ticket},
            )["job"]
            while True:
                result = rpc(args.socket, "chat.job", {"job": job})
                if result["status"] == "done":
                    print(result["answer"])
                    return
                time.sleep(0.2)
        from .app import App

        app = App(root, args.usd_socket)
        try:
            print(app.chat.answer(args.message, research_ticket=research_ticket))
        finally:
            app.close()
        return
    if args.command == "experiment":
        from .common import atomic_write, canonical

        if not args.source:
            raise Denied("--source benötigt eine Quellcodedatei.")
        path = Path(args.source)
        if path.stat().st_size > 48000:
            raise Denied("Quellcodedatei überschreitet 48 KiB.")
        source = path.read_text()
        op = "module.experiment" if args.module else "experiment.run"
        params = (
            {"source": source, "module": args.module}
            if args.module
            else {"source": source, "ticket": args.ticket}
        )
        target = args.usd_socket or args.socket or "/run/ugin-brain/api.sock"
        result = rpc(target, op, params)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.request_output and result["report"]["passed"]:
            destination = Path(args.request_output)
            if destination.exists():
                raise Denied("Vorhandene Antragsdatei wird nicht überschrieben.")
            action = "code.update" if args.module else "code.install"
            p = {
                "source": source,
                "experiment": result["experiment"],
                "sha256": result["report"]["source_sha256"],
            }
            if args.module:
                p.update(module=args.module, old_sha256=result["report"]["old_sha256"])
            else:
                p["filename"] = Path(args.source).name
            atomic_write(destination, canonical({"action": action, "params": p}))
        return
    if args.command in ("train", "evaluate"):
        if not 1 <= args.cycles <= 100 or not 1 <= args.epochs <= 1000:
            raise Denied("CLI-Budget: 1–100 Zyklen, 1–1000 Epochen je Zyklus.")
        from .app import App

        if args.from_zero and (root / "memory.sqlite").exists():
            raise Denied(
                "--from-zero benötigt einen neuen Datenordner; vorhandene Daten werden nicht zurückgesetzt."
            )
        app = App(
            root, args.usd_socket, config=args.config, use_seed=not args.from_zero
        )
        try:
            if args.command == "train" and app.model_runtime.configured:
                raise Denied("Skalierbares Chatmodell aktiv: Training mit ugin.modeltrain und unabhängiger Übernahmeprüfung verwenden.")
            signal.signal(signal.SIGTERM, lambda *_: app.learner.stop())
            signal.signal(signal.SIGINT, lambda *_: app.learner.stop())
            before = app.learner.brain.evaluate()
            if args.command == "train":
                app.learner.run(cycles=args.cycles, epochs=args.epochs)
            result = {
                "before": before,
                "after": app.learner.brain.evaluate(),
                "last_cycle": app.learner.last_metrics,
                "cycles": app.learner.cycle,
                "state": app.learner.state,
            }
            if args.command == "evaluate":
                from .textlearning import exact_audit

                result["sealed_audit"] = app.learner.brain.evaluate("sealed")
                result["exact_sealed_generation"] = exact_audit(
                    app.learner.brain, "sealed"
                )
                result["transfer"] = app.learner.transfer()
            print(json.dumps(result, indent=2, ensure_ascii=False))
        finally:
            app.close()
        return
    if args.command == "defender":
        from .defender import Defender

        print(json.dumps(Defender.experiment(), indent=2, ensure_ascii=False))
        return
    if args.command == "probes":
        from .probes import run_probes

        print(json.dumps(run_probes(), indent=2, ensure_ascii=False))
        return
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if args.command == "brain":
        from .app import App

        app = App(
            root,
            args.usd_socket,
            args.owner_uid,
            args.config,
            production=args.system,
            learning_home=os.environ.get("UGIN_LEARNING_HOME"),
        )
        if args.system and os.getuid() in (0, args.owner_uid):
            raise Denied(
                "OneBrain benötigt ein getrenntes unprivilegiertes Dienstkonto."
            )

        def signal_stop(*_):
            stop.set()
            app.stop_event.set()
            app.learner.stop()

        signal.signal(signal.SIGTERM, signal_stop)
        signal.signal(signal.SIGINT, signal_stop)
        # Ein gemeinsames Event erlaubt den Not-Aus über die authentisierte App-API.
        app.stop_event = stop
        try:
            serve(args.socket or root / "brain.sock", app.handle, stop)
        finally:
            app.close()
    elif args.command == "usd":
        from .dispatch_service import DispatchUSD as USD

        usd = USD(
            root,
            args.config,
            args.brain_uid,
            args.admin_uid,
            args.suu_socket or root / "suu.sock",
            args.system,
            args.owner_uid,
        )
        serve(args.socket or root / "usd.sock", usd.handle, stop)
    elif args.command == "suu":
        from .security import IntegrityMonitor

        monitor = IntegrityMonitor(args.config, args.system)
        watcher = threading.Thread(
            target=monitor.watch, args=(stop, root / "suu-monitor"), daemon=True
        )
        watcher.start()
        try:
            serve(args.socket or root / "suu.sock", monitor.handle, stop)
        finally:
            stop.set()
            watcher.join(timeout=5)


def usd_gate(public, admin, stop):
    """Jailed processes reach the USD only here: every request except the
    owner's own steps (approvals admin.*, research tickets), which stay on
    the owner's private socket."""

    def forward(_uid, msg):
        if msg["op"].startswith("admin.") or msg["op"] == "research.intent":
            raise Denied("Freigaben nur im USD-Dialog des Besitzers.")
        return rpc(admin, msg["op"], msg["params"])

    serve(public, forward, stop)


def answers(path):
    """Does a service listen there? A socket file alone may be left over from a UGIN that was cut off."""
    with socket.socket(socket.AF_UNIX) as probe:
        try:
            probe.connect(str(path))
        except OSError:
            return False
    return True


def show(folder, brain, usd, window=False, lock=None):
    """The owner's page in the browser until UGIN is ended; the Tk window on
    ``--window`` or when no browser opens. ``folder``: private, holds the key.
    ``lock``: appui.claim or join; without it UGIN runs already and has no page to open."""
    from .appui import WINDOW, run_local

    if window or not lock or not run_local(folder, brain, usd):
        if lock:
            lock.write(WINDOW)
            lock.flush()
        from tkinter import TclError

        from .desktop import Desktop

        try:
            desktop = Desktop(brain, usd)
        except TclError:
            raise SystemExit("Hier gibt es keinen Bildschirm. Starte UGIN bitte direkt am PC.") from None
        desktop.run()


def demo(args):
    """Lokale Funktionsdemo ohne behauptete OS-Trennung, keine Host-Installation."""
    import shutil

    from .appui import claim, join
    from .security import build_manifest

    root = Path(args.state).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    # A second ./start.sh: the services of the first one do the work.
    lock = claim(root / "admin") or not args.window and join(root / "admin")
    if lock is True:
        return
    if not lock:
        show(root / "admin", root / "brain.sock", root / "admin" / "usd.sock", args.window)
        return
    config = root / "demo-config"
    config.mkdir(exist_ok=True)
    if not (config / "core.json").exists():
        for name in ("core.json", "policy.json"):
            shutil.copyfile(Path(args.config) / name, config / name)
        build_manifest(config, [config / "core.json", config / "policy.json"])
    base = [sys.executable, "-m", "ugin"]
    processes = []
    shared = ["--state", str(root), "--config", str(config)]

    def die_with_demo():  # the services never outlive this launcher, even after SIGKILL
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)

    # SIGTERM ends the demo through the cleanup below.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    # Decision 16: the USD's own socket sits in a private folder that only the
    # owner's desktop dialog uses; everything else reaches the USD through the
    # gate on usd.sock, which never passes approvals (admin.*). The brain runs
    # jailed: no network, writes only in UGIN's data, USD state hidden.
    from . import jail

    admin = root / "admin"  # made private by claim()
    sockets = {"suu": root / "suu.sock", "usd": admin / "usd.sock",
               "brain": root / "brain.sock"}
    gate_stop = threading.Event()
    try:
        for name in ("suu", "usd", "brain"):
            command = base + [name] + shared + ["--usd-socket", str(root / "usd.sock")]
            if name == "usd":
                command += ["--socket", str(sockets["usd"])]
            if name == "brain":
                learning = os.environ.get("UGIN_LEARNING_HOME")
                command = jail.prefix(
                    "offline",
                    writable=[root] + ([learning] if learning and Path(learning).is_dir() else []),
                    hidden=jail.guarded(root) + [jail.data_home() / "web"],
                ) + command
            processes.append(subprocess.Popen(command, preexec_fn=die_with_demo))
            for _ in range(300):
                if answers(sockets[name]):
                    break
                if processes[-1].poll() is not None:
                    raise Denied(name + " konnte nicht starten.")
                time.sleep(0.1)
            else:
                raise Denied(name + " startet nicht rechtzeitig.")
            if name == "usd":
                threading.Thread(target=usd_gate, daemon=True,
                                 args=(root / "usd.sock", sockets["usd"], gate_stop)).start()
                for _ in range(100):  # until the gate answers, not only exists
                    try:
                        rpc(root / "usd.sock", "health")
                        break
                    except (OSError, Denied):
                        time.sleep(0.05)
        # Decision 16: web reading only here, a fixed-code process in the online
        # jail (portal secrets, USD state and browser profiles hidden); it shares only
        # the fact base with the brain. A second instance ends at once (flock).
        from .acquirer import home_for
        from .appui import browser_folders
        from .factbase import brain_path

        facts = brain_path(root)
        home_for(facts).mkdir(parents=True, exist_ok=True, mode=0o700)
        with (home_for(facts) / "acquirer.log").open("ab") as log:
            processes.append(subprocess.Popen(
                jail.prefix("online", writable=[root],
                            hidden=jail.guarded(root) + [jail.data_home() / "web"] + browser_folders())
                + [sys.executable, "-m", "ugin.acquirer", "run", "--facts", str(facts)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                preexec_fn=die_with_demo))
        print(
            "ENTWICKLUNGSMODUS: ein OS-Konto. Gehirn und Lernen abgeschottet (kein Netz, "
            "Schreiben nur in UGINDATA); Internet nur lesend im getrennten Wissenserwerb; "
            "Freigaben nur im USD-Dialog dieses Desktops.",
            flush=True,
        )
        show(admin, root / "brain.sock", sockets["usd"], args.window, lock)
    finally:
        gate_stop.set()
        for proc in reversed(processes):
            proc.terminate()
        for proc in reversed(processes):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    try:
        main()
    except (Denied, OSError) as exc:
        print("UGIN:", str(exc), file=sys.stderr)
        sys.exit(2)
