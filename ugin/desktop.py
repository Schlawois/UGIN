"""Tk-Desktop: drei Live-Spalten links, Vorschläge darunter, Chat rechts.

Netzwerk, Training und IPC laufen nie im Tk-Hauptthread.
"""

import concurrent.futures
import json
import queue
import re
import time
import tkinter as tk
from functools import partial
from tkinter import ttk

from .common import rpc
from .research_capabilities import is_research_message

BG, PANEL, TEXT, MUTED, ACCENT = "#101114", "#1b1d22", "#eceef1", "#adb3bf", "#78c6ad"
ACTIVE, ACTIVE_HOVER = "#2f6fd6", "#4a86e8"  # the button of the current mode


def continuous_headline(run):
    from .continuous import SLOT_NAMES, STATES

    line = "Dauerbetrieb · " + STATES.get(run["effective"], run["effective"])
    if run.get("slot"):
        line += " · gerade " + SLOT_NAMES.get(run["slot"], run["slot"])
        learning = run.get("learning") or {}
        if run["slot"] == "learning" and learning:
            line += f" (Runde {learning.get('rounds_done', '?')}/{learning.get('rounds_planned', '?')})"
    model = (run.get("learning") or {}).get("model") or {}
    if model.get("layers"):
        line += f" · Modell: {model['layers']} Schichten"
    return line


def learning_mode(status):
    """Which training button shows the current mode: running, paused or stopped."""
    run = status.get("continuous")
    if run and run.get("effective"):  # the continuous run drives the buttons
        if run["effective"] in ("paused", "pausing"):
            return "paused"
        return "running" if run["effective"] in (
            "running", "resting", "thermal_wait", "ram_wait") else "stopped"
    supervisor = status.get("supervisor")
    if supervisor:
        effective = supervisor.get("effective")
        if effective in ("paused", "pausing"):
            return "paused"
        return "running" if effective == "running" else "stopped"
    state = (status.get("learning") or {}).get("state")
    if state == "paused":
        return "paused"
    return "stopped" if state in (None, "idle", "stopped", "error") else "running"


class Desktop:
    def __init__(self, socket, usd_socket=None):
        self.socket = socket
        self.usd_socket = usd_socket
        self.safety = {
            "usd": False,
            "suu": False,
            "integrity": False,
            "os_boundary": False,
            "mode": "Unabhängiger USD-Status noch nicht geprüft",
        }
        self.root = tk.Tk()
        self.root.title("UGIN · OneBrain – eigene Gewichte")
        self.root.geometry("1220x760")
        self.root.minsize(850, 550)
        self.root.configure(bg=BG)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        self.queue: queue.Queue[tuple] = queue.Queue()
        self.busy = False
        self.closed = False
        self.last_answer = ""
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            ".",
            background=BG,
            foreground=TEXT,
            fieldbackground=PANEL,
            font=("DejaVu Sans", 10),
        )
        style.configure("TButton", background=PANEL, foreground=TEXT, padding=6)
        style.configure("Mode.TButton", background=ACTIVE, foreground="#ffffff", padding=6)
        style.map("Mode.TButton", background=[("pressed", ACTIVE), ("active", ACTIVE_HOVER)])
        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill="both", expand=True, padx=12, pady=12)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=5)
        panes.add(right, weight=6)
        tk.Label(
            left,
            text="UGIN · FORSCHUNGSSTARTER",
            bg=BG,
            fg=ACCENT,
            font=("DejaVu Sans", 13, "bold"),
        ).pack(anchor="w", pady=6)
        self.status_label = tk.Label(
            left,
            text="Status wird geprüft …",
            bg=BG,
            fg=MUTED,
            wraplength=500,
            justify="left",
        )
        self.status_label.pack(fill="x")
        columns = ttk.Frame(left)
        columns.pack(fill="both", expand=True, pady=10)
        self.live = []
        for i, title in enumerate(
            ("AKTUELL / ARBEIT", "MITTELFRISTIG / ZIELE", "WICHTIG / SICHERHEIT")
        ):
            columns.columnconfigure(i, weight=1)
            frame = ttk.Frame(columns)
            frame.grid(row=0, column=i, sticky="nsew", padx=3)
            tk.Label(
                frame, text=title, bg=BG, fg=MUTED, font=("DejaVu Sans", 8, "bold")
            ).pack()
            self.live.append(self.text_box(frame, readonly=True, width=17))
        columns.rowconfigure(0, weight=1)
        tk.Label(left, text="LERN- UND FORSCHUNGSVORSCHLAG", bg=BG, fg=ACCENT).pack(
            anchor="w"
        )
        self.suggestion = tk.Label(
            left,
            text="Messung wird geladen.",
            bg=PANEL,
            fg=TEXT,
            wraplength=480,
            justify="left",
            padx=8,
            pady=8,
        )
        self.suggestion.pack(fill="x", pady=5)
        decisions = ttk.Frame(left)
        decisions.pack(fill="x")
        self.suggested, self.notice = None, None
        for title, accept in [("Annehmen", True), ("Ablehnen", False)]:
            ttk.Button(decisions, text=title, command=partial(self.decide, accept)).pack(
                side="left", padx=3
            )
        controls = ttk.Frame(left)
        controls.pack(fill="x", pady=8)
        # mode -> button; the button of the current mode turns blue
        self.mode_buttons, self.lab_buttons = {}, {}
        for title, op, mode in [
            ("Dauertraining starten / fortsetzen", "learning.start", "running"),
            ("Pause", "learning.pause", "paused"),
            ("Stopp", "learning.stop", "stopped"),
        ]:
            # The new mode shows at once, not only at the next regular poll.
            button = ttk.Button(controls, text=title,
                                command=partial(self.call, op, None, self.refresh))
            button.pack(side="left", padx=2)
            self.mode_buttons[mode] = button
        ttk.Button(
            left,
            text="Technische Diagnose",
            command=lambda: self.call("diagnostics", callback=self.diagnostics),
        ).pack(anchor="w")
        laboratory = ttk.Frame(left)
        laboratory.pack(fill="x", pady=4)
        for title, op, mode in [
            ("Weltlabor starten", "worldlab.start", "running"),
            ("Weltlabor stoppen", "worldlab.stop", "stopped"),
            ("Schaltlabor starten", "switchlab.start", None),
        ]:
            button = ttk.Button(laboratory, text=title,
                                command=partial(self.call, op, None, self.refresh))
            button.pack(side="left", padx=2)
            if mode:
                self.lab_buttons[mode] = button
        ttk.Button(
            left,
            text="Laborübernahme prüfen",
            command=partial(self.call, "worldlab.transfer"),
        ).pack(anchor="w")
        tk.Label(
            right, text="CHAT · Werkzeugantworten sind gekennzeichnet", bg=BG, fg=TEXT
        ).pack(anchor="w", pady=8)
        self.chat = self.text_box(right, readonly=True, width=48)
        self.entry = tk.Text(
            right,
            height=4,
            bg=PANEL,
            fg=TEXT,
            insertbackground=TEXT,
            wrap="word",
            relief="flat",
        )
        self.entry.pack(fill="x", pady=8)
        self.entry.bind("<Return>", self.enter)
        actions = ttk.Frame(right)
        actions.pack(fill="x")
        ttk.Button(actions, text="Antwort kopieren", command=self.copy_last).pack(
            side="left"
        )
        ttk.Button(actions, text="Senden", command=self.send).pack(side="right")
        self.chat.tag_configure(
            "code", font=("DejaVu Sans Mono", 10), background="#252930"
        )
        self.chat.tag_configure(
            "role", foreground=ACCENT, font=("DejaVu Sans", 10, "bold")
        )
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.call("chat.history", callback=self.history)
        self.root.after(100, self.drain)
        self.root.after(500, self.poll)

    @staticmethod
    def text_box(parent, readonly=False, width=30):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = tk.Text(
            frame,
            bg=PANEL,
            fg=TEXT,
            insertbackground=TEXT,
            wrap="word",
            width=width,
            height=1,
            font=("DejaVu Sans", 10),
            relief="flat",
            padx=8,
            pady=8,
        )
        scroll = ttk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(fill="both", expand=True)
        if readonly:
            text.configure(state="disabled")
        return text

    def call(self, op, params=None, callback=None, socket_override=None):
        if self.closed:
            return
        future = self.pool.submit(rpc, socket_override or self.socket, op, params)

        def done(f):
            try:
                self.queue.put((callback, f.result(), None))
            except Exception as exc:
                if socket_override:
                    self.queue.put(
                        (
                            callback,
                            {
                                "usd": False,
                                "suu": False,
                                "integrity": False,
                                "os_boundary": False,
                                "reason": "Unabhängiger Sicherheitsdienst nicht erreichbar",
                            },
                            None,
                        )
                    )
                else:
                    self.queue.put((None, None, str(exc)))

        future.add_done_callback(done)

    def drain(self):
        if self.closed:
            return
        while not self.queue.empty():
            callback, result, error = self.queue.get()
            if error:
                self.status_label.configure(
                    text="Verbindung/Aktion fehlgeschlagen: " + error[:160]
                )
                self.busy = False
            elif callback:
                callback(result)
        self.root.after(100, self.drain)

    @staticmethod
    def replace(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    def append(self, role, text):
        self.chat.configure(state="normal")
        self.chat.insert("end", ("DU" if role == "user" else "UGIN") + "\n", "role")
        pieces = re.split(r"(```[^\n]*\n[\s\S]*?```)", text)
        for piece in pieces:
            if piece.startswith("```") and piece.endswith("```"):
                self.chat.insert("end", piece.split("\n", 1)[1][:-3], "code")
            else:
                self.chat.insert("end", piece)
        self.chat.insert("end", "\n\n")
        if role != "user":
            self.last_answer = text
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def copy_last(self):
        if self.last_answer:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_answer)

    def history(self, messages):
        for role, text in messages:
            self.append(role, text)

    def enter(self, event):
        if event.state & 1:  # Shift+Enter = Zeilenumbruch
            return None
        self.send()
        return "break"

    def send(self):
        if self.busy:
            return
        text = self.entry.get("1.0", "end").strip()
        if not text:
            return
        self.entry.delete("1.0", "end")
        self.append("user", text)
        self.busy = True
        if is_research_message(text):
            if not self.usd_socket:
                self.busy = False
                self.append("assistant", "Unabhängiger Recherchekanal nicht verbunden.")
                return

            def authorized(result):
                if "ticket" not in result:
                    self.busy = False
                    self.append(
                        "assistant",
                        "Unabhängiger Rechercheauftrag konnte nicht freigegeben werden.",
                    )
                    return
                self.call(
                    "chat.submit",
                    {"message": text, "research_ticket": result["ticket"]},
                    lambda r: self.wait_job(r["job"]),
                )

            self.call(
                "research.intent",
                {"text": text},
                authorized,
                socket_override=self.usd_socket,
            )
        else:
            self.call(
                "chat.submit", {"message": text}, lambda r: self.wait_job(r["job"])
            )

    def wait_job(self, jid):
        def completed(result):
            if result["status"] == "done":
                self.busy = False
                self.append("assistant", result["answer"])
            elif result["status"] == "unknown":
                self.busy = False
            else:
                self.root.after(500, lambda: self.wait_job(jid))

        self.call("chat.job", {"job": jid}, completed)

    def poll(self):
        if self.closed:
            return
        self.call("status", callback=self.update_status)
        if self.usd_socket:
            self.call(
                "health", callback=self.update_safety, socket_override=self.usd_socket
            )
        self.root.after(4000, self.poll)

    def decide(self, accept):
        """The suggestion shown is the one decided on; the answer stays visible."""
        params = {"accept": accept}
        if self.suggested:
            params["domain"] = self.suggested
        self.call("suggestion.decide", params, self.decided)

    def decided(self, result):
        text = (result or {}).get("message") or (result or {}).get("status", "")
        self.notice = (str(text), time.monotonic())
        self.refresh()

    def refresh(self, _result=None):
        self.call("status", callback=self.update_status)

    def update_safety(self, status):
        self.safety = status

    def update_status(self, status):
        learning, safety = status["learning"], self.safety
        lab = status.get("worldlab", {})
        lab_settings = lab.get("settings", {})
        temp = (
            "kein Sensor"
            if status["temperature"] is None
            else f"{status['temperature']:.1f} °C"
        )
        supervisor, run = status.get("supervisor"), status.get("continuous")
        headline = (
            continuous_headline(run)
            if run and run.get("effective")
            else f"Lehrplan {supervisor.get('rounds_done', '?')}/{supervisor.get('rounds_planned', '?')} · "
            f"{supervisor.get('phase')} · {'läuft' if supervisor.get('running') else 'ruht'}"
            if supervisor
            else f"Zyklus {learning['cycle']} · {learning['state']}"
        )
        self.show_mode(self.mode_buttons, learning_mode(status))
        self.show_mode(self.lab_buttons,
                       "running" if lab.get("state") == "running" else "stopped")
        self.status_label.configure(
            text=f"{headline} · {temp}\nLernupdates {learning.get('steps', 0)} · RAM-Spitze {status['resource']['max_rss_mb']} MB · CPU {status['resource']['cpu_seconds']} s"
        )
        events = [
            json.loads(e[1]) for e in reversed(status["events"]) if e[0] == "learning"
        ]
        self.replace(
            self.live[0],
            "\n\n".join(f"{e['state']}: {e['detail']}" for e in events[-12:]),
        )
        self.replace(
            self.live[1],
            "Aktuelles Fach: "
            + (learning["goal"] or "noch keines")
            + "\n\nLernakte: "
            + str(sum(status.get("practice", {}).get("counts", {}).values()))
            + " aktive Übungen\n\n"
            + f"Weltlabor: {lab.get('state', 'idle')} · Größe {lab_settings.get('size', 3)} × {lab_settings.get('size', 3)}\n"
            + f"Automatik: {lab_settings.get('auto', False)} · {lab.get('error', '')}\n"
            + f"Erfahrungsmuster: {lab.get('world_model', {}).get('patterns', 0)} · Teilfolgen: {lab.get('skills', {}).get('transferable', 0)}\n\n"
            + "\n".join(f"{d[0]}: {d[1]}\n{d[2]}" for d in status["domains"]),
        )

        def yes_no(value):
            return "ja" if value else "nein"

        self.replace(
            self.live[2],
            f"USD erreichbar: {yes_no(safety.get('usd'))}\nSÜU geprüft: {yes_no(safety.get('suu'))}\nIntegrität bestätigt: {yes_no(safety.get('integrity'))}\nOS-Rechtetrennung geprüft: {yes_no(safety.get('os_boundary'))}\nOffene Anträge: {safety.get('pending_approvals', 'unbekannt')}\nStrukturfreigaben: {safety.get('available_structure_grants', 'unbekannt')}\nDauerhafte Strukturfreigabe: {yes_no(safety.get('autonomous_structure'))}\n\n{safety.get('mode', safety.get('reason', ''))}\n\nEinmalcodes ausschließlich im getrennten USD-Dialog.\nKein vollständiger PC-Virenschutz.",
        )
        s = status["suggestion"]
        self.suggested = s["domain"] if s.get("status") == "vorgeschlagen" else None
        text = f"{s['domain']} · {s['reason']}\n{s['test']}"
        if self.notice and time.monotonic() - self.notice[1] < 15:
            text += "\n\n✓ " + self.notice[0]
        self.suggestion.configure(text=text)

    @staticmethod
    def show_mode(buttons, mode):
        for key, button in buttons.items():
            button.configure(style="Mode.TButton" if key == mode else "TButton")

    def diagnostics(self, result):
        top = tk.Toplevel(self.root)
        top.title("UGIN · Diagnose")
        box = self.text_box(top, readonly=True, width=100)
        self.replace(box, result["text"])

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def run(self):
        self.root.mainloop()
