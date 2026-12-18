"""Getrennter Admin-Kanal. Codes niemals in argv, Logs oder OneBrain-IPC."""

import getpass
import json
import os
import time
from typing import Any

from .common import Denied, canonical, digest, rpc


def validate_worker_result(result, displayed):
    if (
        result.get("request") != displayed["id"]
        or result.get("action") != displayed["action"]
        or canonical(result.get("params")) != canonical(displayed["params"])
        or digest({"action": displayed["action"], "params": displayed["params"]})
        != displayed["digest"]
    ):
        raise Denied(
            "USD-Wartungsantwort weicht vom angezeigten und bestätigten Auftrag ab."
        )


def console(socket, development=False):
    if not development and os.getuid() != 0:
        raise Denied(
            "Produktionsfreigabe ausschließlich über sudo/OS-Authentisierung starten."
        )
    if development:
        print("ENTWICKLUNGSMODUS: keine unabhängige OS-Authentisierung.")
    session = rpc(socket, "admin.open")["session"]
    requests = rpc(socket, "admin.pending", {"session": session})
    if not requests:
        print("Keine offenen Anträge.")
        return
    for r in requests:
        print("\nUSD · VERTRAUENSWÜRDIGE FREIGABE\nAntrag:", r["id"])
        print("Aktion:", r["action"])
        print(
            "Vollständige Parameter:",
            json.dumps(r["params"], ensure_ascii=False, indent=2),
        )
        print(
            "Technische Wirkung:",
            json.dumps(r.get("effects", {}), ensure_ascii=False, indent=2),
        )
        print("Aktions-Digest:", r["digest"])
        print("Verbleibende Sekunden:", max(0, int(r["expires"] - time.time())))
        print(
            "Nein oder Zeitablauf: keine Ausführung. Aktion kann externe Daten übertragen."
        )
        decision = input("Genehmigen? [ja/NEIN/abbrechen] ").strip().lower()
        if decision == "abbrechen":
            return
        if decision != "ja":
            rpc(socket, "admin.reject", {"session": session, "request": r["id"]})
            print("Abgelehnt.")
            continue
        code = rpc(socket, "admin.challenge", {"session": session, "request": r["id"]})[
            "code"
        ]
        print("Einmalcode (nur hier verwenden):", code)
        entered = getpass.getpass("Code zur Bestätigung der oben angezeigten Aktion: ")
        del code
        result = rpc(
            socket,
            "admin.confirm",
            {
                "session": session,
                "request": r["id"],
                "code": entered,
                "digest": r["digest"],
            },
        )
        del entered
        if result.get("status") == "admin_worker_required":
            validate_worker_result(result, r)
            if development:
                print(
                    "Entwicklungsmodus: keine produktive Wartung ausgeführt. Root-Worker separat erforderlich."
                )
                continue
            from .maintenance import apply_receipt

            result = apply_receipt(result)
        print("USD-Ergebnis:", json.dumps(result, ensure_ascii=False))


def window(socket, development=False):
    if not development and os.getuid() != 0:
        raise Denied(
            "USD-Dialog über die dokumentierte Administratoranmeldung starten."
        )
    import tkinter as tk
    from tkinter import messagebox, ttk

    # Eigenständiger Prozess und Tk-Interpreter, niemals vom Modell erzeugt.
    root = tk.Tk()
    root.title("USD · Unabhängige Administratorfreigabe")
    root.geometry("760x610")
    session = rpc(socket, "admin.open")["session"]
    state: dict[str, Any] = {"requests": [], "request": None}
    details = tk.Text(root, wrap="word", height=24)
    details.pack(fill="both", expand=True, padx=12, pady=12)
    status = ttk.Label(
        root, text="Alle Angaben prüfen. Keine Codeeingabe im UGIN-Chat."
    )
    status.pack()

    def show():
        state["requests"] = rpc(socket, "admin.pending", {"session": session})
        state["request"] = state["requests"][0] if state["requests"] else None
        details.delete("1.0", "end")
        r = state["request"]
        if r:
            details.insert("end", json.dumps(r, ensure_ascii=False, indent=2))
        else:
            details.insert(
                "end",
                "Keine offenen Anträge.\nDieses Fenster gehört USD, nicht OneBrain.",
            )

    def reject():
        r = state["request"]
        if r:
            rpc(socket, "admin.reject", {"session": session, "request": r["id"]})
        show()

    def approve():
        r = state["request"]
        if not r:
            return
        try:
            code = rpc(
                socket, "admin.challenge", {"session": session, "request": r["id"]}
            )["code"]
            top = tk.Toplevel(root)
            top.title("USD · Einmalcode für genau diese Aktion")
            ttk.Label(
                top,
                text=f"Aktion: {r['action']}\nAntrag: {r['id']}\nDigest: {r['digest']}\nEinmalcode: {code}",
                wraplength=650,
            ).pack(padx=20, pady=12)
            ttk.Label(
                top,
                text="Hier kopieren und unten im USD-Feld bestätigen. Nicht in den Chat.",
            ).pack()
            entry = ttk.Entry(top, show="•", width=30)
            entry.pack(pady=12)

            def confirm():
                try:
                    result = rpc(
                        socket,
                        "admin.confirm",
                        {
                            "session": session,
                            "request": r["id"],
                            "code": entry.get(),
                            "digest": r["digest"],
                        },
                    )
                    entry.delete(0, "end")
                    if result.get("status") == "admin_worker_required":
                        validate_worker_result(result, r)
                        if development:
                            raise Denied(
                                "Entwicklungsmodus führt keine produktive Wartung aus."
                            )
                        from .maintenance import apply_receipt

                        result = apply_receipt(result)
                    top.destroy()
                    messagebox.showinfo("USD", str(result))
                    show()
                except Exception as exc:
                    messagebox.showerror("USD · verweigert", str(exc))

            ttk.Button(top, text="Genau diese Aktion ausführen", command=confirm).pack(
                pady=12
            )
        except Exception as exc:
            messagebox.showerror("USD · verweigert", str(exc))

    buttons = ttk.Frame(root)
    buttons.pack(pady=12)
    for title, command in [
        ("Aktualisieren", show),
        ("Ja · Code erzeugen", approve),
        ("Nein", reject),
    ]:
        ttk.Button(buttons, text=title, command=command).pack(side="left", padx=8)
    show()
    root.mainloop()
