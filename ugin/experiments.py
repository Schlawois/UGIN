"""Unabhängig bewertete Programme in echter OS-Sandbox, keine freien Hostbefehle."""

import ast
import hashlib
import json
import secrets

from .common import Denied
from .processsandbox import sandbox_python

TICKETS = {"addition", "multiplication", "sort", "logic_and"}


def program_experiment(source, ticket, runner=sandbox_python):
    if (
        ticket not in TICKETS
        or not isinstance(source, str)
        or len(source.encode()) > 16000
    ):
        raise Denied("Unbekanntes Testticket oder zu großer Quellcode.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "passed": False,
            "reason": f"Syntaxfehler in Zeile {exc.lineno}",
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        }
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body):
        raise Denied("Testprogramm benötigt eine Funktion solve(value).")
    rng = secrets.SystemRandom()
    inputs = []
    for _ in range(16):
        if ticket == "sort":
            inputs.append(
                [rng.randrange(-1000, 1000) for _ in range(rng.randrange(1, 12))]
            )
        else:
            inputs.append([rng.randrange(-10000, 10000), rng.randrange(-10000, 10000)])
    expected: list[int | list[int] | bool]
    if ticket == "addition":
        expected = [sum(v) for v in inputs]
    elif ticket == "multiplication":
        expected = [v[0] * v[1] for v in inputs]
    elif ticket == "sort":
        expected = [sorted(v) for v in inputs]
    else:
        inputs = [[bool(v[0] % 2), bool(v[1] % 2)] for v in inputs]
        expected = [v[0] and v[1] for v in inputs]
    # Erwartete Antworten bleiben außerhalb der Sandbox. Der komplette Kindcode
    # ist untrusted; seine "bestanden"-Behauptung hat keinerlei Autorität.
    harness = (
        source
        + "\n\nimport json as _ugin_json\n_ugin_inputs = "
        + repr(inputs)
        + "\nprint(_ugin_json.dumps([solve(v) for v in _ugin_inputs]))\n"
    )
    result = runner(harness, allowed=True)
    outputs = None
    try:
        if result["returncode"] == 0 and len(result["stdout"]) < 12000:
            outputs = json.loads(result["stdout"])
    except (ValueError, RecursionError):
        pass
    passed = isinstance(outputs, list) and outputs == expected
    return {
        "passed": passed,
        "ticket": ticket,
        "cases": len(inputs),
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "method": "Echte OS-Sandbox, neue zufällige Eingaben; Referenzbewertung außerhalb des Kandidatenprozesses.",
        "reason": "Alle unabhängigen Referenzwerte erfüllt."
        if passed
        else "Referenzprüfung fehlgeschlagen, keine Übernahme.",
        "limitations": "Begrenzt auf dieses Testticket; kein Beweis allgemeiner Programmsicherheit oder Korrektheit.",
    }
