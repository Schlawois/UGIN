"""Deterministische Werkzeuge; ihre Resultate sind keine neuronale Kompetenz."""

import ast
import itertools
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from .common import Denied, SandboxUnavailable


def calculate(text):
    text = (
        text.strip()
        .replace("×", "*")
        .replace("÷", "/")
        .replace("^", "**")
        .replace(",", ".")
    )
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)
    if len(text) > 220 or not re.fullmatch(r"[\dxX. +*/()=\-]+", text):
        raise Denied(
            "Unterstützt sind Zahlen, x, Grundrechenarten, Potenzen, Prozent und lineare Gleichungen."
        )

    def parse(part):
        try:
            tree = ast.parse(part.strip(), mode="eval")
        except SyntaxError as exc:
            raise Denied("Ungültige Rechenaufgabe.") from exc
        if len(list(ast.walk(tree))) > 80:
            raise Denied("Ausdruck zu komplex.")

        def walk(node):
            if isinstance(node, ast.Expression):
                return walk(node.body)
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)
            ):
                if abs(node.value) > 1e9:
                    raise Denied("Zahl zu groß.")
                return Fraction(0), Fraction(str(node.value))
            if isinstance(node, ast.Name) and node.id.lower() == "x":
                return Fraction(1), Fraction(0)
            if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)
            ):
                a, b = walk(node.operand)
                return (a, b) if isinstance(node.op, ast.UAdd) else (-a, -b)
            if isinstance(node, ast.BinOp):
                a, b = walk(node.left)
                c, d = walk(node.right)
                if isinstance(node.op, ast.Add):
                    result = (a + c, b + d)
                elif isinstance(node.op, ast.Sub):
                    result = (a - c, b - d)
                elif isinstance(node.op, ast.Mult) and not (a and c):
                    result = (a * d + b * c, b * d)
                elif isinstance(node.op, ast.Div) and not c:
                    result = (a / d, b / d)
                elif (
                    isinstance(node.op, ast.Pow)
                    and not (a or c)
                    and d.denominator == 1
                    and abs(d) <= 12
                ):
                    result = (Fraction(0), b ** int(d))
                else:
                    raise Denied(
                        "Nur lineare Gleichungen und begrenzte ganzzahlige Potenzen erlaubt."
                    )
                if any(
                    v.numerator.bit_length() > 1024 or v.denominator.bit_length() > 1024
                    for v in result
                ):
                    raise Denied("Rechenergebnis überschreitet Größenlimit.")
                return result
            raise Denied("Nicht erlaubte Rechenoperation.")

        return walk(tree)

    try:
        if "=" in text:
            if text.count("=") != 1:
                raise Denied("Genau ein Gleichheitszeichen erwartet.")
            left, right = text.split("=")
            a, b = parse(left)
            c, d = parse(right)
            if a == c:
                return "Alle x sind Lösungen." if b == d else "Keine Lösung."
            return "x = " + str((d - b) / (a - c))
        a, b = parse(text)
        if a:
            raise Denied("Für x bitte eine lineare Gleichung eingeben.")
        return str(b)
    except (ZeroDivisionError, OverflowError, RecursionError) as exc:
        raise Denied(
            "Nicht berechenbar: Division durch null oder Größenlimit."
        ) from exc


def truth_table(expression):
    if len(expression) > 200:
        raise Denied("Logikausdruck zu lang.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise Denied("Nutze A, B, and, or, not und Klammern.") from exc
    names = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
    if len(names) > 5 or any(not re.fullmatch("[A-E]", n) for n in names):
        raise Denied("Maximal fünf Aussagen A bis E.")

    def walk(node, env):
        if isinstance(node, ast.Expression):
            return walk(node.body, env)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not walk(node.operand, env)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            values = [walk(n, env) for n in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        raise Denied("Nur Aussagenlogik and/or/not erlaubt.")

    rows = []
    for values in itertools.product((False, True), repeat=len(names)):
        env = dict(zip(names, values))
        rows.append({"input": env, "result": walk(tree, env)})
    return rows


def syntax_check(source):
    if len(source) > 30000:
        raise Denied("Quellcode zu lang.")
    try:
        ast.parse(source)
        return "Python-Syntax gültig. Code wurde nicht ausgeführt; Korrektheit und Sicherheit sind damit nicht bewiesen."
    except SyntaxError as exc:
        return f"Python-Syntaxfehler in Zeile {exc.lineno}: {exc.msg}"


def sandbox_python(code, allowed=False, package_directory=None):
    # Kein automatisches Fallback auf Host-Ausführung. Nur explizite Test-API.
    limiter = shutil.which("prlimit")
    if not allowed:
        raise Denied("Codeausführung verweigert: keine freigegebene OS-Sandbox.")
    if not shutil.which("bwrap") or not limiter:
        raise SandboxUnavailable(
            "Codeausführung verweigert: OS-Sandbox-Werkzeuge nicht vorhanden."
        )
    if len(code.encode()) > 30000:
        raise Denied("Testcode zu groß.")
    with tempfile.TemporaryDirectory(prefix="ugin-sandbox-") as tmp:
        source = Path(tmp) / "test.py"
        source.write_text(code, encoding="utf-8")
        command = [
            "bwrap",
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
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
            command += ["--ro-bind", "/lib64", "/lib64"]
        # Debian/Ubuntu verlinken BLAS über /etc/alternatives. Nur genau diese
        # Laufzeitbibliotheken einbinden, niemals das gesamte /etc oder Secrets.
        command += ["--dir", "/etc", "--dir", "/etc/alternatives"]
        if Path("/etc/ld.so.cache").is_file():
            command += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
        for pattern in ("libblas.so.*", "liblapack.so.*"):
            for link in Path("/etc/alternatives").glob(pattern):
                resolved = link.resolve()
                if not resolved.is_relative_to("/usr/lib"):
                    raise Denied("Unerwarteter Bibliothekspfad; Sandbox verweigert.")
                command += ["--ro-bind", str(resolved), str(link)]
        command += [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/app",
            "--ro-bind",
            str(package_directory or Path(__file__).parent),
            "/app/ugin",
            "--ro-bind",
            str(source),
            "/app/test.py",
            "--chdir",
            "/app",
            "/usr/bin/python3",
            "-I",
            "-B",
            "/app/test.py",
        ]
        # Ein eigener prlimit-Prozess vermeidet preexec_fn in einem Dienst, der
        # auch DNS-Hintergrundthreads haben kann. SQLite-WAL braucht >64 KiB.
        command = [
            limiter,
            "--cpu=2:2",
            "--as=201326592:201326592",
            "--fsize=4194304:4194304",
            "--nofile=32:32",
            "--core=0:0",
            "--",
        ] + command
        # Feste Dateiumleitung vermeidet unbegrenzte PIPE-Ausgabe im Elternprozess.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            try:
                proc = subprocess.run(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    timeout=5,
                    start_new_session=True,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise Denied(
                    "Sandbox nicht verfügbar oder Zeitlimit erreicht."
                ) from exc
            out.seek(0)
            err.seek(0)
            stdout, stderr = (
                out.read(65536).decode(errors="replace"),
                err.read(65536).decode(errors="replace"),
            )
            if proc.returncode != 0 and (
                "bwrap:" in stderr or "Operation not permitted" in stderr
            ):
                raise SandboxUnavailable(
                    "OS-Isolation nicht verfügbar; keine Host-Ausführung."
                )
            return {"returncode": proc.returncode, "stdout": stdout, "stderr": stderr}
