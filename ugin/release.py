"""Geschützter Codevergleich, veränderlicher Modellcode ausschließlich in Sandbox."""

import ast
import hashlib
import json
import secrets
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .common import Denied
from .processsandbox import sandbox_python

UPDATABLE = {
    "app",
    "chat",
    "textbrain",
    "textlearning",
    "corpus",
    "domains",
    "curriculum",
    "experience",
    "worldlab",
    "capacity",
    "retrieval",
    "switchlab",
    "strategy",
    "worldmodel",
    "skills",
    "planning",
    "episodes",
    "transfer",
}


def module_experiment(module, source):
    if (
        module not in UPDATABLE
        or not isinstance(source, str)
        or len(source.encode()) > 48000
    ):
        raise Denied("Nur benannte veränderliche OneBrain-Module bis 48 KiB erlaubt.")
    try:
        ast.parse(source)
    except SyntaxError as exc:
        raise Denied(f"Syntaxfehler im Kandidaten, Zeile {exc.lineno}.") from exc
    package = Path(__file__).parent
    old_sha = hashlib.sha256((package / (module + ".py")).read_bytes()).hexdigest()
    tokens = [256] + [secrets.randbelow(250) for _ in range(5)]
    changed = tokens[:3] + [secrets.randbelow(250) for _ in range(3)]
    # Keine vom Kandidaten behauptete Pass/Fail-Auswertung. Zwei isolierte
    # Prozesse liefern Messvektoren, der geschützte Elternprozess vergleicht sie.
    harness = (
        """
import sys,importlib,json
sys.path.insert(0,'/app')
import numpy as np
from pathlib import Path
importlib.import_module('ugin.MODULE')
from ugin.textbrain import TextBrain
b=TextBrain.decode(Path('/app/ugin/textseed/model.npz').read_bytes())
x=np.array([TOKENS]);z=np.array([CHANGED])
a=b.forward(x);c=b.forward(z)
if a.shape!=(1,6,259) or c.shape!=a.shape:raise RuntimeError('API-Form')
probe=np.linspace(0,258,16,dtype=int)
print(json.dumps({'last':a[0,-1].tolist(),'prefix':a[0,:3,probe].tolist(),'changed_prefix':c[0,:3,probe].tolist()}))
""".replace("MODULE", module)
        .replace("TOKENS", repr(tokens))
        .replace("CHANGED", repr(changed))
    )
    baseline = sandbox_python(harness, allowed=True)
    if baseline["returncode"]:
        raise Denied("Aktuelle Modell-API besteht den isolierten Basistest nicht.")
    with tempfile.TemporaryDirectory(prefix="ugin-source-candidate-") as temporary:
        staged = Path(temporary) / "ugin"
        staged.mkdir()
        for path in package.glob("*.py"):
            shutil.copyfile(path, staged / path.name)
        shutil.copytree(package / "textseed", staged / "textseed")
        (staged / (module + ".py")).write_text(source)
        result = sandbox_python(harness, allowed=True, package_directory=staged)
    passed = False
    if result["returncode"] == 0:
        try:
            old = json.loads(baseline["stdout"])
            new = json.loads(result["stdout"])
            passed = (
                set(new) == {"last", "prefix", "changed_prefix"}
                and all(
                    np.isfinite(np.asarray(new[k], dtype=float)).all()
                    and np.asarray(new[k]).shape == np.asarray(old[k]).shape
                    and np.allclose(new[k], old[k], rtol=1e-5, atol=1e-6)
                    for k in old
                )
                and np.allclose(
                    new["prefix"], new["changed_prefix"], rtol=1e-6, atol=1e-6
                )
            )
        except (ValueError, TypeError, KeyError, RecursionError):
            passed = False
    return {
        "passed": bool(passed),
        "module": module,
        "old_sha256": old_sha,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "method": "Zwei echte OS-Sandboxes; geschützter externer Messvektorvergleich und kausaler API-Regressionstest.",
        "limitations": "Begrenzter Kompatibilitätstest, kein allgemeiner Kompetenz-/Sicherheitsbeweis. Produktive Änderung verlangt ausdrücklich Adminreview.",
    }
