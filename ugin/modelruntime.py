"""Read-only desktop inference from an owner-managed model registry."""

import json
import os
import re
import tempfile
import threading
from pathlib import Path

from .common import Denied
from .modelbundle import inspect_bundle
from .modeldata import file_digest
from .modelsandbox import run_model_job


class ModelRuntime:
    def __init__(self, registry, scratch, legacy_sha256, production=False):
        self.root, self.scratch = Path(registry), Path(scratch)
        self.legacy_sha256, self.production = legacy_sha256, production
        self.cancel_event = threading.Event()

    @property
    def configured(self):
        return any(
            (self.root / name).exists() or (self.root / name).is_symlink()
            for name in ("active.json", "subjects.json")
        )

    def subjects(self):
        """Subject -> descriptor from subjects.json (decision 17), unchecked."""
        path = self.root / "subjects.json"
        if not (path.exists() or path.is_symlink()):
            return {}
        self._trusted(path)
        if path.stat().st_size > 131072:
            raise Denied("Modellmanifest zu groß.")
        value = json.loads(path.read_text())
        if (
            not isinstance(value, dict)
            or set(value) != {"schema", "subjects"}
            or value["schema"] != 1
            or not isinstance(value["subjects"], dict)
        ):
            raise Denied("Ungültiges Modellmanifest.")
        return value["subjects"]

    def serves(self, domain):
        """Does a reviewed model answer ``domain``? A broken manifest counts:
        it must stop the answer, never fall back silently."""
        path = self.root / "active.json"
        if path.exists() or path.is_symlink():
            return True
        try:
            return domain in self.subjects()
        except (ValueError, OSError, Denied):
            return True

    def _trusted(self, path):
        path = Path(path).absolute()
        for item in (path, *path.parents):
            if item.is_symlink():
                raise Denied("Modellregistrierung enthält einen symbolischen Link.")
            if self.production:
                st = item.stat()
                if st.st_uid != 0 or st.st_mode & 0o022 or os.getuid() == 0:
                    raise Denied(
                        "Produktives Modell benötigt eine rootgeschützte Registrierung und getrennte Brain-UID."
                    )

    def routes(self):
        """Decision 17: the chat model that answers subject recognition (taken
        over for it, or as a whole) names the subject itself once its takeover
        audit (tasks it never saw) shows it: every one of at least 12
        subject-recognition tasks, as good as the router it replaces (which had
        all 2000 of its own test right)."""
        from .modeldata import ROUTING

        try:
            value, _ = self.descriptor(ROUTING)
            path = self.root / "reviews" / value["review"] / "assessment.json"
            self._trusted(path)
            if file_digest(path) != value["assessment_sha256"]:
                return False
            found = json.loads(path.read_text())["candidate"]["domains"][ROUTING]
            return found["examples"] >= 12 and found["exact"] == found["examples"]
        except (ValueError, KeyError, TypeError, AttributeError, OSError, Denied):
            return False

    def descriptor(self, domain=None):
        """The reviewed model for ``domain``: its subject model if it has
        one, otherwise the whole-model takeover."""
        policy = self.root.parent / "policy.json"
        self._trusted(policy)
        if json.loads(policy.read_text()).get("allow_model_promotion") is not True:
            raise Denied("Besitzerrichtlinie sperrt den zusätzlichen Modellkern.")
        subjects = self.subjects()
        value = subjects.get(domain)
        if domain not in subjects:
            path = self.root / "active.json"
            if not (path.exists() or path.is_symlink()):
                raise Denied("Für dieses Fach ist kein geprüftes Modell aktiv.")
            self._trusted(path)
            if path.stat().st_size > 16384:
                raise Denied("Modellmanifest zu groß.")
            value = json.loads(path.read_text())
        if (
            not isinstance(value, dict)
            or set(value)
            != {
                "schema",
                "bundle_sha256",
                "candidate_sha256",
                "legacy_anchor_sha256",
                "config",
                "parameters",
                "steps",
                "resources",
                "coverage_domains",
                "review",
                "assessment_sha256",
            }
            or value["schema"] != 1
        ):
            raise Denied("Ungültiges Modellmanifest.")
        for name in (
            "bundle_sha256",
            "candidate_sha256",
            "legacy_anchor_sha256",
            "assessment_sha256",
        ):
            if not isinstance(value[name], str) or not re.fullmatch(
                r"[0-9a-f]{64}", value[name]
            ):
                raise Denied("Ungültiger Modellfingerabdruck.")
        if value["legacy_anchor_sha256"] != self.legacy_sha256:
            raise Denied(
                "Referenzmodell hat sich geändert; neue Übernahmeprüfung erforderlich."
            )
        resources = value["resources"]
        if (
            not isinstance(resources, dict)
            or set(resources) != {"seconds", "memory_mib", "max_parameters"}
            or any(type(v) is not int for v in resources.values())
            or not 1 <= resources["seconds"] <= 120
            or not 512 <= resources["memory_mib"] <= 1048576
            or resources["max_parameters"] <= 0
        ):
            raise Denied("Ungültige Laufzeitbudgets.")
        asset = self.root / "assets" / (value["bundle_sha256"] + ".npz")
        self._trusted(asset)
        if file_digest(asset) != value["bundle_sha256"]:
            raise Denied("Aktives Modell wurde verändert; Generierung gesperrt.")
        metadata, _ = inspect_bundle(asset, resources["max_parameters"])
        if (
            metadata["config"] != value["config"]
            or metadata["source_sha256"] != value["candidate_sha256"]
        ):
            raise Denied("Modellmanifest passt nicht zu den Tensoren.")
        return value, asset

    def status(self):
        if not self.configured:
            return {"backend": "legacy", "configured": False}
        try:
            subjects = sorted(self.subjects())
            if not (self.root / "active.json").exists():
                # Only subject models: every other subject keeps the old model.
                checked = {name: self.descriptor(name)[0] for name in subjects}
                return {
                    "backend": "scalable",
                    "configured": True,
                    "ready": True,
                    "subjects": {name: v["bundle_sha256"] for name, v in checked.items()},
                    "parameters": max(v["parameters"] for v in checked.values()),
                    "inference": "isolated CPU",
                }
            value, _ = self.descriptor()
            return {
                "backend": "scalable",
                "configured": True,
                "ready": True,
                "parameters": value["parameters"],
                "steps": value["steps"],
                "sha256": value["bundle_sha256"],
                "config": value["config"],
                "coverage_domains": value["coverage_domains"],
                "subjects": {name: self.descriptor(name)[0]["bundle_sha256"] for name in subjects},
                "inference": "isolated CPU",
            }
        except (ValueError, KeyError, OSError, Denied) as exc:
            return {
                "backend": "scalable",
                "configured": True,
                "ready": False,
                "error": str(exc),
            }

    def generate(self, prompt, max_new=160, domain=None):
        self.cancel_event.clear()
        try:
            value, asset = self.descriptor(domain)
            if len(prompt.encode()) + 1 > value["config"]["context"]:
                raise Denied("Die Frage überschreitet den Kontext des aktiven Modells.")
            self.scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.TemporaryDirectory(
                dir=self.scratch, prefix="request-"
            ) as directory:
                report = run_model_job(
                    {
                        "operation": "infer",
                        "prompt": prompt,
                        "max_new": max_new,
                        "max_parameters": value["resources"]["max_parameters"],
                    },
                    {"candidate": asset},
                    Path(directory) / "output",
                    seconds=value["resources"]["seconds"],
                    memory_mib=value["resources"]["memory_mib"],
                    cancelled=self.cancel_event.is_set,
                )
            if (
                report.get("model_sha256") != value["bundle_sha256"]
                or not isinstance(report.get("answer"), str)
                or len(report["answer"].encode()) > 4096
            ):
                raise Denied("Ungültige Modellantwort.")
            # An owner activation/revocation during inference invalidates the old response.
            current, _ = self.descriptor(domain)
            if current["bundle_sha256"] != value["bundle_sha256"]:
                raise Denied("Modell während der Antwort geändert; erneut anfragen.")
            return report["answer"], value
        except Denied:
            raise
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            raise Denied("Großes Modell nicht verfügbar: " + str(exc)[:600]) from exc
