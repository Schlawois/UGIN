"""Echte neuronale Laborläufe mit Kandidatenkopien, kein Training des Liefermodells.

Nur hier wird ein 45-Grad-Sensor simuliert; kein produktiver Schutzschalter.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ugin.app import App


def run():
    project = Path(__file__).resolve().parent.parent
    seed_path = project / 'ugin/textseed/model.npz'
    seed_sha = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='ugin-worldlab-') as temp:
        app = App(temp)
        app.learner.sensor = lambda: 45
        active = app.learner.brain.encode()
        app.worldlab.configure({'train_worlds': 2, 'test_worlds': 2, 'max_steps': 8, 'updates': 2, 'seconds': 30})
        started = time.monotonic()
        app.worldlab.start()
        app.worldlab.thread.join(140)
        assert not app.worldlab.busy, 'Zeitlimit'
        assert not app.worldlab.error, app.worldlab.error
        report = json.loads((Path(temp)/'worldlab/report.json').read_text())
        assert len(report['results']) == 3
        assert all(r['complete'] and r['training']['updates'] == 2 for r in report['results']), report
        assert app.learner.brain.encode() == active
        assert report['sealed_audit']['complete']
        candidate_sha = hashlib.sha256(app.worldlab.candidate.encode()).hexdigest()
        app.close()
        reopened = App(temp)
        reopened.worldlab.resume()
        assert hashlib.sha256(reopened.worldlab.candidate.encode()).hexdigest() == candidate_sha
        assert reopened.learner.brain.encode() == active
        reopened.close()
        assert hashlib.sha256(seed_path.read_bytes()).hexdigest() == seed_sha
        return {'passed': True, 'scope': 'Reale NumPy-Netzvorwärtsläufe und Gradientenupdates; Test-Sensor 45 °C; keine Aussage über allgemeine Intelligenz.', 'seconds': time.monotonic()-started, 'seed_sha256': seed_sha, 'restart_resume': True, 'active_model_unchanged': True, 'report': report}


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
