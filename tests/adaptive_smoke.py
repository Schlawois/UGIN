"""Reale Lernkopie mit strukturierten Zuständen, Erfahrungsmustern und Teilfolgen.

Simulierter 45-°C-Sensor nur im Test; kein Training der Liefergewichte.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

PROJECT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PROJECT))
from ugin.app import App
from ugin.worldlab import evaluate_worlds
from ugin.planning import SearchLimits
from ugin.worlds import suite


def run():
    seed=PROJECT/'ugin/textseed/model.npz'
    sha=hashlib.sha256(seed.read_bytes()).hexdigest()
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='ugin-adaptive-') as temp:
        app=App(temp);app.learner.sensor=lambda:45
        original=app.learner.brain.encode()
        app.worldlab.configure({'variants':['adaptive'],'train_worlds':16,'test_worlds':2,'max_steps':8,'updates':2,'plan_depth':3,'plan_width':2,'plan_nodes':6,'seconds':60,'preview_mode':'adaptive'})
        app.worldlab.start();app.worldlab.thread.join(145)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        report=json.loads((Path(temp)/'worldlab/report.json').read_text())
        assert report['results'][0]['complete'],report
        assert report['results'][0]['training']['updates']==2
        assert report['results'][0]['validation']['retrieval_hits']>0,report
        assert report['sealed_audit']['complete']
        assert app.worldlab.dynamics.summary()['patterns']>0
        dynamics=app.worldlab.dynamics.serialize();skills=app.worldlab.skills.serialize()
        assert app.learner.brain.encode()==original
        validation = suite(3, 'validation', 2, report['run_seed'] + 1, 8)
        frozen = app.worldlab.candidate
        with_memory = evaluate_worlds(frozen, validation, 'adaptive', 8, planning=SearchLimits(3,2,6), dynamics=app.worldlab.dynamics, skills=app.worldlab.skills)
        without_memory = evaluate_worlds(frozen, validation, 'adaptive', 8, planning=SearchLimits(3,2,6))
        assert without_memory['retrieval_hits'] == 0
        ablation = {'same_weights':True,'same_worlds':True,'with_memory_and_skills':with_memory,'without_memory_and_skills':without_memory}
        app.close()
        reopened=App(temp);reopened.worldlab.resume()
        assert reopened.worldlab.dynamics.serialize()==dynamics
        assert reopened.worldlab.skills.serialize()==skills
        assert reopened.learner.brain.encode()==original
        reopened.worldlab.configure({'use_memory':False,'use_skills':False,'skill_capacity':16})
        assert not reopened.worldlab.settings.use_memory
        reopened.close()
        assert hashlib.sha256(seed.read_bytes()).hexdigest()==sha
        return {'passed':True,'seconds':time.monotonic()-start,'scope':'Echter Transformer, gelernte lokale Erfahrungsregeln, strukturierte Dekodierung und Makros; handgewählte Merkmale/Heuristiken, kein allgemeiner Intelligenznachweis. Test-Sensor 45 °C.','report':report,'ablation':ablation,'bundle_restart_verified':True,'owner_disable_verified':True,'active_and_seed_unchanged':True}


if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
