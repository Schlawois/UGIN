"""Reale NN-Planung und Übernahmeprüfung; Test-Sensor ausschließlich hier 45 °C."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

PROJECT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PROJECT))
from ugin.app import App


def run():
    seed=PROJECT/'ugin/textseed/model.npz'
    sha=hashlib.sha256(seed.read_bytes()).hexdigest()
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='ugin-planning-') as temp:
        app=App(temp)
        app.learner.sensor=lambda:45
        original=app.learner.brain.encode()
        app.worldlab.configure({'variants':['planner'],'plan_depth':2,'plan_width':1,'plan_nodes':2,'train_worlds':2,'test_worlds':2,'max_steps':8,'updates':2,'seconds':30})
        app.worldlab.start();app.worldlab.thread.join(80)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        report=json.loads((Path(temp)/'worldlab/report.json').read_text())
        assert report['results'][0]['complete'],report
        assert report['results'][0]['training']['updates']==2
        memory=app.worldlab.memory.summary()
        assert memory['episodes'].get('train',0)>0,memory
        replay=app.worldlab.memory.replay_examples()
        assert replay and all(e.split=='train' for e in replay)
        assert app.learner.brain.encode()==original
        app.worldlab.start_transfer();app.worldlab.thread.join(210)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        outcome=json.loads((Path(temp)/'worldlab/transfer-report.json').read_text())
        if outcome['promoted']:
            assert outcome['retention_passed'] and outcome['world_gain_passed']
        else:
            assert app.learner.brain.encode()==original
        assert not outcome['sealed_used'] and not outcome['training_data_imported']
        app.close()
        reopened=App(temp)
        assert reopened.worldlab.memory.summary()==memory
        if not outcome['promoted']:assert reopened.learner.brain.encode()==original
        reopened.close()
        assert hashlib.sha256(seed.read_bytes()).hexdigest()==sha
        return {'passed':True,'scope':'Reale NN-Vorwärtsläufe, Gradientenupdates, geprüfte Erfahrungen und Gewichtstransferprüfung; Test-Sensor 45 °C.','seconds':time.monotonic()-started,'world_report':report,'memory':memory,'replay_examples':len(replay),'transfer_report':outcome,'seed_unchanged':True}


if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
