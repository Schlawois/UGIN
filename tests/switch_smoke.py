"""Real shared neural candidate, learned binary rules, restart; no host actions."""
import hashlib
import json
import tempfile
from pathlib import Path
from ugin.app import App
from ugin.retrieval import MemoryRouter


def run():
    with tempfile.TemporaryDirectory(prefix='ugin-switch-') as temp:
        app=App(temp)
        app.learner.sensor=lambda:45
        initial=app.learner.brain.encode()
        app.worldlab.configure({'variants':['adaptive'],'train_worlds':4,'test_worlds':2,'max_steps':4,'updates':1,'plan_depth':2,'plan_width':2,'plan_nodes':4,'seconds':60})
        app.worldlab.start()
        app.worldlab.thread.join(90)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        maze_families={e.family for e in app.worldlab.candidate.corpus.select('train')}
        maze_dynamics=app.worldlab.dynamics.serialize()
        app.worldlab.configure({'train_worlds':4,'test_worlds':2,'max_steps':8,'updates':2,'plan_depth':3,'plan_width':3,'plan_nodes':12,'seconds':60})
        app.worldlab.start_switch()
        app.worldlab.thread.join(90)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        report=json.loads((Path(temp)/'worldlab/switch-report.json').read_text())
        assert report['complete'],report
        assert report['training']['updates']==2
        assert report['sealed']['complete']
        assert app.learner.brain.encode()==initial
        candidate=app.worldlab.candidate
        sha=hashlib.sha256(candidate.encode()).hexdigest()
        rules=app.worldlab.switchlab.model.serialize()
        assert len(rules['rules'])==4
        rows=MemoryRouter().retrieve(candidate,'Schalter Zustand',3)
        assert all(r['split']=='train' for r in rows)
        assert maze_families <= {e.family for e in candidate.corpus.select('train')}
        assert app.worldlab.dynamics.serialize()==maze_dynamics
        assert candidate.corpus.select('train',{'Mathematik'})
        assert any(e.family.startswith('switch-v1:') for e in candidate.corpus.select('train'))
        app.close()
        app=App(temp)
        app.worldlab.resume()
        assert hashlib.sha256(app.worldlab.candidate.encode()).hexdigest()==sha
        assert app.worldlab.switchlab.model.serialize()==rules
        assert app.worldlab.dynamics.serialize()==maze_dynamics
        assert app.learner.brain.encode()==initial
        app.close()
        return {'passed':True,'scope':'Real NumPy gradients; test temperature sensor 45 C; reference probes only in training; hand-defined bit features and planning heuristic. No general intelligence claim.','report':report,'retrieval_examples':rows,'shared_corpus':True,'preceding_maze_training_and_memory_preserved':True,'restart':True,'main_unchanged':True}

if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
