"""Real NN-prior ablation: same weights, rules, worlds, and prediction budget."""
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

from ugin.switches import step, suite
from ugin.switchlab import SwitchDynamics, evaluate
from ugin.textbrain import TextBrain
from ugin.worldlab import Settings


def run():
    seed_path=Path(__file__).resolve().parent.parent/'ugin/textseed/model.npz'
    original=hashlib.sha256(seed_path.read_bytes()).hexdigest()
    model=TextBrain.decode(seed_path.read_bytes())
    memory=SwitchDynamics()
    train=suite(4,'train',4,46091)
    for w in train:
        for state in (0,15):
            for action in '0123':memory.learn(w,state,action,step(w,state,action))
    settings=Settings(plan_depth=5,plan_width=4,plan_nodes=32,max_steps=8)
    groups={'validation4':suite(4,'validation',8,7021),'validation5':suite(5,'validation',8,7022),'sealed5':suite(5,'sealed',8,7023)}
    started=time.monotonic()
    def stop():return time.monotonic()-started>90
    report={}
    for name,worlds in groups.items():
        report[name]={}
        for strategy in ('beam','frontier'):
            metrics=evaluate(model,memory,worlds,replace(settings,plan_strategy=strategy),stop)
            assert metrics['complete'],(name,strategy)
            report[name][strategy]=metrics
    assert hashlib.sha256(seed_path.read_bytes()).hexdigest()==original
    return {'passed':True,'same_weights':True,'same_rules':True,'same_worlds':True,'same_prediction_budget':True,'settings':settings.__dict__,'seed_sha256':original,'seconds':time.monotonic()-started,'scope':'Own trained Transformer supplies action order; bit transition table learned only from train-world probes. Programmer-defined features, search and heuristic; no new neural gradient updates in this ablation.','results':report}

if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
