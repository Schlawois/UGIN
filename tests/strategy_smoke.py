"""Real candidate training and automatic comparisons; no forced strategy win."""
import hashlib
import json
import tempfile
from pathlib import Path

from ugin.app import App
from ugin.strategy import effective_settings, status


def run():
    seed_path=Path(__file__).resolve().parent.parent/'ugin/textseed/model.npz'
    seed_sha=hashlib.sha256(seed_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='ugin-strategy-') as temp:
        app=App(temp);app.learner.sensor=lambda:45
        original=app.learner.brain.encode()
        app.chat.answer('Dynamik an')
        assert app.worldlab.settings.auto_strategy and app.worldlab.settings.auto
        app.worldlab.configure({'auto':False,'auto_strategy':True,'strategy_seconds':30,'strategy_confirmations':2,'cycles':2,'train_worlds':2,'test_worlds':4,'max_steps':8,'updates':1,'plan_depth':5,'plan_width':4,'plan_nodes':32,'seconds':60})
        app.worldlab.start_switch();app.worldlab.thread.join(190)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        switch=json.loads((Path(temp)/'worldlab/switch-report.json').read_text())
        assert switch['complete'] and switch['strategy_comparison']['complete'],switch
        history=app.store.get_state('strategy_history',[])
        assert len(history)==2,history
        assert app.worldlab.candidate.steps==app.learner.brain.steps+2
        assert app.learner.brain.encode()==original
        settings=app.worldlab.settings
        selected=status(app.store)['switch']['selected']
        assert effective_settings(app.store,'switch',settings,app.worldlab.source_signature()).plan_strategy==selected
        app.close()
        app=App(temp);app.worldlab.resume();app.learner.sensor=lambda:45
        assert status(app.store)['switch']['selected']==selected
        assert effective_settings(app.store,'switch',app.worldlab.settings,app.worldlab.source_signature()).plan_strategy==selected
        assert app.learner.brain.encode()==original
        app.worldlab.configure({'cycles':1,'variants':['adaptive'],'train_worlds':4,'test_worlds':2,'max_steps':4,'plan_depth':2,'plan_width':2,'plan_nodes':4})
        app.worldlab.start();app.worldlab.thread.join(130)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        maze=json.loads((Path(temp)/'worldlab/report.json').read_text())
        assert maze['strategy_comparison'] is not None
        assert app.learner.brain.encode()==original
        app.chat.answer('Dynamik aus')
        assert not app.worldlab.settings.auto_strategy and not app.worldlab.settings.auto
        assert effective_settings(app.store,'maze',app.worldlab.settings,app.worldlab.source_signature()).plan_strategy==app.worldlab.settings.plan_strategy
        app.close()
    assert hashlib.sha256(seed_path.read_bytes()).hexdigest()==seed_sha
    return {'passed':True,'scope':'Real neural candidate updates and real strategy comparisons; unchanged main/seed weights. Test sensor 45 C. No forced positive result, no general intelligence claim.','switch_comparisons':history,'switch_report':switch,'maze_comparison':maze['strategy_comparison'],'persisted_selected':selected,'restart':True,'disable_honored':True,'main_and_seed_unchanged':True}

if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
