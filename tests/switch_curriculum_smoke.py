"""Two actual neural training cycles, validation-only curriculum, restart."""
import json
import tempfile
from pathlib import Path
from ugin.app import App
from ugin.switchlab import adapt_switch_settings


def run():
    with tempfile.TemporaryDirectory(prefix='ugin-curriculum-') as temp:
        app=App(temp);app.learner.sensor=lambda:45
        original=app.learner.brain.encode()
        app.worldlab.configure({'auto':True,'cycles':2,'switch_bits':4,'switch_min_bits':3,'switch_max_bits':5,'train_worlds':2,'test_worlds':4,'max_steps':8,'updates':1,'plan_strategy':'frontier','plan_depth':5,'plan_width':4,'plan_nodes':32,'seconds':60})
        starting=app.worldlab.settings
        app.worldlab.start_switch();app.worldlab.thread.join(140)
        assert not app.worldlab.busy and not app.worldlab.error,app.worldlab.error
        history=app.store.get_state('switch_curriculum',[])
        assert len(history)==2,history
        expected=adapt_switch_settings(starting,history).switch_bits
        assert app.worldlab.settings.switch_bits==expected
        assert app.worldlab.candidate.steps==app.learner.brain.steps+2
        assert app.learner.brain.encode()==original
        summary=app.store.get_state('switch_report',{})
        app.close()
        app=App(temp);app.worldlab.resume()
        assert app.worldlab.settings.switch_bits==expected
        assert app.store.get_state('switch_curriculum',[])==history
        assert app.learner.brain.encode()==original
        app.close()
        return {'passed':True,'scope':'Real Transformer gradients, learned bit rules, two cycles. Test sensor 45 C, temporary state; no main model promotion.','history':history,'next_switch_bits':expected,'summary':summary,'restart':True,'main_unchanged':True}

if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
