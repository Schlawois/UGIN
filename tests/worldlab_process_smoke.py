"""Neues Labor über echten lokalen IPC; Test-Backend mit 45-°C-Sensor."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from ugin.common import Denied, rpc

BACKEND = '''
import signal,threading,sys
from pathlib import Path
from ugin.app import App
from ugin.common import serve
r=Path(sys.argv[1]); a=App(r); a.learner.sensor=lambda:45
stop=threading.Event()
signal.signal(signal.SIGTERM,lambda *_: (a.worldlab.stop(),stop.set()))
try: serve(r/'brain.sock',a.handle,stop)
finally:a.close()
'''


def run():
    with tempfile.TemporaryDirectory(prefix='ugin-world-ipc-') as temp:
        root = Path(temp)
        socket = root/'brain.sock'
        child = subprocess.Popen([sys.executable, '-c', BACKEND, temp], cwd=PROJECT, env=dict(os.environ, PYTHONPATH=str(PROJECT), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            for _ in range(600):
                if socket.exists():break
                if child.poll() is not None:raise RuntimeError(child.stderr.read().decode())
                time.sleep(.05)
            else:raise RuntimeError('Brainprozess nach 30 Sekunden nicht bereit')
            configured = rpc(socket, 'worldlab.configure', {'size':3,'train_worlds':2,'test_worlds':2,'max_steps':8,'updates':2,'seconds':30,'variants':['policy']})
            assert configured['settings']['size'] == 3
            assert 'observation' in rpc(socket, 'worldlab.new', {'seed':42})
            rpc(socket, 'worldlab.start')
            try:
                rpc(socket, 'learning.start')
                raise AssertionError('Paralleltraining zugelassen')
            except Denied:
                pass
            for _ in range(1000):
                status = rpc(socket, 'worldlab.status')
                if not status['busy']:break
                time.sleep(.1)
            else:raise RuntimeError('Laborzeitlimit')
            assert status['state']=='done' and not status['error'], status
            report=json.loads((root/'worldlab/report.json').read_text())
            assert report['results'][0]['training']['updates']==2
            assert report['active_model_changed'] is False
            rpc(socket,'worldlab.action',{'action':'UGIN'})
            assert rpc(socket,'status')['learning']['steps']==600
            pointer = (root/'worldlab/candidate.json').read_bytes()
            child.terminate()
            child.communicate(timeout=15)
            child = subprocess.Popen([sys.executable, '-c', BACKEND, temp], cwd=PROJECT, env=dict(os.environ, PYTHONPATH=str(PROJECT), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            for _ in range(600):
                if socket.exists():break
                if child.poll() is not None:raise RuntimeError(child.stderr.read().decode())
                time.sleep(.05)
            else:raise RuntimeError('Brain-Neustart nach 30 Sekunden nicht bereit')
            rpc(socket, 'worldlab.new', {'seed':42})
            rpc(socket, 'worldlab.action', {'action':'UGIN'})
            assert (root/'worldlab/candidate.json').read_bytes() == pointer
            assert rpc(socket,'status')['learning']['steps']==600
            return {'passed':True,'scope':'Echter Brainprozess und Unix-IPC im Entwicklungsmodus; Test-Sensor 45 °C. Kein USD-/Root-Abnahmetest.','labor_completed':True,'parallel_training_rejected':True,'preview_neural_action':True,'restart_resume':True,'active_model_unchanged':True}
        finally:
            child.terminate()
            child.communicate(timeout=15)


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
