"""Echter Drei-Prozess-Test der Dauerfreigabe, ohne Modelltraining."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from ugin.common import rpc
from ugin.security import build_manifest


def run():
    with tempfile.TemporaryDirectory(prefix='ugin-permanent-') as temporary:
        root = Path(temporary)
        conf = root/'config'
        conf.mkdir()
        for name in ('core.json', 'policy.json'):
            (conf/name).write_bytes((PROJECT/'config'/name).read_bytes())
        build_manifest(conf, [conf/'core.json', conf/'policy.json'])
        children = []
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        def start(name):
            child = subprocess.Popen([sys.executable, '-m', 'ugin', name, '--state', str(root), '--config', str(conf), '--usd-socket', str(root/'usd.sock')], cwd=PROJECT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            children.append(child)
            for _ in range(100):
                if child.poll() is not None:
                    raise RuntimeError(name+' startet nicht')
                if (root/(name+'.sock')).exists():
                    return child
                time.sleep(.05)
            raise RuntimeError('Start-Zeitlimit')
        try:
            start('suu')
            usd = start('usd')
            start('brain')
            before = rpc(root/'brain.sock', 'status')['learning']
            job = rpc(root/'brain.sock', 'chat.submit', {'message': 'Architektur: Schicht'})['job']
            for _ in range(100):
                result = rpc(root/'brain.sock', 'chat.job', {'job': job})
                if result['status'] == 'done':
                    break
                time.sleep(.05)
            else:
                raise RuntimeError('Chat-Zeitlimit')
            assert 'Dauerhafte Besitzerfreigabe' in result['answer']
            pending = rpc(root/'brain.sock', 'status')['learning']['structure_pending']
            assert pending['request'].startswith('permanent:')
            health = rpc(root/'usd.sock', 'health')
            assert health['autonomous_structure'] and health['pending_approvals'] == 0
            usd.terminate()
            usd.communicate(timeout=10)
            start('usd')
            assert rpc(root/'usd.sock', 'structure.consume', pending)['persistent']
            after = rpc(root/'brain.sock', 'status')['learning']
            assert after['steps'] == before['steps'] and after['architecture'] == before['architecture'] and after['state'] == 'idle'
            return {'passed': True, 'persistent_after_restart': True, 'no_otp_per_candidate': True, 'model_training': False, 'model_unchanged': True, 'scope': 'Echte Unix-IPC mit drei Prozessen; Entwicklungsmodus gleicher UID, keine Root-/Zielhardwareabnahme.'}
        finally:
            for child in reversed(children):
                if child.poll() is None:
                    child.terminate()
                child.communicate(timeout=15)


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
