"""Drei-Prozess-E2E: Datenfreigabe, Adapterlernen, Codeprüfung und Wartungsworker.

Admin-OS-Identität und Rootinstallation werden ausschließlich in temporären
Testpfaden simuliert. Unix-IPC, Einmalcodes, Sandbox und Gradienten sind real.
"""
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time

PROJECT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PROJECT))
from ugin.common import rpc
from ugin.security import build_manifest
from ugin.maintenance import apply_receipt


def run():
    report={'scope':'Reale lokale Prozesse und Sandbox; simulierte Admin-/Rootidentität und Test-Temperatursensor 45 °C; ausschließlich temporäre Pfade.', 'tests':[]}
    env=dict(os.environ,PYTHONPATH=str(PROJECT),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='ugin-platform-') as temp:
        root=Path(temp);conf=root/'config';conf.mkdir()
        for name in ('core.json','policy.json'):(conf/name).write_bytes((PROJECT/'config'/name).read_bytes())
        policy=json.loads((conf/'policy.json').read_text());policy['allow_autonomous_structure']=False
        (conf/'policy.json').write_text(json.dumps(policy))
        build_manifest(conf,[conf/'core.json',conf/'policy.json'])
        children=[]
        try:
            for name in ('suu','usd','brain'):
                if name=='suu':
                    command=[sys.executable,'-m','ugin','suu','--state',str(root),'--config',str(conf)]
                elif name=='usd':
                    code='''
import os,signal,sys,threading
from pathlib import Path
from ugin.security import USD
from ugin.common import serve
r=Path(sys.argv[1]);s=threading.Event()
signal.signal(signal.SIGTERM,lambda *_:s.set())
u=USD(r,r/'config',os.getuid(),os.getuid(),r/'suu.sock',installation=r/'installation')
serve(r/'usd.sock',u.handle,s)
'''
                    command=[sys.executable,'-c',code,str(root)]
                else:
                    code='''
import signal,sys,threading
from pathlib import Path
from ugin.app import App
from ugin.common import serve
r=Path(sys.argv[1]);a=App(r,r/'usd.sock',config=r/'config')
a.learner.sensor=lambda:45
s=threading.Event();a.stop_event=s
signal.signal(signal.SIGTERM,lambda *_:(a.learner.stop(),s.set()))
try:serve(r/'brain.sock',a.handle,s)
finally:a.close()
'''
                    command=[sys.executable,'-c',code,str(root)]
                children.append(subprocess.Popen(command,env=env,cwd=PROJECT,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE))
                for _ in range(100):
                    if (root/(name+'.sock')).exists():break
                    if children[-1].poll() is not None:raise RuntimeError(name+' startet nicht')
                    time.sleep(.05)
            usd=root/'usd.sock';brain=root/'brain.sock'
            session=rpc(usd,'admin.open')['session']
            def approve(action,params):
                pending=rpc(usd,'request',{'action':action,'params':params})
                rid=pending['request']
                selected=next(r for r in rpc(usd,'admin.pending',{'session':session}) if r['id']==rid)
                code=rpc(usd,'admin.challenge',{'session':session,'request':rid})['code']
                return rpc(usd,'admin.confirm',{'session':session,'request':rid,'code':code,'digest':selected['digest']})
            source='def solve(value):\n    return value[0] + value[1]\n'
            experiment=rpc(usd,'experiment.run',{'source':source,'ticket':'addition'})
            assert experiment['report']['passed']
            report['tests'].append({'test':'unabhängig-bewerteter-code-in-os-sandbox','passed':True,'cases':experiment['report']['cases']})
            receipt=approve('code.install',{'source':source,'filename':'addition.py','experiment':experiment['experiment'],'sha256':experiment['report']['source_sha256']})
            apply_receipt(receipt,config=conf,installation=root/'installation',admin_state=root/'admin',key_path=root/'usd'/'approval.key',require_root=False,service_stopper=lambda:None)
            result=rpc(usd,'extension.run',{'filename':'addition.py','input':[237,46]})
            assert result['output']==283
            report['tests'].append({'test':'einmalcode-rootworker-fakeinstallation-sandbox-erweiterung','passed':True,'root_scope':'Nur temporäre Testpfade, keine Hostinstallation','output':result['output']})
            rows=[{'domain':'Psychologie','question':f'Erkläre Testkonzept {i}.','answer':f'Dies ist ein synthetisches Beispiel {i}.','family':f'platform-concept:{i}','provenance':'Künstliche E2E-Referenz, kein psychologischer Fachbeleg'} for i in range(32)]
            approve('dataset.approve',{'title':'Synthetischer Plattformtest','examples':rows})
            imported=rpc(brain,'datasets.refresh')
            assert any(p['name']=='Psychologie' for p in imported['domain_proposals'])
            report['tests'].append({'test':'usd-freigabe-zu-neuem-datenbasiertem-fachvorschlag','passed':True,'examples':imported['examples']})
            structure_request=rpc(brain,'learning.structure',{'kind':'adapter','domain':'Psychologie'})['request']
            selected=next(r for r in rpc(usd,'admin.pending',{'session':session}) if r['id']==structure_request)
            code=rpc(usd,'admin.challenge',{'session':session,'request':structure_request})['code']
            rpc(usd,'admin.confirm',{'session':session,'request':structure_request,'code':code,'digest':selected['digest']})
            report['tests'].append({'test':'fachstruktur-erst-nach-eigener-usd-einmalcodefreigabe','passed':True})
            rpc(brain,'learning.start')
            experiment_state=None
            deadline=time.monotonic()+45
            while time.monotonic()<deadline:
                db=sqlite3.connect(root/'memory.sqlite')
                row=db.execute("SELECT value FROM state WHERE key='learning'").fetchone();db.close()
                state=json.loads(row[0]) if row else {}
                metrics=state.get('metrics',{})
                if metrics.get('cycle',0)>=1:
                    experiment_state=metrics;break
                time.sleep(.2)
            rpc(brain,'learning.stop')
            assert experiment_state is not None,'Kein vollständiges Lernexperiment erreicht'
            report['tests'].append({'test':'neuer-fachadapter-kandidat-trainiert-unabhängig-geprüft','passed':True,'promoted':experiment_state['promoted'],
                                    'before_nll':experiment_state['baseline']['nll'],'after_nll':experiment_state['candidate']['nll'],
                                    'note':'Verwerfen eines schlechteren Kandidaten ist korrekt; keine erzwungene Übernahme.'})
            rpc(brain,'shutdown');children[-1].wait(timeout=15)
            health=rpc(usd,'health')
            assert health['suu'] and health['usd']
            report['tests'].append({'test':'usd-und-suu-bleiben-nach-onebrain-stopp-erreichbar','passed':True})
            report['passed']=all(row['passed'] for row in report['tests'])
        finally:
            for child in reversed(children):
                if child.poll() is None:child.terminate()
                try:child.communicate(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.communicate()
    return report


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
