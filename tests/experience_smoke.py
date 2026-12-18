"""Echter Nutzeraufgaben-/Datenfreigabeweg; kein Training am ausgelieferten Modell."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PROJECT))
from ugin.common import rpc
from ugin.security import build_manifest


def run():
    report = {'scope':'Echte Prozesse, Unix-IPC und Modellinferenz. Gleiche UID im Entwicklungsmodus; Adminidentität nur für diesen Test. Keine Rootinstallation, kein Modelltraining.', 'tests':[]}
    with tempfile.TemporaryDirectory(prefix='ugin-experience-') as temporary:
        root = Path(temporary)
        conf = root/'config'
        conf.mkdir()
        for name in ('core.json','policy.json'):
            (conf/name).write_bytes((PROJECT/'config'/name).read_bytes())
        build_manifest(conf,[conf/'core.json',conf/'policy.json'])
        children=[]
        try:
            for name in ('suu','usd','brain'):
                child=subprocess.Popen([sys.executable,'-m','ugin',name,'--state',str(root),'--config',str(conf),'--usd-socket',str(root/'usd.sock')],cwd=PROJECT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                children.append(child)
                for _ in range(100):
                    if child.poll() is not None:raise RuntimeError(name+' startet nicht')
                    if (root/(name+'.sock')).exists():break
                    time.sleep(.05)
                else:raise RuntimeError('Startzeit überschritten')
            brain=root/'brain.sock'
            usd=root/'usd.sock'
            before=rpc(brain,'status')['learning']
            def chat(message):
                jid=rpc(brain,'chat.submit',{'message':message})['job']
                for _ in range(400):
                    result=rpc(brain,'chat.job',{'job':jid})
                    if result['status']=='done':return result['answer']
                    time.sleep(.05)
                raise RuntimeError('Chat-Zeitlimit')
            for i in range(30):
                result=chat(f'Übungsaufgabe: {7000+i}+17')
                assert re.search(r'Aufgabe [a-f0-9]{24}',result),result
            assert rpc(brain,'practice.list')['counts']=={'unverified':30}
            params=rpc(usd,'datasets.list')
            assert params==[],params
            report['tests'].append({'name':'30 echte Aufgaben gespeichert; kein stiller Trainingsimport','passed':True})
            result=chat('Lernakte prüfen')
            match=re.match(r'(\d+) bekannte Übungen',result)
            assert match and int(match[1])>0,result
            ledger=json.loads((root/'lernakte.json').read_text())
            attempts=[a for item in ledger['tasks'] for a in item['attempts']]
            assert len(attempts)==int(match[1])
            assert all(a['model_steps']==before['steps'] and a['verifier']=='calculator' for a in attempts)
            report['tests'].append({'name':'Neuronal erzeugte Lösungsversuche extern mit Rechnerreferenz beurteilt','passed':True,'attempts':len(attempts),'solved':sum(a['status']=='solved' for a in attempts),'note':'Bekannte Übungen; keine allgemeine Kompetenzquote.'})
            pending=rpc(brain,'practice.dataset')['request']
            session=rpc(usd,'admin.open')['session']
            selected=next(row for row in rpc(usd,'admin.pending',{'session':session}) if row['id']==pending)
            assert selected['action']=='dataset.approve'
            assert len(selected['params']['examples'])==30
            code=rpc(usd,'admin.challenge',{'session':session,'request':pending})['code']
            rpc(usd,'admin.confirm',{'session':session,'request':pending,'code':code,'digest':selected['digest']})
            refreshed=rpc(brain,'datasets.refresh')
            assert refreshed['datasets']==1
            assert refreshed['examples']>594
            after=rpc(brain,'status')['learning']
            assert before['steps']==after['steps'] and after['state']=='idle'
            report['tests'].append({'name':'Lehrdaten nach separater USD-Einmalcodefreigabe in gemeinsamen Korpus übernommen','passed':True,'corpus_examples':refreshed['examples'],'training_updates':0})
            report['passed']=True
        finally:
            for child in reversed(children):
                if child.poll() is None:child.terminate()
                child.communicate(timeout=15)
    return report


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
