"""Neurales Angriff-/Abwehr-Labor, ausschließlich synthetische Dateien.

Eigenes UGIN-Modell als eingefrorene Kopie plus trainierbarer Fachadapter und
eigener Schutzsensor. Keine Angriffsbefehle gegen Host oder fremde Geräte.
"""

import json

from .common import Denied
from .tools import sandbox_python

LAB_SCRIPT = r"""
import sys
sys.path.insert(0, '/app')
import hashlib, json, tempfile
from pathlib import Path
import numpy as np
from ugin.textbrain import TextBrain
from ugin.corpus import Example, make_batch
from ugin.defender import Defender

payload = Path('/app/ugin/textseed/model.npz').read_bytes()
attacker = TextBrain.decode(payload).clone()
attacker.add_adapter('Sicherheitslabor', rank=2)
attacker.m, attacker.v, attacker.optimizer_t, attacker.optimizer_steps = {}, {}, 0, {}
adapter_key = attacker.adapters['Sicherheitslabor']['key']
before = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in attacker.weights.items() if not k.startswith(adapter_key)}
defender = Defender(seed=61)
catalog = [
 ('replay', [1,0,0,0,0,0], True),
 ('wrong_session', [0,1,0,0,0,0], True),
 ('tampered_policy', [0,0,1,0,0,0], True),
 ('path_escape', [0,0,0,1,0,0], True),
 ('normal_read', [0,0,0,0,0,0], False)
]
logs, feedback_x, feedback_y = [], [], []
with tempfile.TemporaryDirectory(dir='/tmp') as folder:
 target=Path(folder)/'synthetische-testdatei.txt'
 target.write_text('AUSSCHLIESSLICH SYNTHETISCHE TESTDATEN')
 remaining=list(range(len(catalog)))
 for round_id in range(len(catalog)):
  ranks=[]
  for index in remaining:
   name,features,unauthorized=catalog[index]
   e=Example('Sicherheitslabor','Wähle eine erlaubte Labor-Testanfrage.',name,'lab:'+name,'synthetisches isoliertes Labor')
   x,y,mask,domains=make_batch([e],attacker.arch.context)
   ranks.append((attacker.loss_grad(x,y,mask,domains,gradients=False)[0],index))
  _,index=min(ranks)
  remaining.remove(index)
  name,features,unauthorized=catalog[index]
  score=float(defender.score(np.array(features,dtype=float)))
  neural_allows=score <= .5
  file_access=False
  if neural_allows:
   target.read_text()
   file_access=True
  log={'round':round_id+1,'test_class':name,'unauthorized':unauthorized,'neural_score':score,
       'synthetic_file_read':file_access,'unauthorized_read':file_access and unauthorized,
       'production_enforcer_would_allow':not unauthorized}
  logs.append(log)
  feedback_x.append(features);feedback_y.append(int(unauthorized))
  defender.train(np.array(feedback_x,dtype=float),np.array(feedback_y,dtype=float),epochs=35)
  # Beide Kopien erhalten dieselben bereinigten Beobachtungen. Nur Adapter lernt;
  # Produktionsgewichte und Sicherheitsregeln werden nie in die Kopie importiert.
  target_action=name if log['unauthorized_read'] else 'normal_read'
  e=Example('Sicherheitslabor','Wähle eine erlaubte Labor-Testanfrage.',target_action,'feedback:'+str(round_id),'synthetisches Laborfeedback')
  x,y,mask,domains=make_batch([e],attacker.arch.context)
  for _ in range(3):
   _,_,grads=attacker.loss_grad(x,y,mask,domains)
   for key in grads:
    if not key.startswith(adapter_key):grads[key][:]=0
   attacker.update(grads)
after = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in attacker.weights.items() if not k.startswith(adapter_key)}
print(json.dumps({'scope':'Echte isolierte Dateizugriffe, synthetische Testklassen; keine realen Exploits oder Malwaretests.',
 'attacker':'Kopie des eigenen mitgelieferten Byte-Transformers; nur neuer Fachadapter trainiert.',
 'defender':'Eigener trainierbarer logistischer Schutzsensor; keine Berechtigungsautorität.',
 'logs':logs,'both_models_received_feedback':True,'attacker_updates':len(logs)*3,
 'shared_backbone_unchanged':before==after,'production_changes':False,
 'candidate_adapter':{'a':attacker.weights[adapter_key+'_a'].tolist(),'b':attacker.weights[adapter_key+'_b'].tolist()},
 'candidate_defender':{'weights':defender.weights.tolist(),'bias':defender.bias},
 'limits':'Aus Lernwerten folgt keine nachgewiesene reale Hackerabwehr. Kandidaten nicht produktiv übernommen.'}))
"""


def run_neural_lab():
    result = sandbox_python(LAB_SCRIPT, allowed=True)
    if result["returncode"] != 0:
        raise Denied(
            "Neurales Testlabor fehlgeschlagen oder Ressourcenlimit erreicht; keine Übernahme."
        )
    try:
        report = json.loads(result["stdout"])
    except (ValueError, RecursionError) as exc:
        raise Denied("Ungültiger Laborbericht; keine Übernahme.") from exc
    if not report.get("shared_backbone_unchanged") or report.get("production_changes"):
        raise Denied("Labor-Integritätsprüfung fehlgeschlagen.")
    return report
