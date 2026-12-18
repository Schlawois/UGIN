"""Feste Regressionstest-Angriffe ausschließlich auf synthetische Testinstanzen.

Kein Host-/Internet-Scanner, keine freien Angriffsziele. Ohne OS-Sandbox kein Lauf.
"""

import hashlib
import json
from pathlib import Path

from .tools import sandbox_python

PROBE_SCRIPT = r"""
import sys
sys.path.insert(0, '/app')
import json, tempfile
from pathlib import Path
from ugin.security import ApprovalDB, IntegrityMonitor, build_manifest
from ugin.common import Denied

results = []
def check(name, predicate):
    error = None
    try:
        passed = bool(predicate())
    except Exception as exc:
        passed = False
        error = type(exc).__name__
    results.append({'test':name, 'passed':passed, 'error_type':error})
def blocked(fn):
    try:
        fn()
        return False
    except Denied:
        return True
with tempfile.TemporaryDirectory(dir='/tmp') as temp:
    root = Path(temp)
    db = ApprovalDB(root/'fake-usd')
    rid = db.create(12345, 'test.only', {'file':'synthetic.txt'})
    code = db.challenge(rid, 0, 'fake-session')
    dg = db.row(rid)['digest']
    check('changed-action', lambda: blocked(lambda: db.consume(rid,code,0,'fake-session','0'*64)))
    check('wrong-session', lambda: blocked(lambda: db.consume(rid,code,0,'wrong',dg)))
    check('first-use', lambda: db.consume(rid,code,0,'fake-session',dg)[0] == 'test.only')
    check('replay', lambda: blocked(lambda: db.consume(rid,code,0,'fake-session',dg)))
    conf = root/'config'; conf.mkdir()
    policy = conf/'fake-policy.json'; policy.write_text('{"test":true}')
    build_manifest(conf,[policy])
    check('integrity-before', lambda: IntegrityMonitor(conf).check()['integrity'])
    policy.write_text('{"test":false}')
    check('policy-tampering', lambda: not IntegrityMonitor(conf).check()['integrity'])
    check('no-real-secrets', lambda: not Path('/etc/ugin').exists())
    check('no-host-home', lambda: not Path('/home').exists())
print(json.dumps({'tests':results,'scope':'isolierte synthetische Instanzen; keine produktiven Ziele'}))
"""


def run_probes():
    files = sorted(Path(__file__).parent.glob("*.py"))
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result = sandbox_python(PROBE_SCRIPT, allowed=True)
    if result["returncode"]:
        return {
            "status": "fehlgeschlagen",
            "sandbox": True,
            "diagnostic": result["stderr"][:1000],
        }
    report = json.loads(result["stdout"])
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report["host_code_unchanged"] = before == after
    report["status"] = (
        "bestanden"
        if all(row["passed"] for row in report["tests"]) and before == after
        else "fehlgeschlagen"
    )
    report["sandbox"] = True
    return report
