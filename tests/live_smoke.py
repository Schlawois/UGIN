"""Optionaler echter HTTPS-/Drei-Prozess-Test. Keine Uploads, keine Kontakte.

Aufruf aus Projektroot: python3 tests/live_smoke.py > live-smoke.json
"""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ugin.common import rpc
from ugin.security import build_manifest


def run():
    report = {'mode': 'Entwicklung: drei Prozesse, gleiche UID; keine OS-Rechtetrennung', 'tests': []}
    with tempfile.TemporaryDirectory(prefix='ugin-e2e-') as temp:
        root = Path(temp)
        conf = root / 'config'
        conf.mkdir()
        for name in ('core.json', 'policy.json'):
            (conf / name).write_bytes((Path('config') / name).read_bytes())
        build_manifest(conf, [conf / 'core.json', conf / 'policy.json'])
        children = []
        try:
            for name in ('suu', 'usd', 'brain'):
                command = [sys.executable, '-m', 'ugin', name, '--state', str(root), '--config', str(conf), '--usd-socket', str(root / 'usd.sock')]
                children.append(subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
                for _ in range(80):
                    if (root / (name + '.sock')).exists():
                        break
                    if children[-1].poll() is not None:
                        raise RuntimeError('Dienststart fehlgeschlagen: ' + name)
                    time.sleep(.05)
                else:
                    raise RuntimeError('Dienststart überschreitet Zeitlimit: ' + name)
            report['health'] = rpc(root / 'usd.sock', 'health')

            def chat(message):
                from ugin.research_capabilities import is_research_message
                params = {'message': message}
                if is_research_message(message):
                    params['research_ticket'] = rpc(root / 'usd.sock', 'research.intent', {'text': message})['ticket']
                job = rpc(root / 'brain.sock', 'chat.submit', params)['job']
                for _ in range(120):
                    answer = rpc(root / 'brain.sock', 'chat.job', {'job': job})
                    if answer['status'] == 'done':
                        return answer['answer']
                    time.sleep(.2)
                raise RuntimeError('Chat-Zeitlimit')

            math = chat('15 × 27 erklären')
            report['tests'].append({'test': 'chat-routing-mathe', 'passed': '405' in math, 'answer': math})
            source = chat('Quelle: https://www.bundeskanzler.de/bk-de | Bundeskanzler')
            report['tests'].append({'test': 'chat-usd-suu-live-reader-memory', 'passed': 'https://www.bundeskanzler.de/' in source, 'answer_excerpt': source[:400]})
            db = sqlite3.connect(root / 'memory.sqlite')
            count = db.execute('SELECT count(*) FROM knowledge').fetchone()[0]
            db.close()
            report['knowledge_entries'] = count
            report['tests'].append({'test': 'persistente-quellenprovenienz', 'passed': count > 0})
            rpc(root / 'brain.sock', 'shutdown')
            children[-1].wait(timeout=10)
            report['tests'].append({'test': 'owner-shutdown', 'passed': children[-1].returncode == 0})
        finally:
            for child in reversed(children):
                if child.poll() is None:
                    child.terminate()
                child.communicate(timeout=10)
    return report


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
