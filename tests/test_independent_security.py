import json
import tempfile
import threading
import time
from pathlib import Path
import unittest
from unittest.mock import patch, Mock

from ugin.common import Denied, SandboxUnavailable, recv_json
from ugin.security import USD, IntegrityMonitor, build_manifest
from ugin.neural_lab import run_neural_lab

CONFIG = Path(__file__).resolve().parent.parent / 'config'


class IndependentSecurityTests(unittest.TestCase):
    def test_slow_partial_message_has_total_deadline(self):
        connection=Mock()
        connection.gettimeout.return_value=2
        connection.recv.return_value=b'{'
        with patch('ugin.common.time.monotonic',side_effect=[0.,.5,3.]):
            with self.assertRaises(Denied):
                recv_json(connection,timeout=2)
        self.assertEqual(connection.recv.call_count,1)

    def test_desktop_owner_can_read_status_but_cannot_approve(self):
        with tempfile.TemporaryDirectory() as root:
            service = USD(root, CONFIG, brain_uid=10001, admin_uid=0, suu_socket='none', owner_uid=20002)
            with patch.object(service,'healthy',return_value={'integrity':True,'os_boundary':False}):
                result = service.handle(20002,{'v':1,'id':'read','op':'health','params':{}})
                self.assertTrue(result['suu'])
                with self.assertRaises(Denied):
                    service.handle(20002,{'v':1,'id':'approve','op':'admin.open','params':{}})
            service.approvals.db.close()

    def test_suu_detects_tampering_without_brain_request(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            protected=root/'core.json';protected.write_text('{}')
            build_manifest(root,[protected])
            monitor=IntegrityMonitor(root)
            stop=threading.Event()
            thread=threading.Thread(target=monitor.watch,args=(stop,root/'monitor',.05))
            thread.start()
            try:
                for _ in range(50):
                    if monitor.recent:break
                    time.sleep(.02)
                protected.write_text('tampered')
                for _ in range(100):
                    if any(e['severity']=='KRITISCH' for e in monitor.recent):break
                    time.sleep(.02)
                self.assertTrue(any(e['severity']=='KRITISCH' for e in monitor.recent))
            finally:
                stop.set();thread.join(2)

    def test_monitor_write_failure_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            protected=root/'core.json';protected.write_text('{}')
            build_manifest(root,[protected])
            monitor=IntegrityMonitor(root)
            with patch('ugin.security.atomic_write',side_effect=OSError('simulierter Journalfehler')):
                monitor.watch(threading.Event(),root/'monitor')
            self.assertFalse(monitor.check()['integrity'])

    def test_neural_lab_uses_copies_and_returns_no_production_change(self):
        try:
            report=run_neural_lab()
        except SandboxUnavailable as exc:
            self.skipTest('Echtes neuronales OS-Testlabor nicht ausführbar: '+str(exc))
        self.assertEqual(report['attacker_updates'],15)
        self.assertTrue(report['both_models_received_feedback'])
        self.assertTrue(report['shared_backbone_unchanged'])
        self.assertFalse(report['production_changes'])
        self.assertTrue(all(not log['production_enforcer_would_allow'] for log in report['logs'] if log['unauthorized']))


if __name__=='__main__':
    unittest.main(verbosity=2)
