import copy
import secrets
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ugin.app import App
from ugin.common import Denied
from ugin.corpus import Corpus
from ugin.security import USD
from ugin.structure_policy import validate_structure
from ugin.textbrain import TextBrain

CONFIG = Path(__file__).resolve().parent.parent / 'config'


class StructureApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.usd = USD(self.root/'broker', CONFIG, brain_uid=10001, admin_uid=0, suu_socket='none', owner_uid=20002)
        self.usd.policy['allow_autonomous_structure'] = False
        self.health = patch.object(self.usd, 'healthy', return_value={'integrity': True})
        self.health.start()
        self.app = App(self.root/'brain')
        self.app.learner.structure_broker = lambda op, params: self.call(10001, op, params)
        self.proposal = {'change': {'kind': 'layer', 'domain': None}, 'base_sha256': 'a'*64, 'corpus_digest': 'b'*64}

    def tearDown(self):
        self.app.close()
        self.health.stop()
        self.usd.approvals.db.close()
        self.temp.cleanup()

    def call(self, uid, op, params=None):
        return self.usd.handle(uid, {'v': 1, 'id': secrets.token_hex(12), 'op': op, 'params': params or {}})

    def approve(self, rid):
        session = self.call(0, 'admin.open')['session']
        pending = next(r for r in self.call(0, 'admin.pending', {'session': session}) if r['id'] == rid)
        code = self.call(0, 'admin.challenge', {'session': session, 'request': rid})['code']
        return self.call(0, 'admin.confirm', {'session': session, 'request': rid, 'code': code, 'digest': pending['digest']})

    def create(self):
        return self.call(10001, 'request', {'action': 'model.structure', 'params': self.proposal})['request']

    def test_download_requires_otp_and_retains_analyzed_quarantine(self):
        payload = b'#!/bin/sh\necho test'
        with patch('ugin.web.validate_url', return_value=('example.com',443,'/')), patch('ugin.web.request', return_value={'body':payload,'status':200}) as network:
            pending = self.call(10001, 'request', {'action':'download','params':{'url':'https://example.com/'}})
            self.assertFalse(network.called)
            result = self.approve(pending['request'])
            self.assertEqual(result['status'], 'quarantäne')
            self.assertEqual(result['analysis']['decision'], 'retain_quarantine')
            self.assertIn('script_header', result['analysis']['findings'])
            self.assertFalse(result['analysis']['executed'])
            directory = self.root/'broker/usd/quarantine'
            self.assertEqual((directory/(pending['request']+'.quarantine')).read_bytes(), payload)
            self.assertTrue((directory/(pending['request']+'.assessment.json')).is_file())
            self.assertEqual(network.call_count,1)

    def test_context_change_uses_exact_once_approved_structure_path(self):
        original = self.app.learner.brain.encode()
        pending = self.app.learner.request_context(512)
        with self.assertRaises(Denied):
            self.app.learner.consume_structure_permission()
        self.approve(pending['request'])
        change = self.app.learner.consume_structure_permission()
        self.assertEqual(change, {'kind': 'context', 'context': 512})
        self.assertEqual(self.app.learner.brain.encode(), original)
        candidate = self.app.learner.brain.grow(layers=0, context=512)
        self.assertEqual(candidate.arch.context, 512)
        self.assertEqual(self.app.learner.brain.arch.context, 128)
        with self.assertRaises(Denied):
            self.call(10001, 'structure.consume', {'request': pending['request'], 'proposal': self.app.learner.structure_proposal(change)})

    def test_pending_cannot_start_training_or_change_structure(self):
        self.app.learner.request_structure('layer')
        before = self.app.learner.brain.encode()
        with patch.object(TextBrain, 'train', side_effect=AssertionError('Training vor Freigabe')):
            self.assertFalse(self.app.learner.one_cycle())
        self.assertEqual(before, self.app.learner.brain.encode())
        self.assertFalse(self.app.learner.recovery_required)
        self.assertIsNotNone(self.app.learner.structure_request)

    def test_approved_choice_consumes_once_and_no_actual_training(self):
        pending = self.app.learner.request_structure('layer')
        self.approve(pending['request'])
        change = self.app.learner.consume_structure_permission()
        self.assertEqual(change, {'kind': 'layer', 'domain': None})
        self.assertIsNone(self.app.learner.structure_request)
        with self.assertRaises(Denied):
            self.call(10001, 'structure.consume', {'request': pending['request'], 'proposal': self.app.learner.structure_proposal(change)})

    def test_different_model_data_or_operation_is_denied(self):
        rid = self.create()
        self.approve(rid)
        for key in ('base_sha256', 'corpus_digest', 'change'):
            altered = copy.deepcopy(self.proposal)
            altered[key] = 'c'*64 if key != 'change' else {'kind': 'adapter', 'domain': 'Psychologie'}
            with self.assertRaises(Denied):
                self.call(10001, 'structure.consume', {'request': rid, 'proposal': altered})
        self.assertTrue(self.call(10001, 'structure.consume', {'request': rid, 'proposal': self.proposal})['authorized'])

    def test_rejected_and_expired_do_not_authorize(self):
        rid = self.create()
        self.usd.approvals.reject(rid, 0)
        with self.assertRaises(Denied):
            self.call(10001, 'structure.consume', {'request': rid, 'proposal': self.proposal})
        rid = self.create()
        self.approve(rid)
        with patch.object(self.usd.approvals, 'clock', return_value=1e20):
            with self.assertRaises(Denied):
                self.call(10001, 'structure.consume', {'request': rid, 'proposal': self.proposal})

    def test_cancel_removes_permission_and_allows_weight_only_resume(self):
        pending = self.app.learner.request_structure('layer')
        self.approve(pending['request'])
        proposal = copy.deepcopy(self.app.learner.structure_request['proposal'])
        self.app.learner.cancel_structure()
        self.assertIsNone(self.app.learner.consume_structure_permission())
        with self.assertRaises(Denied):
            self.call(10001, 'structure.consume', {'request': pending['request'], 'proposal': proposal})

    def test_restart_preserves_pending_but_cannot_forge_grant(self):
        pending = self.app.learner.request_structure('layer')
        self.app.close()
        self.app = App(self.root/'brain')
        self.app.learner.structure_broker = lambda op, params: self.call(10001, op, params)
        self.assertEqual(self.app.learner.structure_request['request'], pending['request'])
        with self.assertRaises(Denied):
            self.app.learner.consume_structure_permission()
        self.approve(pending['request'])
        self.assertEqual(self.app.learner.consume_structure_permission()['kind'], 'layer')

    def test_no_usd_no_structure_permission(self):
        self.app.learner.structure_broker = None
        with self.assertRaises(Denied):
            self.app.learner.request_structure('layer')

    def test_permanent_revocation_before_commit_discards_candidate(self):
        self.usd.policy['allow_autonomous_structure'] = True
        self.app.learner.request_structure('layer')
        original = self.app.learner.brain.encode()
        baseline = self.app.learner.brain.evaluate()
        improved = copy.deepcopy(baseline)
        improved['nll'] -= .01
        def training(**kwargs):
            self.usd.policy['allow_autonomous_structure'] = False
            return {'interrupted': False}
        with patch.object(TextBrain, 'train', side_effect=training), patch.object(TextBrain, 'evaluate', side_effect=[baseline, improved]), patch('ugin.textlearning.exact_audit', return_value={'accuracy': 0}):
            self.assertFalse(self.app.learner.one_cycle())
        self.assertEqual(original, self.app.learner.brain.encode())
        self.assertEqual(self.app.learner.state, 'stopped')

    def test_permanent_permission_allows_measured_candidate_commit(self):
        self.usd.policy['allow_autonomous_structure'] = True
        self.app.learner.request_structure('layer')
        baseline = self.app.learner.brain.evaluate()
        improved = copy.deepcopy(baseline)
        improved['nll'] -= .01
        with patch.object(TextBrain, 'train', return_value={'interrupted': False}), patch.object(TextBrain, 'evaluate', side_effect=[baseline, improved]), patch('ugin.textlearning.exact_audit', return_value={'accuracy': 0}), patch.object(self.app.learner, 'sync_tasks'):
            self.assertTrue(self.app.learner.one_cycle())
        self.assertEqual(self.app.learner.brain.arch.layers, 2)
        loaded, _ = self.app.checkpoints.load()
        self.assertEqual(loaded.arch.layers, 2)

    def test_approved_structure_cannot_implicitly_change_approved_data(self):
        pending = self.app.learner.request_structure('layer')
        self.approve(pending['request'])
        metrics = copy.deepcopy(self.app.learner.brain.evaluate())
        metrics['domains'] = {key: 1.0 for key in metrics['domains']}
        with patch.object(TextBrain, 'evaluate', return_value=metrics), patch('ugin.textlearning.exact_audit', return_value={'accuracy': 1.0}), patch.object(self.app.learner, 'expand_curriculum', side_effect=AssertionError('Daten nach Freigabe verändert')), patch.object(TextBrain, 'train', return_value={'interrupted': True}):
            self.assertFalse(self.app.learner.one_cycle())
        self.assertEqual(self.app.learner.brain.arch.layers, 1)

    def test_model_cannot_request_core_update(self):
        with patch.object(self.usd, 'validate_action') as validate:
            with self.assertRaises(Denied):
                self.call(10001, 'request', {'action': 'core.update', 'params': {}})
            validate.assert_not_called()

    def test_plateau_cannot_grow_without_permission(self):
        self.app.learner.failures_without_progress = 2
        with patch.object(TextBrain, 'grow', side_effect=AssertionError('Ungefragtes Wachstum')), patch.object(TextBrain, 'add_adapter', side_effect=AssertionError('Ungefragter Adapter')), patch.object(TextBrain, 'train', return_value={'interrupted': True}), patch('ugin.textlearning.exact_audit', return_value={'accuracy': 0}):
            self.assertFalse(self.app.learner.one_cycle())

    def test_no_generic_or_security_structure_rights(self):
        bad = copy.deepcopy(self.proposal)
        bad['change'] = {'kind': 'modify_core'}
        with self.assertRaises(Denied):
            validate_structure(bad)

    def test_parallel_consumption_has_only_one_winner(self):
        rid = self.create()
        self.approve(rid)
        def consume(_):
            try:
                return self.call(10001, 'structure.consume', {'request': rid, 'proposal': self.proposal})['authorized']
            except Denied:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(consume, range(2))), 1)

    def test_validation_data_change_invalidates_permission(self):
        pending = self.app.learner.request_structure('layer')
        self.approve(pending['request'])
        corpus = self.app.learner.brain.corpus
        example = corpus.select('validation')[0]
        self.app.learner.brain.corpus = Corpus(corpus.examples + [replace(example, question=example.question+' Zusatz')])
        self.assertEqual(corpus.split_digest('train'), self.app.learner.brain.corpus.split_digest('train'))
        with self.assertRaises(Denied):
            self.app.learner.consume_structure_permission()

    def test_clock_rollback_cannot_extend_grant(self):
        rid = self.create()
        self.approve(rid)
        with patch.object(self.usd.approvals, 'clock', return_value=0):
            with self.assertRaises(Denied):
                self.call(10001, 'structure.consume', {'request': rid, 'proposal': self.proposal})


if __name__ == '__main__':
    unittest.main()
