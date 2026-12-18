import copy
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ugin.common import Denied
from ugin.domains import domain_candidate
from ugin.security import USD
from ugin.textbrain import Architecture, TextBrain
from ugin.textlearning import text_promotion_allowed

CONFIG = Path(__file__).resolve().parent.parent / 'config'


class PersistentStructureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.usd = USD(self.temp.name, CONFIG, brain_uid=10001, admin_uid=0, suu_socket='none', owner_uid=20002)
        self.usd.policy['allow_autonomous_structure'] = True
        self.health = patch.object(self.usd, 'healthy', return_value={'integrity': True, 'os_boundary': False})
        self.health.start()
        self.proposal = {'change': {'kind': 'layer', 'domain': None}, 'base_sha256': 'a'*64, 'corpus_digest': 'b'*64}

    def tearDown(self):
        self.health.stop()
        self.usd.approvals.db.close()
        self.temp.cleanup()

    def call(self, op, params=None, uid=10001):
        return self.usd.handle(uid, {'v': 1, 'id': secrets.token_hex(12), 'op': op, 'params': params or {}})

    def request(self):
        result = self.call('request', {'action': 'model.structure', 'params': self.proposal})
        self.assertTrue(result['persistent'])
        return {'request': result['request'], 'proposal': self.proposal}

    def test_permission_is_reusable_without_expiry_or_otp(self):
        pending = self.request()
        with patch.object(self.usd.approvals, 'clock', return_value=1e20):
            for _ in range(2):
                self.assertTrue(self.call('structure.consume', pending)['authorized'])
        self.assertEqual(self.usd.approvals.list_pending(), [])

    def test_revocation_denies_previously_authorized_candidate(self):
        pending = self.request()
        self.usd.policy['allow_autonomous_structure'] = False
        with self.assertRaises(Denied):
            self.call('structure.consume', pending)

    def test_status_exposes_persistent_scope(self):
        self.assertTrue(self.call('health')['autonomous_structure'])
        self.usd.policy['allow_autonomous_structure'] = False
        self.assertFalse(self.call('health')['autonomous_structure'])

    def test_permission_survives_usd_restart(self):
        pending = self.request()
        self.health.stop()
        self.usd.approvals.db.close()
        self.usd = USD(self.temp.name, CONFIG, brain_uid=10001, admin_uid=0, suu_socket='none', owner_uid=20002)
        self.health = patch.object(self.usd, 'healthy', return_value={'integrity': True, 'os_boundary': False})
        self.health.start()
        self.assertTrue(self.call('structure.consume', pending)['persistent'])

    def test_scope_excludes_core_and_unknown_operations(self):
        for change in ({'kind': 'modify_core'}, {'kind': 'security_disable'}):
            proposal = copy.deepcopy(self.proposal)
            proposal['change'] = change
            with self.assertRaises(Denied):
                self.call('request', {'action': 'model.structure', 'params': proposal})
        with self.assertRaises(Denied):
            self.call('request', {'action': 'core.update', 'params': {}})

    def test_changed_proposal_cannot_reuse_fingerprint(self):
        pending = self.request()
        pending['proposal'] = copy.deepcopy(self.proposal)
        pending['proposal']['base_sha256'] = 'c'*64
        with self.assertRaises(Denied):
            self.call('structure.consume', pending)

    def test_owner_channel_cannot_impersonate_brain(self):
        with self.assertRaises(Denied):
            self.call('structure.consume', self.request(), uid=20002)


class RemovalTests(unittest.TestCase):
    def test_adapter_removal_cleans_weights_optimizer_and_routes(self):
        model = TextBrain(Architecture(16, 2, 1, 32))
        model.add_adapter('Test')
        key = model.adapters['Test']['key']
        model.domain_routes['Alias'] = 'Test'
        model.disabled_domains.add('Test')
        for suffix in ('_a', '_b'):
            model.m[key+suffix] = np.zeros_like(model.weights[key+suffix])
            model.v[key+suffix] = np.zeros_like(model.weights[key+suffix])
            model.optimizer_steps[key+suffix] = 1
        candidate = domain_candidate(model, 'remove', ['Test'])
        self.assertIn('Test', model.adapters)
        self.assertNotIn('Test', candidate.adapters)
        self.assertEqual(candidate.domain_routes, {})
        self.assertEqual(candidate.disabled_domains, set())
        self.assertFalse(any(k.startswith(key) for table in (candidate.weights, candidate.m, candidate.v, candidate.optimizer_steps) for k in table))
        self.assertEqual(TextBrain.decode(candidate.encode()).adapters, {})

    def test_layer_removal_is_candidate_only_and_keeps_minimum(self):
        model = TextBrain(Architecture(16, 2, 1, 32))
        with self.assertRaises(Denied):
            model.prune()
        grown = model.grow(layers=1)
        candidate = grown.prune()
        self.assertEqual(grown.arch.layers, 2)
        self.assertEqual(candidate.arch.layers, 1)
        self.assertFalse(any(k.startswith('l1_') for k in candidate.weights))
        for key in model.weights:
            np.testing.assert_array_equal(candidate.weights[key], model.weights[key])
        self.assertEqual(TextBrain.decode(candidate.encode()).arch.layers, 1)

    def test_compression_requires_no_measured_regression(self):
        before = {'corpus_digest': 'same', 'nll': 1., 'accuracy': .8, 'exact_accuracy': .5, 'parameters': 100, 'domain_details': {'Test': {'nll': 1., 'anchor_nll': 1.}}}
        after = copy.deepcopy(before)
        after['parameters'] = 90
        self.assertTrue(text_promotion_allowed(before, after))
        after['exact_accuracy'] = .4
        self.assertFalse(text_promotion_allowed(before, after))


if __name__ == '__main__':
    unittest.main()
