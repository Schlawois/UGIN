import copy
import hashlib
import json
import tempfile
import time
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

from ugin.common import Denied, SandboxUnavailable, canonical, read_json, digest
from ugin.experiments import program_experiment
from ugin.maintenance import apply_receipt, receipt_for
from ugin.security import USD, build_manifest
from ugin.textbrain import Architecture, TextBrain
from ugin.domains import domain_candidate, route_question
from ugin.corpus import builtin_corpus

CONFIG = Path(__file__).resolve().parent.parent / 'config'


class MaintenanceTests(unittest.TestCase):
    def test_root_client_rejects_substituted_worker_action(self):
        from ugin.admin import validate_worker_result
        action='core.update';params={'manifest':{'identity':'Angezeigt'}}
        displayed={'id':'a'*32,'action':action,'params':params,'digest':digest({'action':action,'params':params})}
        result={'request':'a'*32,'action':'code.update','params':{'source':'anderer Auftrag'}}
        with self.assertRaises(Denied):
            validate_worker_result(result,displayed)

    def test_code_update_keeps_protected_modules_unreachable(self):
        source='new_value = 2\n';old='old_value = 1\n'
        target=self.installation/'ugin'/'domains.py';target.parent.mkdir();target.write_text(old)
        params={'module':'domains','source':source,'experiment':'c'*32,'sha256':hashlib.sha256(source.encode()).hexdigest(),'old_sha256':hashlib.sha256(old.encode()).hexdigest()}
        expires=time.time()+60;rid='e'*32
        receipt={'status':'admin_worker_required','action':'code.update','params':params,'request':rid,'expires':expires,
                 'receipt':receipt_for(self.key,'code.update',params,rid,expires)}
        self.apply(receipt)
        self.assertEqual(target.read_text(),source)
        params['module']='security';rid='f'*32
        receipt.update(request=rid,params=params,receipt=receipt_for(self.key,'code.update',params,rid,expires))
        with self.assertRaises(Denied):
            self.apply(receipt)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = self.root / 'config'
        self.config.mkdir()
        for name in ('core.json', 'policy.json'):
            (self.config / name).write_bytes((CONFIG / name).read_bytes())
        self.key = b't' * 32
        self.keypath = self.root / 'key'
        self.keypath.write_bytes(self.key)
        self.installation = self.root / 'installation'
        self.installation.mkdir()
        build_manifest(self.config, [self.config / 'core.json', self.config / 'policy.json'])

    def tearDown(self):
        self.tmp.cleanup()

    def receipt(self, kind='core.update'):
        old = read_json(self.config / ('core.json' if kind == 'core.update' else 'policy.json'))
        new = copy.deepcopy(old)
        new['version'] += 1
        params = {'manifest': new, 'expected_version': old['version']}
        expires = time.time() + 60
        rid = 'b' * 32
        return {'status': 'admin_worker_required', 'action': kind, 'params': params, 'request': rid,
                'expires': expires, 'receipt': receipt_for(self.key, kind, params, rid, expires)}

    def apply(self, receipt):
        return apply_receipt(receipt, config=self.config, installation=self.installation,
                             admin_state=self.root / 'admin', key_path=self.keypath, require_root=False,
                             service_stopper=lambda: None)

    def test_real_file_update_under_synthetic_root(self):
        result = self.apply(self.receipt())
        self.assertIn('angewendet', result['status'])
        self.assertEqual(read_json(self.config / 'core.json')['version'], 2)
        self.assertTrue(list((self.root / 'admin').glob('*.backup.json')))

    def test_replay_and_parameter_change_rejected(self):
        receipt = self.receipt()
        changed = copy.deepcopy(receipt)
        changed['params']['manifest']['identity'] = 'Manipuliert'
        with self.assertRaises(Denied):
            self.apply(changed)
        self.apply(receipt)
        with self.assertRaises(FileExistsError):
            self.apply(receipt)

    def test_expired_root_receipt_rejected(self):
        receipt = self.receipt()
        receipt['expires'] = time.time() - 1
        receipt['receipt'] = receipt_for(self.key, receipt['action'], receipt['params'], receipt['request'], receipt['expires'])
        with self.assertRaises(Denied):
            self.apply(receipt)

    def test_policy_cannot_remove_fixed_budgets(self):
        receipt = self.receipt('policy.update')
        receipt['params']['manifest']['approval_seconds'] = 999999
        receipt['receipt'] = receipt_for(self.key, receipt['action'], receipt['params'], receipt['request'], receipt['expires'])
        with self.assertRaises(Denied):
            self.apply(receipt)

    def test_service_stop_failure_prevents_write(self):
        receipt = self.receipt()
        def fail():
            raise OSError('simulierter Dienst-Stoppfehler')
        with self.assertRaises(OSError):
            apply_receipt(receipt, config=self.config, installation=self.installation,
                          admin_state=self.root / 'admin', key_path=self.keypath, require_root=False, service_stopper=fail)
        self.assertEqual(read_json(self.config / 'core.json')['version'], 1)


class ProgramExperimentTests(unittest.TestCase):
    def test_protected_modules_cannot_be_source_candidates(self):
        from ugin.release import module_experiment
        for name in ('security','common','maintenance','admin','tools','__main__','training_policy','release'):
            with self.assertRaises(Denied):
                module_experiment(name,'x=1')

    def test_real_module_candidate_comparison(self):
        from ugin.release import module_experiment
        source=(CONFIG.parent/'ugin'/'domains.py').read_text()+'\n# Unveränderter API-Testkandidat.\n'
        try:
            report=module_experiment('domains',source)
        except SandboxUnavailable as exc:
            self.skipTest('Echte Quellcode-Sandbox nicht verfügbar: '+str(exc))
        self.assertTrue(report['passed'])
        bad_source='raise RuntimeError("absichtlich defekter Kandidat")\n'
        report=module_experiment('domains',bad_source)
        self.assertFalse(report['passed'])

    def test_usd_dataset_validation_never_imports_mutable_brain(self):
        from ugin.training_policy import validate_training_rows
        rows=[{'domain':'Testfach','question':f'Frage {i}?','answer':f'Antwort {i}.','family':f'independent:{i}','provenance':'synthetisch'} for i in range(30)]
        with patch.dict(sys.modules,{'ugin.corpus':None,'ugin.textbrain':None}):
            result=validate_training_rows(rows)
        self.assertIn('Testfach',result['domains'])

    def test_external_judge_does_not_trust_program_verdict(self):
        report = program_experiment('def solve(v): return 0', 'addition', runner=lambda *_args, **_kw: {'returncode': 0, 'stdout': '{"passed":true}'})
        self.assertFalse(report['passed'])

    def test_missing_sandbox_does_not_fallback(self):
        def denied(*_args, **_kw):
            raise Denied('Keine OS-Isolation')
        with self.assertRaises(Denied):
            program_experiment('def solve(v): return sum(v)', 'addition', runner=denied)

    def test_failing_and_passing_real_sandbox(self):
        # Falls der Host echte Isolation verweigert: kein simuliertes Bestehen.
        try:
            report = program_experiment('def solve(v): return v[0]+v[1]', 'addition')
        except SandboxUnavailable as exc:
            self.skipTest('Echte OS-Sandbox hier nicht verfügbar: ' + str(exc))
        self.assertTrue(report['passed'])
        report = program_experiment('def solve(v): return -999', 'addition')
        self.assertFalse(report['passed'])

    def test_unknown_ticket_rejected(self):
        with self.assertRaises(Denied):
            program_experiment('def solve(v): return v', 'host_root')


class DomainLifecycleTests(unittest.TestCase):
    def test_merge_disable_restore_roundtrip(self):
        model = TextBrain(Architecture(16, 2, 1, 32))
        model.corpus = builtin_corpus()
        model.add_adapter('Mathematik')
        model.add_adapter('Physik')
        merged = domain_candidate(model, 'merge', ['Mathematik', 'Physik'], 'Naturwissenschaft')
        self.assertEqual(merged.resolve_domain('Physik'), 'Naturwissenschaft')
        self.assertEqual(model.resolve_domain('Physik'), 'Physik')
        disabled = domain_candidate(merged, 'disable', ['Physik'])
        restored = domain_candidate(disabled, 'restore', ['Physik'])
        self.assertNotIn('Physik', restored.disabled_domains)
        self.assertEqual(restored.resolve_domain('Physik'), 'Physik')
        loaded = TextBrain.decode(disabled.encode())
        self.assertEqual(loaded.domain_routes, disabled.domain_routes)
        self.assertEqual(loaded.disabled_domains, disabled.disabled_domains)

    def test_split_needs_validated_new_data(self):
        model = TextBrain()
        model.corpus = builtin_corpus()
        model.add_adapter('Physik')
        with self.assertRaises(Denied):
            domain_candidate(model, 'split', ['Physik'], ['UnbelegtA', 'UnbelegtB'])

    def test_data_based_router(self):
        result = route_question(builtin_corpus(), 'Elektromotor elektrische Leistung Energie')
        self.assertEqual(result['domain'], 'Physik')
        self.assertIn('Trainingsfragen', result['method'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
