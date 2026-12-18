import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from ugin.common import Denied, digest
from ugin.corpus import Corpus, Example, builtin_corpus, training_sample
from ugin.experience import Experience, teacher
from ugin.store import Store


def family_for(split):
    return next('practice-test:'+str(i) for i in range(100) if Example('Test', 'Q', 'A', 'practice-test:'+str(i), 'test').split == split)


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = Store(self.root/'memory.sqlite')
        self.experience = Experience(self.store, self.root)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def record(self, key, output):
        return self.experience.record(key, output, 'a'*64, 4)

    def test_calculator_reference_and_actual_attempt_history(self):
        item = self.experience.add('Was ist 7/2?', 'Mathematik')
        self.assertEqual(item['answer'], '7/2')
        self.assertEqual(self.record(item['id'], '4'), 'failed')
        self.assertEqual(self.record(item['id'], '3.5'), 'solved')
        self.experience.export()
        rows = json.loads((self.root/'lernakte.json').read_text())['tasks']
        self.assertEqual([a['status'] for a in rows[0]['attempts']], ['failed','solved'])
        self.assertEqual(rows[0]['attempts'][0]['output'], '4')
        self.assertEqual(rows[0]['attempts'][1]['model_steps'], 4)
        self.assertEqual(self.experience.reference(item['id'], '3.5')['answer'], '7/2')
        identity = self.experience.add('1=1', 'Mathematik')
        self.assertEqual(self.record(identity['id'], identity['answer']), 'solved')

    def test_unknown_or_owner_answer_is_never_self_validated(self):
        item = self.experience.add('Was bedeutet Testbegriff?')
        self.assertEqual(self.record(item['id'], 'Beliebige Behauptung'), 'unverified')
        self.experience.reference(item['id'], 'Beliebige Behauptung')
        self.assertEqual(self.record(item['id'], 'Beliebige Behauptung'), 'unverified')
        self.assertEqual(self.experience.failures(), {})

    def test_owner_cannot_replace_exact_calculator_truth(self):
        item = self.experience.add('7+5')
        with self.assertRaises(Denied):
            self.experience.reference(item['id'], '13')
        self.assertEqual(self.experience.get(item['id'])['answer'], '12')

    def test_no_eval_and_extreme_numeric_output_is_bounded(self):
        self.assertIsNone(teacher("__import__('os').system('false')"))
        item = self.experience.add('2+2')
        self.assertEqual(self.record(item['id'], '1e999999999'), 'failed')
        self.assertEqual(self.record(item['id'], '9'*7000), 'failed')
        with self.assertRaises(Denied):
            self.record(item['id'], 'a'*8001)

    def test_dedup_archive_reopen_and_restart(self):
        item = self.experience.add('Was ist Test?')
        self.assertEqual(self.experience.add('  WAS  IST Test?  ')['id'], item['id'])
        self.experience.archive(item['id'])
        self.assertEqual(self.experience.summary()['tasks'], [])
        self.experience.add('Was ist Test?')
        self.store.close()
        self.store = Store(self.root/'memory.sqlite')
        self.experience = Experience(self.store, self.root)
        self.assertEqual(len(self.experience.summary()['tasks']), 1)

    def test_verified_reference_revocation_downgrades_future_grading(self):
        item = self.experience.add('Erkläre Referenztest.')
        approved = Corpus([Example('Sprache', item['question'], 'Geprüfte Antwort', family_for('train'), 'Admin-Test', 'admin_validated')])
        self.experience.bind_corpus(approved)
        self.assertEqual(self.record(item['id'], 'Geprüfte Antwort'), 'solved')
        self.experience.bind_corpus(Corpus([]))
        self.assertEqual(self.experience.get(item['id'])['status'], 'unverified')
        self.assertEqual(self.record(item['id'], 'Geprüfte Antwort'), 'unverified')

    def test_sealed_reference_never_enters_practice_or_export(self):
        item = self.experience.add('Verborgene Prüffrage?')
        sealed = Corpus([Example('Test', item['question'], 'SEALED_SECRET', family_for('sealed'), 'sealed', 'admin_validated')])
        self.experience.bind_corpus(sealed)
        self.assertIsNone(self.experience.get(item['id'])['answer'])
        self.experience.export()
        self.assertNotIn('SEALED_SECRET', (self.root/'lernakte.json').read_text())

    def test_conflicting_approved_answers_do_not_create_truth(self):
        item = self.experience.add('Konfliktfrage?')
        family = family_for('validation')
        corpus = Corpus([Example('Test',item['question'],answer,family,'fixture','admin_validated') for answer in ('A','B')])
        self.experience.bind_corpus(corpus)
        self.assertEqual(self.record(item['id'], 'A'), 'unverified')

    def test_stale_corpus_and_restart_cannot_restore_revoked_reference(self):
        item = self.experience.add('Lokale Prüffrage?')
        corpus = Corpus([Example('Sprache',item['question'],'Antwort',family_for('train'),'fixture','admin_validated')])
        self.experience.bind_corpus(corpus)
        self.assertEqual(self.record(item['id'],'Antwort'), 'solved')
        self.experience.invalidate_references()
        self.experience.sync_references(corpus)
        self.assertEqual(self.record(item['id'],'Antwort'), 'unverified')
        self.experience.bind_corpus(corpus)
        self.store.close()
        self.store = Store(self.root/'memory.sqlite')
        self.experience = Experience(self.store,self.root)
        self.assertEqual(self.record(item['id'],'Antwort'), 'unverified')

    def test_revision_change_does_not_rewrite_prior_attempts(self):
        item = self.experience.add('Was bedeutet eine Revision?')
        self.experience.reference(item['id'],'Erste Lehrantwort')
        self.record(item['id'],'Modellantwort')
        self.experience.reference(item['id'],'Neue Lehrantwort')
        self.record(item['id'],'Neue Lehrantwort')
        self.experience.export()
        attempts = json.loads((self.root/'lernakte.json').read_text())['tasks'][0]['attempts']
        self.assertLess(attempts[0]['reference_revision'], attempts[1]['reference_revision'])
        self.assertEqual(attempts[0]['output'],'Modellantwort')
        self.assertIsNone(attempts[1]['expected'])

    def test_pending_correction_survives_sync_and_requires_conflict_resolution(self):
        item = self.experience.add('Was bedeutet Korrekturtest?')
        approved = Corpus([Example('Sprache',item['question'],'Alte Antwort',family_for('train'),'fixture','admin_validated')])
        self.experience.bind_corpus(approved)
        self.experience.reference(item['id'],'Neue Antwort')
        self.experience.sync_references(approved)
        self.assertEqual(self.experience.get(item['id'])['proposed_answer'],'Neue Antwort')
        self.assertEqual(self.record(item['id'],'Alte Antwort'),'unverified')
        with self.assertRaisesRegex(Denied,'widerspricht'):
            self.experience.dataset(approved)
        replacement = Corpus([Example('Sprache',item['question'],'Neue Antwort',family_for('train'),'fixture','admin_validated')])
        self.experience.bind_corpus(replacement)
        self.assertEqual(self.record(item['id'],'Neue Antwort'),'solved')

    def test_audit_uses_question_only_and_not_reference_in_prompt(self):
        item = self.experience.add('1+1', 'Mathematik')
        brain = Mock(corpus=Corpus([]), steps=7)
        brain.encode.return_value = b'test weights'
        brain.generate.return_value = '2'
        result = self.experience.audit(brain)
        self.assertEqual(result['results'], [{'id': item['id'], 'status':'solved'}])
        self.assertNotIn('Antwort: 2', brain.generate.call_args.args[0])
        self.assertEqual(brain.generate.call_args.args[1], 'Mathematik')
        brain.train.assert_not_called()

    def test_stopped_audit_creates_no_partial_attempt(self):
        self.experience.add('1+1')
        brain = Mock(corpus=Corpus([]), steps=7)
        brain.encode.return_value = b'test weights'
        result = self.experience.audit(brain, should_stop=lambda: True)
        self.assertEqual(result['tested'], 0)
        brain.generate.assert_not_called()

    def test_dataset_is_proposal_and_never_modifies_training_corpus(self):
        corpus = builtin_corpus()
        before = corpus.split_digest('train')
        for i in range(30):
            self.experience.add(f'{7000+i}+17', 'Mathematik')
        params = self.experience.dataset(corpus)
        self.assertEqual(len(params['examples']), 30)
        self.assertEqual(corpus.split_digest('train'), before)
        self.assertTrue(all(set(r)=={'domain','question','answer','family','provenance'} for r in params['examples']))
        approved = corpus.merge_approved(params['examples'], {'request':'fixture','status':'admin_approved','digest':digest(params['examples'])})
        self.assertGreater(len(approved.select('train')), len(corpus.select('train')))

    def test_unreferenced_model_claims_are_excluded_from_dataset(self):
        item = self.experience.add('Was ist Bewusstsein?')
        self.record(item['id'], 'Ich behaupte etwas.')
        with self.assertRaises(Denied):
            self.experience.dataset(builtin_corpus())

    def test_code_like_inputs_and_invalid_ids_are_not_commands(self):
        with self.assertRaises(Denied):
            self.experience.add('Einmalcode 1234567890')
        for key in ('../../file', "' OR 1=1 --", None):
            with self.assertRaises(Denied):
                self.experience.get(key)
        self.assertEqual(self.experience.summary()['tasks'], [])

    def test_memory_search_preserves_source_and_status(self):
        self.store.remember('Elektromotor','Elektrische Energie wird umgewandelt.',{'url':'https://example.org/'},'quellenbasiert')
        self.store.remember('Elektromotor','Falsche Notiz',{},'verworfen')
        rows = self.store.search('Elektromotor')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['source'], 'https://example.org/')
        self.assertEqual(rows[0]['status'], 'quellenbasiert')
        self.assertEqual(self.store.search("' OR 1=1 --"), [])


class ReplaySamplerTests(unittest.TestCase):
    def test_focus_is_real_and_other_domains_are_replayed(self):
        corpus = builtin_corpus()
        rows = training_sample(corpus, np.random.default_rng(4), focus_domain='Mathematik')
        self.assertEqual(sum(r.domain=='Mathematik' for r in rows), 2)
        self.assertTrue(all(r.split=='train' for r in rows))
        self.assertTrue(all(r in corpus.select('train') for r in rows))

    def test_adapter_only_training_never_leaks_other_domains(self):
        rows = training_sample(builtin_corpus(), np.random.default_rng(4), domains=['Physik'], focus_domain='Mathematik')
        self.assertEqual({r.domain for r in rows}, {'Physik'})
        self.assertEqual(len(rows), 4)


if __name__ == '__main__':
    unittest.main()
