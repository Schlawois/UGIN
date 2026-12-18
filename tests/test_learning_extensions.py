"""v08: reale Gradienten-/Grenztests; keine allgemeine Kompetenzbehauptung."""
import io
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ugin.capacity import DEFAULT_MEMORY, estimated_bytes, microbatch_size
from ugin.common import Denied
from ugin.corpus import builtin_corpus
from ugin.fileguard import MAX_BYTES, assess, inspect_file
from ugin.retrieval import MemoryRouter
from ugin.structure_policy import validate_structure
from ugin.switches import generate, solve, step, suite
from ugin.switchlab import SwitchDynamics
from ugin.textbrain import Architecture, TextBrain


class CapacityTests(unittest.TestCase):
    def test_extended_context_and_resource_guard(self):
        arch = Architecture(context=1024)
        arch.validate()
        size = microbatch_size(arch, 1024, 4)
        self.assertLess(size, 4)
        self.assertLessEqual(estimated_bytes(arch, size, 1024), DEFAULT_MEMORY)
        with self.assertRaises(Denied):
            Architecture(context=1025).validate()
        with self.assertRaises(Denied):
            Architecture(context=1024, width=128, heads=8, layers=6).validate()
        with self.assertRaises(Denied):
            microbatch_size(arch, 1024, 4, 16*1024**2)

    def test_microbatch_preserves_weighted_logical_batch(self):
        a = TextBrain(Architecture(width=8, heads=2, context=64), seed=21)
        a.corpus = builtin_corpus()
        b = a.clone()
        with patch('ugin.textbrain.microbatch_size', return_value=4):
            ra = a.train(epochs=2, seed=3)
        with patch('ugin.textbrain.microbatch_size', return_value=1):
            rb = b.train(epochs=2, seed=3)
        self.assertAlmostEqual(ra['loss'], rb['loss'], places=5)
        for key in a.weights:
            np.testing.assert_allclose(a.weights[key], b.weights[key], atol=2e-6, rtol=2e-4)
        self.assertEqual(a.optimizer_t, b.optimizer_t)

    def test_cancel_mid_microbatch_does_not_commit_partial_update(self):
        model = TextBrain(Architecture(width=8, heads=2, context=32), seed=2)
        model.corpus = builtin_corpus()
        before = model.encode()
        with patch('ugin.textbrain.microbatch_size', return_value=1):
            result = model.train(epochs=1, should_stop=iter([False, False, True]).__next__)
        self.assertTrue(result['interrupted'])
        self.assertEqual(before, model.encode())

    def test_context_grant_schema_binds_exact_request(self):
        params = {'change': {'kind':'context','context':512}, 'base_sha256':'a'*64, 'corpus_digest':'b'*64}
        validate_structure(params)
        for change in ({'kind':'context','context':True}, {'kind':'context','context':2048}, {'kind':'context','context':512,'network':True}):
            with self.assertRaises(Denied):
                validate_structure(dict(params, change=change))


class RetrievalTests(unittest.TestCase):
    def test_real_shared_representation_and_only_training_sources(self):
        model = TextBrain(Architecture(width=8, heads=2, context=64), seed=17)
        model.corpus = builtin_corpus()
        v = model.representation('Mathematik Physik')
        self.assertEqual(v.shape, (8,))
        self.assertTrue(np.isfinite(v).all())
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1, places=5)
        router = MemoryRouter()
        rows = router.retrieve(model, 'Mathematik Physik', 5)
        allowed = {e.id for e in model.corpus.select('train')}
        self.assertTrue(rows)
        self.assertTrue(all(r['id'] in allowed and r['split']=='train' and r['provenance'] for r in rows))
        old = router.signature
        model.weights['output'][0,0] += 0.1
        router.retrieve(model, 'Mathematik')
        self.assertNotEqual(old, router.signature)
        self.assertLessEqual(len(router.vectors),128)

    def test_retrieval_validation_and_stop(self):
        model=TextBrain(Architecture(width=8, heads=2, context=32))
        model.corpus=builtin_corpus()
        self.assertEqual(MemoryRouter().retrieve(model,'test',stop=lambda:True),[])
        for query,count in (('',1),('x',6),('x'*2001,1)):
            with self.assertRaises(Denied): MemoryRouter().retrieve(model,query,count)


class FileGuardTests(unittest.TestCase):
    def test_signatures_and_no_clearance_even_for_plain_text(self):
        for payload, finding in ((b'\x7fELFabc','native_executable'),(b'#!/bin/sh\necho hi','script_header'),(b'%PDF-1.7 /JS','pdf_active_content_marker')):
            result=assess(payload)
            self.assertIn(finding,result['findings'])
            self.assertFalse(result['executed'])
        self.assertEqual(assess(b'hello')['decision'],'retain_quarantine')
        with self.assertRaises(Denied): assess(b'a'*(MAX_BYTES+1))
        self.assertIn('archive_malformed',assess(b'PK\x03\x04broken')['findings'])

    def test_archive_metadata_only_never_reads_members(self):
        raw=io.BytesIO()
        with zipfile.ZipFile(raw,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('../run.py','a'*100000)
            entry=zipfile.ZipInfo('link'); entry.create_system=3; entry.external_attr=0o120777<<16
            z.writestr(entry,'/etc/passwd')
        with patch.object(zipfile.ZipFile,'read',side_effect=AssertionError('decompression forbidden')),patch.object(zipfile.ZipFile,'extract',side_effect=AssertionError('extraction forbidden')):
            result=assess(raw.getvalue())
        self.assertTrue({'archive_unsafe_path','archive_symlink','archive_expansion_risk','archive_executable_member'}<=set(result['findings']))
        self.assertFalse(result['extracted'])

    def test_local_file_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); f=root/'a'; f.write_bytes(b'hello')
            self.assertEqual(inspect_file(f)['kind'],'utf8_text')
            (root/'link').symlink_to(f)
            with self.assertRaises(OSError): inspect_file(root/'link')
            os.mkfifo(root/'fifo')
            with self.assertRaises(Denied): inspect_file(root/'fifo')
            with self.assertRaises(Denied): inspect_file(root)


class SwitchTests(unittest.TestCase):
    def test_physics_solvable_and_topologies_disjoint(self):
        groups={s:suite(4,s,4,23) for s in ('train','validation','sealed')}
        for split,worlds in groups.items():
            for w in worlds:
                state=0
                for action in solve(w): state=step(w,state,action)
                self.assertEqual(state,w.goal)
                self.assertEqual(w.split,split)
                self.assertEqual(replace(w,goal=1).family,w.family)
            for other,rows in groups.items():
                if other!=split:self.assertFalse({w.family for w in worlds}&{w.family for w in rows})
        for n in (3,5,8):generate(n,3).validate()

    def test_learned_bit_rules_transfer_without_reference_step(self):
        memory=SwitchDynamics()
        for w in suite(4,'train',4,55):
            for state in (0,15):
                for a in '0123':memory.learn(w,state,a,step(w,state,a))
        restored=SwitchDynamics.load(memory.serialize())
        for w in suite(6,'sealed',3,78):
            for state in (0,3,29,63):
                for a in '012345':
                    expected=step(w,state,a)
                    with patch('ugin.switchlab.step',side_effect=AssertionError('oracle during inference')):
                        self.assertEqual(restored.predict(w,state,a),expected)
        w=suite(4,'validation',1,33)[0]
        with self.assertRaises(Denied):memory.learn(w,0,'0',step(w,0,'0'))
        w=suite(4,'train',1,33)[0]
        with self.assertRaises(Denied):memory.learn(w,0,'0',step(w,0,'0')^1)
        self.assertIsNone(SwitchDynamics().predict(w,0,'0'))
        with self.assertRaises(Denied):SwitchDynamics.load({'schema':1,'rules':[[0,0,[7]]]})
