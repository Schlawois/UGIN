"""Gezielte Such- und Übernahmetests; künstliche Testgraphen sind markiert."""
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from ugin.common import Denied
from ugin.planning import SearchLimits, search
from ugin.switches import suite
from ugin.switchlab import adapt_switch_settings, curriculum_key, evaluate_policy
from ugin.textbrain import Architecture, TextBrain
from ugin.worldlab import Settings


class FrontierTests(unittest.TestCase):
    def test_keeps_detour_discarded_by_layer_beam(self):
        # Synthetischer Graph: nur der zunächst schlechtere Umweg erreicht G.
        edges={'S':{'a':'A','b':'B'},'A':{'c':'C','d':'D'},'B':{'e':'E','f':'F'},'E':{'g':'G'}}
        values={'S':0,'A':5,'B':4,'C':6,'D':5,'E':-5,'F':-6,'G':20}
        args=('S',lambda s:list(edges.get(s,{})),lambda s,a:edges[s][a],values.__getitem__)
        beam=search(*args,SearchLimits(3,2,12),goal=lambda s:s=='G')
        frontier=search(*args,SearchLimits(3,2,12,'frontier'),goal=lambda s:s=='G')
        self.assertEqual(beam[0],'a')
        self.assertEqual(frontier[0],'b')
        self.assertEqual(frontier[1],'B')
        self.assertEqual(frontier[2]['path'],'beg')
        self.assertLessEqual(frontier[2]['nodes'],12)

    def test_prediction_budget_depth_cycle_and_stop(self):
        for budget in (1,3,8):
            calls=[]
            def predict(s,a):calls.append((s,a));return s+int(a)
            result=search(0,lambda s:['1','2'],predict,float,SearchLimits(3,2,budget,'frontier'))
            self.assertEqual(result[2]['nodes'],len(calls))
            self.assertLessEqual(len(calls),budget)
            self.assertLessEqual(len(result[2]['path']),3)
        result=search(0,lambda s:['x'],lambda s,a:s,float,SearchLimits(3,2,8,'frontier'))
        self.assertTrue(result[2]['fallback'])
        stopped=threading.Event()
        def cancel(s,a):stopped.set();return 1
        result=search(0,lambda s:['x'],cancel,float,SearchLimits(3,2,8,'frontier'),stop=stopped.is_set)
        self.assertIsNone(result[0])
        self.assertTrue(result[2]['interrupted'])

    def test_macro_counts_each_prediction_and_returns_first(self):
        result=search(0,lambda s:['1'],lambda s,a:s+int(a),float,SearchLimits(3,2,8,'frontier'),macros=lambda n:['22'] if n>=2 else [],goal=lambda s:s==4)
        self.assertEqual(result[0],'2')
        self.assertEqual(result[1],2)
        self.assertEqual(result[2]['path'],'22')
        self.assertGreaterEqual(result[2]['nodes'],3)

    def test_settings_explicit_and_invalid_strategy_rejected(self):
        Settings(plan_strategy='frontier').validate()
        with self.assertRaises(Denied):Settings(plan_strategy='unbounded').validate()


class WeightOnlyTests(unittest.TestCase):
    def test_real_model_policy_never_uses_worldmodel_or_teacher(self):
        model=TextBrain(Architecture(8,2,1,128))
        world=suite(4,'validation',1,37)[0]
        with patch('ugin.switchlab.predict',side_effect=AssertionError('no dynamics')),patch('ugin.switchlab.solve',side_effect=AssertionError('no teacher')),patch('ugin.switchlab.search',side_effect=AssertionError('no planning')):
            result=evaluate_policy(model,[world],Settings(max_steps=4))
        self.assertTrue(result['complete'])
        self.assertEqual(result['mode'],'weights_only')
        self.assertEqual(result['episodes'][0]['split'],'validation')

    def test_interruption_and_nonfinite_values_cannot_pass(self):
        model=TextBrain(Architecture(8,2,1,128))
        world=suite(4,'validation',2,38)
        result=evaluate_policy(model,world,Settings(),stop=lambda:True)
        self.assertFalse(result['complete'])
        self.assertEqual(result['completed'],0)
        with patch.object(model,'forward',return_value=np.full((1,128,259),np.nan)):
            with self.assertRaises(Denied):evaluate_policy(model,world,Settings())


class SwitchCurriculumTests(unittest.TestCase):
    def row(self,settings,solved=4,complete=True):
        return {"key":curriculum_key(settings),"solved":solved,"planned":4,"complete":complete}

    def test_growth_needs_repeated_validation_and_respects_owner_limits(self):
        settings=Settings(auto=True,switch_min_bits=4,switch_max_bits=5)
        row=self.row(settings)
        self.assertEqual(adapt_switch_settings(settings,[row]),settings)
        grown=adapt_switch_settings(settings,[row,row])
        self.assertEqual(grown.switch_bits,5)
        self.assertEqual(adapt_switch_settings(grown,[self.row(grown)]*3).switch_bits,5)
        self.assertEqual(adapt_switch_settings(settings,[self.row(settings,0)]*2).switch_bits,4)

    def test_no_change_on_incomplete_different_budget_or_disabled_auto(self):
        settings=Settings(auto=True)
        self.assertEqual(adapt_switch_settings(settings,[self.row(settings,complete=False)]*4),settings)
        self.assertEqual(adapt_switch_settings(settings,[self.row(replace(settings,plan_nodes=32))]*4),settings)
        disabled=replace(settings,auto=False)
        self.assertEqual(adapt_switch_settings(disabled,[self.row(disabled)]*4),disabled)
        # Sealed figures are not read or accepted as a decision argument.
        row=self.row(settings,0);row["sealed_solved"]=100
        self.assertEqual(adapt_switch_settings(settings,[row,row]).switch_bits,3)

    def test_invalid_owner_bounds(self):
        for bad in ({'switch_min_bits':5},{'switch_max_bits':3},{'switch_max_bits':9}):
            with self.assertRaises(Denied):Settings(**bad).validate()
