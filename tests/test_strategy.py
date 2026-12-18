"""Steuerungsmechanik mit expliziten Messwert-Testdoubles, kein Leistungsnachweis."""
import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ugin.common import Denied
from ugin.store import Store
from ugin.strategy import checked_score, compare, effective_settings, status
from ugin.worldlab import Settings


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)/'state.sqlite'
        self.store=Store(self.path)
        self.settings=Settings(auto_strategy=True,max_steps=4)
        self.source={'weights':'a','data':'b'}

    def tearDown(self):
        self.store.close();self.temp.cleanup()

    def groups(self,seed=0):
        return [[SimpleNamespace(family=f'v:{seed}:{g}:{n}',split='validation') for n in range(2)] for g in range(2)]

    def evaluator(self, winner='frontier', mode='solved'):
        def evaluate(worlds,settings,stop):
            good=settings.plan_strategy==winner
            episodes=[{'family':w.family,'split':w.split,'status':'success' if good or mode=='steps' else 'step_limit','steps':2 if good else 4} for w in worlds]
            return {'planned':len(worlds),'completed':len(worlds),'solved':sum(e['status']=='success' for e in episodes),'complete':True,'episodes':episodes}
        return evaluate

    def run_compare(self,seed=0,**kwargs):
        return compare(self.store,'switch',self.settings,self.source,'model',self.groups(seed),kwargs.pop('evaluate',self.evaluator()),**kwargs)

    def test_two_disjoint_confirmations_then_restart_and_reverse(self):
        first=self.run_compare(1)
        self.assertEqual(first['selected'],'beam');self.assertEqual(first['confirmations'],1)
        self.assertFalse(first['changed'])
        second=self.run_compare(2)
        self.assertTrue(second['changed']);self.assertEqual(second['selected'],'frontier')
        self.store.close();self.store=Store(self.path)
        self.assertEqual(effective_settings(self.store,'switch',self.settings,self.source).plan_strategy,'frontier')
        self.run_compare(3,evaluate=self.evaluator('beam'))
        result=self.run_compare(4,evaluate=self.evaluator('beam'))
        self.assertTrue(result['changed']);self.assertEqual(result['selected'],'beam')

    def test_overlap_cannot_manufacture_confirmation(self):
        self.run_compare(1)
        for _ in range(3):
            result=self.run_compare(1)
            self.assertFalse(result['changed']);self.assertEqual(result['confirmations'],1)
        self.assertTrue(self.run_compare(2)['changed'])

    def test_stale_context_manual_and_disabled_settings_win(self):
        self.run_compare(1);self.run_compare(2)
        for settings in (replace(self.settings,auto_strategy=False),replace(self.settings,plan_nodes=32)):
            self.assertEqual(effective_settings(self.store,'switch',settings,self.source).plan_strategy,'beam')
        self.assertEqual(effective_settings(self.store,'switch',self.settings,{'weights':'new'}).plan_strategy,'beam')
        self.assertEqual(effective_settings(self.store,'maze',self.settings,self.source).plan_strategy,'beam')
        self.assertEqual(self.settings.plan_strategy,'beam')
        report=status(self.store,replace(self.settings,plan_nodes=32),self.source)
        self.assertFalse(report['switch']['applicable'])
        self.assertEqual(report['switch']['effective_strategy'],'beam')
        self.assertEqual(report['switch']['selected'],'frontier')

    def test_sealed_train_and_overlapping_groups_are_not_selection_data(self):
        for split in ('sealed','train'):
            groups=self.groups();groups[0][0].split=split
            with self.assertRaises(Denied):compare(self.store,'switch',self.settings,self.source,'m',groups,self.evaluator())
        groups=self.groups();groups[1][0].family=groups[0][0].family
        result=compare(self.store,'switch',self.settings,self.source,'m',groups,self.evaluator())
        self.assertFalse(result['complete']);self.assertEqual(status(self.store),{})

    def test_interruption_timeout_or_model_change_cannot_commit(self):
        for kwargs in ({'stop':lambda:True},{'unchanged':lambda:False}):
            self.assertFalse(self.run_compare(**kwargs)['complete'])
            self.assertEqual(status(self.store),{})
        with patch('ugin.strategy.time.monotonic',side_effect=[0,100]):
            self.assertFalse(self.run_compare()['complete'])
        self.assertEqual(status(self.store),{})

    def test_success_counts_are_recomputed_and_families_checked(self):
        groups=self.groups();result=self.evaluator()(groups[0],self.settings,lambda:False)
        self.assertIsNotNone(checked_score(result,groups[0],4))
        for key,value in (('solved',True),('solved',2),('completed',1),('complete',False)):
            bad=copy.deepcopy(result);bad[key]=value
            self.assertIsNone(checked_score(bad,groups[0],4))
        bad=copy.deepcopy(result);bad['episodes'][0]['family']='other'
        self.assertIsNone(checked_score(bad,groups[0],4))
        bad=copy.deepcopy(result);bad['episodes'][0]['steps']=float('nan')
        self.assertIsNone(checked_score(bad,groups[0],4))

    def test_regression_in_one_group_blocks_more_total_wins(self):
        def evaluate(worlds,settings,stop):
            first=worlds[0].family.split(':')[2]=='0'
            win=(settings.plan_strategy=='beam' and first) or (settings.plan_strategy=='frontier' and not first)
            rows=[{'family':w.family,'split':w.split,'status':'success' if win else 'step_limit','steps':4} for w in worlds]
            return {'planned':2,'completed':2,'complete':True,'solved':2 if win else 0,'episodes':rows}
        for seed in (1,2):
            r=self.run_compare(seed,evaluate=evaluate)
            self.assertEqual(r['selected'],'beam');self.assertEqual(r['confirmations'],0)

    def test_equal_outcomes_can_reward_fewer_actions_and_history_is_bounded(self):
        for seed in range(20):self.run_compare(seed,evaluate=self.evaluator(mode='steps'))
        self.assertEqual(status(self.store)['switch']['selected'],'frontier')
        self.assertEqual(len(self.store.get_state('strategy_history',[])),16)
        self.assertNotIn('pending_families',status(self.store)['switch'])

    def test_setting_schema_rejects_unbounded_controls(self):
        for values in ({'auto_strategy':1},{'strategy_seconds':31},{'strategy_seconds':True},{'strategy_confirmations':0},{'strategy_confirmations':5}):
            with self.assertRaises(Denied):Settings(**values).validate()


class MemoryControlTests(unittest.TestCase):
    def test_switch_memory_can_be_disabled(self):
        from ugin.switches import suite
        from ugin.switchlab import evaluate
        from ugin.textbrain import Architecture, TextBrain
        memory=Mock()
        memory.predict.side_effect=AssertionError('disabled memory used')
        model=TextBrain(Architecture(8,2,1,128))
        worlds=suite(4,'validation',2,74)
        result=evaluate(model,memory,worlds,Settings(use_memory=False,max_steps=4,plan_depth=1,plan_nodes=1),lambda:False)
        self.assertTrue(result['complete'])
        memory.predict.assert_not_called()
