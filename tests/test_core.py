import math
import random
import unittest
from collections import Counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.stats import fisher_exact

from dgmark.candidates import snapshot_candidates, event_candidates
from dgmark.response import paired_response, carrier_response, clean_candidate_responses
from dgmark.embedding import watermark_loss, carrier_watermark_loss, joint_loss
from dgmark.selection import prepare_snapshot_candidates, score_candidates, flatten_grad, select_snapshot, select_snapshot_strict
from dgmark.event_selection import select_event, select_event_conflict, select_event_balanced, select_event_tgat
from dgmark.verification import extract_bits, verify


class CoreTests(unittest.TestCase):
    def test_response_and_gradient(self):
        scores = torch.tensor([[.2,.7,.4,.5],[.6,.3,.1,.4]], dtype=torch.float64, requires_grad=True)
        bits = torch.tensor([1,0])
        original = (scores[:,1]-scores[:,0])-(scores[:,3]-scores[:,2])
        ref = torch.relu(.8-(2.*bits-1.)*original).mean()
        actual = watermark_loss(scores,bits,.8)
        torch.testing.assert_close(paired_response(scores),original)
        torch.testing.assert_close(actual,ref)
        torch.testing.assert_close(torch.autograd.grad(actual,scores)[0],torch.autograd.grad(ref,scores)[0])

    def test_snapshot_candidates(self):
        adjs = [csr_matrix(np.eye(6,k=k)) for k in (0,1,2)]
        edges = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,0]]
        a, stats = snapshot_candidates(adjs,edges,[1]*6,3,seed=9,pairs_per_window=5)
        b,_ = snapshot_candidates(adjs,edges,[1]*6,3,seed=9,pairs_per_window=5)
        self.assertEqual(a,b)
        self.assertEqual(len(a),10)
        self.assertEqual(len(stats),2)
        self.assertTrue(all(x['after_end']==x['before_end']+1 and x['q1']!=x['q2'] for x in a))

    def test_event_candidates(self):
        a = event_candidates(np.arange(100),np.arange(100)+1,np.arange(100.),np.arange(100),seed=9,num_candidates=30,min_gap_events=2,max_gap_events=5,edge_window=4)
        self.assertEqual(len(a),30)
        self.assertTrue(all(x['time_after']>x['time_before'] and x['q1']!=x['q2'] for x in a))

    def test_gradient_selection_and_balance(self):
        p = torch.nn.Parameter(torch.tensor(.4))
        raw = []
        for i in range(32):
            r = .04 if i%2 else -.04
            raw.append(dict(id=i,q1=[4*i,4*i+1],q2=[4*i+2,4*i+3],before_end=i+1,after_end=i+2,clean_response=r,time_bucket=i%4))
        candidates=prepare_snapshot_candidates(raw)
        def response(item):
            return p * (.1 if item['clean_response']>0 else -.1)
        task_grad=flatten_grad(p*p,[p])
        scored=score_candidates(candidates,response,[p],task_grad,keep_gradient=True)
        self.assertEqual(len(scored),64)
        for x in scored:
            self.assertTrue(math.isfinite(x['alignment_score']))
        results = [select_snapshot(scored,num_bits=8,seed=9),select_snapshot_strict(scored,num_bits=8,seed=9),select_event(scored,num_bits=8,seed=9),select_event_tgat(scored,num_bits=8,seed=9,rng=random.Random(9),max_node_reuse=3,max_time_bucket_reuse=8),select_event_balanced(scored,num_bits=8,max_node_reuse=3,max_time_bucket_reuse=8),select_event_conflict(scored,num_bits=8,max_node_reuse=3,max_time_bucket_reuse=8,conflict_lambda=2,max_negative_pair_cos=1,balance_bonus=.1)]
        for chosen in results:
            self.assertEqual(len(chosen),8)
            self.assertEqual(Counter(x['owner_bit'] for x in chosen),{0:4,1:4})
            self.assertEqual(sum(x['owner_bit']==x['clean_bit'] for x in chosen),4)
            self.assertEqual(len({tuple(x['q1']) for x in chosen}),8)

    def test_callback_embedding_and_verification(self):
        p=torch.nn.Parameter(torch.tensor(.5))
        carriers=[dict(q1=[0,1],q2=[2,3],before_end=1,after_end=2,bit=1)]
        def predict(edge,end):
            return torch.sigmoid(p*end*(1 if edge[0]==0 else -1))
        r=carrier_response(predict,carriers[0]); self.assertGreater(float(r.detach()),0)
        loss,_=carrier_watermark_loss(predict,carriers,1.)
        self.assertIsNotNone(torch.autograd.grad(joint_loss(p*p,loss,.5),p)[0])
        self.assertEqual(extract_bits(predict,carriers),[1])

    def test_fisher(self):
        owner=[0]*16+[1]*16
        report=verify(owner,owner)
        self.assertTrue(report['verified'])
        self.assertAlmostEqual(report['p_fisher_one_sided'],1/math.comb(32,16),places=16)
        for extracted in (owner,[0,1]*16,list(reversed(owner))):
            report=verify(owner,extracted)
            self.assertAlmostEqual(report['p_fisher_one_sided'],fisher_exact(report['contingency_table'],alternative='greater').pvalue,places=12)
        self.assertFalse(verify([0],[0])['verified'])


if __name__=='__main__':
    unittest.main()
