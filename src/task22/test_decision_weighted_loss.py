"""가중 loss의 shift·mask·비율·gradient를 검사합니다."""
import unittest
import torch
from decision_weighted_loss import weighted_causal_loss

class WeightedLossTest(unittest.TestCase):
    def test_all_ones_matches_original_causal_ce_and_gradients(self):
        torch.manual_seed(7)
        a=torch.randn(1,6,5,requires_grad=True);b=a.detach().clone().requires_grad_()
        labels=torch.tensor([[-100,-100,-100,2,4,1]])
        weights=(labels!=-100).float()
        actual=weighted_causal_loss(a,labels,weights)
        expected=torch.nn.functional.cross_entropy(b[:,:-1,:].reshape(-1,5),labels[:,1:].reshape(-1),ignore_index=-100)
        torch.testing.assert_close(actual,expected)
        actual.backward();expected.backward();torch.testing.assert_close(a.grad,b.grad)
        self.assertTrue(torch.equal(a.grad[:,:2],torch.zeros_like(a.grad[:,:2])))
        self.assertTrue(torch.equal(a.grad[:,-1],torch.zeros_like(a.grad[:,-1])))

    def test_weighting_changes_relative_gradients_not_token_alignment(self):
        logits=torch.zeros(1,4,3,requires_grad=True)
        labels=torch.tensor([[-100,0,1,2]])
        weights=torch.tensor([[0.,5.,1.,1.]])
        loss=weighted_causal_loss(logits,labels,weights);loss.backward()
        torch.testing.assert_close(loss,torch.log(torch.tensor(3.)))
        torch.testing.assert_close(logits.grad[0,0].norm(),5*logits.grad[0,1].norm())
        self.assertEqual(float(logits.grad[0,3].abs().sum()),0)

    def test_ignored_tokens_cannot_acquire_weight(self):
        with self.assertRaises(ValueError):
            weighted_causal_loss(torch.zeros(1,3,2),torch.tensor([[-100,-100,1]]),torch.ones(1,3))

    def test_rejects_missing_target_weight(self):
        with self.assertRaises(ValueError):
            weighted_causal_loss(torch.zeros(1,3,2),torch.tensor([[-100,0,1]]),torch.zeros(1,3))

if __name__=='__main__':unittest.main()
