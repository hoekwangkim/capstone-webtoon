"""종류별 합계와 batch1·accumulation gradient의 가중치 보존을 검사합니다."""
import unittest
import torch
from class_balanced_loss import class_balance_weights, scale_example_loss
from decision_weighted_loss import weighted_causal_loss


class ClassBalancedLossTest(unittest.TestCase):
    def test_train_class_totals_are_equal_and_mean_weight_is_one(self):
        counts, weights = class_balance_weights(['좌우']*35+['생성소멸']*9+['없음']*26)
        self.assertEqual(counts, {'좌우':35,'생성소멸':9,'없음':26})
        for name in counts:
            self.assertAlmostEqual(counts[name]*weights[name],70/3)
        self.assertAlmostEqual(sum(counts[k]*weights[k] for k in counts)/70,1.)
        self.assertAlmostEqual(weights['생성소멸']/weights['좌우'],35/9)

    def test_batch_one_weight_scales_loss_and_gradients_without_cancelling(self):
        torch.manual_seed(11)
        a=torch.randn(1,4,3,requires_grad=True);b=a.detach().clone().requires_grad_()
        labels=torch.tensor([[-100,0,1,2]]);token_weights=torch.tensor([[0.,5.,1.,5.]])
        factor=70/27
        x=scale_example_loss(weighted_causal_loss(a,labels,token_weights),factor)
        y=weighted_causal_loss(b,labels,token_weights)
        torch.testing.assert_close(x,factor*y)
        x.backward();y.backward();torch.testing.assert_close(a.grad,factor*b.grad)

    def test_accumulation_preserves_relative_sample_contributions(self):
        _,weights=class_balance_weights(['좌우']*35+['생성소멸']*9+['없음']*26)
        a=torch.tensor([.2,.3,.4],requires_grad=True)
        labels=['좌우','생성소멸','없음']
        for i,label in enumerate(labels):
            (scale_example_loss(a[i].square(),weights[label])/3).backward()
        expected=torch.tensor([2*a.detach()[i]*weights[label]/3 for i,label in enumerate(labels)])
        torch.testing.assert_close(a.grad,expected)

    def test_weight_one_preserves_existing_field_weighted_loss(self):
        a=torch.tensor(1.7,requires_grad=True);b=scale_example_loss(a,1.)
        torch.testing.assert_close(a,b);b.backward();self.assertEqual(a.grad.item(),1.)

    def test_invalid_or_missing_classes_and_weights_fail(self):
        for labels in [[],['좌우'],['좌우','생성소멸','색속성']]:
            with self.assertRaises(ValueError):class_balance_weights(labels)
        for weight in [0.,-1.,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):scale_example_loss(torch.tensor(1.),weight)


if __name__=='__main__':unittest.main()
