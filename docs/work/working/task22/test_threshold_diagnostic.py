"""점수의 causal shift·후처리·threshold 경계를 확인합니다."""
import json,math,unittest
import torch
from threshold_diagnostic import candidate_text,common_prefix_length,likelihood_margin,suffix_log_probs,threshold_points,apply_threshold,summarize_thresholds


def answer(key,kind='좌우',identity='예'):
    d={'같은인물':identity,'차이':'없음' if kind=='없음' else '있음','종류':kind,
       '부위':'없음' if kind=='없음' else '손·팔','소품':'없음','근거':'검사용 근거'}
    return {'key':key,'answer':json.dumps(d,ensure_ascii=False),'output_validation':{'status':'ok'}}


class ThresholdTest(unittest.TestCase):
    def test_candidate_has_no_rationale_or_gold(self):
        self.assertEqual(candidate_text('예','있음'),'{'+'"같은인물": "예", "차이": "있음"')
        with self.assertRaises(ValueError):candidate_text('예','비공개 정답')

    def test_common_prefix(self):
        self.assertEqual(common_prefix_length([1,2,3,4],[1,2,5,4]),2)
        with self.assertRaises(ValueError):common_prefix_length([1,2],[1,2,3])

    def test_sequence_sum_not_mean(self):
        self.assertAlmostEqual(likelihood_margin([-1,-2],[-2]),-1)
        with self.assertRaises(ValueError):likelihood_margin([math.nan],[-1])

    def test_causal_shift_suffix_only(self):
        ids=torch.tensor([[0,1,2,1]])
        logits=torch.tensor([[[5.,0.,0.],[0.,1.,4.],[0.,3.,1.],[8.,0.,0.]]])
        actual=suffix_log_probs(logits,ids,2)
        expected=torch.stack([torch.log_softmax(logits[0,1],0)[2],torch.log_softmax(logits[0,2],0)[1]])
        torch.testing.assert_close(actual,expected)
        logits[0,0]=torch.tensor([-100.,100.,0.]);torch.testing.assert_close(suffix_log_probs(logits,ids,2),expected)

    def test_boundary_ties_and_negative_scores(self):
        points=threshold_points([-3.,-3.,2.])
        self.assertEqual(len(points),3);self.assertIsNone(points[0]['threshold'])
        self.assertTrue(-3<points[1]['threshold']<=2);self.assertGreater(points[2]['threshold'],2)

    def test_equality_keeps_error_and_input_unchanged(self):
        r=answer('a');original=r.copy();out,suppressed=apply_threshold([r],{'a':2.},2.)
        self.assertEqual(out,[r]);self.assertEqual(suppressed,[]);self.assertEqual(r,original)

    def test_suppression_clears_error_fields_only(self):
        r=answer('a');out,suppressed=apply_threshold([r],{'a':1.},2.)
        d=json.loads(out[0]['answer']);self.assertEqual(suppressed,['a']);self.assertEqual(d['같은인물'],'예')
        for key in ['차이','종류','부위','소품']:self.assertEqual(d[key],'없음')
        self.assertEqual(json.loads(r['answer'])['종류'],'좌우')

    def test_original_normal_and_different_unchanged(self):
        records=[answer('n','없음'),answer('d','없음','아니오')]
        self.assertEqual(apply_threshold(records,{},999)[0],records)

    def test_invalid_is_not_converted_to_normal(self):
        r={'key':'bad','answer':'{','output_validation':{'status':'invalid_json'}}
        self.assertEqual(apply_threshold([r],{},999)[0],[r])

    def test_recall_loss_cannot_be_selected(self):
        normal=json.loads(answer('n','없음')['answer']);positive=json.loads(answer('p')['answer'])
        rows=[{'id':k,'metadata':{'assistant_target':gold,'acceptable_targets':[gold]}} for k,gold in [('n',normal),('p',positive)]]
        raw=[answer('n'),answer('p')]
        bad=summarize_thresholds(rows,raw,[{'key':'n','margin':3.},{'key':'p','margin':1.}])
        self.assertIsNone(bad['selected_candidate'])
        good=summarize_thresholds(rows,raw,[{'key':'n','margin':1.},{'key':'p','margin':3.}])
        self.assertEqual(good['selected_candidate'],'threshold_01')
        self.assertFalse(good['final_adoption'])


if __name__=='__main__':unittest.main()
