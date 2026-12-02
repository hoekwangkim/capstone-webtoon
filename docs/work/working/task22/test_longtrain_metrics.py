"""종류만 맞힌 답과 구조 정답, 서로 다른 정상 집계를 검사합니다."""
import unittest
from longtrain_metrics import comparison_metrics


class LongtrainMetricsTest(unittest.TestCase):
    def example(self, invalid=False):
        rows = [{'id': str(i), 'metadata': {'assistant_target': {'같은인물': identity, '종류': kind}}}
                for i, (identity, kind) in enumerate([('예','없음'),('아니오','없음'),('예','생성소멸'),('예','생성소멸')])]
        details = [{'key':str(i),'gold':r['metadata']['assistant_target']['종류'], 'prediction':p,
                    'structured_target_correct':correct, 'status':'invalid_json' if invalid and i==0 else 'ok'}
                   for i,(r,p,correct) in enumerate(zip(rows,['좌우','없음','생성소멸','생성소멸'],[False,True,False,True]))]
        score = {'details':details,'structured_target_hits':2,'valid_for_reporting':not invalid,'typed_micro':{},'diagnostics':{}}
        return rows, score

    def test_normal_and_different_person_are_separate(self):
        m = comparison_metrics(*self.example())
        self.assertEqual((m['normal_fp'],m['normal_count']),(1,1))
        self.assertEqual((m['different_person_fp'],m['different_person_count']),(0,1))

    def test_type_recall_is_not_structure_recall(self):
        m = comparison_metrics(*self.example())
        self.assertEqual((m['presence_kind_hits'],m['presence_structured_hits'],m['presence_count']),(2,1,2))

    def test_invalid_is_not_silently_a_correct_normal(self):
        m = comparison_metrics(*self.example(invalid=True))
        self.assertEqual(m['invalid_count'],1)
        self.assertEqual(m['normal_structured_hits'],0)
        self.assertFalse(m['valid_for_reporting'])

    def test_missing_id_rejected(self):
        rows,score=self.example();score['details']=score['details'][:-1]
        with self.assertRaises(AssertionError):comparison_metrics(rows,score)


if __name__ == '__main__':unittest.main()
