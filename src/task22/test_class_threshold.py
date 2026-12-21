"""예측 종류에 따른 routing과 경계·보존 규칙을 확인합니다."""
from copy import deepcopy
import json
import math
import unittest
from apply_class_threshold import apply_class_threshold


def answer(key, kind='좌우', identity='예'):
    return {'key': key, 'answer': json.dumps({'같은인물': identity, '차이': '없음' if kind == '없음' else '있음',
            '종류': kind, '부위': '없음' if kind == '없음' else '손·팔', '소품': '없음', '근거': '검사'}, ensure_ascii=False),
            'output_validation': {'status': 'ok'}}


class ClassThresholdTest(unittest.TestCase):
    def setUp(self):
        self.thresholds = {'좌우': 4.44, '생성소멸': 1.69}

    def test_routing_uses_prediction_only(self):
        rows = [answer('lr'), answer('presence', '생성소멸')]
        out, audit = apply_class_threshold(rows, {'lr': 3., 'presence': 3.}, self.thresholds)
        self.assertEqual([json.loads(x['answer'])['종류'] for x in out], ['없음', '생성소멸'])
        self.assertEqual([x['threshold'] for x in audit], [4.44, 1.69])

    def test_equality_retains_and_below_suppresses(self):
        for kind, boundary in self.thresholds.items():
            out, audit = apply_class_threshold([answer('x', kind)], {'x': boundary}, self.thresholds)
            self.assertEqual(audit[0]['action'], 'retained')
            out, audit = apply_class_threshold([answer('x', kind)], {'x': math.nextafter(boundary, -math.inf)}, self.thresholds)
            self.assertEqual(audit[0]['action'], 'suppressed')

    def test_no_error_identity_and_invalid_unchanged(self):
        rows = [answer('normal', '없음'), answer('different', '없음', '아니오'), answer('bad')]
        rows[-1]['output_validation']['status'] = 'invalid_json'
        out, _ = apply_class_threshold(rows, {}, self.thresholds)
        self.assertEqual(out, rows)

    def test_no_mutation_and_provenance(self):
        rows = [answer('x')]; before = deepcopy(rows)
        out, _ = apply_class_threshold(rows, {'x': 0.}, self.thresholds)
        self.assertEqual(rows, before)
        self.assertEqual(out[0]['original_answer'], rows[0]['answer'])
        self.assertEqual(out[0]['routing_kind'], '좌우')
        self.assertEqual(out[0]['decision_source'], 'class_threshold_suppression')

    def test_bad_policy_missing_score_and_duplicate_rejected(self):
        for policy in [{'좌우': 4.44}, {'좌우': math.nan, '생성소멸': 1.69}, {'좌우': True, '생성소멸': 1.69}]:
            with self.assertRaises(ValueError): apply_class_threshold([], {}, policy)
        for scores in [{}, {'x': math.inf}]:
            with self.assertRaises(ValueError): apply_class_threshold([answer('x')], scores, self.thresholds)
        with self.assertRaises(ValueError): apply_class_threshold([answer('x'), answer('x')], {'x': 2.}, self.thresholds)


if __name__ == '__main__':
    unittest.main()
