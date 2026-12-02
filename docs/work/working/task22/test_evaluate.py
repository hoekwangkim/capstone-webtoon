"""잘못된 종류·범위 밖 답·누락 때문에 점수가 부풀지 않는지 검증합니다."""
import json
import tempfile
import unittest
from pathlib import Path

from evaluate import evaluate, prediction, read_rows
from run_baseline import preflight, resolve


def answer(key, code="없음", **extra):
    body = {"같은인물": "예", "차이": "없음" if code == "없음" else "있음", "종류": code,
            "부위": "손·팔" if code != "없음" else "없음", "소품": "없음", "근거": "시험용 답"}
    body.update(extra)
    return {"key": key, "answer": json.dumps(body, ensure_ascii=False)}


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"key": "e1", "group": "error", "code": "좌우", "part": "손·팔"},
                     {"key": "e2", "group": "error", "code": "생성소멸", "part": "소품"},
                     {"key": "n1", "group": "nodiff"}]

    def test_perfect(self):
        result = evaluate(self.rows, [answer("e1", "좌우"), answer("e2", "생성소멸"), answer("n1")])
        self.assertEqual(result["typed_micro"]["f1"], 1)
        self.assertEqual(result["typed_micro"]["recall_fraction"], "2/2")

    def test_wrong_kind_counts_false_positive_and_false_negative(self):
        r = evaluate(self.rows, [answer("e1", "생성소멸"), answer("e2", "좌우"), answer("n1")])
        self.assertEqual(r["binary"]["f1"], 1)
        self.assertEqual((r["typed_micro"]["tp"], r["typed_micro"]["fp"], r["typed_micro"]["fn"]), (0, 2, 2))

    def test_false_positive_and_denominators(self):
        r = evaluate(self.rows, [answer("e1", "좌우"), answer("e2"), answer("n1", "좌우")])
        self.assertEqual(r["typed_micro"]["precision_fraction"], "1/2")
        self.assertEqual(r["typed_micro"]["recall_fraction"], "1/2")

    def test_out_of_scope_is_not_a_detection(self):
        r = evaluate(self.rows, [answer("e1", "색속성"), answer("e2", "색속성"), answer("n1", "색속성")])
        self.assertEqual(r["binary"]["tp"], 0)
        self.assertEqual(r["binary"]["fp"], 0)
        self.assertEqual(r["diagnostics"]["out_of_scope"], 3)

    def test_malformed_answer_is_explicit(self):
        for text in ("[]", "null", "틀린 답", '{"종류":"좌우"}'):
            with self.subTest(text=text):
                r = evaluate(self.rows, [{"key": "e1", "answer": text}, answer("e2"), answer("n1")])
                self.assertFalse(r["valid_for_reporting"])

    def test_inconsistent_schema(self):
        self.assertEqual(prediction(answer("e1", "좌우", 차이="없음"))[1], "inconsistent_schema")
        self.assertEqual(prediction(answer("e1", "좌우", 같은인물="아니오"))[1], "inconsistent_schema")

    def test_incomplete_or_extra_answers_rejected(self):
        for answers in ([answer("e1")], [answer("e1"), answer("e2"), answer("n1"), answer("other")]):
            with self.assertRaises(ValueError):
                evaluate(self.rows, answers)

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.rows, [answer("e1"), answer("e1"), answer("n1")])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jsonl"
            p.write_text('\n'.join(json.dumps(answer("same")) for _ in range(2)))
            with self.assertRaises(ValueError):
                read_rows(p)

    def test_parting_is_separate(self):
        rows = self.rows + [{"key": "p1", "group": "parting"}]
        r = evaluate(rows, [answer("e1"), answer("e2"), answer("n1"), answer("p1", "좌우")])
        self.assertEqual(r["main_pairs"], 3)
        self.assertEqual(r["typed_micro"]["tp"], 0)
        self.assertEqual(r["parting"], {"pairs": 1, "typed_hits": 1})

    def test_permutation_is_reproducible(self):
        answers = [answer("e1", "좌우"), answer("e2"), answer("n1", "좌우")]
        self.assertEqual(evaluate(self.rows, answers)["permutation_reference"], evaluate(self.rows, answers)["permutation_reference"])

    def test_execution_error_invalidates_report(self):
        r = evaluate(self.rows, [{"key": "e1", "error": "OOM"}, answer("e2"), answer("n1")])
        self.assertFalse(r["valid_for_reporting"])

    def test_unicode_paths_and_parent_escape(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "가").mkdir()
            (Path(d) / "가" / "episode.png").touch()
            self.assertTrue(resolve(d, "가/episode.png").is_file())
            with self.assertRaises(ValueError):
                resolve(d, "../outside")
            side = {"kind": "piece", "episode": "가"}
            self.assertEqual(preflight(d, [{"prev": side, "query": side}]), {"pairs": 1, "source_files": 1})


if __name__ == "__main__":
    unittest.main()
