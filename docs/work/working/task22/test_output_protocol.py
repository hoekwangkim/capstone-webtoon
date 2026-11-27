"""형식 제약이 label을 정답으로 고치지 않고 잘린 출력을 거부하는지 검사합니다."""
import json
import unittest

from lmformatenforcer import JsonSchemaParser, CharacterLevelParserConfig
from output_protocol import schema, validate_output
from evaluate import prediction


def body(**updates):
    value = {"같은인물": "예", "차이": "있음", "종류": "좌우", "부위": "얼굴",
             "소품": "없음", "근거": "위치가 바뀌었습니다."}
    value.update(updates)
    return value


class OutputProtocolTests(unittest.TestCase):
    def text(self, value):
        return json.dumps(value, ensure_ascii=False)

    def test_all_class_choices_remain_available(self):
        for kind in ("좌우", "생성소멸", "없음"):
            text = self.text(body(종류=kind, 차이="없음" if kind == "없음" else "있음"))
            self.assertEqual(validate_output(text, [1, 2], [2])["status"], "ok")
            self.assertEqual(prediction({"answer": text})[0], kind)

    def test_contradictory_fields_rejected(self):
        for value in (body(차이="없음"), body(같은인물="아니오"), body(종류="색속성")):
            self.assertEqual(validate_output(self.text(value), [1, 2], [2])["status"], "invalid_schema")

    def test_reason_limit_and_escaping(self):
        for reason, expected in [("가" * 80, "ok"), ("가" * 81, "invalid_schema"), ('"인용"과 \\ 기호', "ok")]:
            self.assertEqual(validate_output(self.text(body(근거=reason)), [1, 2], [2])["status"], expected)

    def test_no_partial_json_repair(self):
        text = self.text(body())[:-1]
        self.assertEqual(validate_output(text, [1, 2], [2])["status"], "invalid_json")

    def test_tiny_budget_cannot_pass(self):
        validation = validate_output(self.text(body()), [1], [2], budget=1)
        self.assertEqual(validation["status"], "token_limit")
        self.assertEqual(prediction({"answer": self.text(body()), "output_validation": validation})[1], "token_limit")

    def test_missing_eos_and_eos_on_last_step(self):
        text = self.text(body())
        self.assertEqual(validate_output(text, [1], [2], budget=2)["status"], "missing_eos")
        self.assertEqual(validate_output(text, [1, 2], [2], budget=2)["status"], "ok")

    def test_missing_extra_and_nonstring_fields_rejected(self):
        value = body(); del value["근거"]
        for invalid in (value, body(extra="x"), body(소품=3)):
            self.assertEqual(validate_output(self.text(invalid), [1, 2], [2])["status"], "invalid_schema")
        self.assertEqual(prediction({"answer": None})[1], "invalid_json")

    def test_parser_accepts_korean_and_stops_long_reason(self):
        alphabet = ''.join(chr(i) for i in range(32, 127)) + ''.join(chr(i) for i in range(0xAC00, 0xD7A4)) + '·'
        config = CharacterLevelParserConfig(alphabet=alphabet, max_consecutive_whitespaces=1, force_json_field_order=True)
        for value in (body(), body(같은인물="아니오", 차이="없음", 종류="없음", 부위="없음"), body(종류="생성소멸")):
            parser = JsonSchemaParser(schema(), config)
            for c in self.text(value):
                self.assertIn(c, parser.get_allowed_characters())
                parser = parser.add_character(c)
            self.assertTrue(parser.can_end())
        parser = JsonSchemaParser(schema(), config)
        prefix = self.text(body(근거="가" * 80))[:-2]
        for c in prefix:
            self.assertIn(c, parser.get_allowed_characters())
            parser = parser.add_character(c)
        self.assertNotIn("가", parser.get_allowed_characters())
        self.assertIn('"', parser.get_allowed_characters())


if __name__ == "__main__":
    unittest.main()
