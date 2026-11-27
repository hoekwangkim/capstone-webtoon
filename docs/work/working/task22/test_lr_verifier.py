"""2차 검증의 분기·보존·실패 처리를 확인합니다."""
import json
import unittest
from copy import deepcopy
from lr_verifier import build_prompt, rejection_reasons, routed_ids, apply_verification, validate_output


def proof(**changes):
    value = {'같은인물': '예', '비교대상': '검을 잡은 손', '기준좌우': '왼쪽', '검사좌우': '오른쪽',
             '양쪽에서확인': '예', '유지필요': '예', '정상변화설명': '불가능', '근거': '양쪽 그림에서 손을 확인했습니다.'}
    value.update(changes); return value


def answer(key, kind='좌우'):
    return {'key': key, 'answer': json.dumps({'같은인물': '예', '차이': '없음' if kind == '없음' else '있음',
            '종류': kind, '부위': '손·팔', '소품': '없음', '근거': '검을 잡은 손이 바뀌었습니다.'}, ensure_ascii=False),
            'image_sha256': ['a','b'], 'output_validation': {'status': 'ok'}}


def verification(key, **changes):
    return {'key': key, 'answer': json.dumps(proof(**changes), ensure_ascii=False), 'output_validation': {'status': 'ok'}}


class VerifierTest(unittest.TestCase):
    def test_all_conditions_needed(self):
        self.assertEqual(rejection_reasons(proof()), [])
        for field, value in [('같은인물','아니오'),('비교대상','확인불가'),('양쪽에서확인','확인불가'),('검사좌우','왼쪽'),('기준좌우','확인불가'),('유지필요','아니오'),('정상변화설명','가능')]:
            self.assertTrue(rejection_reasons(proof(**{field:value})), field)

    def test_routing_and_untouched_other_predictions(self):
        original=[answer('lr'),answer('presence','생성소멸'),answer('none','없음')]; before=deepcopy(original)
        self.assertEqual(routed_ids(original), ['lr'])
        out, decisions=apply_verification(original,[verification('lr', 정상변화설명='가능')])
        self.assertEqual(out[1:],original[1:]); self.assertEqual(original,before)
        parsed=json.loads(out[0]['answer']); self.assertEqual(parsed['같은인물'],'예')
        self.assertTrue(all(parsed[f]=='없음' for f in ['차이','종류','부위','소품']))
        self.assertEqual(out[0]['original_answer'],original[0]['answer'])

    def test_confirmation_retains_exact_answer(self):
        original=[answer('lr')]
        out,_=apply_verification(original,[verification('lr')]);self.assertEqual(out,original)

    def test_missing_extra_duplicate_and_invalid_abort(self):
        for records in [[],[verification('extra')],[verification('lr'),verification('lr')]]:
            with self.assertRaises(ValueError):apply_verification([answer('lr')],records)
        invalid=verification('lr');invalid['output_validation']['status']='token_limit'
        with self.assertRaises(ValueError):apply_verification([answer('lr')],[invalid])

    def test_schema_and_eos_failure_not_normal(self):
        text=json.dumps(proof(),ensure_ascii=False)
        self.assertEqual(validate_output(text,[1,2],[2])['status'],'ok')
        self.assertEqual(validate_output(text,[1],[2],budget=1)['status'],'token_limit')
        self.assertEqual(validate_output(text[:-1],[2],[2])['status'],'invalid_json')

    def test_prompt_contains_only_claim_not_id_or_gold(self):
        value=answer('SECRET_PAIR_ID');text=build_prompt(value['answer'])
        self.assertNotIn('SECRET_PAIR_ID',text)
        claim=json.loads(text.split('검증할 이전 판정(JSON 데이터):\n')[1])
        self.assertEqual(set(claim),{'부위','소품','근거'})

    def test_parser_allows_confirmation_and_uncertainty(self):
        from lmformatenforcer import JsonSchemaParser, CharacterLevelParserConfig
        from lr_verifier import schema
        alphabet=''.join(chr(i) for i in range(32,127))+''.join(chr(i) for i in range(0xAC00,0xD7A4))+'·'
        config=CharacterLevelParserConfig(alphabet=alphabet,max_consecutive_whitespaces=1,force_json_field_order=True)
        for value in [proof(),proof(같은인물='확인불가',비교대상='확인불가',기준좌우='확인불가',검사좌우='확인불가',양쪽에서확인='확인불가',유지필요='확인불가',정상변화설명='확인불가')]:
            parser=JsonSchemaParser(schema(),config)
            for char in json.dumps(value,ensure_ascii=False):
                self.assertIn(char,parser.get_allowed_characters());parser=parser.add_character(char)
            self.assertTrue(parser.can_end())

    def test_token_enforcer_cannot_end_inside_korean_minlength_string(self):
        import torch
        from lmformatenforcer import TokenEnforcerTokenizerData
        from lr_verifier import prefix_function
        value = proof(비교대상='바닥의 돌', 근거='바닥의 돌을 잡은 손입니다.')
        text = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
        chars = sorted(set(text + ''.join(chr(i) for i in range(32, 127))))
        token_ids = {char: i for i, char in enumerate(chars)}
        eos = len(chars)
        data = TokenEnforcerTokenizerData(
            [(i, char, False) for i, char in enumerate(chars)],
            lambda ids: ''.join(chars[i] for i in ids if i < eos),
            eos, False, eos + 1,
        )
        allow = prefix_function(data)
        sent = [eos]
        for index, char in enumerate(text):
            allowed = allow(0, torch.tensor(sent))
            self.assertNotIn(eos, allowed, f'미완성 JSON에서 EOS 허용: {text[:index]}')
            self.assertIn(token_ids[char], allowed)
            sent.append(token_ids[char])
        self.assertIn(eos, allow(0, torch.tensor(sent)))


if __name__=='__main__':unittest.main()
