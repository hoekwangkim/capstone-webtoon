"""원래 좌우 경고의 근거를 재검증하고 확인된 경고만 유지합니다."""
from copy import deepcopy
import json
import os
from pathlib import Path
from jsonschema import Draft202012Validator

MAX_NEW_TOKENS = 1024
POLICY = {'version': 'lr_verifier_v1', 'routing': 'class_threshold_output_predicted_left_right',
          'class_thresholds': {'좌우': 4.44, '생성소멸': 1.69},
          'original_images_unchanged': True, 'same_frozen_adapter': True,
          'claim_source': 'original_model_body_prop_reason_not_gold',
          'retain_rule': 'same_identity_and_target_and_both_visible_and_opposite_anatomical_sides_and_continuity_required_and_no_normal_explanation',
          'invalid_policy': 'abort_comparison_not_count_as_normal',
          'non_left_right_unchanged': True, 'no_new_error_or_reclassification': True}


def schema():
    tri = {'type': 'string', 'enum': ['예', '아니오', '확인불가']}
    side = {'type': 'string', 'enum': ['왼쪽', '오른쪽', '확인불가']}
    fields = {'같은인물': tri, '비교대상': {'type': 'string', 'minLength': 1, 'maxLength': 24},
              '기준좌우': side, '검사좌우': side, '양쪽에서확인': tri, '유지필요': tri,
              '정상변화설명': {'type': 'string', 'enum': ['가능', '불가능', '확인불가']},
              '근거': {'type': 'string', 'minLength': 1, 'maxLength': 120}}
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def build_prompt(original_answer):
    value = json.loads(original_answer)
    claim = {k: value[k] for k in ['부위', '소품', '근거']}
    return Path(__file__).with_name('lr_verifier_prompt.txt').read_text().rstrip() + '\n' + json.dumps(claim, ensure_ascii=False)


def validate_output(text, ids, eos, budget=MAX_NEW_TOKENS):
    ended = bool(ids and ids[-1] in eos)
    try:
        status = 'ok' if Draft202012Validator(schema()).is_valid(json.loads(text)) else 'invalid_schema'
    except (ValueError, TypeError):
        status = 'invalid_json'
    if not ended: status = 'token_limit' if len(ids) >= budget else 'missing_eos'
    return {'status': status, 'ended_with_eos': ended, 'hit_token_limit': len(ids) >= budget and not ended}


def prefix_function(tokenizer_data):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
    os.environ['LMFE_MAX_CONSECUTIVE_WHITESPACES'] = '1'
    os.environ['LMFE_STRICT_JSON_FIELD_ORDER'] = 'true'
    # minLength의 문자 집합은 parser 생성 때 저장되므로 tokenizer와 먼저 맞춥니다.
    config = CharacterLevelParserConfig(alphabet=tokenizer_data.tokenizer_alphabet,
                                       max_consecutive_whitespaces=1,
                                       force_json_field_order=True)
    return build_transformers_prefix_allowed_tokens_fn(tokenizer_data, JsonSchemaParser(schema(), config))


def rejection_reasons(value):
    Draft202012Validator(schema()).validate(value)
    conditions = {'same_identity': value['같은인물'] == '예',
                  'target_identified': value['비교대상'].strip() not in {'', '없음', '확인불가'},
                  'both_visible': value['양쪽에서확인'] == '예',
                  'opposite_anatomical_sides': {value['기준좌우'], value['검사좌우']} == {'왼쪽', '오른쪽'},
                  'continuity_required': value['유지필요'] == '예',
                  'normal_change_excluded': value['정상변화설명'] == '불가능'}
    return [k for k, ok in conditions.items() if not ok]


def routed_ids(answers):
    result = []
    for record in answers:
        if record.get('output_validation', {}).get('status', 'ok') != 'ok':
            raise ValueError('유효하지 않은 1차 판정으로 비교하지 않습니다')
        value = json.loads(record['answer'])
        if value['같은인물'] == '예' and value['차이'] == '있음' and value['종류'] == '좌우': result.append(record['key'])
    if len({r['key'] for r in answers}) != len(answers): raise ValueError('1차 ID 중복')
    return result


def apply_verification(answers, verifications):
    expected = set(routed_ids(answers))
    actual = {r['key']: r for r in verifications}
    if len(actual) != len(verifications) or actual.keys() != expected:
        raise ValueError('2차 검증 대상 누락·중복·추가')
    result, decisions = [], []
    for source in answers:
        record = deepcopy(source); key = source['key']
        if key not in actual:
            result.append(record); continue
        verification = actual[key]
        if verification['output_validation']['status'] != 'ok':
            raise ValueError('유효하지 않은 2차 출력을 정상으로 처리하지 않습니다')
        value = json.loads(verification['answer']); reasons = rejection_reasons(value)
        decisions.append({'key': key, 'action': 'suppressed' if reasons else 'retained', 'rejection_reasons': reasons})
        if reasons:
            parsed = json.loads(source['answer'])
            parsed.update({'차이': '없음', '종류': '없음', '부위': '없음', '소품': '없음',
                           '근거': '2차 검증에서 좌우 오류의 필수 근거가 확인되지 않아 경고를 보류했습니다.'})
            record = {'key': key, 'answer': json.dumps(parsed, ensure_ascii=False),
                      'image_sha256': source['image_sha256'], 'original_answer': source['answer'],
                      'verification_answer': verification['answer'], 'rejection_reasons': reasons,
                      'decision_source': 'lr_second_pass_suppression',
                      'output_validation': {'status': 'ok', 'origin': 'schema_valid_postprocessing_not_generation'}}
        result.append(record)
    return result, decisions
