"""기존 두 컷을 유지하고 세 번째 참고 시트만 추가합니다."""
from copy import deepcopy

SHEET_NOTE = '\n추가 참고: Picture 3은 Picture 1의 대상 인물을 위한 character sheet입니다. 얼굴과 고정된 외형을 참고해 인물을 비교하세요. 이 시트는 검사 컷의 정답이 아니며, 현재 의상·소품의 존재·행동·어느 손을 쓰는지가 항상 같아야 한다는 뜻이 아닙니다. 오류 판정은 Picture 1과 Picture 2의 장면을 위 기준에 따라 비교하세요.'
POLICY = {'version': 'sheet_context_v1', 'model': 'frozen_epoch20',
          'sheet_position': 3, 'source_images_unchanged': True,
          'sheet_scope': 'human_reviewed_face_sheet; validation_and_reserved_test_assets_removed',
          'uncovered': 'preserve_original_prediction; report_separately',
          'thresholds': {'좌우': 4.44, '생성소멸': 1.69},
          'new_likelihood_for_changed_inputs': True, 'threshold_tuning': False,
          'second_pass_verifier': False, 'training': False}


def with_sheet(user_messages):
    if len(user_messages) != 1 or user_messages[0]['role'] != 'user':
        raise ValueError('정답을 제외한 user 입력만 받습니다')
    content = user_messages[0]['content']
    if len(content) != 3 or [x['type'] for x in content] != ['image', 'image', 'text']:
        raise ValueError('기존 두 이미지와 prompt가 필요합니다')
    result = deepcopy(user_messages)
    result[0]['content'].insert(2, {'type': 'image'})
    result[0]['content'][-1]['text'] += SHEET_NOTE
    return result


def merge_covered(original, augmented, covered_ids):
    old = {r['key']: r for r in original}; new = {r['key']: r for r in augmented}
    if len(old) != len(original) or len(new) != len(augmented):
        raise ValueError('중복 pair ID')
    if len(covered_ids) != len(set(covered_ids)) or set(new) != set(covered_ids) or not set(new) <= set(old):
        raise ValueError('시트 연결 대상 누락·추가')
    if any(r.get('output_validation', {}).get('status') != 'ok' for r in [*original, *augmented]):
        raise ValueError('형식 실패를 정상으로 처리하지 않습니다')
    return [deepcopy(new.get(r['key'], r)) for r in original]
