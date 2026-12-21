"""종류 recall과 전체 구조 정답, 정상·다른 인물 오탐을 구분합니다."""
from collections import Counter


def comparison_metrics(rows, score):
    targets = {r['id']: r['metadata']['assistant_target'] for r in rows}
    details = score['details']
    assert len(details) == len(targets) and {d['key'] for d in details} == targets.keys()
    normal = [d for d in details if targets[d['key']]['같은인물'] == '예' and d['gold'] == '없음']
    different = [d for d in details if targets[d['key']]['같은인물'] == '아니오']
    presence = [d for d in details if d['gold'] == '생성소멸']
    def errors(items):
        return sum(d['status'] == 'ok' and d['prediction'] in {'좌우', '생성소멸'} for d in items)
    return {
        'pairs': len(rows), 'valid_for_reporting': score['valid_for_reporting'],
        'structured_hits': score['structured_target_hits'],
        'normal_fp': errors(normal), 'normal_count': len(normal),
        'normal_structured_hits': sum(d['structured_target_correct'] for d in normal),
        'different_person_fp': errors(different), 'different_person_count': len(different),
        'different_person_structured_hits': sum(d['structured_target_correct'] for d in different),
        'presence_kind_hits': sum(d['status'] == 'ok' and d['prediction'] == '생성소멸' for d in presence),
        'presence_structured_hits': sum(d['structured_target_correct'] for d in presence),
        'presence_count': len(presence),
        'by_kind_structured': {k: {'hits': sum(d['gold'] == k and d['structured_target_correct'] for d in details),
                                  'count': sum(d['gold'] == k for d in details)} for k in ['좌우', '생성소멸', '없음']},
        'prediction_counts': dict(Counter(d['prediction'] for d in details)),
        'invalid_count': sum(d['status'] != 'ok' for d in details),
        'typed_micro': score['typed_micro'], 'diagnostics': score['diagnostics'],
    }
