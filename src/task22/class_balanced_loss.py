"""Train 종류 수만으로 example loss의 상대 기여도를 조정합니다."""
from collections import Counter
import math

CLASS_NAMES = frozenset(['좌우', '생성소멸', '없음'])


def class_balance_weights(labels):
    counts = Counter(labels)
    if set(counts) != CLASS_NAMES:
        raise ValueError('Train에 좌우·생성소멸·없음 세 종류가 모두 있어야 합니다')
    total = sum(counts.values())
    weights = {name: total / (len(CLASS_NAMES) * counts[name]) for name in sorted(CLASS_NAMES)}
    return dict(counts), weights


def scale_example_loss(loss, class_weight):
    """이미 token 정규화를 마친 scalar loss에 곱합니다. 다시 weight로 나누지 않습니다."""
    if loss.ndim != 0 or not math.isfinite(class_weight) or class_weight <= 0:
        raise ValueError('Scalar loss와 양의 유한 class weight가 필요합니다')
    return loss * class_weight
