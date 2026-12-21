"""판단 field 값만 가중하고 기존 assistant mask를 보존합니다."""
import torch
from diagnose_lora_bias import field_groups

DECISION_FIELDS = frozenset(['같은인물','차이','종류','부위','소품'])
DECISION_WEIGHT = 5.0


def token_weights(processor, row, batch, multiplier=DECISION_WEIGHT):
    if multiplier < 1:
        raise ValueError('판단 가중치는 1 이상이어야 합니다')
    categories = field_groups(processor,row,batch)
    mask = batch['labels'] != -100
    weights = torch.zeros_like(batch['labels'],dtype=torch.float32)
    weights[mask] = torch.tensor([multiplier if c in DECISION_FIELDS else 1.0 for c in categories])
    if torch.any((weights>0) != mask):
        raise ValueError('가중치와 assistant mask가 다릅니다')
    return weights,categories


def weighted_causal_loss(logits, labels, weights):
    """다음 token 예측의 가중 평균입니다. Prompt/image token은 제외합니다."""
    if logits.shape[:2] != labels.shape or weights.shape != labels.shape:
        raise ValueError('Logits/label/weight 길이가 다릅니다')
    labels=labels[:,1:]
    weights=weights[:,1:]
    mask=labels!=-100
    if torch.any(weights[~mask]!=0) or torch.any(weights[mask]<=0) or not mask.any():
        raise ValueError('Supervised token 가중치가 잘못됐습니다')
    # 실제 assistant 위치만 float32로 계산해 불필요한 전체 vocabulary 복사를 줄입니다.
    values=torch.nn.functional.cross_entropy(logits[:,:-1,:][mask].float(),labels[mask],reduction='none')
    selected=weights[mask].float()
    return (values*selected).sum()/selected.sum()
