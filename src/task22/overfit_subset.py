"""기존 train에서 상충 입력을 제외한 4·4·4 진단 subset을 고정합니다."""
from collections import Counter, defaultdict
import hashlib
import json
from diagnose_lora_bias import choose_diverse

FIELDS = ('같은인물', '차이', '종류', '부위', '소품')


def input_signature(row):
    data=[row['metadata']['rendered_pixel_sha256'],row['messages'][0]]
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def target_set(row):
    return {tuple(a[k] for k in FIELDS) for a in row['metadata']['acceptable_targets']}


def select_subset(train):
    if any(r['metadata']['split']!='train' for r in train):
        raise ValueError('Train 외 입력이 포함됐습니다')
    same_inputs=defaultdict(list)
    for row in train:same_inputs[input_signature(row)].append(row)
    conflicts={k:[r['id'] for r in rows] for k,rows in same_inputs.items()
               if not set.intersection(*(target_set(r) for r in rows))}
    selected=[];seen=set()
    buckets=[('좌우',4,None),('생성소멸',4,None),('없음',1,'아니오'),('없음',3,'예')]
    for kind,count,identity in buckets:
        pool=[r for r in train if r['metadata']['assistant_target']['종류']==kind
              and (identity is None or r['metadata']['assistant_target']['같은인물']==identity)
              and input_signature(r) not in conflicts and input_signature(r) not in seen]
        chosen=choose_diverse(pool,count)
        selected+=chosen;seen.update(input_signature(r) for r in chosen)
    if len(selected)!=12 or len(seen)!=12:
        raise ValueError('서로 다른 입력12건을 확보하지 못했습니다')
    if Counter(r['metadata']['assistant_target']['종류'] for r in selected)!=Counter({'좌우':4,'생성소멸':4,'없음':4}):
        raise ValueError('4·4·4 구성이 아닙니다')
    return selected,conflicts


def manifest_rows(rows):
    return [{'id':r['id'],'input_sha256':input_signature(r),'image_sha256':r['metadata']['rendered_pixel_sha256'],
             'target':r['metadata']['assistant_target'],'acceptable_targets':r['metadata']['acceptable_targets'],
             'group_id':r['metadata']['group_id'],'work':r['metadata']['work'],'images':r['images']} for r in rows]


def reached_goal(score):
    return score['pairs']==12 and score['valid_for_reporting'] and score['structured_target_hits']==12
