"""사전에 고정한 시트 train12건만 선택합니다."""
from collections import Counter,defaultdict
from overfit_subset import input_signature,target_set

def select_sheet_overfit(train,ids):
    if len(ids)!=12 or len(set(ids))!=12 or any(r['metadata']['split']!='train' for r in train):raise ValueError('train12 외 입력 또는 중복 ID')
    byid={r['id']:r for r in train}
    if len(byid)!=len(train) or not set(ids)<=set(byid):raise ValueError('ID 누락 또는 중복')
    rows=[byid[k] for k in ids]
    if any(len(r['images'])!=3 for r in rows):raise ValueError('선택한 모든 pair에 시트가 필요합니다')
    if Counter(r['metadata']['assistant_target']['종류'] for r in rows)!=Counter({'좌우':4,'생성소멸':4,'없음':4}):raise ValueError('4/4/4 구성 불일치')
    negative=[r['metadata']['assistant_target']['같은인물'] for r in rows if r['metadata']['assistant_target']['종류']=='없음']
    if Counter(negative)!=Counter({'예':3,'아니오':1}):raise ValueError('정상3/다른인물1 구성 불일치')
    grouped=defaultdict(list)
    for r in train:grouped[input_signature(r)].append(r)
    if len({input_signature(r) for r in rows})!=12:raise ValueError('같은 입력 중복')
    for r in rows:
        if not set.intersection(*(target_set(x) for x in grouped[input_signature(r)])):raise ValueError('동일 입력의 상충 정답')
    return rows
