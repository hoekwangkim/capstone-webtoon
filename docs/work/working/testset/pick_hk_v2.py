"""히어로킬러 시험셋 대상 고르기(사람 확인 단계 생략판, 일정표 2026-11-29 변경 규칙).
① 20회차를 seed "20261126|type"으로 섞어 앞 10 = 좌우, 나머지 = 생성소멸.
② 회차마다 prev가 있는 쌍을 (query piece, i) 순으로 정렬 → seed "20261126|히어로킬러/<ep>"로 섞음(make_hk_check.py와 같은 방식).
   첫 쌍 = 합성 대상, 그다음 쌍 중 합성 대상과 조각이 겹치지 않는 첫 쌍 = 차이 없음. 예비로 다음 후보 2개씩.
"""
import json, os, random, sys
import cv2, numpy as np
PAIRS = [sys.argv[1], sys.argv[2]]   # 새 쌍 폴더, 기존 end2end 폴더
OUT = sys.argv[3]
DATA = os.path.expanduser('~/Library/CloudStorage/GoogleDrive-<계정>/My Drive/캡디_웹툰 테스트/webtoon_data/히어로킬러')
EPS = ['ep005','ep015','ep027','ep040','ep056','ep068','ep080','ep093','ep108','ep120','ep132','ep144','ep156','ep168','ep180','ep192','ep204','ep216','ep228','ep240']
def load(ep):
    for d in PAIRS:
        p = os.path.join(d, f'pairs_히어로킬러_{ep}.jsonl')
        if os.path.exists(p): return [json.loads(l) for l in open(p, encoding='utf-8')]
    raise SystemExit('없음 ' + ep)
order = sorted(EPS); random.Random('20261126|type').shuffle(order)
lr = set(order[:10])
pcs = lambda r: {r['query']['piece'], r['prev']['piece']}
os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
def crop(img, a, pad=0.5):
    y0, y1 = a['y0'], a['y1']; piece = img[y0:y1].copy(); b = a['box']
    h, w = piece.shape[:2]; lw = max(3, w // 200)
    cv2.rectangle(piece, (b[0], b[1]), (b[2], b[3]), (40, 40, 255), lw)
    return piece
res = []
for ep in EPS:
    rows = [r for r in load(ep) if r['prev']]
    rows.sort(key=lambda r: (r['query']['piece'], r['query']['i']))
    random.Random(f'20261126|히어로킬러/{ep}').shuffle(rows)
    def nod_for(t, start):
        return next((r for r in rows[start:] if not (pcs(r) & pcs(t))), None)
    tgt = rows[0]; nod = nod_for(tgt, 1)
    backups = []
    for k in range(1, len(rows)):
        if len(backups) == 2: break
        if rows[k] is nod: continue
        backups.append(rows[k])
    img = cv2.imdecode(np.fromfile(os.path.join(DATA, ep, 'episode.png'), dtype=np.uint8), cv2.IMREAD_COLOR)
    def save(r, name):
        cv2.imwrite(os.path.join(OUT, 'images', f'{ep}_{name}_앞컷.png'), crop(img, r['prev']))
        cv2.imwrite(os.path.join(OUT, 'images', f'{ep}_{name}_검사컷.png'), crop(img, r['query']))
        return {k: r[k] for k in ('query', 'prev', 'dist')}
    entry = {'episode': ep, 'kind': '좌우' if ep in lr else '생성소멸', 'pairs_total': len(rows),
             'target': save(tgt, '합성대상'), 'nodiff': save(nod, '차이없음') if nod else None,
             'backups': [save(b, f'예비{j+1}') for j, b in enumerate(backups)]}
    res.append(entry); print(ep, entry['kind'], len(rows), 'nod' if nod else 'NO-NOD', flush=True)
json.dump({'rule': __doc__, 'type_order': order, 'episodes': res}, open(os.path.join(OUT, 'hk_selection_v2.json'), 'w'), ensure_ascii=False, indent=1)
