"""인물 탐지 + CCIP 묶기 동작 확인. 개발용 회차(헬로, 굿바이 11화)만. 채점하지 않음."""
import sys, os, json, time
import numpy as np
from PIL import Image, ImageDraw
from imgutils.detect import detect_person, detect_faces, detect_heads
from imgutils.metrics import ccip_extract_feature, ccip_batch_differences, ccip_default_threshold, ccip_clustering

W = sys.argv[1]
cuts = sorted(os.listdir(f'{W}/cuts'))
for d in ('crops_person', 'crops_head', 'boxes', 'groups'):
    os.makedirs(f'{W}/out/{d}', exist_ok=True)
rows, crops = [], []
for c in cuts:
    im = Image.open(f'{W}/cuts/{c}').convert('RGB')
    lab = json.load(open(f'{W}/labels/L{c[1:8]}.json', encoding='utf-8'))
    n_label = lab['label']['character']['char_num']
    t = time.time(); P = detect_person(im); tp = time.time() - t
    t = time.time(); F = detect_faces(im); tf = time.time() - t
    t = time.time(); H = detect_heads(im); th = time.time() - t
    dr = im.copy(); d = ImageDraw.Draw(dr)
    for (box, _, s), col in [(x, 'red') for x in P] + [(x, 'blue') for x in H] + [(x, 'green') for x in F]:
        d.rectangle(box, outline=col, width=4)
    dr.save(f'{W}/out/boxes/{c[:8]}.jpg', quality=85)
    for kind, dets in (('person', P), ('head', H)):
        for i, (box, _, s) in enumerate(dets):
            name = f'{c[:8]}_{kind}{i}.jpg'
            im.crop(box).save(f'{W}/out/crops_{kind}/{name}', quality=90)
            crops.append(dict(kind=kind, cut=c[:8], name=name, box=list(map(int, box)), score=round(float(s), 3)))
    rows.append(dict(cut=c[:8], size=im.size, label_persons=n_label, person=len(P), head=len(H), face=len(F),
                     person_scores=[round(float(x[2]), 2) for x in P], sec=[round(tp, 2), round(tf, 2), round(th, 2)]))
    print(rows[-1], flush=True)

res = dict(cuts=rows, crops=crops, threshold=float(ccip_default_threshold()))
for kind in ('person', 'head'):
    cs = [x for x in crops if x['kind'] == kind]
    if len(cs) < 2: continue
    imgs = [Image.open(f"{W}/out/crops_{kind}/{x['name']}") for x in cs]
    t = time.time()
    feats = [ccip_extract_feature(i) for i in imgs]
    diff = ccip_batch_differences(feats)
    lab_o = ccip_clustering(feats, method='optics')
    lab_d = ccip_clustering(feats, method='dbscan')
    sec = round(time.time() - t, 1)
    same = (diff <= res['threshold'])
    res[kind] = dict(names=[x['name'] for x in cs], diff=np.round(diff, 3).tolist(),
                     optics=[int(v) for v in lab_o], dbscan=[int(v) for v in lab_d], sec=sec)
    print(kind, 'n', len(cs), 'sec', sec, 'optics', res[kind]['optics'], 'dbscan', res[kind]['dbscan'], flush=True)
    for x, g in zip(cs, lab_d):
        gd = f'{W}/out/groups/{kind}_dbscan_{"none" if g < 0 else g}'
        os.makedirs(gd, exist_ok=True)
        Image.open(f"{W}/out/crops_{kind}/{x['name']}").save(f"{gd}/{x['name']}")
    # 같은 crop을 다시 넣어 값이 같은지
    f2 = ccip_extract_feature(imgs[0])
    res[kind]['refeature_maxabs'] = float(np.abs(np.array(f2) - np.array(feats[0])).max())
json.dump(res, open(f'{W}/out/result.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
