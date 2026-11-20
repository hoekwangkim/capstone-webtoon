# 손 라벨 다른 날 다시 보기 페이지(그림 내장 단독 HTML, 화면 제목 「손 라벨 두 번째 확인」). 첫 최종 답 기준 층별 무작위 40장(R17·L13·unknown6·both4, seed 20261121), 순서 섞음, 이전 답·회차 없음.
# 쓰는 법: python3 make_recheck_day2.py <hand_test 폴더> <key.json> <crops 폴더> <만들 html> <표본 json>
import base64, json, os, random, sys
HT, key_path, crops, out, sample_out = sys.argv[1:6]
sys.path.insert(0, HT)
from make_hand_review import PAGE
SEED, N = 20261121, {"R": 17, "L": 13, "unknown": 6, "both": 4}
final = json.load(open(os.path.join(HT, "labels", "human_final.json"))); key = json.load(open(key_path))
rng = random.Random(SEED); pick = []
for lab, n in N.items():
    pick += rng.sample(sorted(h for h, v in final.items() if v == lab), n)
rng.shuffle(pick)
json.dump({"seed": SEED, "strata": N, "note": "같은 사람이 다른 날 다시 보기. 답은 넣지 않음", "sample": pick}, open(sample_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
imgs = {}
for h in pick:
    ep, piece, person = key[h].split("_")
    imgs[h] = "data:image/jpeg;base64," + base64.b64encode(open(os.path.join(crops, f"_no_error_사신소년_2부_ep{ep[1:]}", f"{piece}_{person}.jpg"), "rb").read()).decode()
page = (PAGE.replace("<title>손 라벨 확인</title>", "<title>손 라벨 두 번째 확인</title>").replace("<h1>손 라벨 확인</h1>", "<h1>손 라벨 두 번째 확인</h1>")
        .replace('const LS = "handreview-answers";', 'const LS = "handreview-second";').replace("im.src = `img/${c}.jpg`;", "im.src = IMGS[c];")
        .replace("<script>\nconst CUTS", "<script>const IMGS=" + json.dumps(imgs) + ";</script>\n<script>\nconst CUTS"))
assert "IMGS[c]" in page and "handreview-second" in page and "const IMGS=" in page
head = '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>'
open(out, "w", encoding="utf-8").write(head + page.replace("__DATA__", json.dumps(pick)) + "</body></html>")
print(out, len(pick), round(os.path.getsize(out) / 1e6, 1), "MB")
