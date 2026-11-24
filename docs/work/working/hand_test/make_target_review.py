# 손 라벨 대상 인물 확인 페이지(그림 내장 단독 HTML)를 만든다. 계획서 「정한 것」 7번(대상 인물 지정).
# 그림마다 원본 조각에 대상 탐지 상자(빨강)와 같은 조각의 다른 인물 상자(회색)를 그려 보여 주고,
#   "물건을 쥔 사람이 한 명 / 여러 명 / 빨간 상자 안에 여러 명이라 대상 불명"을 묻는다. 여러 명이면 빨간 상자 인물의 손을 새로 묻는다.
#   기존 답·에이전트 답·회차는 넣지 않는다.
# 쓰는 법: python3 make_target_review.py <hand_test 폴더> <key.json> <webtoon_data/_no_error/사신소년_2부 폴더> <만들 html>
#   대상 그림 = labels/human_final.json의 가린 이름 전부(사람이 본 그림).
import base64, io, json, os, sys
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
HT, key_path, EPDIR, out = sys.argv[1:5]
final = json.load(open(os.path.join(HT, "labels", "human_final.json")))
key = json.load(open(key_path))
det = {}
for f in os.listdir(HT):
    if f.startswith("detect_ep") and f.endswith(".jsonl"):
        for line in open(os.path.join(HT, f)):
            r = json.loads(line); det[(f[9:12], r["piece"])] = r

names = sorted(final)
by_ep = {}
for h in names:
    e, pc, i = key[h].split("_"); by_ep.setdefault(e[1:], []).append((h, int(pc[1:]), int(i)))

imgs = {}
for ep, items in sorted(by_ep.items()):
    full = Image.open(os.path.join(EPDIR, f"ep{ep}", "episode.png")).convert("RGB")
    for h, pc, i in items:
        r = det[(ep, pc)]
        piece = full.crop((0, r["y0"], r["w"], r["y1"]))
        d = ImageDraw.Draw(piece)
        for p in r["persons"]:
            if p["i"] != i:
                d.rectangle(p["box"], outline=(150, 150, 150), width=4)
        x0, y0, x1, y1 = r["persons"][i]["box"]
        d.rectangle((x0, y0, x1, y1), outline=(255, 40, 30), width=8)
        m = int(0.35 * max(x1 - x0, y1 - y0))          # 대상 상자 둘레 여백만 남겨 그림을 줄인다
        ctx = piece.crop((max(0, x0 - m), max(0, y0 - m), min(piece.width, x1 + m), min(piece.height, y1 + m)))
        sc = min(1.0, 620 / ctx.width, 1000 / ctx.height)
        if sc < 1:
            ctx = ctx.resize((max(1, int(ctx.width * sc)), max(1, int(ctx.height * sc))), Image.LANCZOS)
        buf = io.BytesIO(); ctx.save(buf, "JPEG", quality=78)
        imgs[h] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    print("ep", ep, len(items), flush=True)

PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "target_review_page.html"), encoding="utf-8").read()
html = PAGE.replace("__NAMES__", json.dumps(names)).replace("__IMGS__", json.dumps(imgs))
open(out, "w", encoding="utf-8").write(html)
print(out, len(names), "장", round(os.path.getsize(out) / 1e6, 1), "MB")
