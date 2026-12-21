import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
D = Path("/Users/a/Library/CloudStorage/GoogleDrive-<계정>/My Drive/캡디_웹툰 테스트/webtoon_data")
J = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/e2e_heads_foldC_v2/judge_foldC_heads.jsonl")
OUT = Path(sys.argv[1])
rows = []
for x in J.read_text(encoding="utf-8").splitlines():
    if not x.strip(): continue
    r = json.loads(x)
    try: a = json.loads(r["answer"])
    except Exception: continue
    if a.get("차이") == "있음": rows.append((r, a))
print("yes", len(rows))
test = json.loads(Path("/Users/a/capstone-webtoon/docs/work/working/testset/real_44_testset.json").read_text(encoding="utf-8"))
gold = [(ln["episode"], ln["y"]) for ln in test["lines"]]
random.seed(20261211)
pick = random.sample(rows, 40)
pick.sort(key=lambda t: t[0]["key"])
H = 460
font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 22)
cache = {}
def ep(rel):
    if rel not in cache:
        cache.clear(); cache[rel] = Image.open(D / rel / "episode.png").convert("RGB")
    return cache[rel]
meta = []
tiles = []
for n, (r, a) in enumerate(pick, 1):
    full = ep(r["episode"])
    ims = []
    for side in ("prev", "query"):
        p = r[side]
        im = full.crop((0, p["y0"], full.width, p["y1"])).copy()
        dr = ImageDraw.Draw(im); x0, b0, x1, b1 = p["box"]
        dr.rectangle((x0, b0, x1, b1), outline=(255, 0, 0), width=6)
        im = im.resize((round(im.width * H / im.height), H)); ims.append(im)
    w = ims[0].width + ims[1].width + 20
    t = Image.new("RGB", (w, H + 34), "white")
    t.paste(ims[0], (0, 34)); t.paste(ims[1], (ims[0].width + 20, 34))
    ImageDraw.Draw(t).text((4, 2), f"#{n}  {r['key']}   [앞 컷 | 검사 컷]", fill="black", font=font)
    tiles.append(t)
    near = any(e == r["episode"] and (y[0] - 300 <= r["query"]["y1"] and r["query"]["y0"] <= y[1] + 300) for e, y in gold)
    meta.append({"n": n, "key": r["key"], "src": r["query"].get("src"), "gold_near": near,
                 "종류": a.get("종류"), "부위": a.get("부위"), "소품": a.get("소품"), "근거": a.get("근거")})
for g in range(0, 40, 4):
    ts = tiles[g:g+4]
    W = max(t.width for t in ts); Ht = sum(t.height for t in ts) + 10 * (len(ts) - 1)
    s = Image.new("RGB", (W, Ht), (200, 200, 200)); y = 0
    for t in ts: s.paste(t, (0, y)); y += t.height + 10
    s.save(OUT / f"g{g//4+1:02d}.jpg", quality=85)
(OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
from collections import Counter
print(Counter(m["종류"] for m in meta), sum(m["gold_near"] for m in meta))
