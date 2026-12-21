"""데모 페이지(demo.html)를 만든다. 실제 컷이 들어가므로 만들어진 demo.html은 git에 넣지 않는다.
쓰는 법: python make_demo.py --fold3 <fold3_v2 폴더> --webtoon <webtoon_data 폴더> --judge <judge_foldC_heads.jsonl>
  (--score를 주지 않으면 --judge와 같은 폴더의 score_foldC_heads.json을 읽는다.)

화면 1 · 회차 분석 — 회차 한 편이 들어가 쌍이 만들어지는 과정(컷 분할 → 인물 탐지 → 같은 인물 짝짓기 → 모델 판정).
- 회차 전체를 여러 줄로 펼친 그림(sheet) 위에 회차 전체의 인물 box·짝·「차이 있음」 답을 그린다.
  줄 경계에 걸친 box는 중심이 있는 줄에 넣고 그 줄 안으로 자른다. 정답 오류 위치는 ../testset/real_44_testset.json의 y.
- 44교시 생존 수업 9화. fold C 모델 + 머리 탐지기로 실제로 돌린 회차 전체 pipeline의 저장 결과를 다시 보여 준다.
- 인물 box와 짝: ../fold3/e2e_heads/pairs_*.jsonl, 모델 답: --judge, 13회차 합계: --score.
- 화면에 그리는 구간은 컷 84~87(인물이 또렷하고 box가 겹치지 않는 구간)이다. 이 구간의 3쌍은 손대지 않고 그대로 쓴다
  (컷 85의 인물이 컷 84의 다른 인물과 짝지어진 것도 pipeline이 낸 그대로다).
  컷 88부터는 웹툰 대사가 화면에서 가장 큰 글씨가 되어 자막을 가리므로 넣지 않는다(2026-12-18).
- 정답 오류가 있는 컷은 따로 확대해 보여 준다(goldcut): 그 컷에서 모델이 「차이 있음」이라고 한 인물 box와 답의 종류·부위, 정답지의 높이 범위와 종류·부위.
- 숫자(컷·인물·쌍·「있음」)는 구간이 아니라 회차 전체 값이다. 이 구간에는 「있음」 답이 없어서 구간 값만 보이면 결과가 좋아 보인다.

화면 2 · 쌍 단위 검수 — 범위를 좁혀 검증한 쌍 단위 판정.
- 쌍: ../fold3/fold3_scores_v3.json(최종 모델 fold3_base_v1, 286쌍 채점)에서 시험 묶음 C의 8쌍을 고정해 쓴다.
  화면 1과 같은 fold C 모델의 답이다. 44교시 생존 수업 7쌍 + 하렘의 남자들 1쌍.
  찾음 1 · 오탐 2 · 놓침 2 · 정상 3(fold C 전체 비율 10 · 18 · 21 · 52에 가깝게). 44교시에는 모델이 찾은 쌍이 없어서
  찾은 쌍 하나만 같은 묶음의 다른 작품(합성 오류)에서 가져왔고, 근거까지 정답과 맞은 쌍(hit.근거)으로 골랐다.
  44교시의 놓친 2쌍은 실제 오류다. t44_nodiff_n27은 9화 컷 89~90의 쌍이다.
- 그림: eval_C/images의 렌더 그림(모델이 실제로 본 그림, 빨간 box 포함).
- 쌍마다 작품 이름을 화면에 적는다(한 쌍은 다른 작품이므로).

영상에만 나오는 화면(자동 재생) — 제작 과정 카드, 퀴즈, 실제 오류 두 쌍, 사용 전, 회차 13개의 합계, 판정 모델, 실제 오류를 짚은 예(배낭), 마무리.
- 퀴즈는 화면 2의 놓친 쌍 t44_error_81과 같은 오류다. 빨간 box가 없는 원본 컷을 쓰고, 손 위치는 ../fold3/s6_roi_labels.json(사람이 확인)이다.
- 제작 과정 카드의 콘티·선화는 완성 컷을 바꿔 만든 연출용 그림이다(make_stages.py). 실제 작업 파일이 아니므로 화면에 「연출 화면」이라고 적는다.
- 배낭(44교시 2화, 정답지 83번)은 화면 1·2의 fold C 모델이 아니라 **앞서 422쌍으로 학습한 모델**의 답이다(--bag). 사람이 고른 두 컷을 넣은 시험이고,
  회차 전체를 자동으로 돌렸을 때는 이 쌍을 맞히지 못했다. 같은 방식의 세 학습은 모두 같은 답이지만 다른 방식으로 학습한 모델 중에는 놓친 것도 있다.
- 원본 컷은 src_v5/(git 제외)에 둔다.
"""
import argparse
import base64
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

Image.MAX_IMAGE_PIXELS = None   # 회차 그림은 세로로 12만 px가 넘는 한 장이다

HERE = Path(__file__).resolve().parent
FOLD3 = HERE.parent / "fold3"
# (id, 기대 분류) — 분류가 채점 파일과 다르면 멈춘다
PICK = [("synth_S060_E", "TP"), ("t44_nodiff_n19", "FP"), ("t44_error_81", "FN"), ("t44_nodiff_n27", "TN"),
        ("t44_nodiff_n05", "FP"), ("t44_nodiff_n09", "TN"), ("t44_error_95", "FN"), ("t44_nodiff_n12", "TN")]
PICK_FOLD = "C"
EP_WORK, EP_NO, EP_PIECES = "44교시 생존 수업", 9, (84, 87)
STRIP_W = 420
BRING = (119, 0)   # 영상에서 「앞 컷을 데려오는」 예로 쓸 자동 짝(검사 컷 번호, 그 컷의 몇 번째 인물). 앞 컷은 33컷 전이고 두 컷 모두 대사가 없다. 눈으로 같은 인물임을 확인했다(2026-12-19)
# 회차 전체 채점에서 「찾은 줄」은 같은 높이에 종류가 같은 「있음」 답이 하나라도 있으면 세는 값이라, 오류를 맞혔다는 뜻이 아니다.
# 화면에는 「정답을 맞힌 답」을 적는다: 찾은 줄 중 부위까지 맞은 줄(found_part_ok)에서, 사람이 다른 인물에 대한 답으로 확인한 줄을 뺀다.
# 81번 줄은 fold3/README.md 「회차 전체 시험 결과」에 다른 인물(L81_1)에 대한 답으로 기록돼 있다.
# (score 파일의 found_by_target_person은 이 채점 모드에서 계산되지 않는 칸이라 쓰지 않는다.)
OTHER_PERSON_ROWS = {81}
SHEET_CW, SHEET_H, SHEET_GAP, SHEET_BG = 52, 600, 8, (13, 14, 17)   # 줄 너비·줄 높이·줄 간격(px), 배경색(틀의 --bg와 같게)


INTRO_ID = "t44_error_81"
# 도입에서 확대할 자리(원본 컷 px: 가운데 x, 가운데 y, 높이)와 엄지 위치. 확대 자리는 사람이 확인한 손 좌표를 포함해야 한다(아래 assert).
# 엄지 위치는 확대한 그림을 눈으로 보고 적었다. 정답지의 「왼손이어야 하는 위치 → 오른손 형태」와 맞는다.
# 누구의 어느 손인지 보이도록 목·어깨까지 넣는다(두 컷의 크기 비 약 2.23에 맞춘 높이). 오른쪽 끝은 그림의 흰 테두리 안쪽이다.
INTRO_VIEW = [(805, 632, 215), (385, 297, 96)]
INTRO_THUMB = [(849, 605), (431, 302)]
INTRO_WIDE = [(474, 590, 790), (236, 279, 354)]   # 퀴즈를 낼 때 보여 줄 넓은 자리(두 컷의 같은 범위)
SRC = HERE / "src_v5"
# 퀴즈 정답에서 두 컷을 같은 자리에 겹쳐 번갈아 보여 준다. 오류 컷 → 정상 컷 좌표로 옮기는 행렬(SIFT로 맞춘 값, 손 자리는 빼고 맞춤)과 보여 줄 범위(정상 컷 px)
BLINK_M = [[2.1484, 0.0036, 0.0496], [0.0010, 2.1223, 0.0288]]
BLINK_BOX = (110, 390, 946, 830)
# 실제 오류 소개와 배낭: 그림마다 보여 줄 자리(가운데 x, 가운데 y, 높이)와 동그라미(가운데 x, y, 반지름, 점선 여부). 확대한 그림을 눈으로 보고 적었다.
# 손 두 장은 앞뒤 컷이 아니라 같은 컷의 두 판이다. 화면에 「앞 컷」「뒤 컷」이라고 적지 않는다.
CASES = {
    "button": {"work": "44교시 생존 수업", "no": 34, "row": 95, "ratio": 1.2,
               "cuts": [("button_0.png", (300, 470, 190), (306, 481, 13, False)), ("button_1.png", (225, 265, 150), (229, 279, 9, True))]},
    "hand": {"work": "44교시 생존 수업", "no": 9, "row": 87, "ratio": 1.2,
             "cuts": [("hand_0.png", (160, 546, 236), (240, 600, 30, False)), ("hand_1.png", (273, 538, 455), (85, 631, 56, False))]},
    "bag": {"work": "44교시 생존 수업", "no": 2, "row": 83, "ratio": 0.8,
            "cuts": [("bag_0.png", (235, 445, 460), (272, 525, 62, True)), ("bag_1.png", (454, 840, 590), (418, 972, 118, False))]},
}
STAGES = [("콘티", "conti.jpg"), ("선화", "line.jpg"), ("채색", "color.jpg"), ("검수", "color.jpg"), ("수정", "color.jpg"), ("업로드", "color.jpg")]
BG = (13, 14, 17)
BEFORE_Y, BEFORE_W = (1400, 8300), 400   # 사용 전 화면에서 내려 볼 구간(회차 px)과 화면 너비


def uri(im, q=85):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def load(path, max_h=620):
    im = Image.open(path).convert("RGB")
    if im.height > max_h:
        im = im.resize((round(im.width * max_h / im.height), max_h))
    return im


def thumb(im, size=80):
    s = min(im.size)
    left, top = (im.width - s) // 2, 0   # 위쪽(얼굴)이 보이게 위에서 자른다
    return im.crop((left, top, left + s, top + s)).resize((size, size))


def review_pairs(bundle):
    rows = {r["id"]: r for r in json.loads((FOLD3 / "fold3_scores_v3.json").read_text(encoding="utf-8"))["rows"]}
    metas = {}
    ev = bundle / f"eval_{PICK_FOLD}"
    for line in (ev / "t44.metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            m = json.loads(line)
            metas[m["id"]] = m
    pairs = []
    for pid, want in PICK:
        r, m = rows[pid], metas[pid]
        ans = json.loads(r["answer"])
        pos, err = ans["차이"] == "있음", r["group"] == "error"
        cat = ("TP" if pos else "FN") if err else ("FP" if pos else "TN")
        assert r["fold"] == PICK_FOLD and cat == want, (pid, cat, want)
        assert cat != "TP" or r["hit"]["근거"], pid   # 「모델 찾음」으로 보여 줄 쌍은 근거까지 맞은 것만
        ims = [load(ev / p) for p in m["images"]]
        pairs.append({"id": pid, "group": r["group"], "kind": "실제 오류" if r["real"] else "합성 오류", "work": r["work"],
                      "ans": ans, "gold": r["gold"], "imgs": [uri(im) for im in ims], "thumb": uri(thumb(ims[1]), 80)})
    return pairs


def intro(bundle, webtoon):
    """도입: 실제 오류 한 쌍의 원본 컷(빨간 box 없음)과 확대할 자리."""
    meta = next(m for m in map(json.loads, filter(str.strip, (bundle / f"eval_{PICK_FOLD}/t44.metadata.jsonl").read_text(encoding="utf-8").splitlines()))
                if m["id"] == INTRO_ID)
    assert meta["real"] and meta["assistant_target"]["종류"] == "좌우" and meta["assistant_target"]["부위"] == "손·팔"
    lab = next(x for x in json.loads((FOLD3 / "s6_roi_labels.json").read_text(encoding="utf-8"))["labels"] if x["id"] == INTRO_ID)
    assert lab["confirmed"]
    out = []
    for g, roi, (cx, cy, vh), th, wide in zip(meta["geometry"], lab["roi"], INTRO_VIEW, INTRO_THUMB, INTRO_WIDE):
        im = Image.open(webtoon / g["source"]).convert("RGB")
        assert list(im.size) == g["source_size"], (im.size, g["source_size"])
        x0, y0, x1, y1 = [v / g["scale"] for v in roi]   # 라벨은 모델 입력 그림 px → 원본 컷 px
        vw = vh * 1.2
        assert cx - vw / 2 <= x0 + 5 and x1 - 5 <= cx + vw / 2 <= im.width and cy - vh / 2 <= y0 and y1 <= cy + vh / 2, (g["source"], x0, y0, x1, y1)
        im = im.crop((0, 0, min(im.width, round(cx + vw / 2) + 14), im.height))   # 원본 컷 오른쪽 여백의 세로줄을 뺀다
        work, ep = g["source"].split("/")[:2]
        out.append({"img": uri(im, 88), "size": list(im.size), "view": [cx, cy, vh], "thumb": list(th), "wide": list(wide),
                    "hand": [round(v) for v in (x0, y0, x1, y1)], "work": work, "no": int(ep[2:])})
    return out


def blink(webtoon):
    """퀴즈 두 컷을 겹친 그림 두 장. 흐린 정도만 맞추고(오류 컷이 더 작은 그림이다) 색은 건드리지 않는다."""
    meta = next(x for x in json.loads((FOLD3 / "s6_roi_labels.json").read_text(encoding="utf-8"))["labels"] if x["id"] == INTRO_ID)
    assert meta["confirmed"]
    rd = lambda n: cv2.imdecode(np.fromfile(webtoon / "44교시 생존 수업/ep001" / n, np.uint8), cv2.IMREAD_COLOR)
    a, b = rd("normal_cut.png"), rd("error_cut.png")
    b = cv2.warpAffine(b, np.float32(BLINK_M), (a.shape[1], a.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.GaussianBlur(a, (0, 0), 1.0)
    d = cv2.cvtColor(cv2.absdiff(a, b), cv2.COLOR_BGR2GRAY)
    hand, face = d[580:700, 780:930].mean(), d[380:560, 560:760].mean()
    assert hand > 2 * face, (hand, face)   # 손이 가장 크게 달라야 한다
    x0, y0, x1, y1 = BLINK_BOX
    pil = lambda m: Image.fromarray(cv2.cvtColor(cv2.resize(m[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    # 손의 가운데(그림 안의 비율)
    return {"imgs": [uri(pil(a), 88), uri(pil(b), 88)], "size": [(x1 - x0) * 2, (y1 - y0) * 2], "hand": [(890 - x0) * 2, (634 - y0) * 2, 150]}


def spot():
    """배낭만 크게 보여 줄 때 쓰는 넓은 그림(검사 컷 아래쪽 전체 너비)과 배낭의 가운데·반지름."""
    im = Image.open(SRC / "bag_1.png").convert("RGB")
    (_, _, (mx, my, r, _)), y0 = CASES["bag"]["cuts"][1], 640
    im = im.crop((0, y0, im.width, im.height))
    return {"img": uri(im.resize((im.width * 2, im.height * 2), Image.LANCZOS), 88), "size": [im.width, im.height], "mark": [mx, my - y0, r]}


def wall():
    """회차 13개를 폭 18px 띠로 잘라 화면 하나(1278×648)에 모두 편 그림. 회차마다 새 띠에서 시작한다."""
    d = json.loads((FOLD3 / "e2e_heads/pairs_summary.json").read_text(encoding="utf-8"))
    eps = sorted(k[-5:] for k in d if k.startswith(EP_WORK))
    P, G, H, Z = 18, 1.2, 648, 3
    cols, span = [], {}
    for e in eps:
        im = Image.open(SRC / "eps" / f"{e}.jpg").convert("RGB")
        size = d[f"{EP_WORK}_{e}"]["size"]
        assert abs(im.height / im.width - size[1] / size[0]) < .2, (e, im.size, size)
        cw = round((P - G) * Z)
        im = im.resize((cw, round(im.height * cw / im.width)), Image.LANCZOS)
        n = math.ceil(im.height / (H * Z))
        span[e] = [len(cols) * P, n * P]
        cols += [im.crop((0, i * H * Z, cw, min(im.height, (i + 1) * H * Z))) for i in range(n)]
    out = Image.new("RGB", (len(cols) * P * Z, H * Z), BG)
    for i, c in enumerate(cols):
        out.paste(c, (i * P * Z, 0))
    assert 1240 <= out.width / Z <= 1280, out.size
    return {"img": uri(out, 74), "w": out.width / Z, "h": H, "from": span[f"ep{EP_NO:03d}"], "n": len(eps)}


def bag_missed(judge):
    """자막 「회차 전체를 자동으로 돌리면 아직 놓칩니다」의 근거: 최종 모델이 배낭 컷의 어느 인물에도 배낭이 달라졌다고 답하지 않았다."""
    y0, y1 = next(ln["y"] for ln in json.loads((HERE.parent / "testset/real_44_testset.json").read_text(encoding="utf-8"))["lines"] if ln["row"] == 83)
    n = 0
    for x in judge.read_text(encoding="utf-8").splitlines():
        r = json.loads(x) if x.strip() else None
        if r and r["episode"] == f"{EP_WORK}/ep002" and r["query"]["y1"] >= y0 and r["query"]["y0"] <= y1:
            a = json.loads(r["answer"])
            assert not (a["차이"] == "있음" and ("가방" in a["소품"] + a["근거"] or "배낭" in a["소품"] + a["근거"])), a
            n += 1
    assert n, "배낭 컷에 대한 답이 없다"
    return n


def cases():
    """실제 오류 소개(단추·손)와 배낭. 정답지에 있는 줄인지 확인하고 보여 줄 자리만 잘라 넣는다."""
    lines = {ln["row"]: ln for ln in json.loads((HERE.parent / "testset/real_44_testset.json").read_text(encoding="utf-8"))["lines"]}
    out = {}
    for k, c in CASES.items():
        ln = lines[c["row"]]
        assert ln["episode"] == f'{c["work"]}/ep{c["no"]:03d}', (k, ln["episode"])
        cuts = []
        for name, (cx, cy, vh), (mx, my, r, dash) in c["cuts"]:
            im = Image.open(SRC / name).convert("RGB")
            vw = vh * c["ratio"]
            x0, y0 = cx - vw / 2, cy - vh / 2
            assert x0 >= 0 and y0 >= 0 and x0 + vw <= im.width + 1 and y0 + vh <= im.height + 1, (name, im.size, x0, y0, x0 + vw, y0 + vh)
            H = 1000
            crop = im.crop((round(x0), round(y0), round(x0 + vw), round(y0 + vh))).resize((round(H * c["ratio"]), H), Image.LANCZOS)
            # 동그라미는 그림 높이에 대한 비율로 넘긴다
            cuts.append({"img": uri(crop, 88), "mark": [round((mx - x0) / vh, 4), round((my - y0) / vh, 4), round(r / vh, 4), dash]})
        out[k] = {"work": c["work"], "no": c["no"], "cuts": cuts}
    return out


def bag_answer(outputs):
    """배낭 쌍에 대한 앞선 학습 모델의 답. 같은 방식으로 학습한 세 번의 답이 모두 같은지, 화면의 쌍과 같은 입력인지 확인한다."""
    b = outputs / "t44_lora_eval_v1/bundle_v2/t44.metadata.jsonl"
    meta = next(m for m in map(json.loads, filter(str.strip, b.read_text(encoding="utf-8").splitlines())) if m["id"] == "error|83")
    runs = ["t44_lora_eval_v1/run/control/t44", "var_runs_a100_v1/run/seed2/t44_v4_nosheet", "seed3_hk_a100_v1/run/seed3/t44_v4_nosheet"]
    got = []
    for r in runs:
        row = next(x for x in map(json.loads, filter(str.strip, (outputs / r / "answers.jsonl").read_text(encoding="utf-8").splitlines())) if x["key"] == "error|83")
        if r.endswith("nosheet"):
            assert row["image_sha256"] == meta["rendered_raw_sha256"], r
        a = json.loads(row["answer"])
        assert (a["같은인물"], a["차이"], a["종류"], a["부위"], a["소품"], a["근거"]) == ("예", "있음", "생성소멸", "소품", "파란 배낭", "파란 배낭: 없음 → 있음"), (r, a)
        got.append(a)
    ex = [x for x in (outputs / "sft_synth_v2/train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    names = (outputs / "sft_synth_v2/examples.metadata.jsonl").read_text(encoding="utf-8")
    assert "44교시" not in names   # 시험 작품은 학습에 쓰지 않았다
    return {"ans": got[0], "train_n": len(ex)}


def stages():
    """제작 과정 카드 여섯 장(540×880). 모두 퀴즈의 오류 컷 하나로 만든다."""
    W, H = 540, 880
    out = []
    for name, f in STAGES:
        pic = ImageOps.fit(Image.open(SRC / f).convert("RGB"), (W, H), Image.LANCZOS, centering=(.5, .5))
        card = Image.new("RGB", (W, H), BG)
        mask = Image.new("L", (W * 2, H * 2), 0)
        if name == "업로드":      # 휴대폰 화면에 올라간 모습
            d = ImageDraw.Draw(card)
            d.rounded_rectangle([2, 2, W - 3, H - 3], 58, fill=(34, 37, 44), outline=(120, 126, 138), width=4)
            ImageDraw.Draw(mask).rounded_rectangle([44, 44, W * 2 - 44, H * 2 - 44], 80, fill=255)
            card.paste(pic, (0, 0), mask.resize((W, H), Image.LANCZOS))
            d.rounded_rectangle([W / 2 - 62, 34, W / 2 + 62, 58], 12, fill=(20, 22, 27))
        else:
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, W * 2 - 1, H * 2 - 1], 48, fill=255)
            if name == "검수":    # 돋보기
                S = 4
                cx, cy, r = 330, 330, 120
                lens = pic.crop((cx - 75, cy - 75, cx + 75, cy + 75)).resize((r * 2, r * 2), Image.LANCZOS)
                m = Image.new("L", (r * 2 * S, r * 2 * S), 0)
                ImageDraw.Draw(m).ellipse([0, 0, r * 2 * S - 1, r * 2 * S - 1], fill=255)
                over = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
                o = ImageDraw.Draw(over)
                o.line([(cx + 88) * S, (cy + 88) * S, (cx + 175) * S, (cy + 190) * S], fill=(30, 33, 40, 255), width=40 * S)
                o.ellipse([(cx - r - 10) * S, (cy - r - 10) * S, (cx + r + 10) * S, (cy + r + 10) * S], outline=(30, 33, 40, 255), width=16 * S)
                pic.paste(lens, (cx - r, cy - r), m.resize((r * 2, r * 2), Image.LANCZOS))
                over = over.resize((W, H), Image.LANCZOS)
                pic.paste(over, (0, 0), over)
            if name == "수정":    # 연필
                S = 4
                over = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
                o = ImageDraw.Draw(over)
                # 빨간 동그라미는 그리지 않는다. 어디에 쳐도 「그곳을 고쳤다」「그곳이 틀렸다」로 읽힌다(처음 보는 사람이 모자를 오류로 봤다, 2026-12-19)
                o.polygon([(v[0] * S, v[1] * S) for v in ((192, 330), (212, 388), (372, 548), (410, 510), (250, 350))], fill=(250, 196, 60, 255))
                o.polygon([(v[0] * S, v[1] * S) for v in ((192, 330), (212, 388), (250, 350))], fill=(244, 226, 196, 255))
                o.polygon([(v[0] * S, v[1] * S) for v in ((192, 330), (199, 351), (213, 337))], fill=(229, 50, 45, 255))
                over = over.resize((W, H), Image.LANCZOS)
                pic.paste(over, (0, 0), over)
            card.paste(pic, (0, 0), mask.resize((W, H), Image.LANCZOS))
        out.append({"name": name, "img": uri(card, 88)})
    return out


def scale():
    """회차 전체 pipeline을 돌린 44교시 13개 회차의 컷 수와 자동으로 만든 쌍 수."""
    d = json.loads((FOLD3 / "e2e_heads/pairs_summary.json").read_text(encoding="utf-8"))
    d = [v for k, v in d.items() if k.startswith(EP_WORK)]
    return {"eps": len(d), "cuts": sum(v["pieces_used"] for v in d), "pairs": sum(v["pairs"] for v in d)}


def sheet(full, apps, answers, gold_y):
    """회차 전체를 SHEET_H 높이의 줄 여러 개로 펼친 그림과, 그 위에 그릴 box·짝·정답 위치."""
    W, H = full.size
    cw, ch, gap = SHEET_CW, SHEET_H, SHEET_GAP
    s = cw / W
    th = round(H * s)
    n = -(-th // ch)
    small = full.resize((cw * 2, th * 2), Image.LANCZOS)          # 화면의 2배 크기로 만든다
    img = Image.new("RGB", ((n * (cw + gap) - gap) * 2, ch * 2), SHEET_BG)
    for c in range(n):
        img.paste(small.crop((0, c * ch * 2, cw * 2, min(th, (c + 1) * ch) * 2)), (c * (cw + gap) * 2, 0))

    def place(x0, y0, x1, y1):   # 회차 좌표의 네모 → sheet 좌표 [x, y, w, h]
        c = min(n - 1, int((y0 + y1) / 2 * s // ch))
        top, bot = max(0.0, y0 * s - c * ch), min(float(ch), y1 * s - c * ch)
        return [round(c * (cw + gap) + x0 * s, 1), round(top, 1), round((x1 - x0) * s, 1), round(bot - top, 1)]

    def rect(p):
        x0, b0, x1, b1 = p["box"]
        return place(x0, p["y0"] + b0, x1, p["y0"] + b1)

    boxes, links = [], []
    for a in apps:
        q = a["query"]
        r = rect(q)
        ans = answers.get((q["piece"], q["i"]))
        # [x, y, w, h, 회차 안에서의 세로 위치(0~1, 훑는 순서), 「차이 있음」 여부]
        boxes.append(r + [round((q["y0"] + (q["box"][1] + q["box"][3]) / 2) / H, 5), int(bool(ans and ans.get("차이") == "있음"))])
        if a["prev"]:
            p = rect(a["prev"])
            links.append([round(r[0] + r[2] / 2, 1), round(r[1] + r[3] / 2, 1), round(p[0] + p[2] / 2, 1), round(p[1] + p[3] / 2, 1)])
    return {"img": uri(img, 80), "w": n * (cw + gap) - gap, "h": ch, "cw": cw, "gap": gap, "n": n, "th": th,
            "boxes": boxes, "links": links, "gold": [place(0, y0, W, y1) for y0, y1 in gold_y], "place": place}


def episode(webtoon, judge, score):
    rel, tag = f"{EP_WORK}/ep{EP_NO:03d}", f"{EP_WORK}_ep{EP_NO:03d}"
    apps = [json.loads(x) for x in (FOLD3 / "e2e_heads" / f"pairs_{tag}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    summ = json.loads((FOLD3 / "e2e_heads/pairs_summary.json").read_text(encoding="utf-8"))[tag]
    answers, all_eps = {}, set()
    for x in judge.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        r = json.loads(x)
        all_eps.add(r["episode"])
        if r["episode"] == rel:
            try:
                answers[(r["query"]["piece"], r["query"]["i"])] = json.loads(r["answer"])
            except json.JSONDecodeError:
                answers[(r["query"]["piece"], r["query"]["i"])] = None
    # 쌍 파일·요약·모델 답이 같은 실행에서 나온 것인지 확인한다
    assert len(apps) == summ["appearances"] and sum(1 for a in apps if a["prev"]) == summ["pairs"] == len(answers), \
        (len(apps), summ["appearances"], summ["pairs"], len(answers))
    yes = sum(1 for a in answers.values() if a and a.get("차이") == "있음")
    sc = json.loads(score.read_text(encoding="utf-8"))
    main = sc["main_wo_line3"]
    assert sc["diff"]["있음"] == main["yes_answers"], (sc["diff"], main["yes_answers"])

    W, H = summ["size"]
    k0, k1 = EP_PIECES
    win = [a for a in apps if k0 <= a["query"]["piece"] <= k1]
    y0, y1 = min(a["query"]["y0"] for a in win), max(a["query"]["y1"] for a in win)
    full = Image.open(webtoon / rel / "episode.png").convert("RGB")
    assert full.size == (W, H), (full.size, W, H)
    s = STRIP_W / W
    strip = full.crop((0, y0, W, y1))
    strip = strip.resize((STRIP_W, round(strip.height * s)))

    def crop(p, size=96):
        x0, b0, x1, b1 = p["box"]
        im = full.crop((x0, p["y0"] + b0, x1, p["y0"] + b1))
        return uri(thumb(im, size), 82)

    test = json.loads((HERE.parent / "testset/real_44_testset.json").read_text(encoding="utf-8"))
    gold_lines = [ln for ln in test["lines"] if ln["episode"] == rel]
    gold_y = [ln["y"] for ln in gold_lines]
    assert gold_y, rel
    hit_rows = (set(main["found"]) & set(main["found_part_ok"])) - OTHER_PERSON_ROWS
    gold_hit = len(hit_rows & {ln["row"] for ln in test["lines"] if ln["episode"] == rel})
    sh = sheet(full, apps, answers, gold_y)
    # 영상의 「앞 컷을 데려온다」 장면: pipeline이 실제로 지은 짝 하나(BRING). 컷 전체 그림과 인물 box, 회차 전체 그림에서의 자리
    ba = next(a for a in apps if (a["query"]["piece"], a["query"]["i"]) == BRING)
    assert ba["prev"] and ba["query"]["piece"] - ba["prev"]["piece"] >= 20, ba
    bring = {}
    for key, c in (("q", ba["query"]), ("p", ba["prev"])):
        im = full.crop((0, c["y0"], W, c["y1"]))
        bring[key] = {"piece": c["piece"], "y": [c["y0"], c["y1"]], "box": c["box"], "rect": sh["place"](0, c["y0"], W, c["y1"]),
                      "img": uri(im.resize((800, round(im.height * 800 / W)), Image.LANCZOS), 86)}
    sh["win"] = sh.pop("place")(0, y0, W, y1)
    assert sum(b[5] for b in sh["boxes"]) == yes and len(sh["links"]) == summ["pairs"]

    cuts, boxes, pairs = {}, [], []
    for a in win:
        q = a["query"]
        cuts[q["piece"]] = [round((q["y0"] - y0) * s), round((q["y1"] - y0) * s)]
        x0, b0, x1, b1 = q["box"]
        boxes.append({"piece": q["piece"], "i": q["i"], "src": q["src"], "first": a["prev"] is None,
                      "box": [round(x0 * s), round((q["y0"] - y0 + b0) * s), round(x1 * s), round((q["y0"] - y0 + b1) * s)]})
        if a["prev"]:
            ans = answers[(q["piece"], q["i"])]
            pairs.append({"piece": q["piece"], "i": q["i"], "prev": a["prev"]["piece"], "dist": a["dist"],
                          "same": ans and ans.get("같은인물"), "diff": ans and ans.get("차이"),
                          "a": crop(a["prev"]), "b": crop(q)})
    # 정답 오류가 있는 컷: 그 컷에서 모델이 「차이 있음」이라고 한 인물과 답의 종류·부위, 정답지의 높이 범위
    assert len(gold_lines) == 1, rel
    gl = gold_lines[0]
    gcut = [a for a in apps if a["query"]["y1"] >= gl["y"][0] and a["query"]["y0"] <= gl["y"][1]]
    assert len({a["query"]["piece"] for a in gcut}) == 1, [a["query"]["piece"] for a in gcut]
    gq = gcut[0]["query"]
    GH = 1040                                   # 화면에는 520px로 그린다(2배 크기로 넣는다)
    gs = GH / (gq["y1"] - gq["y0"])
    gim = full.crop((0, gq["y0"], W, gq["y1"]))
    gim = gim.resize((round(W * gs), GH), Image.LANCZOS)
    gboxes = []
    for a in gcut:
        ans = answers.get((a["query"]["piece"], a["query"]["i"]))
        if ans and ans.get("차이") == "있음":
            gboxes.append({"box": [round(v * gs / 2, 1) for v in a["query"]["box"]], "kind": ans["종류"], "part": ans["부위"]})
    goldcut = {"piece": gq["piece"], "img": uri(gim, 84), "w": round(W * gs / 2, 1), "h": GH / 2, "boxes": gboxes,
               "gold": {"y": [round((gl["y"][0] - gq["y0"]) * gs / 2, 1), round((gl["y"][1] - gq["y0"]) * gs / 2, 1)],
                        "kind": gl["code"], "part": gl["part"], "what": gl["what"]}}
    by0, by1 = BEFORE_Y
    walk = full.crop((0, by0, W, by1))
    walk = walk.resize((BEFORE_W, round(walk.height * BEFORE_W / W)))
    marks = sorted({(a["query"]["y0"], a["query"]["y1"]) for a in apps})
    return {"work": EP_WORK, "no": EP_NO, "size": [W, H], "cuts_n": summ["pieces_used"], "apps_n": summ["appearances"],
            "pairs_n": summ["pairs"], "yes_n": yes, "win": {"pieces": [k0, k1], "y": [y0, y1], "h": strip.height, "img": uri(strip, 80)},
            "walk": {"img": uri(walk, 82), "h": walk.height, "y": [by0, by1], "pieces": sorted({(a["query"]["y0"], a["query"]["piece"]) for a in apps if a["query"]["y0"] < by1})},
            "marks": [[round(a / H, 5), round(b / H, 5)] for a, b in marks],
            "cuts": [{"piece": k, "y": v} for k, v in sorted(cuts.items())], "boxes": boxes, "pairs": pairs,
            "sheet": sh, "bring": bring, "gold_n": len(gold_y), "gold_hit": gold_hit, "goldcut": goldcut,
            "all": {"eps": len(all_eps), "answers": sc["answers"], "yes": main["yes_answers"], "wrong": main["wrong"],
                    "lines": main["lines"], "found": len(main["found"]), "correct": len(hit_rows)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold3", required=True, type=Path, help="fold3_v2 bundle 폴더(eval_A가 들어 있는 곳)")
    ap.add_argument("--webtoon", required=True, type=Path, help="webtoon_data 폴더(작품/epNNN/episode.png)")
    ap.add_argument("--judge", required=True, type=Path, help="회차 전체 시험의 모델 답(judge_foldC_heads.jsonl)")
    ap.add_argument("--score", type=Path, help="회차 전체 시험 채점(score_foldC_heads.json). 기본: --judge와 같은 폴더")
    ap.add_argument("--outputs", type=Path, help="앞서 학습한 모델의 결과가 있는 폴더(t44_lora_eval_v1 등). 기본: --fold3의 위 폴더")
    a = ap.parse_args()
    pairs = review_pairs(a.fold3)
    ep = episode(a.webtoon, a.judge, a.score or a.judge.parent / "score_foldC_heads.json")
    data = {"work": f"fold {PICK_FOLD} 시험 묶음", "pairs": pairs, "ep": ep, "intro": intro(a.fold3, a.webtoon),
            "cases": cases(), "bag": bag_answer(a.outputs or a.fold3.parent), "stages": stages(), "scale": scale(),
            "blink": blink(a.webtoon), "wall": wall(), "spot": spot()}
    assert bag_missed(a.judge) and ep["all"]["correct"] == 0   # 회차 전체 자동 실행에서는 배낭도, 처음의 손도 맞히지 못했다
    page = (HERE / "demo_template.html").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    out = HERE / "demo.html"
    out.write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(out.name, round(out.stat().st_size / 1e6, 2), "MB", [w for _, w in PICK])
    print("회차:", ep["cuts_n"], "컷 ·", ep["apps_n"], "인물 ·", ep["pairs_n"], "쌍 · 있음", ep["yes_n"], "| 구간 쌍", len(ep["pairs"]), "|", ep["all"])
    print("영상:", data["scale"], data["bag"])


if __name__ == "__main__":
    main()
