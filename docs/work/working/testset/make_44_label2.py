# 실제 오류 시험셋(ADR_데이터_분할 결정 6) 두 번째 사람 확인 페이지를 만든다.
# 쓰는 법: python make_44_label2.py <만들 html>   (dghs-imgutils가 있는 venv로 돌린다)
# 1부: 차이 없음 후보 60쌍 중 사람이 「오류 있음」으로 고른 11쌍(real_44_testset.json의 flagged_by_human)에
#      오류 종류·부위·무엇이 어떻게를 받는다. 맞으면 시험셋 정답 줄로 더한다(담당자 결정 2026-11-25: 팀원 판단을 믿음).
# 2부: 「판정만」 채점은 질문 v3처럼 대상 인물에 빨간 테두리를 그려 넣으므로, 정답 13줄의 정상 컷·오류 컷에서
#      인물을 탐지(detect_person 기본값)해 번호를 붙이고 사람이 대상 번호를 고른다. 못 찾았으면 「없음」(그림 전체를 대상으로 씀).
# 그림은 base64로 넣으므로 만든 html은 레포에 넣지 않는다(.gitignore). 답은 페이지에서 JSON으로 내려받는다.
import base64
import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(HERE, "..", "end2end")
sys.path.insert(0, E2E)
from make_pair_check import find_root, render, resolve  # noqa: E402
from imgutils.detect import detect_person  # noqa: E402

SHOW = 520


def uri(im):
    sc = min(1.0, SHOW / im.width, 1100 / im.height)
    if sc < 1:
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def numbered(path):
    """그림에서 인물을 찾아 번호 상자를 그린다. 반환: (그림 uri, 상자 목록)."""
    im = Image.open(path).convert("RGB")
    dets = [([int(v) for v in b], round(float(s), 3)) for b, _, s in detect_person(im)]
    d = ImageDraw.Draw(im)
    lw = max(3, im.width // 200)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", max(28, im.width // 18))
    except OSError:
        font = ImageFont.load_default()
    for k, (b, _) in enumerate(dets, 1):
        d.rectangle(b, outline=(30, 90, 255), width=lw)
        d.rectangle([b[0], b[1], b[0] + font.size * 1.2, b[1] + font.size * 1.25], fill=(30, 90, 255))
        d.text((b[0] + 4, b[1]), str(k), fill=(255, 255, 255), font=font)
    return uri(im), [{"n": k, "box": b, "score": s} for k, (b, s) in enumerate(dets, 1)]


def main(out):
    ts = json.load(open(os.path.join(HERE, "real_44_testset.json"), encoding="utf-8"))
    sample = {p["id"]: p for p in json.load(open(os.path.join(HERE, "nodiff_44_sample.json"), encoding="utf-8"))["pairs"]}
    data = resolve(find_root(), "webtoon_data")
    cache, part1, part2 = {}, [], []
    for pid in ts["flagged_by_human"]["ids"]:
        p = sample[pid]
        ep = p["episode"]
        if ep not in cache:
            cache.clear()
            cache[ep] = cv2.imdecode(np.fromfile(resolve(data, ep + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        part1.append({"id": pid, "head": f"{pid} · {ep.split('/')[-1]} {p['query']['piece']}조각 (앞 컷 {p['prev']['piece']}조각)",
                      "imgs": [["앞 컷 (빨간 테두리가 대상)", render(cache[ep], p["prev"])],
                               ["검사할 컷 (빨간 테두리가 대상)", render(cache[ep], p["query"])]]})
    boxes = {}
    for L in ts["lines"]:
        nu, nb = numbered(resolve(data, L["normal_cut"]))
        eu, eb = numbered(resolve(data, L["error_cut"]))
        boxes[str(L["row"])] = {"normal": nb, "error": eb}
        part2.append({"id": f"r{L['row']}", "row": L["row"],
                      "head": f"정답지 {L['row']}번 줄 · {L['episode'].split('/')[-1]} · {L['code']} · {L['person']} · {L['part']}"
                              + (f" · {L['prop']}" if L.get("prop") else ""),
                      "what": L["what"], "nn": len(nb), "ne": len(eb),
                      "imgs": [[f"정상 컷 (파란 번호 상자 {len(nb)}개)", nu], [f"오류 컷 (파란 번호 상자 {len(eb)}개)", eu]]})
    json.dump({"note": "make_44_label2.py가 정상 컷·오류 컷에서 찾은 인물 상자(번호 n). 사람이 고른 번호를 이 상자로 바꿔 쓴다.", "boxes": boxes},
              open(os.path.join(HERE, "label2_44_boxes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tpl = open(os.path.join(HERE, "label2_44_template.html"), encoding="utf-8").read()
    payload = json.dumps({"part1": part1, "part2": part2}, ensure_ascii=False).replace("</", "<\\/")
    open(out, "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", payload))
    print(out, "1부", len(part1), "2부", len(part2), round(os.path.getsize(out) / 1e6, 1), "MB",
          "상자 수", {k: (len(v["normal"]), len(v["error"])) for k, v in boxes.items()})


if __name__ == "__main__":
    main(sys.argv[1])
