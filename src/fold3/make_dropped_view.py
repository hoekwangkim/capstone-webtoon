"""빠진 103쌍(팀원 검토에서 X) 확인 페이지: 어떤 오류였고, 최종 모델(fold3_base_v1)이 무엇을 잡았나(2026-12-06).
쓰는 법: python make_dropped_view.py [--bundle fold3_v2 폴더] [--out dropped_view_page.html]
- 대상: fold3_scores.json(389쌍 채점) 줄 중 fold3_scores_v3.json(286쌍)에 없는 쌍. review_drop.json의 103쌍과 같은지 확인한다.
- 모델 답·정답·일치(있음/종류/종류·부위/근거)는 fold3_scores.json rows를 그대로 쓴다. 일치 판정은 Claude(사람 확인 아님).
- 그림: fold3_v2 eval_{fold}/images(모델이 실제로 본 렌더 그림, 빨간 box 포함)를 JPEG q85 base64로 넣는다.
  실제 웹툰 원고가 들어가므로 만든 html은 레포에 넣지 않는다(.gitignore). 템플릿 dropped_view_template.html은 추적한다.
"""
import argparse
import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
BUNDLE = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v2")
SRC_LABEL = {"train422": "학습용으로 모은 쌍", "t44": "44교시 정답지", "hk": "히어로킬러"}


def to_uri(path):
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def level(r):
    """잡은 정도. 근거 일치가 종류·부위 일치 없이 나오는 경우가 있어(같은 물건을 짚고 종류를 틀림) 따로 둔다."""
    if r["group"] == "nodiff":
        return "오탐" if r["positive"] else "맞게 없음"
    h = r["hit"]
    if not h["있음"]:
        return "못 잡음"
    if h["근거"]:
        return "근거까지" if h["종류·부위"] else "근거만 맞음"
    if h["종류·부위"]:
        return "종류·부위까지"
    if h["종류"]:
        return "종류까지"
    return "있음만"


def memo_group(s):
    if not s:
        return "메모 없음"
    if "픽셀" in s:
        return "픽셀 오류"
    if "작" in s:
        return "너무 작음"
    if "안 보" in s or "안보" in s:
        return "잘 안 보임"
    if "애매" in s or "어색" in s:
        return "애매함·어색함"
    return "기타"


def rate(rows):
    e = [r for r in rows if r["group"] == "error"]
    n = [r for r in rows if r["group"] == "nodiff"]
    return {"error": len(e), "caught": sum(r["positive"] for r in e), "reason": sum(r["hit"]["근거"] for r in e),
            "nodiff": len(n), "fp": sum(r["positive"] for r in n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--out", default=str(HERE / "dropped_view_page.html"))
    a = ap.parse_args()
    bundle, out = Path(a.bundle), Path(a.out)

    s389 = json.loads((HERE / "fold3_scores.json").read_text(encoding="utf-8"))
    s286 = json.loads((HERE / "fold3_scores_v3.json").read_text(encoding="utf-8"))
    kept = {(r["fold"], r["id"]) for r in s286["rows"]}
    gone = [r for r in s389["rows"] if (r["fold"], r["id"]) not in kept]
    memo = json.loads((HERE / "review_drop.json").read_text(encoding="utf-8"))["drop"]
    assert {r["id"] for r in gone} == set(memo) and len(gone) == 103, len(gone)

    meta = {}
    for F in "ABC":
        for line in (bundle / f"eval_{F}/t44.metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                meta[(F, m["id"])] = m

    order = ["근거까지", "종류·부위까지", "종류까지", "근거만 맞음", "있음만", "못 잡음", "오탐", "맞게 없음"]
    gone.sort(key=lambda r: (order.index(level(r)), r["fold"], r["work"], r["id"]))

    items = []
    for no, r in enumerate(gone, 1):
        m = meta[(r["fold"], r["id"])]
        assert m["assistant_target"] == r["gold"], r["id"]
        caps = []
        for k, g in enumerate(m["geometry"]):
            cap = "그림 1 · 기준 컷" if k == 0 else "그림 2 · 확인 컷"
            caps.append(cap + (f" — {g['source']}" if g.get("source") else ""))
        items.append({"no": no, "id": r["id"], "fold": r["fold"], "work": r["work"], "group": r["group"],
                      "real": r["real"], "src": SRC_LABEL[r["src"]], "gold": r["gold"], "answer": json.loads(r["answer"]),
                      "positive": r["positive"], "hit": r["hit"], "level": level(r),
                      "memo": memo[r["id"]], "memo_group": memo_group(memo[r["id"]]), "caps": caps,
                      "imgs": [to_uri(bundle / f"eval_{r['fold']}" / p) for p in m["images"]]})
        if no % 25 == 0:
            print(no, "/", len(gone), flush=True)

    payload = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "model": "fold3_base_v1 (3-fold LoRA 20 epoch)", "judge": s389["judge"],
               "kept_286": rate(s286["rows"]), "dropped_103": rate(gone), "items": items}
    # <script> 안에 넣으므로 글에 "</"가 있어도 script가 끝나지 않게 바꾼다(JSON 값은 그대로).
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = (HERE / "dropped_view_template.html").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    out.write_text(page.replace("/*DATA*/null", data), encoding="utf-8")
    print(out, json.dumps(payload["dropped_103"], ensure_ascii=False), json.dumps(payload["kept_286"], ensure_ascii=False),
          round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
