"""3폴드 389쌍(fold3_v2 학습·평가 쌍 전부)을 한 화면에 한 쌍씩 보며 팀원이 「데이터로 쓸지」 O/X를 정하는 단독 HTML을 만든다.
쓰는 법: python make_fold3_review.py <fold3_v2 폴더> <만들 html>
- 그림: eval_A/B/C의 렌더 그림(모델이 실제로 보는 그림, 빨간 box 포함)을 크기 그대로 JPEG q85 base64로 넣는다.
  실제 웹툰 원고가 들어가므로 만든 html은 레포에 넣지 않는다(.gitignore). 템플릿 fold3_review_template.html은 추적한다.
- 정답: eval metadata의 assistant_target(학습 정답)을 그대로 보여 준다.
- 순서: fold A→B→C, 작품, 오류→정상, id. 답 JSON(human_fold3_review_<이름>.json)은 id로 맞춘다.
"""
import base64
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC_LABEL = {"train422": "기존 학습 데이터", "t44": "44교시 정답지", "hk": "히어로킬러"}


def to_uri(path):
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main(root, out):
    root, out = Path(root), Path(out)
    manifest = json.loads((root / "train_bundle/fold3_manifest.json").read_text(encoding="utf-8"))
    metas = []
    for fold in "ABC":
        for line in (root / f"eval_{fold}/t44.metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                metas.append((fold, json.loads(line)))
    ids = [m["id"] for _, m in metas]
    assert len(ids) == len(set(ids)) == manifest["train_pairs"], (len(ids), manifest["train_pairs"])
    assert not set(manifest["dropped_ambiguous"]) & set(ids), "뺀 쌍이 들어 있습니다"
    metas.sort(key=lambda fm: (fm[0], fm[1]["work"], fm[1]["group"] != "error", fm[1]["id"]))

    items = []
    for no, (fold, m) in enumerate(metas, 1):
        assert len(m["images"]) == len(m["geometry"]) == 2
        caps = []
        for k, g in enumerate(m["geometry"]):
            cap = f"그림 {k + 1} · " + ("앞 컷(기준)" if k == 0 else "확인 컷")
            caps.append(cap + (f" — {g['source']}" if g.get("source") else ""))
        items.append({"no": no, "id": m["id"], "fold": fold, "work": m["work"], "group": m["group"], "real": m["real"],
                      "src": m["src"], "src_label": SRC_LABEL[m["src"]], "target": m["assistant_target"], "caps": caps,
                      "imgs": [to_uri(root / f"eval_{fold}" / p) for p in m["images"]]})
        if no % 50 == 0:
            print(no, "/", len(metas), flush=True)

    payload = {"dataset_version": manifest["dataset_version"],
               "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "items": items}
    # <script> 안에 넣으므로 정답 글에 "</"가 있어도 script가 끝나지 않게 바꾼다(JSON 값은 그대로).
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = (HERE / "fold3_review_template.html").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    out.write_text(page.replace("/*DATA*/null", data), encoding="utf-8")
    g = [it["group"] for it in items]
    print(out, "쌍", len(items), "오류", g.count("error"), "정상", g.count("nodiff"),
          round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
