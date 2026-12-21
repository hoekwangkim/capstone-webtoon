"""44교시 오류 13줄에서 모델이 「있음」이라고 답한 경우, 그 근거가 정답지 오류를 가리키는지 사람이 그림으로 확인하는 단독 HTML을 만듭니다.

- 대상: 기준선·control·sheet가 오류 줄에 「있음」(같은인물≠아니오, 차이=있음, 종류≠없음)으로 답한 것 전부. 종류가 틀린 답도 넣습니다.
- 같은 줄에서 판단·근거가 똑같은 답은 한 화면으로 합칩니다. 화면에는 모델 이름을 보이지 않습니다(블라인드). 어느 모델 답인지는 별도 key 파일에만 둡니다.
- 그림: 모델이 본 그림 그대로(t44 bundle, 축소 + 빨간 box). 페이지에 JPEG(q 92)로 넣습니다. 실제 웹툰 원고가 들어가므로 레포에 넣지 않습니다.
- 질문: 「모델 근거가 정답지에 적힌 오류(같은 부위·같은 변화)를 가리키는가」 맞음 / 아님 / 모르겠음·일부만.
사용: python make_t44_rationale_check.py <t44_lora_eval_v1 폴더> <기준선 answers.jsonl>
결과: <폴더>/rationale_check/t44_rationale_check.html, rationale_check_key.json

stage 7 (seed2·seed3·t70_s1~3, control은 2026-11-30에 이미 확인):
사용: python make_t44_rationale_check.py --stage7 <t44_lora_eval_v1 폴더> <stage7 scores_local.json> <결과 폴더>
결과: <결과 폴더>/t44_rationale_check_stage7.html, rationale_check_stage7_key.json
- 그림은 같은 t44 bundle을 씁니다(답의 image_sha256이 bundle과 같은지 검사하고, 다르면 멈춥니다).
- 예전에 사람이 확인한 답과 판단·근거가 똑같은 화면은 key 파일의 prior_human에 그때 답을 적어 둡니다(화면에는 그대로 나옵니다. 일관성 비교용).
"""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
TESTSET = HERE.parent / "testset"
FIELDS = ["같은인물", "차이", "종류", "부위", "소품", "근거"]


def yes(a):
    return bool(a) and a.get("같은인물") != "아니오" and a.get("차이") == "있음" and a.get("종류") not in (None, "없음")


def uri(path):
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def load_answers(path, meta=None):
    """key → 파싱한 답. JSON이 깨진 답은 None. meta를 주면 입력 그림이 bundle과 같은지 검사합니다."""
    out = {}
    for l in Path(path).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if meta is not None and r["image_sha256"] != meta[r["key"]]["rendered_raw_sha256"]:
            raise SystemExit(f"입력 그림이 bundle과 다릅니다: {path} {r['key']}")
        try:
            out[r["key"]] = json.loads(r["answer"])
        except json.JSONDecodeError:
            out[r["key"]] = None
    return out


def main(root, baseline):
    root = Path(root)
    sources = {"기준선": Path(baseline), "control": root / "run/control/t44/answers.jsonl", "sheet": root / "run/sheet/t44/answers.jsonl"}
    build(root / "bundle", sources, root / "rationale_check")


def main_stage7(root, scores, out):
    root = Path(root)
    paths = {n: Path(v["answers_path"]) for n, v in json.loads(Path(scores).read_text()).items()}
    sources = {n: paths[n] for n in ["seed2", "seed3", "t70_s1", "t70_s2", "t70_s3"]}
    old = root / "rationale_check"
    human = json.loads((old / "human_answers_2026-11-30.json").read_text())["answers"]
    prior = {tuple([x["row"]] + [x["answer"][f] for f in FIELDS]): human[x["id"]]
             for x in json.loads((old / "rationale_check_key.json").read_text())["items"] if x["id"] in human}
    build(root / "bundle", sources, Path(out), page="t44_rationale_check_stage7.html", key_name="rationale_check_stage7_key.json",
          lskey="t44_rationale_check_stage7_v1", title="44교시 모델 근거 확인 (stage 7)", id_prefix="s", prior=prior, check_images=True)


def build(bundle, sources, out, page="t44_rationale_check.html", key_name="rationale_check_key.json",
          lskey="t44_rationale_check_v1", title="44교시 모델 근거 확인", id_prefix="r", prior=None, check_images=False):
    inp = {json.loads(l)["key"]: json.loads(l) for l in (TESTSET / "t44_judge_only.jsonl").read_text().splitlines() if l.strip()}
    lines = {L["row"]: L for L in json.loads((TESTSET / "real_44_testset.json").read_text())["lines"]}
    meta = {m["id"]: m for m in map(json.loads, (bundle / "t44.metadata.jsonl").read_text().splitlines())}
    answers = {name: load_answers(path, meta if check_images else None) for name, path in sources.items()}
    items, key = [], []
    for k, r in inp.items():
        if r["group"] != "error":
            continue
        L = lines[r["row"]]
        groups = {}
        for name in sources:
            a = answers[name][k]
            if yes(a):
                sig = tuple(a[f] for f in FIELDS)
                groups.setdefault(sig, []).append(name)
        if not groups:
            continue
        prev, cur = uri(bundle / meta[k]["images"][0]), uri(bundle / meta[k]["images"][1])
        for n, (sig, models) in enumerate(groups.items()):
            a = dict(zip(FIELDS, sig))
            iid = f"{id_prefix}{r['row']}{'abcdef'[n]}"
            truth = f"{L['code']} · {L['part']}{(' · ' + L['prop']) if L.get('prop') else ''} — {L['what']} (인물: {L['person']})"
            model = f"{a['종류']} · {a['부위']} · 소품 「{a['소품']}」 — 근거: {a['근거']}"
            items.append({"id": iid, "desc": f"정답지 {r['row']}번 줄 · {L['episode'].split('/')[-1]}",
                          "truth": truth, "model": model, "prev": prev, "cur": cur})
            key.append({"id": iid, "row": r["row"], "models": models, "answer": a, "kind_correct": a["종류"] == L["code"],
                        "truth": {"code": L["code"], "part": L["part"], "what": L["what"], "person": L["person"]}})
            if prior is not None:
                key[-1]["prior_human"] = prior.get((r["row"],) + sig)
    out.mkdir(parents=True, exist_ok=True)
    intro = ("<details class=\"intro\" open><summary>무엇을 보나요</summary><ul>"
             "<li>44교시 시험셋 오류 13줄 중 모델이 「오류 있음」이라고 답한 경우만 모았습니다. 같은 답은 한 번만 나옵니다. 어느 모델의 답인지는 보이지 않습니다.</li>"
             "<li>위 왼쪽 상자가 정답지에 적힌 오류, 오른쪽이 모델 답입니다. <b>모델 근거가 정답지 오류와 같은 곳·같은 변화를 가리키면 「맞음」</b>, 다른 물건·다른 곳이면 「아님」, 같은 물건이지만 방향(생김/사라짐, 왼손/오른손)이 틀리거나 판단이 어려우면 「모르겠음·일부만」입니다.</li>"
             "<li>모델 답의 종류(좌우/생성소멸)가 정답과 달라도 근거만 보고 고릅니다. 결과는 점수를 바꾸지 않는 참고 기록입니다.</li></ul></details>")
    tpl = (HERE / "t44_rationale_check_template.html").read_text()
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = (tpl.replace("__ITEMS__", payload).replace("__TITLE__", title)
               .replace("__INTRO__", intro).replace("__LSKEY__", lskey))
    (out / page).write_text(html)
    (out / key_name).write_text(json.dumps({
        "page": page, "page_sha256": hashlib.sha256(html.encode()).hexdigest(),
        "answer_sources": {n: str(p) for n, p in sources.items()},
        "note": "id별 모델 이름은 이 파일에만 있습니다. 확인자에게 보내지 않습니다.", "items": key}, ensure_ascii=False, indent=1))
    print(len(items), "items", round(len(html) / 1e6, 1), "MB", [(x["id"], x["models"]) for x in key])


if __name__ == "__main__":
    if sys.argv[1] == "--stage7":
        main_stage7(*sys.argv[2:5])
    else:
        main(*sys.argv[1:3])
