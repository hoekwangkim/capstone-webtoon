"""stage 8: 회차 전체 pipeline에서 정답 줄과 겹치는 자동 쌍(17개)에 모델이 「있음」이라고 답한 경우, 근거가 정답지 오류를 가리키는지 사람이 확인하는 단독 HTML을 만듭니다.

- 대상: score_e2e.py merge로 합친 답 파일(여러 개 가능)에서 정답 줄 자동 쌍에 「있음」(채점기와 같은 규칙)인 답 전부. 종류가 틀린 답도 넣습니다.
- 같은 쌍에서 판단·근거가 똑같은 답은 한 화면으로 합칩니다. 화면에는 모델 이름이 없습니다(블라인드). key 파일에만 있습니다.
- 그림: 모델이 본 그림 그대로(e2e bundle). 실제 웹툰 원고가 들어가므로 결과 폴더는 레포 밖에 둡니다.
- key 파일의 pair_ok는 사람 확인(오류 인물 + 같은 인물 앞 컷) 결과입니다. 화면에는 보이지 않습니다.
사용: python make_e2e_rationale_check.py <e2e bundle 폴더> <결과 폴더> <사람 확인 답 json> <이름=합친 jsonl> [<이름=합친 jsonl> ...]
결과: <결과 폴더>/e2e_rationale_check.html, e2e_rationale_check_key.json
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_t44_rationale_check import FIELDS, TESTSET, uri  # noqa: E402
from score_e2e import E2E, load_rows, yes_kinds  # noqa: E402


def main(bundle, out, human, *named):
    bundle, out = Path(bundle), Path(out)
    sources = dict(x.split("=", 1) for x in named)
    answers = {n: {r["key"]: r["parsed"] for r in load_rows(p)} for n, p in sources.items()}
    ans = json.loads(Path(human).read_text())["ans"]
    sample = json.loads((E2E / "t44_answer_pair_check_sample.json").read_text())["pairs"]
    lines = {L["row"]: L for L in json.loads((TESTSET / "real_44_testset.json").read_text())["lines"]}
    items, key = [], []
    for p in sample:
        if not p["prev"]:
            continue
        k = f"{p['episode']}|{p['query']['piece']}|{p['query']['i']}"
        L = lines[p["line"]]
        groups = {}
        for name in sources:
            a = answers[name][k]
            if yes_kinds(a):
                groups.setdefault(tuple(a.get(f) for f in FIELDS), []).append(name)
        if not groups:
            continue
        ep = p["episode"].split("/")[-1]
        meta = {m["id"]: m for m in map(json.loads, (bundle / ep / "t44.metadata.jsonl").read_text().splitlines())}[k]
        prev, cur = uri(bundle / ep / meta["images"][0]), uri(bundle / ep / meta["images"][1])
        for n, (sig, models) in enumerate(groups.items()):
            a = dict(zip(FIELDS, sig))
            iid = f"e{p['id'][1:]}{'abcdef'[n]}"
            items.append({"id": iid, "desc": f"정답지 {p['line']}번 줄 · {ep}",
                          "truth": f"{L['code']} · {L['part']}{(' · ' + L['prop']) if L.get('prop') else ''} — {L['what']} (인물: {L['person']})",
                          "model": f"{a['종류']} · {a['부위']} · 소품 「{a['소품']}」 — 근거: {a['근거']}", "prev": prev, "cur": cur})
            key.append({"id": iid, "pair": p["id"], "row": p["line"], "models": models, "answer": a, "kind_correct": a["종류"] == L["code"],
                        "pair_ok": ans.get(p["id"] + "_t") == "yes" and ans.get(p["id"]) == "same",
                        "truth": {"code": L["code"], "part": L["part"], "what": L["what"], "person": L["person"]}})
    out.mkdir(parents=True, exist_ok=True)
    intro = ("<details class=\"intro\" open><summary>무엇을 보나요</summary><ul>"
             "<li>회차 전체를 자동으로 돌렸을 때, 정답지 오류 줄과 겹치는 자동 쌍에 모델이 「오류 있음」이라고 답한 경우만 모았습니다. 어느 모델의 답인지는 보이지 않습니다.</li>"
             "<li>왼쪽(앞 컷)과 오른쪽(검사 컷)은 자동으로 짝지은 것입니다. 빨간 테두리가 오류 인물이 아닐 수도 있습니다.</li>"
             "<li><b>모델 근거가 정답지 오류와 같은 곳·같은 변화를 가리키면 「맞음」</b>, 다른 물건·다른 곳·다른 인물이면 「아님」, 같은 물건이지만 방향이 틀리거나 판단이 어려우면 「모르겠음·일부만」입니다.</li>"
             "<li>종류(좌우/생성소멸)가 정답과 달라도 근거만 보고 고릅니다. 결과는 점수를 바꾸지 않는 참고 기록입니다.</li></ul></details>")
    tpl = (HERE / "t44_rationale_check_template.html").read_text()
    html = (tpl.replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
               .replace("__TITLE__", "44교시 회차 전체 — 모델 근거 확인 (stage 8)").replace("__INTRO__", intro)
               .replace("__LSKEY__", "e2e_rationale_check_stage8_" + "_".join(sources)))
    (out / "e2e_rationale_check.html").write_text(html)
    (out / "e2e_rationale_check_key.json").write_text(json.dumps({
        "page": "e2e_rationale_check.html", "page_sha256": hashlib.sha256(html.encode()).hexdigest(),
        "answer_sources": sources, "note": "id별 모델 이름과 pair_ok는 이 파일에만 있습니다. 확인자에게 보내지 않습니다.", "items": key},
        ensure_ascii=False, indent=1))
    print(len(items), "items", round(len(html) / 1e6, 1), "MB", [(x["id"], x["models"], x["pair_ok"]) for x in key])


if __name__ == "__main__":
    main(*sys.argv[1:])
