"""task #22 stage 8 단계 4: 회차 전체 pipeline(1,486쌍) 답을 모아 채점하고 단계별 누수 표를 냅니다.

하는 일
1. Colab 답(run_t44_eval_v2.py, 회차별 answers.jsonl)을 bundle 메타데이터와 합쳐 end2end 채점기가 읽는 jsonl로 만듭니다.
   - 답의 image_sha256이 bundle의 rendered_raw_sha256과 같고, 회차마다 쌍 수가 bundle과 같아야 합니다. 다르면 멈춥니다.
2. end2end/score_dev.py의 t44 모드로 채점합니다(채점기는 고치지 않습니다).
3. 누수 표: 정답 13줄 → 자동 쌍 있음 → (사람 확인) 오류 인물 + 같은 인물 앞 컷 → 모델 「있음」 → 종류 일치.
4. 무작위 기준: 파싱한 답을 쌍 사이에서 500번 섞은 평균(seed 20261126).

사용
  python score_e2e.py merge <bundle 폴더> <run 폴더(…/seed2)> <만들 jsonl>
  python score_e2e.py score <정답지 xlsx> <합친 jsonl> <결과 json> [사람 확인 답 json]
  - 사람 확인 답: t44_answer_pair_check.html에서 복사한 {"ans": {...}}. 없으면 그 칸은 비워 둡니다.
  - 합친 jsonl 자리에 학습 전 기준선(end2end/out/judge_v3_t44.jsonl)을 넣으면 같은 표가 기준선으로 나옵니다.
  python score_e2e.py compare <합친 jsonl A> <합친 jsonl B> [결과 json]
  - 같은 쌍에서 한쪽만 「있음」인 수와 정확 McNemar 양측 p (계획서 「추가 비교 실행 확정」의 읽는 법).
"""
import contextlib
import io
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2E = HERE.parent / "end2end"
sys.path.insert(0, str(E2E))
import score_dev  # noqa: E402

VARIANT = "t44_v4_nosheet"


def merge(bundle, run, out):
    bundle, run = Path(bundle), Path(run)
    summary = json.loads((bundle / "summary.json").read_text())
    rows, report = [], {}
    for ep, info in summary["episodes"].items():
        meta = {m["id"]: m for m in map(json.loads, (bundle / ep / "t44.metadata.jsonl").read_text().splitlines())}
        path = run / ep / VARIANT / "answers.jsonl"
        if not path.exists():
            report[ep] = "답 없음"
            continue
        ans = {}
        for l in path.read_text().splitlines():
            if l.strip():
                a = json.loads(l)
                ans[a["key"]] = a
        if set(ans) != set(meta) or len(ans) != info["pairs"]:
            raise SystemExit(f"{ep}: 답 {len(ans)}개, bundle {info['pairs']}쌍. 쌍 집합이 다릅니다.")
        for k, m in meta.items():
            a = ans[k]
            if a["image_sha256"] != m["rendered_raw_sha256"]:
                raise SystemExit(f"{ep} {k}: 입력 그림이 bundle과 다릅니다.")
            rows.append({"key": k, "episode": m["episode"], "query": m["query"], "prev": m["prev"], "dist": m["dist"],
                         "ver": "v4_lora", "tokens": a.get("tokens"), "out_tokens": a.get("out_tokens"), "sec": a.get("sec"),
                         "output_validation": a.get("output_validation"), "answer": a["answer"]})
        report[ep] = len(ans)
    missing = [ep for ep, v in report.items() if v == "답 없음"]
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"pairs": len(rows), "expected": summary["pairs"], "missing_episodes": missing, "per_episode": report},
                     ensure_ascii=False, indent=1))
    if missing:
        raise SystemExit("답이 없는 회차가 있습니다. 채점하지 않습니다.")


def yes_kinds(parsed):
    """채점기와 같은 규칙: 「있음」 + 종류가 있고, 같은인물이 「아니오」가 아닌 답의 종류 집합."""
    if not parsed or parsed.get("같은인물") == "아니오":
        return set()
    return score_dev.kinds(parsed)


def load_rows(path):
    rows = {}
    for l in Path(path).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            rows[r["key"]] = r
    rows = list(rows.values())
    for r in rows:
        r["parsed"] = score_dev.parse(r.get("answer"))
    return rows


def leak_table(rows, human=None):
    """정답 줄마다 어느 단계까지 갔는지. human이 있으면 사람 확인(오류 인물 + 같은 인물 앞 컷)을 넣습니다."""
    sample = json.loads((E2E / "t44_answer_pair_check_sample.json").read_text())["pairs"]
    by_key = {r["key"]: r for r in rows}
    ok_pairs = target = None
    if human:
        ans = human["ans"]
        want = {p["id"] for p in sample}
        got = {k[:-2] for k in ans if k.endswith("_t")}
        assert want <= got, ("사람 확인 답이 빠진 등장", sorted(want - got))
        # ① 오류 인물(id_t == yes) ② 앞 컷이 같은 인물(id == same). 앞 컷 짝이 없는 등장은 쌍이 아니므로 뺍니다.
        ok_pairs = {p["id"] for p in sample if p["prev"] and ans.get(p["id"] + "_t") == "yes" and ans.get(p["id"]) == "same"}
        target = {p["id"] for p in sample if ans.get(p["id"] + "_t") == "yes"}   # 짝이 있든 없든 오류 인물을 잡은 등장
    table = []
    for L in score_dev.T44["lines"]:
        ps = [p for p in sample if p["line"] == L["row"]]
        pairs = [p for p in ps if p["prev"]]
        row = {"line": L["row"], "code": L["code"], "part": L["part"], "what": L["what"], "appearances": len(ps), "pairs": len(pairs)}

        def answers(sel):
            out = []
            for p in sel:
                key = f"{p['episode']}|{p['query']['piece']}|{p['query']['i']}"
                r = by_key.get(key)
                assert r is not None, ("자동 쌍의 답이 없음", key)
                out.append((p["id"], yes_kinds(r["parsed"]), r["parsed"]))
            return out

        a_all = answers(pairs)
        row["yes_any_pair"] = [i for i, ks, _ in a_all if ks]
        row["kind_ok_any_pair"] = [i for i, ks, _ in a_all if L["code"] in ks]
        if ok_pairs is not None:
            row["target_appearances"] = [p["id"] for p in ps if p["id"] in target]
            good = [p for p in pairs if p["id"] in ok_pairs]
            a_good = answers(good)
            row["good_pairs"] = [p["id"] for p in good]
            row["yes_good_pair"] = [i for i, ks, _ in a_good if ks]
            row["kind_ok_good_pair"] = [i for i, ks, _ in a_good if L["code"] in ks]
        row["answers"] = [{"id": i, "kinds": sorted(ks), "근거": (a or {}).get("근거"), "부위": (a or {}).get("부위"),
                           "소품": (a or {}).get("소품"), "같은인물": (a or {}).get("같은인물")} for i, ks, a in a_all]
        table.append(row)
    n = lambda f: sum(1 for r in table if f(r))
    funnel = {"정답 줄": len(table), "검사 조각에 등장 있음": n(lambda r: r["appearances"]), "자동 쌍 있음": n(lambda r: r["pairs"]),
              "어느 쌍이든 「있음」": n(lambda r: r["yes_any_pair"]), "어느 쌍이든 종류 일치": n(lambda r: r["kind_ok_any_pair"])}
    if ok_pairs is not None:
        funnel.update({"오류 인물을 잡은 등장 있음(사람 확인)": n(lambda r: r["target_appearances"]),
                       "오류 인물 + 같은 인물 쌍 있음(사람 확인)": n(lambda r: r["good_pairs"]),
                       "그 쌍에 「있음」": n(lambda r: r["yes_good_pair"]), "그 쌍에 종류 일치": n(lambda r: r["kind_ok_good_pair"])})
    return {"funnel": funnel, "lines": table}


def permutation(rows, lines, n=500, seed=20261126):
    """파싱한 답을 쌍 사이에서 섞어 같은 채점을 반복한 평균. 「있음」 답 수는 그대로이고 위치만 무작위입니다."""
    rng = random.Random(seed)
    parsed = [r["parsed"] for r in rows]
    acc = {"found": 0, "precision": 0, "f1": 0, "found_any_kind": 0}
    for _ in range(n):
        rng.shuffle(parsed)
        shuffled = [{**r, "parsed": p} for r, p in zip(rows, parsed)]
        s = score_dev.score(shuffled, lines)
        acc["found"] += len(s["found"]); acc["precision"] += s["precision"]; acc["f1"] += s["f1"]
        acc["found_any_kind"] += len(score_dev.score(shuffled, lines, need_kind=False)["found"])
    return {"n": n, "seed": seed, **{k: round(v / n, 3) for k, v in acc.items()}}


def score(xlsx, merged, save, human=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):   # 채점기 출력은 저장 파일로 받습니다
        score_dev.main(xlsx, merged, save, "t44")
    res = json.loads(Path(save).read_text())
    rows = load_rows(merged)
    assert res["answers"] == len(rows)
    lines = [{"line": L["row"], "episode": L["episode"], "code": L["code"], "y": L["y"], "part": L["part"]} for L in score_dev.T44["lines"]]
    main = res["main_wo_line3"]
    assert score_dev.score(rows, lines)["found"] == main["found"], "누수 표용 정답 줄이 채점기와 다릅니다"
    res["leak"] = leak_table(rows, json.loads(Path(human).read_text()) if human else None)
    res["permutation"] = permutation(rows, lines)
    res["other_person_answers"] = sum((r["parsed"] or {}).get("같은인물") == "아니오" for r in rows)
    Path(save).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    any_kind = res["any_kind_wo_line3"]
    print(json.dumps({
        "answers": res["answers"], "unparsed": res["unparsed"], "다른 인물 답": res["other_person_answers"],
        "「있음」 답": main["yes_answers"], "있음 종류": res["positive_kinds"],
        "찾은 줄(종류 일치)": main["found"], "recall": main["recall"], "precision": main["precision"], "f1": main["f1"],
        "찾은 줄(종류 무관)": any_kind["found"], "precision(종류 무관)": any_kind["precision"],
        "무작위 기준": res["permutation"], "누수": res["leak"]["funnel"]}, ensure_ascii=False, indent=1))


def mcnemar_exact(b, c):
    """한쪽만 「있음」인 수 b, c로 정확 이항 양측 p."""
    from math import comb
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(path_a, path_b, save=None):
    a, b = ({r["key"]: r for r in load_rows(p)} for p in (path_a, path_b))
    assert set(a) == set(b), "두 실행의 쌍 집합이 다릅니다"
    sample = json.loads((E2E / "t44_answer_pair_check_sample.json").read_text())["pairs"]
    on_line = {f"{p['episode']}|{p['query']['piece']}|{p['query']['i']}" for p in sample if p["prev"]}
    ya, yb = ({k for k, r in d.items() if yes_kinds(r["parsed"])} for d in (a, b))

    def cell(keys):
        only_a, only_b = len((ya - yb) & keys), len((yb - ya) & keys)
        return {"pairs": len(keys), "yes_a": len(ya & keys), "yes_b": len(yb & keys), "both": len(ya & yb & keys),
                "only_a": only_a, "only_b": only_b, "mcnemar_p": round(mcnemar_exact(only_a, only_b), 4)}

    keys = set(a)
    res = {"a": str(path_a), "b": str(path_b), "all_pairs": cell(keys), "pairs_off_error_lines": cell(keys - on_line),
           "pairs_on_error_lines": cell(keys & on_line),
           "same_person_no": [sum((r["parsed"] or {}).get("같은인물") == "아니오" for r in d.values()) for d in (a, b)],
           "unparsed": [sum(r["parsed"] is None for r in d.values()) for d in (a, b)]}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if save:
        Path(save).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"merge": merge, "score": score, "compare": compare}[sys.argv[1]](*sys.argv[2:])
