# end-to-end 기준선: 판정 답(out_judge_<판>.jsonl)을 정답지와 맞대어 채점한다. 단계 3은 개발용 회차만 넣는다.
# 쓰는 법: python score_dev.py <오류사례_목록.xlsx> <out_judge_*.jsonl> [결과 json] [dev|report]
#   dev(기본) = 개발용 6회차, report = report_episodes.json의 보고용 회차(단계 5),
#   t44 = 실제 오류 시험셋 44교시 13회차(../testset/real_44_testset.json, ADR_데이터_분할 결정 6). 그 파일의 excluded 줄(82·90)은 뺀다.
# 규칙(계획서 「조건」): "있음" 답의 검사 조각 y 범위가 정답 줄 「오류 위치 y」와 겹치고 종류가 같으면 그 줄을 찾음.
#   한 줄에 맞은 답이 여럿이면 하나만 맞음, 나머지는 중복. precision = 맞음 / ("있음" 답 - 중복).
# 질문 v1부터 "같은인물: 아니오"인 답은 "없음"으로 본다(짝이 틀렸다고 model이 답한 것). 이 규칙을 빼고 센 값도 함께 낸다.
# 정답 줄: 개발용 회차, 오류코드 좌우·생성소멸·색속성, 뺀 줄(18·33) 제외. 3번 줄은 보류(오류인지 확인 중)라 넣은 값과 뺀 값을 함께 낸다.
# 덧붙여 셈: 종류를 안 따진 recall, 오류 인물 등장(사람 확인 human_answer_pair_check.json)으로 맞혔는지.
# 단계 4(2026-11-24): 찾은 줄 가운데 부위도 맞은 줄(그 줄에 맞은 답 중 하나라도 「부위」가 정답지 부위와 같으면), 틀린 「있음」 답 수,
#   오류코드별(그 종류라고 답한 「있음」만 셈)·작품별 점수를 낸다.
# 질문 v2는 좌우를 직접 묻지 않는다. 그림마다 쥔 물건·몸 앞/뒤·손이 머리보다 화면 왼쪽/오른쪽인지 받아 인물 자신의 손을 규칙으로 정하고, 두 컷의 손이 다르면 좌우 있음으로 센다(own_hand, kinds).
import json
import os
import re
import sys
from collections import Counter

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = {("복학왕", 3), ("복학왕", 49), ("사신소년_2부", 34), ("사신소년_2부", 35), ("사신소년_2부", 36), ("사신소년_1부", 45)}
CODES = {"좌우", "생성소멸", "색속성"}
DROP = {18, 33}
PENDING = {3}
T44 = json.load(open(os.path.join(HERE, "..", "testset", "real_44_testset.json"), encoding="utf-8"))
T44_DROP = {e["row"] for e in T44["excluded"]}


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


OWN = {("앞", "왼쪽"): "오른손", ("앞", "오른쪽"): "왼손", ("뒤", "왼쪽"): "왼손", ("뒤", "오른쪽"): "오른손"}


def own_hand(a, side):
    """질문 v2: 몸 앞/뒤와 손이 머리보다 화면 왼쪽/오른쪽인지로 인물 자신의 손을 정한다(좌우분해질문 조건 B 규칙)."""
    if a.get(f"{side}_쥔물건", "없음") in ("없음", "", None):
        return None
    return OWN.get((a.get(f"{side}_몸"), a.get(f"{side}_손위치")))


def kinds(a, same_obj=False):
    """답이 「있음」이라고 한 오류 종류 집합. v1은 모델이 고른 종류, v2는 좌우를 규칙으로 계산하고 생성소멸·색속성은 모델 답."""
    if not a:
        return set()
    out = set()
    if a.get("차이") == "있음" and a.get("종류") not in (None, "없음"):
        out.add(a["종류"])
    if "검사컷_손위치" in a:
        h1, h2 = own_hand(a, "앞컷"), own_hand(a, "검사컷")
        if h1 and h2 and h1 != h2 and (not same_obj or a.get("앞컷_쥔물건") == a.get("검사컷_쥔물건")):
            out.add("좌우")
    return out


def episode_set(which):
    if which == "dev":
        return DEV
    if which == "t44":
        return {(e.split("/")[0], int(e.split("/ep")[1])) for e in T44["episodes"]}
    eps = json.load(open(os.path.join(HERE, "report_episodes.json"), encoding="utf-8"))["episodes"]
    return {(e.split("/")[0], int(e.split("/ep")[1])) for e in eps}


def answer_lines(xlsx, summary, eps=DEV):
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["목록"]
    out = []
    for line, r in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
        r = tuple(r) + (None,) * 14   # 2026-11-23 정답지(44교시추가2)는 빈 칸이 많은 줄이 짧게 읽힌다
        try:
            key = (r[0], int(r[1]))
        except (TypeError, ValueError):
            continue
        if key not in eps or r[4] not in CODES or line in DROP or line in T44_DROP or r[11] is None:
            continue
        tag = f"{key[0]}_ep{key[1]:03d}"
        y0, y1 = int(r[11]), int(r[12])
        shift = summary[tag].get("repeat_y_shift") or 0
        if shift and y0 >= shift:
            y0, y1 = y0 - shift, y1 - shift
        out.append({"line": line, "episode": f"{key[0]}/ep{key[1]:03d}", "code": r[4], "y": [y0, y1], "who": r[5],
                    "part": r[6], "what": r[8]})
    return out


def target_keys():
    """사람 확인에서 오류 인물 등장으로 본 (episode, piece, i). L03_3·L04_1은 담당자 설명으로 오류 인물."""
    s = json.load(open(os.path.join(HERE, "answer_pair_check_sample.json"), encoding="utf-8"))["pairs"]
    a = json.load(open(os.path.join(HERE, "human_answer_pair_check.json"), encoding="utf-8"))["ans"]
    yes = {k[:-2] for k, v in a.items() if k.endswith("_t") and v == "yes"} | {"L03_3", "L04_1"}
    return {(p["episode"], p["query"]["piece"], p["query"]["i"]) for p in s if p["id"] in yes}


def score(rows, lines, use_same=True, need_kind=True, tkeys=None, same_obj=False, only_kind=None):
    pos, found, dup, by_target, part_ok = [], {}, 0, 0, set()
    for r in rows:
        a = r["parsed"]
        ks = kinds(a, same_obj)
        if only_kind:
            ks = ks & {only_kind}
        if not ks:
            continue
        if use_same and a.get("같은인물") == "아니오":
            continue
        pos.append(r)
        q = r["query"]
        hit = [L for L in lines if L["episode"] == r["episode"] and q["y0"] < L["y"][1] and q["y1"] > L["y"][0]
               and (not need_kind or L["code"] in ks)]
        for L in hit[:1]:
            if a.get("부위") == L["part"]:
                part_ok.add(L["line"])
            if L["line"] in found:
                dup += 1
            else:
                found[L["line"]] = r
                if tkeys is not None and (r["episode"], q["piece"], q["i"]) in tkeys:
                    by_target += 1
    n_pos = len(pos) - dup
    rec = len(found) / len(lines) if lines else 0
    prec = len(found) / n_pos if n_pos else 0
    f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0
    return {"lines": len(lines), "found": sorted(found), "recall": round(rec, 3), "yes_answers": len(pos), "dup": dup,
            "wrong": len(pos) - len(found) - dup, "precision": round(prec, 3), "f1": round(f1, 3),
            "found_part_ok": sorted(part_ok), "found_by_target_person": by_target}


def breakdown(rows, lines, tkeys):
    """오류코드별(그 종류의 「있음」만)·작품별(그 작품의 답과 줄만) 점수. 줄이 없는 칸은 빼지 않고 lines 0으로 낸다."""
    by_code = {c: score(rows, [L for L in lines if L["code"] == c], tkeys=tkeys, only_kind=c) for c in sorted(CODES)}
    works = sorted({r["episode"].split("/")[0] for r in rows})
    by_work = {w: score([r for r in rows if r["episode"].split("/")[0] == w],
                        [L for L in lines if L["episode"].split("/")[0] == w], tkeys=tkeys) for w in works}
    return {"by_code": by_code, "by_work": by_work}


def main(xlsx, out_path, save=None, which="dev"):
    summary = json.load(open(os.path.join(HERE, "pairs_summary.json"), encoding="utf-8"))
    eps = episode_set(which)
    lines_all = answer_lines(xlsx, summary, eps)
    lines_wo3 = [L for L in lines_all if L["line"] not in PENDING]
    if which == "t44":   # 정답지 줄이 시험셋 파일(사람 확인 결과)과 같아야 한다
        want = {(L["row"], L["code"], tuple(L["y"])) for L in T44["lines"]}
        got = {(L["line"], L["code"], tuple(L["y"])) for L in lines_all}
        assert want == got, ("정답지와 real_44_testset.json이 다름", sorted(want ^ got))
    rows = {}
    for l in open(out_path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rows[r["key"]] = r   # 같은 쌍을 두 번 돌렸으면 마지막 답
    rows = [r for r in rows.values() if (r["episode"].split("/")[0], int(r["episode"].split("/ep")[1])) in eps]
    missing = {f"{w}/ep{n:03d}" for w, n in eps} - {r["episode"] for r in rows}
    if missing:
        print("답이 하나도 없는 회차:", sorted(missing), file=sys.stderr)
    for r in rows:
        r["parsed"] = parse(r.get("answer"))
    tk = target_keys() if which == "dev" else None   # 오류 인물 사람 확인은 개발용만 있음
    res = {
        "answers": len(rows),
        "errors": sum("error" in r for r in rows),
        "unparsed": sum(r["parsed"] is None and "error" not in r for r in rows),
        "same_person": dict(Counter((r["parsed"] or {}).get("같은인물") for r in rows)),
        "diff": dict(Counter((r["parsed"] or {}).get("차이") for r in rows)),
        "kind": dict(Counter((r["parsed"] or {}).get("종류") for r in rows)),
        "main_wo_line3": score(rows, lines_wo3, tkeys=tk),
        "main_with_line3": score(rows, lines_all, tkeys=tk),
        "ignore_same_person_wo_line3": score(rows, lines_wo3, use_same=False, tkeys=tk),
        "any_kind_wo_line3": score(rows, lines_wo3, need_kind=False, tkeys=tk),
        "same_object_lr_wo_line3": score(rows, lines_wo3, tkeys=tk, same_obj=True),
        "breakdown_wo_line3": breakdown(rows, lines_wo3, tk),
        "positive_kinds": dict(Counter(k for r in rows if (r["parsed"] or {}).get("같은인물") != "아니오"
                                       for k in kinds(r["parsed"]))),
        "per_episode_yes": dict(Counter(r["episode"] for r in rows if kinds(r["parsed"])
                                        and (r["parsed"] or {}).get("같은인물") != "아니오")),
        "line_answers": {L["line"]: [{"piece": r["query"]["piece"], "i": r["query"]["i"], "answer": r.get("answer")}
                                     for r in rows if r["episode"] == L["episode"]
                                     and r["query"]["y0"] < L["y"][1] and r["query"]["y1"] > L["y"][0]] for L in lines_all},
    }
    print(json.dumps({k: v for k, v in res.items() if k != "line_answers"}, ensure_ascii=False, indent=1))
    if save:
        json.dump(res, open(save, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
