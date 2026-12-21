"""히어로킬러 합성 시험셋 34쌍(오류 20 + 차이 없음 19)을 여러 모델로 채점해 나란히 적습니다.
지표는 추론 전에 고정했습니다: docs/work/working/task_22_stage6_hk_conditions.md
사용: python score_hk.py <bundle 폴더> <결과 폴더> name=<answers.jsonl> ...
"""
import json
import sys
from collections import Counter
from pathlib import Path


def read(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def parse(row):
    a = row.get("answer")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            return None
    return a if isinstance(a, dict) and a.get("같은인물") in ("예", "아니오") else None


def yes(a):
    return bool(a) and a.get("같은인물") == "예" and a.get("차이") == "있음"


def call(a):
    """쌍 단위 판정: 형식 오류 / 다른 인물 / 없음 / 종류."""
    if not a:
        return "형식 오류"
    if a.get("같은인물") == "아니오":
        return "다른 인물"
    return a.get("종류") if yes(a) else "없음"


def majority(calls):
    flagged = [c for c in calls if c not in ("없음", "다른 인물", "형식 오류")]
    if len(flagged) * 2 <= len(calls):
        return "없음"
    top = Counter(flagged).most_common()
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "없음"


def metrics(meta, calls):
    err = [m for m in meta if m["group"] == "error"]
    nod = [m for m in meta if m["group"] == "nodiff"]
    k = lambda kind: [m for m in err if m["assistant_target"]["종류"] == kind]
    flag = lambda m: calls[m["id"]] not in ("없음", "다른 인물", "형식 오류")
    hit = lambda m: calls[m["id"]] == m["assistant_target"]["종류"]
    return {"오류 「있음」": (sum(map(flag, err)), len(err)), "종류까지": (sum(map(hit, err)), len(err)),
            "좌우(종류까지)": (sum(map(hit, k("좌우"))), len(k("좌우"))), "생성소멸(종류까지)": (sum(map(hit, k("생성소멸"))), len(k("생성소멸"))),
            "차이 없음 오탐": (sum(map(flag, nod)), len(nod)),
            "다른 인물 답": (sum(calls[m["id"]] == "다른 인물" for m in meta), len(meta)),
            "형식 오류": (sum(calls[m["id"]] == "형식 오류" for m in meta), len(meta))}


def main(bundle, out, specs):
    meta = read(Path(bundle) / "t44.metadata.jsonl")
    ids = [m["id"] for m in meta]
    calls = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        rows = {r.get("key") or r.get("id"): r for r in read(path)}
        assert set(rows) == set(ids), (name, len(rows))
        calls[name] = {i: call(parse(rows[i])) for i in ids}
    names = list(calls)
    if len(names) >= 3:
        calls["다수결"] = {i: majority([calls[n][i] for n in names]) for i in ids}
    res = {n: metrics(meta, c) for n, c in calls.items()}
    cols = list(calls)
    lines = ["| 지표 | " + " | ".join(cols) + " | 범위(다수결 제외) |", "|---|" + "---:|" * len(cols) + "---|"]
    for key in res[cols[0]]:
        vals = [res[c][key][0] for c in names]
        lines.append(f"| {key} | " + " | ".join(f"{res[c][key][0]}/{res[c][key][1]}" for c in cols) + f" | {min(vals)}~{max(vals)} |")
    lines += ["", "| 쌍 | 정답 | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for m in meta:
        g = m["assistant_target"]["종류"]
        flag = " (정의 애매)" if m["episode"] in ("ep192", "ep216") and m["group"] == "error" else ""
        lines.append(f"| {m['id']}{flag} | {g} | " + " | ".join(calls[c][m["id"]] for c in cols) + " |")
    changed = {f"{a}-{b}": sum((calls[a][i] == "없음") != (calls[b][i] == "없음") for i in ids)
               for x, a in enumerate(names) for b in names[x + 1:]}
    lines += ["", "「있음/없음」이 바뀐 쌍 수(34쌍 중): " + ", ".join(f"{k} {v}" for k, v in changed.items())]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hk_table.md").write_text("\n".join(lines) + "\n")
    (out / "hk_scores.json").write_text(json.dumps({"metrics": res, "calls": calls, "changed": changed}, ensure_ascii=False, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
