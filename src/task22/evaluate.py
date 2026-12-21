"""좌우·생성소멸 판정 결과를 채점하고 실행별 보고서를 만듭니다."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

CODES = ("좌우", "생성소멸")
PARTS = ("머리", "얼굴", "상의", "하의", "손·팔", "신발", "소품", "없음")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("중복 key가 있습니다. 결과를 임의로 덮어써 채점하지 않습니다.")
    return rows


def prediction(row):
    if row.get("error"):
        return None, "execution_error", None
    if row.get("output_validation", {}).get("status", "ok") != "ok":
        return None, row["output_validation"]["status"], None
    text = row.get("answer", "")
    if not isinstance(text, str):
        return None, "invalid_json", None
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4]
    try:
        a = json.loads(text)
    except (ValueError, TypeError):
        return None, "invalid_json", None
    if not isinstance(a, dict):
        return None, "invalid_schema", None
    if (a.get("같은인물") not in ("예", "아니오") or a.get("차이") not in ("있음", "없음")
            or a.get("종류") not in (*CODES, "없음", "색속성") or a.get("부위") not in PARTS
            or not all(isinstance(a.get(k), str) for k in ("소품", "근거"))):
        return None, "invalid_schema", a
    if a["종류"] == "색속성":
        return "없음", "out_of_scope", a
    if ((a["차이"] == "없음") != (a["종류"] == "없음")
            or (a["같은인물"] == "아니오" and a["차이"] != "없음")):
        return None, "inconsistent_schema", a
    return a["종류"], "ok", a


def metrics(tp, fp, fn, tn=None):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "f2": 5 * p * r / (4 * p + r) if 4 * p + r else 0.0,  # β=2, 2026-12-01 멘토링에서 추가
            "precision_fraction": f"{tp}/{tp + fp}", "recall_fraction": f"{tp}/{tp + fn}"}


def summarize(gold, pred):
    positive = lambda c: c in CODES
    binary = metrics(sum(positive(g) and positive(p) for g, p in zip(gold, pred)),
                     sum(g == "없음" and positive(p) for g, p in zip(gold, pred)),
                     sum(positive(g) and not positive(p) for g, p in zip(gold, pred)),
                     sum(g == p == "없음" for g, p in zip(gold, pred)))
    strict_tp = sum(g in CODES and g == p for g, p in zip(gold, pred))
    strict = metrics(strict_tp, sum(positive(p) for p in pred) - strict_tp,
                     sum(positive(g) for g in gold) - strict_tp)
    by_code = {c: metrics(sum(g == p == c for g, p in zip(gold, pred)),
                         sum(p == c and g != c for g, p in zip(gold, pred)),
                         sum(g == c and p != c for g, p in zip(gold, pred))) for c in CODES}
    return {"binary": binary, "typed_micro": strict, "by_code": by_code,
            "macro_f1": sum(x["f1"] for x in by_code.values()) / len(CODES)}


def evaluate(inputs, answers, shuffles=500):
    expected = {r["key"]: r for r in inputs}
    actual = {r["key"]: r for r in answers}
    if len(expected) != len(inputs) or len(actual) != len(answers):
        raise ValueError("중복 key")
    if expected.keys() != actual.keys():
        raise ValueError(f"입력과 답 불일치: 누락 {len(expected.keys() - actual.keys())}, 추가 {len(actual.keys() - expected.keys())}")
    main, extra, diagnostics = [], [], Counter()
    for key, r in expected.items():
        if r["group"] not in ("error", "nodiff", "parting"):
            raise ValueError(f"지원하지 않는 묶음: {r['group']}")
        g = "없음" if r["group"] == "nodiff" else "좌우" if r["group"] == "parting" else r["code"]
        if g not in (*CODES, "없음"):
            raise ValueError("정답에 범위 밖 종류가 있습니다.")
        p, status, a = prediction(actual[key])
        diagnostics[status] += 1
        rec = {"key": key, "gold": g, "prediction": p, "status": status,
               "part_correct": bool(a and g in CODES and p == g and a["부위"] == r.get("part"))}
        (extra if r["group"] == "parting" else main).append(rec)
    gold, pred = [r["gold"] for r in main], [r["prediction"] for r in main]
    result = {"scope": list(CODES), "main_pairs": len(main), "gold_counts": dict(Counter(gold)),
              "diagnostics": dict(diagnostics), "valid_for_reporting": not any(
                  n for k, n in diagnostics.items() if k not in ("ok", "out_of_scope")),
              **summarize(gold, pred), "part_correct": sum(r["part_correct"] for r in main),
              "parting": {"pairs": len(extra), "typed_hits": sum(r["prediction"] == "좌우" for r in extra)},
              "details": main + extra}
    if shuffles:
        rng, values = random.Random(20261126), []
        for _ in range(shuffles):
            shuffled = pred.copy()
            rng.shuffle(shuffled)
            values.append(summarize(gold, shuffled)["typed_micro"]["f1"])
        result["permutation_reference"] = {"repeats": shuffles, "seed": 20261126,
                                             "mean_typed_f1": sum(values) / len(values)}
    return result


def report(result, metadata):
    lines = ["# task_22 baseline 실행 보고서", "", "- 평가: 사람이 고른 두 컷의 판정 단계입니다. 전체 pipeline 성능이 아닙니다.",
             f"- 상태: {'채점 완료' if result['valid_for_reporting'] else '무효 출력 또는 실행 오류가 있어 최종 성능 보고 보류'}",
             f"- 주요 묶음: {result['main_pairs']}쌍, 정답 분포 {result['gold_counts']}",
             "- 범위: 좌우·생성소멸. 색속성 답은 범위 밖으로 세며 별도 집계합니다.", "",
             "| 평가 | Precision (분자/분모) | Recall (분자/분모) | F1 |", "| --- | --- | --- | --- |"]
    for name, m in [("오류 유무", result["binary"]), ("종류 일치 micro", result["typed_micro"]), *result["by_code"].items()]:
        lines.append(f"| {name} | {m['precision']:.4f} ({m['precision_fraction']}) | {m['recall']:.4f} ({m['recall_fraction']}) | {m['f1']:.4f} |")
    lines += ["", f"- 진단: {result['diagnostics']}", f"- 종류·부위 모두 일치: {result['part_correct']}",
              f"- 가르마 별도 평가: {result['parting']['typed_hits']}/{result['parting']['pairs']} (좌우로 맞힌 수)",
              f"- 답 순열 비교값: {result.get('permutation_reference', '계산하지 않음')}", "",
              "## 실행 기록", "", "```json", json.dumps(metadata, ensure_ascii=False, indent=2), "```", "",
              "## 해석 제한", "", "- 기존 T4 4bit v3와 A100 bf16 v4는 조건이 달라 prompt만의 효과로 해석하지 않습니다.",
              "- 이후 LoRA 비교에는 같은 v4·입력·해상도·환경·JSON decoder 조건을 사용합니다.",
              "- test 결과로 학습 설정을 선택하지 않습니다. 사람의 근거 대조는 별도로 기록해야 합니다.",
              "- 이 보고서는 자동 채점 기록입니다. 이미지의 정답성이나 근거를 재검수했다는 뜻이 아닙니다.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.run_dir / "run.json").read_text())
    if meta["input_sha256"] != digest(args.inputs):
        raise ValueError("실행 입력과 채점 입력의 hash가 다릅니다.")
    result = evaluate(read_rows(args.inputs), read_rows(args.run_dir / "answers.jsonl"))
    (args.run_dir / "score.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (args.run_dir / "report.md").write_text(report(result, meta))
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
