"""기존 44교시 채점 결과(scores_local.json)의 TP·FP로 F2를 다시 계산합니다. 답을 다시 채점하지 않습니다.

- F2 = 5PR / (4P + R), β=2. recall에 precision의 4배 무게(2026-12-01 멘토링).
- 쌍 단위: TP = 오류 쌍에 「있음」, FP = 차이 없음 쌍에 「있음」, recall 분모 = 오류 쌍 13.
- 종류까지: TP = 정답 종류로 「있음」, precision 분모 = 모든 「있음」(score_judge_only.py와 같은 정의).
- 「모두 있음」 기준선: 52쌍 전부 「있음」이라고 답했을 때의 값. F2는 recall 쪽 무게가 커서 이 기준선이 높습니다.
사용: python f2_from_scores.py <out.md> 이름=<scores_local.json>:<run 이름> ...
"""
import json
import sys
from pathlib import Path


def fbeta(tp, fp, n, beta):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n if n else 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r) if b2 * p + r else 0.0


def main(out, specs):
    rows, n_err, n_nod = [], None, None
    for spec in specs:
        label, rest = spec.split("=", 1)
        path, run = rest.rsplit(":", 1)
        s = json.loads(Path(path).read_text())[run]["judge_only"]
        m, k = s["main_pair"], s["main_kind"]
        assert (n_err, n_nod) in ((None, None), (m["error_pairs"], m["nodiff_pairs"])), "시험셋 크기가 run마다 다릅니다"
        n_err, n_nod = m["error_pairs"], m["nodiff_pairs"]
        f1 = fbeta(m["tp"], m["fp"], n_err, 1)
        assert abs(round(f1, 3) - m["f1"]) < 1e-9, (label, f1, m["f1"])  # 기존 F1과 같은 TP·FP를 쓰는지 확인
        rows.append((label, m["tp"], m["fp"], f1, fbeta(m["tp"], m["fp"], n_err, 2),
                     k["tp"], k["all_yes"], fbeta(k["tp"], k["all_yes"] - k["tp"], n_err, 1), fbeta(k["tp"], k["all_yes"] - k["tp"], n_err, 2)))
    rows.append(("(참고) 52쌍 모두 「있음」", n_err, n_nod, fbeta(n_err, n_nod, n_err, 1), fbeta(n_err, n_nod, n_err, 2), None, None, None, None))
    lines = [f"44교시 main {n_err + n_nod}쌍(오류 {n_err} + 차이 없음 {n_nod}). F2 = 5PR/(4P+R). `task22/f2_from_scores.py`로 계산.", "",
             "| run | 쌍 TP/13 | 쌍 FP/39 | 쌍 F1 | 쌍 F2 | 종류 TP/13 | 「있음」 수 | 종류 F1 | 종류 F2 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    for r in rows:
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
