"""검증셋 v2(기존 개발 validation 16쌍 + 합성 추가분 32쌍)로 모델들을 채점해 나란히 적습니다.

- 지표는 기존 validation과 같습니다(lora_experiment_core.score_predictions + longtrain_metrics.comparison_metrics):
  구조 정답(다섯 항목 모두), 같은 인물 정상 오탐, 좌우·생성소멸 종류 recall.
- 기존 16쌍과 추가분 32쌍(전부 합성)은 따로 적고, 합친 48쌍도 적습니다(지난_실험_함정 13번).
- 판정 기준(계획서, 결과 전 확정): 검증셋 v2에서 좌우 종류 recall이 base(control)보다 3건 이상 높고, 같은 인물 정상 오탐이 늘지 않으면 「개선」.
사용: python score_val_v2.py <결과 폴더> name=<orig16 answers>,<orig16 metadata>,<add32 answers> ...
"""
import json
import sys
from pathlib import Path

from lora_experiment_core import score_predictions
from longtrain_metrics import comparison_metrics

ADD_META = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/val_v2/bundle/t44.metadata.jsonl")


def read(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def metrics(rows, answers):
    s = score_predictions(rows, answers)
    m = comparison_metrics(rows, s)
    kinds = {k: {"hits": sum(d["gold"] == k and d["prediction"] == k for d in s["details"]),
                 "count": sum(d["gold"] == k for d in s["details"])} for k in ("좌우", "생성소멸")}
    return {"pairs": s["pairs"], "structured": s["structured_target_hits"], "normal_fp": m["normal_fp"], "normal_count": m["normal_count"],
            "different_fp": m["different_person_fp"], "different_count": m["different_person_count"], "kind": kinds,
            "invalid": m["invalid_count"], "prediction_counts": m["prediction_counts"]}


def main(out, specs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    add_meta = read(ADD_META)
    add_rows = [{"id": m["id"], "metadata": m} for m in add_meta]
    res = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        orig_ans, orig_meta, add_ans = paths.split(",")
        om = {m["id"]: m for m in read(orig_meta) if m["split"] == "validation"}
        oa = read(orig_ans)
        orows = [{"id": a["key"], "metadata": om[a["key"]]} for a in oa]
        aa = read(add_ans)
        res[name] = {"orig16": metrics(orows, oa), "add32": metrics(add_rows, aa), "all48": metrics(orows + add_rows, oa + aa)}
    fmt = lambda d: f"{d['hits']}/{d['count']}"
    lines = []
    for part, title in (("orig16", "기존 개발 validation 16쌍(실제·합성 섞임)"), ("add32", "추가분 32쌍(합성 16사례)"), ("all48", "합계 48쌍")):
        lines += [f"### {title}", "", "| 모델 | 구조 정답 | 같은 인물 정상 오탐 | 다른 인물 오탐 | 좌우 recall | 생성소멸 recall | 형식 오류 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for n, r in res.items():
            d = r[part]
            lines.append(f"| {n} | {d['structured']}/{d['pairs']} | {d['normal_fp']}/{d['normal_count']} | {d['different_fp']}/{d['different_count']} | "
                         f"{fmt(d['kind']['좌우'])} | {fmt(d['kind']['생성소멸'])} | {d['invalid']} |")
        lines.append("")
    if "control" in res:
        c = res["control"]["all48"]
        lines += ["### 판정(계획서 기준, 합계 48쌍, control 대비)", "", "| 모델 | 좌우 recall 차이 | 정상 오탐 차이 | 판정 |", "|---|---:|---:|---|"]
        for n, r in res.items():
            if n == "control":
                continue
            d = r["all48"]
            dl = d["kind"]["좌우"]["hits"] - c["kind"]["좌우"]["hits"]
            df = d["normal_fp"] - c["normal_fp"]
            lines.append(f"| {n} | {dl:+d} | {df:+d} | {'개선' if dl >= 3 and df <= 0 else '미달'} |")
    (out / "val_v2_table.md").write_text("\n".join(lines) + "\n")
    (out / "val_v2_scores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
