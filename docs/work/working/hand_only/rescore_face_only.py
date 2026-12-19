"""이미 있는 판정 모델 답을 「얼굴이 보이는 쌍만」 남겨 다시 채점한다(모델을 다시 돌리지 않음).
제외 목록: hand_only_result.jsonl의 exclude=true(H·B·사람이 「아님」이라 한 쌍, 2026-12-02 담당자 확정).
채점 규칙은 task_22 보고서와 같다:
  「있음」 = 같은인물이 「아니오」가 아니고 차이=있음이고 종류가 좌우·생성소멸.
  종류까지 = 「있음」이면서 종류가 정답과 같음. precision은 쌍 단위(「있음」 중 오류 쌍).
쓰는 법: python rescore_face_only.py  → face_only_scores.json, 표를 화면에 출력
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
O = "/Users/a/Documents/Codex/2026-11-26/lo/outputs"
DRIVE = "/Users/a/Library/CloudStorage/GoogleDrive-<계정>/My Drive/capstone_colab"
T44_SCORE = os.path.join(HERE, "..", "task22", "results", "t44_a100_bf16_v4_01", "score.json")  # 정답 종류(details.gold)

T44 = {
    "학습 전": f"{DRIVE}/task22_baseline_v4_json1/runs/t44_a100_bf16_v4_json1_01/answers.jsonl",
    "train422 control": f"{O}/t44_lora_eval_v1/run/control/t44/answers.jsonl",
    "train422 seed2": f"{O}/var_runs_a100_v1/run/seed2/t44_v4_nosheet/answers.jsonl",
    "train422 seed3": f"{O}/seed3_hk_a100_v1/run/seed3/t44_v4_nosheet/answers.jsonl",
    "train70 s1": f"{O}/stage7_a100_v1/run/t70_s1/t44_v4_nosheet/answers.jsonl",
    "train70 s2": f"{O}/stage7_a100_v1/run/t70_s2/t44_v4_nosheet/answers.jsonl",
    "train70 s3": f"{O}/stage7_a100_v1/run/t70_s3/t44_v4_nosheet/answers.jsonl",
    "+A": f"{O}/t44_lora_eval_v1/run/sheet/t44/answers.jsonl",
    "+B": f"{O}/t44_lora_eval_v1/run2/base_B/t44_b_nosheet/answers.jsonl",
    "+A+B": f"{O}/t44_lora_eval_v1/run2/A_B/t44_b_nosheet/answers.jsonl",  # task_22 보고서 수치와 같은 파일
}
HK = {
    "train422 control": f"{O}/seed3_hk_a100_v1/run/hk/control/t44_v4_nosheet/answers.jsonl",
    "train422 seed2": f"{O}/seed3_hk_a100_v1/run/hk/seed2/t44_v4_nosheet/answers.jsonl",
    "train422 seed3": f"{O}/seed3_hk_a100_v1/run/hk/seed3/t44_v4_nosheet/answers.jsonl",
    "train70 s1": f"{O}/stage7_a100_v1/run/hk/t70_s1/t44_v4_nosheet/answers.jsonl",
    "train70 s2": f"{O}/stage7_a100_v1/run/hk/t70_s2/t44_v4_nosheet/answers.jsonl",
    "train70 s3": f"{O}/stage7_a100_v1/run/hk/t70_s3/t44_v4_nosheet/answers.jsonl",
}


def gold_kinds():
    g = {d["key"]: d["gold"] for d in json.load(open(T44_SCORE, encoding="utf-8"))["details"]}
    for r in map(json.loads, open(f"{O}/hk_eval_v1/bundle/t44.metadata.jsonl", encoding="utf-8")):
        g[r["id"]] = r["assistant_target"]["종류"] if r["group"] == "error" else "없음"
    for r in map(json.loads, open(f"{O}/t44_lora_eval_v1/bundle_v2/t44.metadata.jsonl", encoding="utf-8")):
        g.setdefault(r["id"], "없음")  # nodiff·parting
    return g


def positive(answer):
    try:
        a = json.loads(answer)
    except (TypeError, json.JSONDecodeError):
        return None
    if a.get("같은인물") == "아니오" or a.get("차이") != "있음" or a.get("종류") not in ("좌우", "생성소멸"):
        return None
    return a["종류"]


def score(path, gold, keep):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["group"] in ("error", "nodiff")]
    rows = [r for r in rows if keep(r["key"])]
    err = [r for r in rows if r["group"] == "error"]
    nod = [r for r in rows if r["group"] == "nodiff"]
    hit = sum(positive(r["answer"]) is not None for r in err)
    typed = sum(positive(r["answer"]) == gold[r["key"]] for r in err)
    fp = sum(positive(r["answer"]) is not None for r in nod)
    prec = hit / (hit + fp) if hit + fp else 0.0
    rec = hit / len(err) if err else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"error_n": len(err), "nodiff_n": len(nod), "hit": hit, "typed": typed, "fp": fp,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "chance_precision": round(len(err) / len(rows), 3) if rows else None}


def main():
    res = [json.loads(l) for l in open(os.path.join(HERE, "hand_only_result.jsonl"), encoding="utf-8")]
    excluded = {r["pair_id"] for r in res if r["exclude"] and r["set"] in ("t44", "hk")}
    gold = gold_kinds()
    out = {"excluded_test_pairs": sorted(excluded), "t44": {}, "hk": {}}
    for name, models in (("t44", T44), ("hk", HK)):
        for m, p in models.items():
            out[name][m] = {"전체": score(p, gold, lambda k: True),
                            "얼굴만": score(p, gold, lambda k: k not in excluded)}
    json.dump(out, open(os.path.join(HERE, "face_only_scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name in ("t44", "hk"):
        print(f"\n## {name}")
        print("| 모델 | 범위 | 오류 「있음」 | 종류까지 | 차이 없음 오탐 | precision | F1 |")
        for m, v in out[name].items():
            for sc, s in v.items():
                print(f"| {m} | {sc} | {s['hit']}/{s['error_n']} | {s['typed']}/{s['error_n']} | {s['fp']}/{s['nodiff_n']} "
                      f"| {s['precision']} (우연 {s['chance_precision']}) | {s['f1']} |")


if __name__ == "__main__":
    main()
