"""시트 포함 epoch20 저장 출력에서 좌우 threshold만 바꿔 fp_c24 제거와 recall 유지를 동시에 할 수 있는지 판정합니다.

GPU를 쓰지 않습니다. 저장된 validation 답, margin, metadata만 읽고 기존 후처리·채점 함수를 그대로 씁니다.
사용: python sheet70_lr_threshold_check.py --outputs <산출물 루트> --out <새 결과 디렉터리>
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apply_class_threshold import apply_class_threshold  # noqa: E402
from lora_experiment_core import read_jsonl, score_predictions  # noqa: E402
from threshold_diagnostic import is_error  # noqa: E402

FP = "fp_c24"
AD_THRESHOLD = 1.69  # 생성소멸 고정
OLD_LR = 4.44


def load(outputs):
    meta = [json.loads(x) for x in (outputs / "sft_sheet_v1/base/examples.metadata.jsonl").read_text().splitlines()]
    rows = [{"id": m["id"], "metadata": m} for m in meta if m["split"] == "validation"]
    answers = read_jsonl(outputs / "sheet_train70_v1/sheet/validation/answers.jsonl")
    likes = read_jsonl(outputs / "sheet70_threshold_v1/likelihoods.jsonl")
    decisions = json.loads((outputs / "sheet70_threshold_v1/decisions.json").read_text())
    result = json.loads((outputs / "sheet70_threshold_v1/result.json").read_text())
    assert [r["id"] for r in rows] == [a["key"] for a in answers] == [d["key"] for d in decisions]
    assert len(rows) == 16
    margins = {r["key"]: r["margin"] for r in likes}
    # likelihoods.jsonl과 decisions.json의 margin이 같은 값인지 확인
    for d in decisions:
        if "margin" in d:
            assert d["margin"] == margins[d["key"]], d["key"]
    assert set(margins) == {a["key"] for a in answers if is_error(a)}
    return rows, answers, margins, result


def condition(rows, answers, margins, lr):
    post, decisions = apply_class_threshold(answers, margins, {"좌우": lr, "생성소멸": AD_THRESHOLD})
    return score_predictions(rows, post), decisions


def summary(score, rows, decisions):
    gold = {r["id"]: r["metadata"]["assistant_target"] for r in rows}
    det = {d["key"]: d for d in score["details"]}
    same_normal = [k for k, g in gold.items() if g["종류"] == "없음" and g["같은인물"] == "예"]
    other_normal = [k for k, g in gold.items() if g["종류"] == "없음" and g["같은인물"] != "예"]
    return {
        "fp_c24_prediction": det[FP]["prediction"],
        "same_person_normal_fp": sum(det[k]["prediction"] != "없음" for k in same_normal),
        "same_person_normal_n": len(same_normal),
        "other_person_normal_fp": sum(det[k]["prediction"] != "없음" for k in other_normal),
        "lr_recall": score["by_code"]["좌우"]["recall_fraction"],
        "ad_recall": score["by_code"]["생성소멸"]["recall_fraction"],
        "structured": score["structured_target_hits"],
        "suppressed": [d["key"] for d in decisions if d["action"] == "suppressed"],
    }


def main(outputs, out):
    rows, answers, margins, saved = load(outputs)
    gold = {r["id"]: r["metadata"]["assistant_target"]["종류"] for r in rows}
    raw = {a["key"]: (json.loads(a["answer"])["종류"] if is_error(a) else "없음") for a in answers}

    m_fp = margins[FP]
    lr_hits = {k: margins[k] for k in gold if gold[k] == "좌우" and raw[k] == "좌우"}
    assert len(lr_hits) == 8
    m_min_key = min(lr_hits, key=lr_hits.get)
    m_min = lr_hits[m_min_key]
    interval_exists = m_fp < m_min  # m_FP < t <= m_min 이 비어 있지 않을 조건

    # ① raw, ② 기존, ③ fp_c24 제거 최대 보존
    raw_score = score_predictions(rows, answers)
    old_score, old_dec = condition(rows, answers, margins, OLD_LR)
    assert raw_score == saved["before"] and old_score == saved["after"], "저장 result.json 재현 실패"
    if interval_exists:
        lr3 = m_fp + (m_min - m_fp) / 2
        assert m_fp < lr3 <= m_min
    else:
        lr3 = math.nextafter(m_fp, math.inf)
    new_score, new_dec = condition(rows, answers, margins, lr3)
    assert new_score["details"][[r["id"] for r in rows].index(FP)]["prediction"] == "없음"

    lr_rows = [k for k in gold if gold[k] == "좌우"] + [FP]
    table = []
    for k in lr_rows:
        rk = raw[k]
        th = {"좌우": OLD_LR, "생성소멸": AD_THRESHOLD}.get(rk)
        m = margins.get(k)
        table.append({"key": k, "gold": gold[k], "raw": rk, "margin": m, "threshold_old": th,
                      "after_old": ("유지" if m >= th else "보류") if m is not None else "raw 누락(미산출)",
                      "after_new": ("유지" if m >= lr3 else "보류") if (m is not None and rk == "좌우") else
                                   ("raw 누락(미산출)" if m is None else ("유지" if m >= AD_THRESHOLD else "보류"))})
    lost = sorted([(k, margins[k]) for k in lr_hits if margins[k] < lr3], key=lambda x: x[1])
    result = {
        "scope": "개발 validation 16쌍, 저장 출력 로컬 재채점",
        "m_FP": m_fp, "m_min": m_min, "m_min_key": m_min_key, "interval_exists": interval_exists,
        "lr_threshold_condition3": lr3, "lr_hits_lost_condition3": lost,
        "tie_note": {"r46_margin": margins["err_d78271741521fb5e_r46"], "fp_c24_margin": m_fp,
                     "fp_minus_r46": m_fp - margins["err_d78271741521fb5e_r46"]},
        "comparison": {
            "1_raw": {"lr_threshold": None, "ad_threshold": None, **summary(raw_score, rows, [])},
            "2_old": {"lr_threshold": OLD_LR, "ad_threshold": AD_THRESHOLD, **summary(old_score, rows, old_dec)},
            "3_fp_removed": {"lr_threshold": lr3, "ad_threshold": AD_THRESHOLD, **summary(new_score, rows, new_dec)},
        },
        "table": table,
    }
    out.mkdir(exist_ok=False)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (out / "score_condition3.json").write_text(json.dumps(new_score, ensure_ascii=False, indent=2) + "\n")
    (out / "decisions_condition3.json").write_text(json.dumps(new_dec, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(**vars(p.parse_args()))
