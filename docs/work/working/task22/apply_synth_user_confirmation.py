"""synth_audit_v1 manifest에 사용자 확인(팀원 검수 후 업로드)을 반영해 새 디렉터리에 씁니다. v1은 수정하지 않습니다.

반영 규칙
- 정상 후보(N)는 같은 사례의 오류 pair(E)가 '학습 입력 생성 가능'일 때만 정상 label을 줍니다.
  해당 사례는 팀원 문맥 재검수에서 기준컷이 원본(normal_cut)과 같은 상태라고 '적합' 판정을 받았습니다.
- 팀원 스스로 '판정 보류'·'재작업 필요'로 남긴 사례와 독립 기준컷이 없는 사례는 E·N 모두 그대로 둡니다.
사용: python apply_synth_user_confirmation.py --src <synth_audit_v1> --out <새 디렉터리>
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

CONFIRMATION = {
    "confirmed_on": "2026-11-28",
    "timezone": "Asia/Seoul",
    "source": "사용자의 현재 대화 명시적 확인",
    "user_quote": "아니 전부 다 팀원이 확인해서 올린 거라니까 구글 드라이브에는.",
    "reviewer_as_recorded": "팀원(이름 미기재)",
    "applied_to": "오류 pair가 학습 입력 생성 가능인 사례의 정상 후보",
    "not_applied_to": "팀원 기록상 문맥 판정 보류·재작업 필요 사례, 독립 기준컷 없는 사례",
}
NORMAL_GOLD = {"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음",
               "근거": "좌우·생성소멸 범위에서 확인된 오류가 없습니다."}
TIERS = {"학습 입력 생성 가능": "ready", "추가 확인 필요": "needs_check", "중복·누수로 제외": "excluded"}


def main(src, out):
    rows = [json.loads(x) for x in (src / "manifest_all.jsonl").read_text().splitlines()]
    e_ready = {r["case_id"] for r in rows if r["pair_kind"] == "합성 오류" and r["tier"] == "학습 입력 생성 가능"}
    out.mkdir(exist_ok=False)
    for r in rows:
        if r["pair_kind"] == "원본 정상 후보" and r["case_id"] in e_ready:
            assert r["tier"] == "추가 확인 필요" and r["reference_cut"]
            r["tier"] = "학습 입력 생성 가능"
            r["gold_candidate"] = dict(NORMAL_GOLD)
            r["label_evidence"]["normal_confirmation"] = CONFIRMATION
            r["reasons_before_confirmation"] = r["reasons"]
            r["reasons"] = []
    for tier, name in TIERS.items():
        (out / f"manifest_{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["tier"] == tier))
    (out / "manifest_all.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    counts = defaultdict(Counter)
    for r in rows:
        kind = r["target"]["종류"] if r["pair_kind"] == "합성 오류" else "정상"
        counts[f"{r['work']}|{kind}"][r["tier"]] += 1
    summary = {"source": str(src), "confirmation": CONFIRMATION,
               "tier_totals": dict(Counter(r["tier"] for r in rows)),
               "pair_counts": {k: dict(v) for k, v in sorted(counts.items())}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(**vars(p.parse_args()))
