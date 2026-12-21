"""44교시 63쌍 답 파일 여러 개(기준선, control, sheet)를 같은 채점기로 채점해 나란히 적습니다.

- 채점은 testset/score_judge_only.py를 고치지 않고 그대로 부릅니다(main 쌍 단위·종류까지, parting 따로).
- 무작위 기준선: (1) 쌍 단위 precision의 우연 수준 = 오류 쌍 / main 쌍, (2) task22/evaluate.py의 답 순열 비교값(500번, seed 20261126).
- 지표 정의는 docs/work/working/task_22_stage4_t44_test_plan.md에 추론 전에 고정했습니다. 이 스크립트도 답을 보기 전에 썼습니다.
사용: python score_t44_lora.py <결과 폴더> 기준선=<answers.jsonl> control=<answers.jsonl> sheet=<answers.jsonl>
"""
import contextlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTSET = HERE.parent / "testset"
sys.path.insert(0, str(TESTSET))
import score_judge_only  # noqa: E402
from evaluate import evaluate, read_rows  # noqa: E402


def frac(n, d):
    return f"{n}/{d}" + (f" ({n / d:.3f})" if d else " (-)")


def cell(code, answer):
    if not answer:
        return "형식 오류"
    if answer.get("같은인물") == "아니오":
        return "다른 인물"
    if not score_judge_only.yes(answer):
        return "없음"
    mark = "✓" if answer.get("종류") == code else "✗"
    return f"{answer.get('종류')}·{answer.get('부위')} {mark}"


def main(out, named):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = read_rows(TESTSET / "t44_judge_only.jsonl")
    results = {}
    for name, path in named:
        save = out / f"score_{name}.json"
        with contextlib.redirect_stdout(io.StringIO()):
            score_judge_only.main(str(path), str(save))
        s = json.loads(save.read_text())
        answers = read_rows(path)
        e = evaluate(inputs, answers)
        status = {}
        for a in answers:
            k = a.get("output_validation", {}).get("status", "기록 없음")
            status[k] = status.get(k, 0) + 1
        results[name] = {"answers_path": str(path), "judge_only": s, "output_status": status,
                         "evaluate_diagnostics": e["diagnostics"], "evaluate_binary": e["binary"], "evaluate_typed_micro": e["typed_micro"],
                         "permutation_reference": e["permutation_reference"]}
        assert (e["binary"]["tp"], e["binary"]["fp"]) == (s["main_pair"]["tp"], s["main_pair"]["fp"]) or not e["valid_for_reporting"], \
            "두 채점기의 쌍 단위 TP/FP가 다릅니다"
    names = [n for n, _ in named]
    first = results[names[0]]["judge_only"]
    n_err, n_nod, n_par = first["main_pair"]["error_pairs"], first["main_pair"]["nodiff_pairs"], first["parting"]["pairs"]
    rows = [("오류 쌍에 「있음」 (recall)", lambda s: frac(s["main_pair"]["tp"], n_err)),
            ("차이 없음 쌍에 「있음」 (오탐)", lambda s: frac(s["main_pair"]["fp"], n_nod)),
            ("쌍 단위 precision", lambda s: frac(s["main_pair"]["tp"], s["main_pair"]["tp"] + s["main_pair"]["fp"])),
            ("쌍 단위 F1", lambda s: f"{s['main_pair']['f1']:.3f}"),
            ("쌍 단위 F2", lambda s: f"{s['main_pair'].get('f2', float('nan')):.3f}"),
            ("종류까지 recall", lambda s: frac(s["main_kind"]["tp"], n_err)),
            ("종류까지 precision", lambda s: frac(s["main_kind"]["tp"], s["main_kind"]["all_yes"])),
            ("종류까지 F1", lambda s: f"{s['main_kind']['f1']:.3f}"),
            ("종류까지 F2", lambda s: f"{s['main_kind'].get('f2', float('nan')):.3f}"),
            ("종류·부위까지 맞은 수", lambda s: frac(s["main_kind"]["part_ok"], n_err)),
            ("좌우 recall(종류까지)", lambda s: frac(s["by_code"]["좌우"]["kind_ok"], s["by_code"]["좌우"]["lines"])),
            ("생성소멸 recall(종류까지)", lambda s: frac(s["by_code"]["생성소멸"]["kind_ok"], s["by_code"]["생성소멸"]["lines"])),
            ("오탐의 종류", lambda s: json.dumps(s["nodiff_yes_kinds"], ensure_ascii=False)),
            ("「다른 인물」로 답한 수(error/nodiff/parting)", lambda s: "/".join(str(s["same_person_no"].get(g, 0)) for g in ("error", "nodiff", "parting"))),
            ("형식 오류", lambda s: str(s["unparsed"]))]
    lines = [f"main = error {n_err} + nodiff {n_nod} = {n_err + n_nod}쌍. 쌍 단위 precision의 우연 수준 = {n_err}/{n_err + n_nod} = {n_err / (n_err + n_nod):.3f}", "",
             "| main 52쌍 | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(results[n]["judge_only"]) for n in names) + " |")
    lines.append("| 답 순열 비교값(종류 일치 F1 평균, 500번) | " + " | ".join(f"{results[n]['permutation_reference']['mean_typed_f1']:.3f}" for n in names) + " |")
    lines += ["", f"| parting {n_par}쌍(따로) | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names),
              "| 「있음」 | " + " | ".join(frac(results[n]["judge_only"]["parting"]["yes"], n_par) for n in names) + " |",
              "| 좌우로 답함 | " + " | ".join(frac(results[n]["judge_only"]["parting"]["lr"], n_par) for n in names) + " |",
              "", "| 정답지 줄 | 정답 | " + " | ".join(names) + " |", "|---:|---|" + "---|" * len(names)]
    for row, info in first["error_answers"].items():
        lines.append(f"| {row} | {info['code']}·{info['part']} | " + " | ".join(
            cell(info["code"], results[n]["judge_only"]["error_answers"][row]["answer"]) for n in names) + " |")
    (out / "score_table.md").write_text("\n".join(lines) + "\n")
    (out / "scores_local.json").write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], [tuple(a.split("=", 1)) for a in sys.argv[2:]])
