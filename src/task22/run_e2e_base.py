"""stage 8 추가 비교: 학습 전 모델(adapter 없음)로 44교시 회차 전체 쌍(1,486개)을 추론합니다. 학습·조정은 하지 않습니다.
계획: docs/work/plans/task_22_stage8_end2end_plan.md 「추가 비교 실행 확정」

- 입력 읽기(load_t44)와 생성(generate_rows)은 run_t44_eval_v2.py의 함수를 그대로 부릅니다. 모델 불러오기도 같은 호출이고 LoRA만 붙이지 않습니다.
- 1단계(repro): 「판정만」 63쌍을 judge_v4.txt 문구(2026-11-26 기준선과 같은 입력)로 돌려 저장된 기준선 답과 비교합니다.
  입력 토큰 수가 63쌍 모두 같고 판단 다섯 칸이 61쌍 이상 같아야 통과입니다. 통과하지 못하면 2단계를 시작하지 않습니다.
- 2단계(e2e): 회차별 bundle을 seed2와 글자까지 같은 입력(v4_nosheet)으로 돌립니다. 답 내용은 출력하지 않고 파일에만 씁니다.
  끝난 회차는 <root>/<name>_<회차>_DONE이 남아, 끊긴 뒤 다시 돌리면 남은 회차만 돕니다. 끊긴 회차의 답 폴더는 _partial_N으로 옮깁니다.
"""
import argparse
import copy
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

REPRO_MIN_FIELDS = 61


def compare(new, old, fields):
    """new·old: key → 답 기록. 입력 토큰 수와 판단 칸이 같은지 셉니다."""
    assert set(new) == set(old) and len(old) == 63, "기준선과 쌍 집합이 다릅니다"
    pairs = []
    for k in old:
        pa, pb = json.loads(new[k]["answer"]), json.loads(old[k]["answer"])
        pairs.append({"key": k, "exact": new[k]["answer"] == old[k]["answer"], "fields": all(pa.get(f) == pb.get(f) for f in fields),
                      "same_tokens": new[k]["tokens"] == old[k]["tokens"], "same_images": new[k]["image_sha256"] == old[k]["image_sha256"]})
    check = {"pairs": len(pairs), "exact_answer_matches": sum(p["exact"] for p in pairs),
             "decision_field_matches": sum(p["fields"] for p in pairs), "same_token_pairs": sum(p["same_tokens"] for p in pairs),
             "same_image_pairs": sum(p["same_images"] for p in pairs), "min_field_matches": REPRO_MIN_FIELDS, "details": pairs}
    check["passed"] = (check["same_token_pairs"] == 63 and check["same_image_pairs"] == 63
                       and check["decision_field_matches"] >= REPRO_MIN_FIELDS)
    return check


def with_prompt(rows, prompt):
    """질문 글만 바꾼 입력을 돌려줍니다(그림·순서는 그대로)."""
    out = []
    for r in rows:
        r2 = {**r, "messages": copy.deepcopy(r["messages"])}
        assert r2["messages"][0]["content"][-1]["type"] == "text"
        r2["messages"][0]["content"][-1]["text"] = prompt
        out.append(r2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="base")
    parser.add_argument("--root", type=Path, required=True, help="결과 폴더(runs/<tag>)")
    parser.add_argument("--judge-bundle", type=Path, required=True, help="「판정만」 63쌍 bundle(bundle_v2)")
    parser.add_argument("--plain-prompt", type=Path, required=True, help="judge_v4.txt (기준선이 쓴 문구)")
    parser.add_argument("--baseline-answers", type=Path, required=True, help="2026-11-26 학습 전 「판정만」 답")
    parser.add_argument("--e2e-bundle", type=Path, required=True, help="회차별 bundle이 든 폴더(summary.json)")
    parser.add_argument("--variant", default="v4_nosheet")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    from output_protocol import LMFE_REVISION, MAX_NEW_TOKENS
    from run_lora_weighted import save, now
    from run_synth_train import CONFIG
    from lora_experiment_core import sha, read_jsonl
    from run_t44_eval_v2 import FIELDS, generate_rows, load_t44

    assert "앞 컷 쪽" not in Path(__file__).with_name("answer_schema.json").read_text(), "v4 schema가 아닙니다"
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0), "A100이 아니면 실행하지 않습니다"
    direct_url = importlib.metadata.distribution("lm-format-enforcer").read_text("direct_url.json")
    assert direct_url and LMFE_REVISION in direct_url
    summary = json.loads((args.e2e_bundle / "summary.json").read_text())
    out = args.root / args.name
    out.mkdir(parents=True, exist_ok=True)
    state = {"name": args.name, "adapter": None, "training": False, "status": "loading", "gpu": torch.cuda.get_device_name(0), "started_at": now(),
             "model": CONFIG["model"], "model_revision": CONFIG["model_revision"], "seed": CONFIG["seed"], "max_new_tokens": MAX_NEW_TOKENS,
             "variant": args.variant, "runner_sha256": sha(__file__), "eval_runner_sha256": sha(Path(__file__).with_name("run_t44_eval_v2.py")),
             "environment": {k: importlib.metadata.version(k) for k in
                             ["torch", "transformers", "accelerate", "pillow", "lm-format-enforcer", "jsonschema", "interegular"]},
             "decoder_source": json.loads(direct_url), "episodes": {}}
    run_json = out / f"run_{now().replace(':', '').replace('+', '_')}.json"
    save(run_json, state)
    try:
        torch.manual_seed(CONFIG["seed"])
        torch.cuda.manual_seed_all(CONFIG["seed"])
        model = AutoModelForImageTextToText.from_pretrained(CONFIG["model"], revision=CONFIG["model_revision"], dtype=torch.bfloat16,
                                                            device_map={"": 0}, attn_implementation="sdpa")
        processor = AutoProcessor.from_pretrained(CONFIG["model"], revision=CONFIG["model_revision"])
        decoder = build_token_enforcer_tokenizer_data(processor.tokenizer)

        check_path = out / "repro_check.json"
        if not (check_path.exists() and json.loads(check_path.read_text())["passed"]):
            rows = with_prompt(load_t44(args.judge_bundle, args.variant), args.plain_prompt.read_text().strip())
            rdir = out / "repro"
            if rdir.exists():
                rdir.rename(out / f"_repro_partial_{len(list(out.glob('_repro_partial_*')))}")
            rdir.mkdir()
            new = generate_rows(model, processor, rows, rdir / "answers.jsonl", decoder,
                                lambda row: {"group": row["group"], "image_sha256": row["image_sha256"]})
            check = compare({r["key"]: r for r in new}, {r["key"]: r for r in read_jsonl(args.baseline_answers)}, FIELDS)
            check.update(baseline_answers_sha256=sha(args.baseline_answers), plain_prompt_sha256=sha(args.plain_prompt), gpu=state["gpu"])
            save(check_path, check)
            print("REPRO_CHECK " + json.dumps({k: v for k, v in check.items() if k != "details"}, ensure_ascii=False), flush=True)
            assert check["passed"], "학습 전 기준선 재현 확인을 통과하지 못했습니다. 회차 전체 추론을 시작하지 않습니다."
        state["repro_check_sha256"] = sha(check_path)

        state["status"] = "generating"
        save(run_json, state)
        for ep, info in sorted(summary["episodes"].items()):
            done = args.root / f"{args.name}_{ep}_DONE"
            if done.exists():
                print(f"{args.name}_{ep} 이미 끝남", flush=True)
                continue
            bundle = args.e2e_bundle / ep
            assert sha(bundle / "checksums.json") == info["checksums_sha256"], ep
            rows = load_t44(bundle, args.variant, {"e2e": info["pairs"]})
            edir = out / ep / f"t44_{args.variant}"
            if edir.exists():
                edir.rename(out / ep / f"_partial_{len(list((out / ep).glob('_partial_*')))}")
            edir.mkdir(parents=True)
            answers = generate_rows(model, processor, rows, edir / "answers.jsonl", decoder,
                                    lambda row: {"group": row["group"], "image_sha256": row["image_sha256"]})
            assert len(answers) == info["pairs"]
            state["episodes"][ep] = {"answers": len(answers), "answers_sha256": sha(edir / "answers.jsonl"),
                                     "output_status": dict(Counter(a["output_validation"]["status"] for a in answers))}
            save(run_json, state)
            done.write_text("complete")
            print("T44_DONE " + json.dumps({"name": args.name, "episode": ep, **state["episodes"][ep]}, ensure_ascii=False), flush=True)
        state.update(status="complete", finished_at=now())
        save(run_json, state)
    except Exception as error:
        state.update(status="failed", reason=f"{type(error).__name__}: {error}", failed_at=now())
        save(run_json, state)
        raise


if __name__ == "__main__":
    main()
