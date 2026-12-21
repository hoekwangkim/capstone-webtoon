"""학습이 끝난 LoRA adapter로 (1) 개발 validation 16쌍 재현 확인, (2) 44교시 63쌍 추론을 합니다. 학습·조정은 하지 않습니다.

- 모델 불러오기·LoRA 구조·생성 설정은 run_synth_train.py(학습 run)의 validation 생성과 같습니다.
- adapter는 병합하지 않고, 같은 LoRA 구조에 저장된 weight를 넣은 뒤 hash가 학습 run.json의 final_adapter와 같은지 확인합니다.
- validation 단계: 같은 실행기로 16쌍을 생성해 학습 run이 저장한 답과 비교합니다(44교시 답을 보기 전에 실행기가 맞는지 확인).
- t44 단계: 두 arm의 validation 확인이 모두 통과한 경우에만 63쌍을 생성합니다. 답 내용은 출력하지 않고 파일에만 씁니다.
조건은 docs/work/working/task_22_stage4_t44_test_plan.md에 추론 전에 고정했습니다.
"""
import argparse
import hashlib
import importlib.metadata
import json
import time
from collections import Counter
from pathlib import Path

FIELDS = ["같은인물", "차이", "종류", "부위", "소품"]


def pixel_hash(im):
    return hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode() + im.tobytes()).hexdigest()


def load_t44(bundle, arm):
    """bundle checksum과 그림 hash를 확인하고 63쌍 입력을 읽습니다. 정답은 읽지 않습니다."""
    from PIL import Image
    from lora_experiment_core import sha
    bundle = Path(bundle).resolve()
    checks = json.loads((bundle / "checksums.json").read_text())
    for name, expected in checks.items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or sha(path) != expected:
            raise ValueError(f"t44 bundle checksum 불일치: {name}")
    meta = {m["id"]: m for m in map(json.loads, (bundle / "t44.metadata.jsonl").read_text().splitlines())}
    rows = [json.loads(x) for x in (bundle / arm / "t44.inference.jsonl").read_text().splitlines() if x.strip()]
    if len(rows) != 63 or len({r["id"] for r in rows}) != 63 or set(meta) != {r["id"] for r in rows}:
        raise ValueError("63쌍 입력이 아닙니다")
    if dict(Counter(r["group"] for r in rows)) != {"error": 13, "nodiff": 39, "parting": 11}:
        raise ValueError("묶음별 수가 다릅니다")
    result = []
    for r in rows:
        content = r["messages"][0]["content"]
        if len(r["messages"]) != 1 or [x["type"] for x in content] != ["image", "image", "text"] or len(r["images"]) != 2:
            raise ValueError("두 그림과 질문 하나로 된 입력이 아닙니다")
        images = []
        for name in r["images"]:
            if name not in checks:
                raise ValueError("검증되지 않은 그림 경로")
            with Image.open(bundle / name) as im:
                images.append(im.convert("RGB"))
        m = meta[r["id"]]
        if [pixel_hash(im) for im in images] != m["rendered_pixel_sha256"]:
            raise ValueError(f"그림 pixel이 bundle 기록과 다릅니다: {r['id']}")
        result.append({**r, "pil_images": images, "image_sha256": m["rendered_raw_sha256"]})
    return result


def generate_rows(model, processor, rows, path, tokenizer_data, extra=lambda row: {}):
    """run_lora_longtrain.generate와 같은 생성 호출입니다. 채점하지 않고 답만 파일에 씁니다."""
    import torch
    from output_protocol import MAX_NEW_TOKENS, prefix_function, validate_output
    from run_lora_weighted import append, now
    model.eval()
    model.config.use_cache = True
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    answers = []
    for index, row in enumerate(rows):
        started = time.monotonic()
        text = processor.apply_chat_template(row["messages"][:1], tokenize=False, add_generation_prompt=True, add_vision_id=True)
        enc = processor(text=[text], images=row["pil_images"], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                    prefix_allowed_tokens_fn=prefix_function(tokenizer_data))
        ids = output[0, enc["input_ids"].shape[1]:].tolist()
        answer = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        rec = {"key": row["id"], **extra(row), "answer": answer, "output_validation": validate_output(answer, ids, eos),
               "tokens": int(enc["input_ids"].shape[1]), "out_tokens": len(ids), "finish_token_id": ids[-1] if ids else None,
               "sec": round(time.monotonic() - started, 3), "at": now()}
        append(path, rec)
        answers.append(rec)
        print(f"{path.parent.name}: {index + 1}/{len(rows)} {rec['output_validation']['status']}", flush=True)
        del enc, output
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["validation", "t44"], required=True)
    parser.add_argument("--arm", choices=["control", "sheet"], required=True)
    parser.add_argument("--train-run", type=Path, required=True, help="학습 run의 arm 폴더(run.json, adapter_epoch20, validation)")
    parser.add_argument("--out", type=Path, required=True, help="이 arm의 결과 폴더")
    parser.add_argument("--dataset", type=Path, help="validation 단계: 학습 bundle(sft_sheet_synth_v2)")
    parser.add_argument("--bundle", type=Path, help="t44 단계: build_t44_eval_bundle.py 결과")
    parser.add_argument("--checks", type=Path, nargs="*", default=[], help="t44 단계: 두 arm의 validation_check.json")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    from output_protocol import LMFE_REVISION, MAX_NEW_TOKENS
    from run_lora_weighted import save, now, adapter_digest, base_sample_digest
    from run_synth_train import CONFIG
    from lora_experiment_core import sha, read_jsonl

    train = json.loads((args.train_run / "run.json").read_text())
    assert train["status"] == "complete" and train["arm"] == args.arm and train["config"] == CONFIG
    assert train["train_examples"] == 422 and train["optimizer_updates"] == 2120
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0), "A100이 아니면 실행하지 않습니다"
    direct_url = importlib.metadata.distribution("lm-format-enforcer").read_text("direct_url.json")
    assert direct_url and LMFE_REVISION in direct_url
    if args.stage == "t44":
        checks = [json.loads(p.read_text()) for p in args.checks]
        assert sorted(c["arm"] for c in checks) == ["control", "sheet"] and all(c["passed"] for c in checks), \
            "두 arm의 validation 재현 확인이 통과해야 44교시 추론을 시작합니다"
    stage_dir = args.out / ("validation_repro" if args.stage == "validation" else "t44")
    stage_dir.mkdir(parents=True, exist_ok=False)
    adapter_file = args.train_run / "adapter_epoch20" / "adapter_model.safetensors"
    state = {"stage": args.stage, "arm": args.arm, "status": "loading", "gpu": torch.cuda.get_device_name(0), "started_at": now(),
             "config": CONFIG, "max_new_tokens": MAX_NEW_TOKENS, "threshold": None, "training": False,
             "train_run": str(args.train_run), "train_run_json_sha256": sha(args.train_run / "run.json"),
             "adapter_file_sha256": sha(adapter_file), "runner_sha256": sha(__file__),
             "environment": {k: importlib.metadata.version(k) for k in
                             ["torch", "transformers", "peft", "accelerate", "pillow", "lm-format-enforcer", "jsonschema", "interegular"]},
             "decoder_source": json.loads(direct_url)}
    save(stage_dir / "run.json", state)
    try:
        torch.manual_seed(CONFIG["seed"])
        torch.cuda.manual_seed_all(CONFIG["seed"])
        model = AutoModelForImageTextToText.from_pretrained(CONFIG["model"], revision=CONFIG["model_revision"], dtype=torch.bfloat16,
                                                            device_map={"": 0}, attn_implementation="sdpa")
        processor = AutoProcessor.from_pretrained(CONFIG["model"], revision=CONFIG["model_revision"])
        decoder = build_token_enforcer_tokenizer_data(processor.tokenizer)
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=CONFIG["lora_dropout"],
                                                 target_modules=CONFIG["target_modules"], bias="none", task_type="CAUSAL_LM"))
        assert base_sample_digest(model) == train["base_sample"], "base weight 표본이 학습 때와 다릅니다"
        # 초기화 hash는 참고 기록입니다(난수 소비 순서에 따라 달라질 수 있음). 실제 검증은 아래 final_adapter 비교입니다.
        state["initial_adapter_matches_training"] = adapter_digest(model) == train["initial_adapter"]
        set_peft_model_state_dict(model, load_file(adapter_file))
        state["adapter_digest"] = adapter_digest(model)
        assert state["adapter_digest"] == train["final_adapter"], "불러온 adapter가 학습 결과와 다릅니다"
        state["status"] = "generating"
        save(stage_dir / "run.json", state)
        if args.stage == "validation":
            from sheet_sft_core import load_sheet_bundle
            n_train = sum(1 for x in (args.dataset / "base/train.jsonl").read_text().splitlines() if x.strip())
            rows = load_sheet_bundle(args.dataset, args.arm, (n_train, 16))["validation"]
            new = generate_rows(model, processor, rows, stage_dir / "answers.jsonl", decoder,
                                lambda row: {"image_sha256": row["metadata"]["rendered_pixel_sha256"]})
            old = read_jsonl(args.train_run / "validation" / "answers.jsonl")
            assert [r["key"] for r in new] == [r["key"] for r in old] and len(old) == 16
            pairs = []
            for a, b in zip(new, old, strict=True):
                pa, pb = json.loads(a["answer"]), json.loads(b["answer"])
                pairs.append({"key": a["key"], "exact": a["answer"] == b["answer"], "fields": all(pa[k] == pb[k] for k in FIELDS),
                              "same_input": a["tokens"] == b["tokens"] and a["image_sha256"] == b["image_sha256"]})
            check = {"arm": args.arm, "pairs": len(pairs), "exact_answer_matches": sum(p["exact"] for p in pairs),
                     "decision_field_matches": sum(p["fields"] for p in pairs), "same_input_pairs": sum(p["same_input"] for p in pairs),
                     "saved_answers_sha256": sha(args.train_run / "validation" / "answers.jsonl"),
                     "gpu": state["gpu"], "trained_on_gpu": train["gpu"], "details": pairs}
            check["passed"] = check["decision_field_matches"] == 16 and check["same_input_pairs"] == 16
            save(args.out / "validation_check.json", check)
            print("VALIDATION_CHECK " + json.dumps({k: v for k, v in check.items() if k != "details"}, ensure_ascii=False), flush=True)
            state["validation_check_passed"] = check["passed"]
        else:
            rows = load_t44(args.bundle, args.arm)
            state["bundle_checksums_sha256"] = sha(args.bundle / "checksums.json")
            answers = generate_rows(model, processor, rows, stage_dir / "answers.jsonl", decoder,
                                    lambda row: {"group": row["group"], "image_sha256": row["image_sha256"]})
            state.update(answers=len(answers), answers_sha256=sha(stage_dir / "answers.jsonl"),
                         output_status=dict(Counter(a["output_validation"]["status"] for a in answers)))
            assert len(answers) == 63
            print("T44_DONE " + json.dumps({"arm": args.arm, "answers": len(answers), "output_status": state["output_status"]},
                                           ensure_ascii=False), flush=True)
        state.update(status="complete", finished_at=now())
        save(stage_dir / "run.json", state)
    except Exception as error:
        state.update(status="failed", reason=f"{type(error).__name__}: {error}", failed_at=now())
        save(stage_dir / "run.json", state)
        raise


if __name__ == "__main__":
    main()
