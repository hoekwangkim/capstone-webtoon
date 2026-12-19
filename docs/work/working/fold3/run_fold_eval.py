"""3-fold 평가 bundle(eval_A/B/C) 추론기(2026-12-03 task_28 S0, `docs/work/plans/task_28_판정개선_plan.md`).
- --train-run 없음: 학습하지 않은 Qwen3-VL-8B(zero-shot, S2). --train-run 있음: 그 run의 --adapter-epoch adapter(S5·S9).
- 모델·processor·생성 호출·JSON 제약(answer_schema.json)은 task22/run_t44_eval_v2.py와 같고, adapter 유무만 다릅니다.
- adapter: run.json checkpoints[epoch]의 digest와 불러온 adapter digest가 같아야 하고, 같은 epoch의 validation 답을
  다시 생성해 결정 칸이 모두 같아야(재현 확인) bundle 추론을 시작합니다. LoRA 범위(target_modules)는 run.json config를 씁니다.
- prompt: 모든 입력의 질문이 같아야 하고, 그 hash(prompt_sha256)를 run.json에 남깁니다. --expect-prompt-sha로 조건 간 같음을 확인합니다.
  --prompt-file을 주면 질문 글만 그 파일 내용으로 바꿉니다(S3 프롬프트 후보).
- --ids: 일부 쌍만(재현 확인 40쌍, smoke 1쌍). 정답(assistant_target)은 읽지 않습니다.
출력: <out>/answers.jsonl, <out>/run.json (score_fold3.py는 runs/<F>/t44_v4_nosheet/answers.jsonl을 읽으므로 launcher가 그 경로를 줍니다)
"""
import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

FIELDS = ["같은인물", "차이", "종류", "부위", "소품"]
# run_fold_train.py VARIABLE_KEYS와 같아야 합니다. visual_learning_rate가 빠져 lang_visual adapter를 거부했습니다(2026-12-05 t28_s0s2_v3 S0 smoke).
VARIABLE_KEYS = {"target_modules", "lora_scope", "generation_epochs", "schedule_epochs", "stop_epoch", "visual_learning_rate"}


def pixel_hash(im):
    return hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode() + im.tobytes()).hexdigest()


def load_bundle(bundle, ids=None, prompt_text=None):
    """checksum·그림 pixel hash를 확인하고 입력을 읽습니다. 정답은 읽지 않습니다."""
    from PIL import Image
    from lora_experiment_core import sha
    bundle = Path(bundle).resolve()
    checks = json.loads((bundle / "checksums.json").read_text())
    for name, expected in checks.items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or sha(path) != expected:
            raise ValueError(f"bundle checksum 불일치: {name}")
    meta = {m["id"]: m for m in map(json.loads, (bundle / "t44.metadata.jsonl").read_text().splitlines())}
    rows = [json.loads(x) for x in (bundle / "v4_nosheet/t44.inference.jsonl").read_text().splitlines() if x.strip()]
    assert set(meta) == {r["id"] for r in rows} and len(rows) == len(meta)
    if ids is not None:
        missing = set(ids) - set(meta)
        rows = [r for r in rows if r["id"] in set(ids)]
        return_missing = sorted(missing)
    else:
        return_missing = []
    out = []
    for r in rows:
        content = r["messages"][0]["content"]
        if len(r["messages"]) != 1 or len(r["images"]) != 2 or [x["type"] for x in content] != ["image", "image", "text"]:
            raise ValueError("그림 2장과 질문 하나로 된 입력이 아닙니다")
        if prompt_text is not None:
            r = {**r, "messages": [{**r["messages"][0], "content": content[:2] + [{"type": "text", "text": prompt_text}]}]}
        images = []
        for name in r["images"]:
            if name not in checks:
                raise ValueError("검증되지 않은 그림 경로")
            with Image.open(bundle / name) as im:
                images.append(im.convert("RGB"))
        m = meta[r["id"]]
        if [pixel_hash(im) for im in images] != m["rendered_pixel_sha256"]:
            raise ValueError(f"그림 pixel이 bundle 기록과 다릅니다: {r['id']}")
        out.append({**r, "pil_images": images, "image_sha256": m["rendered_raw_sha256"]})
    return out, return_missing


def prompt_hash(rows):
    hs = {hashlib.sha256(json.dumps(r["messages"][0], ensure_ascii=False, sort_keys=True).encode()).hexdigest() for r in rows}
    assert len(hs) == 1, "입력마다 질문이 다릅니다"
    return hs.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True, help="eval_A|B|C 폴더")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--train-run", type=Path, help="없으면 zero-shot")
    p.add_argument("--adapter-epoch", help="checkpoints 키(7, 20, smoke)")
    p.add_argument("--dataset", type=Path, help="adapter 재현 확인용 학습 bundle(train_bundle)")
    p.add_argument("--ids", type=Path, help="이 쌍만(JSON 목록)")
    p.add_argument("--expect-n", type=int, required=True)
    p.add_argument("--expect-prompt-sha")
    p.add_argument("--prompt-file", type=Path)
    args = p.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    from output_protocol import LMFE_REVISION, MAX_NEW_TOKENS
    from lora_experiment_core import sha, read_jsonl
    from run_lora_weighted import save, now, adapter_digest, base_sample_digest
    from run_lora_longtrain import CONFIG as BASE_CONFIG
    from run_t44_eval_v2 import generate_rows

    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0), "A100이 아니면 실행하지 않습니다"
    assert "앞 컷 쪽" not in Path(__file__).with_name("answer_schema.json").read_text(), "answer_schema.json이 v4가 아닙니다"
    direct_url = importlib.metadata.distribution("lm-format-enforcer").read_text("direct_url.json")
    assert direct_url and LMFE_REVISION in direct_url
    ids = json.loads(args.ids.read_text()) if args.ids else None
    prompt_text = args.prompt_file.read_text() if args.prompt_file else None
    rows, missing = load_bundle(args.bundle, ids, prompt_text)
    assert not missing and len(rows) == args.expect_n, (len(rows), args.expect_n, missing[:5])
    psha = prompt_hash(rows)
    if args.expect_prompt_sha:
        assert psha == args.expect_prompt_sha, f"질문 hash가 기준과 다릅니다: {psha}"

    cfg, train, ck = BASE_CONFIG, None, None
    if args.train_run:
        train = json.loads((args.train_run / "run.json").read_text())
        ck = train["checkpoints"][str(args.adapter_epoch)]
        assert train["status"] in ("complete", "smoke_complete") and train["arm"] == "control"
        cfg = train["config"]
        a = {k: v for k, v in cfg.items() if k not in VARIABLE_KEYS}
        b = {k: v for k, v in BASE_CONFIG.items() if k not in VARIABLE_KEYS}
        assert a == b, "학습 config가 기준과 다릅니다"
    args.out.mkdir(parents=True, exist_ok=False)
    state = {"name": args.name, "status": "loading", "gpu": torch.cuda.get_device_name(0), "started_at": now(), "config": cfg,
             "zero_shot": train is None, "train_run": str(args.train_run) if train else None, "adapter_epoch": args.adapter_epoch,
             "train_run_json_sha256": sha(args.train_run / "run.json") if train else None,
             "bundle": str(args.bundle), "bundle_checksums_sha256": sha(args.bundle / "checksums.json"),
             "ids_sha256": sha(args.ids) if args.ids else None, "prompt_sha256": psha,
             "prompt_file_sha256": sha(args.prompt_file) if args.prompt_file else None,
             "max_new_tokens": MAX_NEW_TOKENS, "runner_sha256": sha(__file__),
             "environment": {k: importlib.metadata.version(k) for k in
                             ["torch", "transformers", "peft", "accelerate", "pillow", "lm-format-enforcer", "jsonschema", "interegular"]},
             "decoder_source": json.loads(direct_url)}
    save(args.out / "run.json", state)
    try:
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        model = AutoModelForImageTextToText.from_pretrained(cfg["model"], revision=cfg["model_revision"], dtype=torch.bfloat16,
                                                            device_map={"": 0}, attn_implementation="sdpa")
        processor = AutoProcessor.from_pretrained(cfg["model"], revision=cfg["model_revision"])
        decoder = build_token_enforcer_tokenizer_data(processor.tokenizer)
        if train:
            from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
            from safetensors.torch import load_file
            model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=cfg["lora_dropout"],
                                                     target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
            assert base_sample_digest(model) == train["base_sample"], "base weight 표본이 학습 때와 다릅니다"
            adapter_file = args.train_run / ck["adapter"] / "adapter_model.safetensors"
            set_peft_model_state_dict(model, load_file(adapter_file))
            state.update(adapter_file_sha256=sha(adapter_file), adapter_digest=adapter_digest(model),
                         trainable_names_sha256=hashlib.sha256("\n".join(n for n, q in model.named_parameters() if "lora_" in n).encode()).hexdigest())
            assert state["adapter_digest"] == ck["adapter_digest"], "불러온 adapter가 학습 기록과 다릅니다"
            # 같은 epoch의 validation 답 재현 확인(통과해야 bundle 추론)
            from sheet_sft_core import load_sheet_bundle
            n_train = sum(1 for x in (args.dataset / "base/train.jsonl").read_text().splitlines() if x.strip())
            mf = json.loads((args.dataset / "fold3_manifest.json").read_text())
            vrows = load_sheet_bundle(args.dataset, "control", (n_train, mf["validation_pairs"]))["validation"][:ck["validation_n"]]
            new = generate_rows(model, processor, vrows, args.out / "validation_repro.jsonl", decoder,
                                lambda row: {"image_sha256": row["metadata"]["rendered_pixel_sha256"]})
            old = read_jsonl(args.train_run / ck["validation_dir"] / "answers.jsonl")[:ck["validation_n"]]
            same = [json.loads(x["answer"]).get(k) == json.loads(y["answer"]).get(k) for x, y in zip(new, old, strict=True) for k in FIELDS]
            same_in = [x["tokens"] == y["tokens"] and x["image_sha256"] == y["image_sha256"] for x, y in zip(new, old, strict=True)]
            state["validation_repro"] = {"pairs": len(new), "decision_fields_all_match": all(same), "same_input": all(same_in)}
            assert all(same) and all(same_in), f"validation 재현 실패: {state['validation_repro']}"
        state["status"] = "generating"
        save(args.out / "run.json", state)
        answers = generate_rows(model, processor, rows, args.out / "answers.jsonl", decoder,
                                lambda row: {"group": row["group"], "image_sha256": row["image_sha256"]})
        state.update(answers=len(answers), answers_sha256=sha(args.out / "answers.jsonl"), status="complete", finished_at=now(),
                     output_status=dict(Counter(a["output_validation"]["status"] for a in answers)))
        save(args.out / "run.json", state)
        print("EVAL_DONE " + json.dumps({"name": args.name, "answers": len(answers), "output_status": state["output_status"],
                                         "prompt_sha256": psha[:12]}, ensure_ascii=False), flush=True)
    except Exception as error:
        state.update(status="failed", reason=f"{type(error).__name__}: {error}", failed_at=now())
        save(args.out / "run.json", state)
        raise


if __name__ == "__main__":
    main()
