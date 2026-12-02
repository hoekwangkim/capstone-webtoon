"""판단 field 5배를 유지하고 train 종류별 class-balanced loss만 추가합니다."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

from lora_experiment_core import accumulation_windows, encode_training, load_bundle, score_predictions, sha
from decision_weighted_loss import token_weights, weighted_causal_loss, DECISION_WEIGHT, DECISION_FIELDS
from class_balanced_loss import class_balance_weights, scale_example_loss
from output_protocol import LMFE_REVISION, MAX_NEW_TOKENS, MODEL_REVISION, prefix_function, validate_output

CONFIG = {"model": "Qwen/Qwen3-VL-8B-Instruct", "model_revision": MODEL_REVISION,
          "dtype": "bfloat16", "quantization": None, "seed": 20261127,
          "epochs": 3, "batch_size": 1, "gradient_accumulation": 4,
          "learning_rate": 1e-4, "weight_decay": 0.01, "warmup_updates": 3,
          "max_grad_norm": 1.0, "lora_rank": 8, "lora_alpha": 16, "lora_dropout": 0.05,
          "target_modules": r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
          "max_new_tokens": MAX_NEW_TOKENS, "generation": "greedy_schema_constrained",
          "loss": "assistant_only_decision_weighted_class_balanced", "class_balance": "N/(3*n_class)_train_only", "class_weight_application": "multiply_example_loss_before_accumulation_no_weight_renormalization", "decision_weight": DECISION_WEIGHT, "decision_fields": sorted(DECISION_FIELDS), "weight_normalization": "sum_token_weights_per_example", "checkpoint_selection": "minimum_validation_token_nll",
          "truncation": False, "attn_implementation": "sdpa"}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def append(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def generate(model, processor, rows, out, tokenizer_data):
    import torch
    out.mkdir()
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
        record = {"key": row["id"], "answer": answer, "output_validation": validate_output(answer, ids, eos),
                  "tokens": enc["input_ids"].shape[1], "out_tokens": len(ids), "finish_token_id": ids[-1] if ids else None,
                  "image_sha256": row["metadata"]["rendered_pixel_sha256"],
                  "sec": round(time.monotonic()-started, 3), "at": now()}
        append(out / "answers.jsonl", record)
        answers.append(record)
        print(f"{out.name}: {index+1}/{len(rows)} {record['output_validation']['status']} {record['sec']}s", flush=True)
        del enc, output
    score = score_predictions(rows, answers)
    save(out / "score.json", score)
    (out / "report.md").write_text(score_report(out.name, score))
    if not score["valid_for_reporting"]:
        raise RuntimeError(f"{out.name}: JSON/EOS 오류가 있어 다음 단계를 진행하지 않습니다")
    return score


def score_report(name, score):
    lines = [f"# {name} validation 평가", "", "현재 평가 입력의 판정 결과이며 전체 회차 성능이 아닙니다.", "",
             f"- JSON/EOS: {score['diagnostics']}", f"- 입력: {score['pairs']}건, {score['gold_counts']}", "",
             "| 지표 | Precision | Recall | F1 | TP/FP/FN |", "|---|---:|---:|---:|---|"]
    for name, m in [("오류 유무", score["binary"]), ("종류 일치", score["typed_micro"]), *score["by_code"].items()]:
        lines.append(f"| {name} | {m['precision']:.4f} ({m['precision_fraction']}) | {m['recall']:.4f} ({m['recall_fraction']}) | {m['f1']:.4f} | {m['tp']}/{m['fp']}/{m['fn']} |")
    lines += ["", f"- 종류·부위·소품 등 구조 정답 일치: {score['structured_target_hits']}/{score['pairs']} (복수 유효 정답 허용, 자유 근거 문장 제외)",
              f"- 같은인물 판정 일치: {score['identity_hits']}/{score['pairs']}",
              "- 일부 오류 box는 assistant 지정이며 사람 box 검수 완료로 해석하지 않습니다.", ""]
    return "\n".join(lines)


def to_cuda(batch):
    return {k: v.to("cuda") for k, v in batch.items()}


def token_nll(model, batches):
    import torch
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for batch in batches:
            n = int((batch["labels"][:, 1:] != -100).sum())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(**to_cuda(batch), use_cache=False)
            value = float(output.loss)
            if not math.isfinite(value) or n == 0:
                raise RuntimeError("유효하지 않은 validation loss입니다")
            total += value*n
            tokens += n
            del output
    return total/tokens


def adapter_digest(model):
    from peft import get_peft_model_state_dict
    h = hashlib.sha256()
    for name, value in sorted(get_peft_model_state_dict(model).items()):
        h.update(name.encode())
        h.update(value.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def base_sample_digest(model):
    """동결 검사를 보조하는 base parameter 표본 hash입니다. 전체 weight hash는 아닙니다."""
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        if "lora_" in name:
            continue
        if value.requires_grad:
            raise RuntimeError(f"base parameter가 학습 가능 상태입니다: {name}")
        flat = value.detach().reshape(-1)
        h.update(name.encode())
        h.update(flat[:16].float().cpu().numpy().tobytes())
        h.update(flat[-16:].float().cpu().numpy().tobytes())
    return h.hexdigest()


def train(model, processor, rows, run, state):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup
    cfg = CONFIG
    model = get_peft_model(model, LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                                          target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not params or any("lora_" not in name or ".language_model.layers." not in name for name, _ in params):
        raise RuntimeError("decoder attention LoRA 외 parameter가 학습 대상입니다")
    state["trainable_parameters"] = sum(p.numel() for _, p in params)
    state["total_parameters"] = sum(p.numel() for p in model.parameters())
    state["trainable_parameter_names"] = [name for name, _ in params]
    state["adapter_initial_sha256"] = adapter_digest(model)
    if state["adapter_initial_sha256"] != state["prior_adapter_initial_sha256"]:
        raise RuntimeError("기존 실험과 adapter 초기값이 다릅니다")
    state["base_sample_initial_sha256"] = base_sample_digest(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print("SFT tensor와 assistant loss mask 생성 시작", flush=True)
    batches = {split: [encode_training(processor, row) for row in records] for split, records in rows.items()}
    masks = {split: [{"id": row["id"], "sequence_tokens": b["input_ids"].shape[1],
                      "supervised_tokens": int((b["labels"] != -100).sum())} for row, b in zip(rows[split], bs, strict=True)] for split, bs in batches.items()}
    save(run / "loss_mask_audit.json", masks)
    train_weights = []
    audit = []
    for row, batch in zip(rows["train"], batches["train"], strict=True):
        weights, categories = token_weights(processor, row, batch)
        train_weights.append(weights)
        audit.append({"id":row["id"], "categories":categories, "supervised_weights":weights[batch["labels"]!=-100].tolist(),
                      "boosted_tokens":int((weights==DECISION_WEIGHT).sum()), "total_weight":float(weights.sum())})
    save(run/"decision_weight_audit.json",audit)
    class_labels = [row['metadata']['assistant_target']['종류'] for row in rows['train']]
    class_counts, class_weights = class_balance_weights(class_labels)
    if class_counts != {'좌우':35, '생성소멸':9, '없음':26}:
        raise RuntimeError('사전 고정한 train 종류 수가 다릅니다')
    class_audit = {'counts':class_counts, 'weights':class_weights,
                   'class_total_weight':{k:class_counts[k]*class_weights[k] for k in class_counts},
                   'rows':[{'id':row['id'], 'class':kind, 'weight':class_weights[kind]} for row,kind in zip(rows['train'],class_labels)]}
    save(run/'class_balance_audit.json',class_audit)
    state['class_balance_counts'] = class_counts
    state['class_balance_weights'] = class_weights
    state["validation_nll_before_training"] = token_nll(model, batches["validation"])
    state["status"] = "training"
    state["training_started_at"] = now()
    save(run / "run.json", state)
    total_updates = math.ceil(len(batches["train"])/cfg["gradient_accumulation"])*cfg["epochs"]
    optimizer = torch.optim.AdamW([p for _, p in params], lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg["warmup_updates"], total_updates)
    optimizer.zero_grad(set_to_none=True)
    history, update = [], 0
    for epoch in range(1, cfg["epochs"]+1):
        order = list(range(len(batches["train"])))
        random.Random(cfg["seed"]+epoch).shuffle(order)
        model.train()
        model.base_model.model.model.visual.eval()
        epoch_loss, epoch_tokens, epoch_objective, epoch_examples = 0.0, 0, 0.0, 0
        epoch_balanced_objective = 0.0
        for window in accumulation_windows(order, cfg["gradient_accumulation"]):
            started = time.monotonic()
            for index in window:
                batch = batches["train"][index]
                n = int((batch["labels"][:, 1:] != -100).sum())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(**to_cuda(batch), use_cache=False)
                loss = weighted_causal_loss(result.logits, batch["labels"].to("cuda"), train_weights[index].to("cuda"))
                if epoch == 1 and epoch_examples == 0:
                    unweighted = weighted_causal_loss(result.logits, batch["labels"].to("cuda"), (batch["labels"]!=-100).float().to("cuda"))
                    if not torch.allclose(unweighted, result.loss, atol=1e-5, rtol=1e-5):
                        raise RuntimeError("가중치1의 loss가 기존 model loss와 다릅니다")
                    state["unit_weight_loss_verified_gpu"] = True
                    del unweighted
                value = float(loss.detach())
                unweighted_value = float(result.loss.detach())
                if not math.isfinite(value):
                    raise RuntimeError("학습 loss가 유한하지 않습니다")
                balanced_loss = scale_example_loss(loss, class_weights[class_labels[index]])
                balanced_value = float(balanced_loss.detach())
                if not math.isfinite(balanced_value):
                    raise RuntimeError('Class-balanced loss가 유한하지 않습니다')
                (balanced_loss / len(window)).backward()
                epoch_balanced_objective += balanced_value
                epoch_loss += unweighted_value*n
                epoch_objective += value
                epoch_examples += 1
                epoch_tokens += n
                del result, loss, balanced_loss
            norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in params], cfg["max_grad_norm"], error_if_nonfinite=True))
            if update == 0 and norm <= 0:
                raise RuntimeError("첫 backward에서 LoRA gradient가 0입니다")
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            record = {"epoch": epoch, "update": update, "total_updates": total_updates, "lr": lr, "grad_norm": norm,
                      "running_train_token_nll": epoch_loss/epoch_tokens, "running_weighted_objective":epoch_objective/epoch_examples, "running_class_balanced_objective":epoch_balanced_objective/epoch_examples, "micro_batches": len(window),
                      "gpu_peak_gib": torch.cuda.max_memory_allocated()/1024**3,
                      "sec": round(time.monotonic()-started, 3), "at": now()}
            append(run / "training_steps.jsonl", record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        validation_loss = token_nll(model, batches["validation"])
        checkpoint = run / f"adapter_epoch{epoch}"
        model.save_pretrained(checkpoint, safe_serialization=True)
        processor.save_pretrained(checkpoint)
        metric = {"epoch": epoch, "updates": update, "train_token_nll": epoch_loss/epoch_tokens,
                  "validation_token_nll": validation_loss, "train_weighted_objective":epoch_objective/epoch_examples, "train_class_balanced_objective":epoch_balanced_objective/epoch_examples, "adapter": checkpoint.name, "adapter_sha256": adapter_digest(model)}
        history.append(metric)
        save(run / "epoch_metrics.json", history)
        print("EPOCH " + json.dumps(metric, ensure_ascii=False), flush=True)
    state["training_finished_at"] = now()
    state["optimizer_updates"] = update
    state["adapter_final_sha256"] = adapter_digest(model)
    state["base_sample_final_sha256"] = base_sample_digest(model)
    if state["base_sample_initial_sha256"] != state["base_sample_final_sha256"]:
        raise RuntimeError("동결한 base weight 표본이 변경됐습니다")
    if state["adapter_initial_sha256"] == state["adapter_final_sha256"]:
        raise RuntimeError("학습 전후 adapter가 같습니다")
    best = min(history, key=lambda m: (m["validation_token_nll"], m["epoch"]))
    state["selected_checkpoint"] = best
    save(run / "run.json", state)
    del optimizer, scheduler, batches
    model.gradient_checkpointing_disable()
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, load_file(run / best["adapter"] / "adapter_model.safetensors"))
    if adapter_digest(model) != best["adapter_sha256"]:
        raise RuntimeError("선택 checkpoint와 실제 로드된 adapter가 다릅니다")
    torch.cuda.empty_cache()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, required=True)
    parser.add_argument("--expected-gpu", choices=["A100", "H100"], required=True)
    args = parser.parse_args()
    if args.run.exists():
        raise FileExistsError("기존 실행 폴더를 덮어쓰거나 재학습하지 않습니다")
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    if not torch.cuda.is_available() or args.expected_gpu not in torch.cuda.get_device_name(0):
        raise RuntimeError("고정한 A100/H100 GPU가 아닙니다")
    prior = json.loads((args.prior_run/"run.json").read_text())
    if prior["status"] != "complete":
        raise RuntimeError("기존 LoRA 비교 실행이 완료 상태가 아닙니다")
    for key,value in prior["config"].items():
        if key != "loss" and CONFIG[key] != value:
            raise RuntimeError(f"Loss 외 설정이 다릅니다: {key}")
    rows = load_bundle(args.dataset)
    for key,name in [("dataset_checksums_sha256","checksums.json"),("dataset_train_sha256","train.jsonl"),("dataset_validation_sha256","validation.jsonl")]:
        if prior[key] != sha(args.dataset/name):
            raise RuntimeError("기존 실험과 dataset이 다릅니다")
    for name in ["judge_v4.txt", "answer_schema.json"]:
        if sha(args.dataset/name) != sha(Path(__file__).parent/name):
            raise ValueError("실행 코드의 prompt/schema와 dataset이 다릅니다")
    decoder = importlib.metadata.distribution("lm-format-enforcer").read_text("direct_url.json")
    if not decoder or LMFE_REVISION not in decoder:
        raise RuntimeError("JSON decoder revision이 다릅니다")
    args.run.mkdir(parents=True)
    code_dir = args.run / "code"
    code_dir.mkdir()
    for name in ["run_lora_balanced.py", "class_balanced_loss.py", "test_class_balanced_loss.py", "run_lora_weighted.py", "decision_weighted_loss.py", "diagnose_lora_bias.py", "run_lora_experiment.py", "lora_experiment_core.py", "output_protocol.py", "evaluate.py", "judge_v4.txt", "answer_schema.json"]:
        shutil.copy2(Path(__file__).parent/name, code_dir/name)
    state = {"created_at": now(), "status": "initializing", "config": CONFIG,
             "dataset_checksums_sha256": sha(args.dataset/"checksums.json"),
             "dataset_train_sha256": sha(args.dataset/"train.jsonl"), "dataset_validation_sha256": sha(args.dataset/"validation.jsonl"),
             "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory/1024**3,
             "cuda": torch.version.cuda, "expected_gpu": args.expected_gpu,
             "environment": {k: importlib.metadata.version(k) for k in ["torch", "transformers", "peft", "accelerate", "pillow", "lm-format-enforcer", "jsonschema"]},
             "code_sha256": {p.name: sha(p) for p in code_dir.iterdir()}, "train_count": len(rows["train"]), "validation_count": len(rows["validation"])}
    state["prior_run"] = str(args.prior_run)
    state["prior_adapter_initial_sha256"] = prior["adapter_initial_sha256"]
    state["controlled_change"] = "기존 판단 field weight5 유지, train 정답 종류의 N/(3*n_class)를 example loss에 곱함; 다른 설정 고정"
    if state["environment"] != prior["environment"] or state["gpu"] != prior["gpu"]:
        raise RuntimeError("기존 실험과 환경/GPU가 다릅니다")
    save(args.run/"run.json", state)
    try:
        torch.manual_seed(CONFIG["seed"])
        torch.cuda.manual_seed_all(CONFIG["seed"])
        random.seed(CONFIG["seed"])
        model = AutoModelForImageTextToText.from_pretrained(CONFIG["model"], revision=MODEL_REVISION,
                    dtype=torch.bfloat16, device_map={"":0}, attn_implementation=CONFIG["attn_implementation"])
        processor = AutoProcessor.from_pretrained(CONFIG["model"], revision=MODEL_REVISION)
        tokenizer_data = build_token_enforcer_tokenizer_data(processor.tokenizer)
        state["status"] = "base_validation"
        save(args.run/"run.json", state)
        base = generate(model, processor, rows["validation"], args.run/"base_validation", tokenizer_data)
        old_answers = [json.loads(x) for x in (args.prior_run/"base_validation/answers.jsonl").read_text().splitlines()]
        new_answers = [json.loads(x) for x in (args.run/"base_validation/answers.jsonl").read_text().splitlines()]
        state["base_exact_reproduction"] = {r["key"]:r["answer"] for r in old_answers} == {r["key"]:r["answer"] for r in new_answers}
        if not state["base_exact_reproduction"]:
            raise RuntimeError("Base 출력이 기존 실행과 달라 비교 조건 확인이 필요합니다")
        state["base_score"] = {k:v for k,v in base.items() if k != "details"}
        save(args.run/"run.json", state)
        model = train(model, processor, rows, args.run, state)
        state["status"] = "lora_validation"
        save(args.run/"run.json", state)
        adapted = generate(model, processor, rows["validation"], args.run/"lora_validation", tokenizer_data)
        state["lora_score"] = {k:v for k,v in adapted.items() if k != "details"}
        from diagnose_lora_bias import probes
        _, controls = probes(rows)
        state["status"] = "same_reference_control"
        save(args.run/"run.json",state)
        control_score = generate(model,processor,controls,args.run/"same_reference_control",tokenizer_data)
        state["same_reference_score"] = {k:v for k,v in control_score.items() if k!="details"}
        state["status"] = "complete"
        state["finished_at"] = now()
        save(args.run/"run.json", state)
        comparison = {"prior_lora":json.loads((args.prior_run/"lora_validation/score.json").read_text()), "base": base, "lora": adapted, "typed_f1_delta_vs_base": adapted["typed_micro"]["f1"]-base["typed_micro"]["f1"],
                      "typed_f1_delta_vs_field5": adapted["typed_micro"]["f1"]-json.loads((args.prior_run/"lora_validation/score.json").read_text())["typed_micro"]["f1"],
                      "selected_checkpoint": state["selected_checkpoint"], "validation_only": True}
        save(args.run/"comparison.json", comparison)
        (args.run/"report.md").write_text(score_report("Base", base)+"\n"+score_report("LoRA", adapted)+"\n검증 loss로 checkpoint를 선택한 개발용 validation 결과입니다. 독립 test 성능이 아닙니다.\n")
        print("EXPERIMENT_COMPLETE " + str(args.run), flush=True)
    except Exception as error:
        state["status"] = "failed"
        state["failed_at"] = now()
        state["failure_type"] = type(error).__name__
        state["failure_message"] = str(error)
        save(args.run/"run.json", state)
        (args.run/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
