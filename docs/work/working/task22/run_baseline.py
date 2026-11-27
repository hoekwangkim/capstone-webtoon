"""고정 입력으로 지정한 GPU의 bf16 baseline을 실행하고 답·환경·보고서를 저장합니다."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from evaluate import digest, evaluate, prediction, read_rows, report
from output_protocol import MODEL_REVISION, LMFE_REVISION, PROTOCOL_ID, MAX_NEW_TOKENS, SCHEMA_PATH, prefix_function, validate_output

FAILURE_OUTPUT = None


def resolve(root, rel):
    root = Path(root).resolve()
    current = root
    for part in Path(rel).parts:
        if part in ("..", "/"):
            raise ValueError("data root 밖 경로는 허용하지 않습니다.")
        matches = [p for p in current.iterdir() if unicodedata.normalize("NFC", p.name) == unicodedata.normalize("NFC", part)]
        if len(matches) != 1:
            raise ValueError(f"파일 경로를 하나로 찾지 못함: {rel}")
        current = matches[0]
    if not current.resolve().is_relative_to(root):
        raise ValueError("data root 밖 경로")
    return current


def source_path(root, side):
    if side["kind"] == "cut":
        return resolve(root, side["path"])
    if side["kind"] == "piece":
        return resolve(root, side["episode"] + "/episode.png")
    raise ValueError("알 수 없는 이미지 입력 종류")


def preflight(root, rows):
    files = {source_path(root, r[s]) for r in rows for s in ("prev", "query")}
    if not rows or any(not p.is_file() for p in files):
        raise ValueError("입력 pair가 없거나 원본 파일이 없습니다.")
    return {"pairs": len(rows), "source_files": len(files)}


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def main():
    global FAILURE_OUTPUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--smoke", action="store_true", help="개발용 입력의 형식·반복 일치만 확인합니다.")
    p.add_argument("--expected-gpu", choices=("A100", "H100"), default="H100", help="실제 할당된 GPU가 이 조건과 다르면 실행하지 않습니다.")
    args = p.parse_args()
    rows = read_rows(args.inputs)
    print(preflight(args.data, rows), flush=True)
    if args.preflight:
        return
    prompt = args.prompt.read_text().strip()
    config = {"mode": "smoke" if args.smoke else "baseline", "model": "Qwen/Qwen3-VL-8B-Instruct", "dtype": "bfloat16", "quantization": None,
              "expected_gpu": args.expected_gpu, "max_pixels": 800000, "max_new_tokens": MAX_NEW_TOKENS, "protocol_id": PROTOCOL_ID,
              "model_revision": MODEL_REVISION, "decoder": "lm-format-enforcer", "decoder_revision": LMFE_REVISION,
              "schema_sha256": digest(SCHEMA_PATH), "protocol_sha256": digest(Path(__file__).with_name("output_protocol.py")),
              "max_consecutive_whitespaces": 1, "force_json_field_order": True, "do_sample": False, "seed": 20261126,
              "input_sha256": digest(args.inputs), "prompt_sha256": digest(args.prompt), "prompt": prompt,
              "runner_sha256": digest(__file__), "scorer_sha256": digest(Path(__file__).with_name("evaluate.py"))}
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "run.json"
    answers_path = args.output / "answers.jsonl"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())
        if any(previous.get(k) != v for k, v in config.items()):
            raise ValueError("기존 실행과 조건이 다릅니다. 새 output 폴더를 지정하세요.")
    else:
        if answers_path.exists():
            raise ValueError("환경 기록 없는 답 파일에 이어 쓰지 않습니다.")
        previous = {**config, "started_at": datetime.now(timezone.utc).isoformat(), "status": "starting"}
    answers = read_rows(answers_path) if answers_path.exists() else []
    if any(r["key"] not in {x["key"] for x in rows} for r in answers):
        raise ValueError("기존 답에 알 수 없는 key가 있습니다.")
    FAILURE_OUTPUT = args.output
    atomic_json(meta_path, previous)
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available() or args.expected_gpu not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"이번 고정 조건은 {args.expected_gpu} bf16입니다. Colab에서 해당 GPU를 선택해야 합니다.")
    torch.manual_seed(config["seed"])
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cuda": torch.version.cuda, **{k: importlib.metadata.version(k) for k in ("transformers", "accelerate", "pillow", "lm-format-enforcer", "jsonschema")}}
    decoder_source = importlib.metadata.distribution("lm-format-enforcer").read_text("direct_url.json")
    if not decoder_source or LMFE_REVISION not in decoder_source:
        raise RuntimeError("고정한 JSON decoder revision이 설치되어 있지 않습니다.")
    env["decoder_source"] = json.loads(decoder_source)
    if "env" in previous and env != previous["env"]:
        raise ValueError("재개 환경의 GPU·library 버전이 달라졌습니다. 새 실행을 사용하세요.")
    meta = {**previous, "env": env, "status": "running"}
    atomic_json(meta_path, meta)
    print(env, flush=True)
    model = AutoModelForImageTextToText.from_pretrained(config["model"], revision=MODEL_REVISION, device_map={"": 0}, dtype=torch.bfloat16).eval()
    processor = AutoProcessor.from_pretrained(config["model"], revision=MODEL_REVISION)
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    tokenizer_data = build_token_enforcer_tokenizer_data(processor.tokenizer)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    meta["eos_token_ids"] = eos_ids
    atomic_json(meta_path, meta)
    Image.MAX_IMAGE_PIXELS = None
    cache = {}

    def render(side):
        path = source_path(args.data, side)
        if side["kind"] == "piece":
            if path not in cache:
                cache.clear()
                with Image.open(path) as im:
                    cache[path] = im.convert("RGB")
            im = cache[path]
            piece = im.crop((0, side["y0"], im.width, side["y1"]))
        else:
            with Image.open(path) as im:
                piece = im.convert("RGB")
        box = [0, 0, piece.width - 1, piece.height - 1] if side["box"] == "full" else side["box"]
        scale = min(1.0, math.sqrt(config["max_pixels"] / (piece.width * piece.height)))
        if scale < 1:
            piece = piece.resize((max(1, int(piece.width * scale)), max(1, int(piece.height * scale))), Image.Resampling.LANCZOS)
        ImageDraw.Draw(piece).rectangle([v * scale for v in box], outline=(255, 40, 30), width=4)
        return piece

    done = {r["key"] for r in answers}
    start = time.monotonic()
    try:
        for r in rows:
            if r["key"] in done:
                continue
            images = [render(r["prev"]), render(r["query"])]
            message = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True, add_vision_id=True)
            enc = processor(text=[text], images=images, return_tensors="pt").to("cuda")
            before = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**enc, max_new_tokens=config["max_new_tokens"], do_sample=False,
                                        prefix_allowed_tokens_fn=prefix_function(tokenizer_data))
            new = output[:, enc["input_ids"].shape[1]:]
            answer = {"key": r["key"], "group": r["group"], "answer": processor.batch_decode(new, skip_special_tokens=True)[0].strip(),
                      "tokens": int(enc["input_ids"].shape[1]), "out_tokens": int(new.shape[1]),
                      "sizes": [im.size for im in images], "image_sha256": [hashlib.sha256(im.tobytes()).hexdigest() for im in images],
                      "sec": round(time.monotonic() - before, 3), "at": datetime.now(timezone.utc).isoformat()}
            answer["finish_token_id"] = int(new[0, -1]) if new.shape[1] else None
            answer["output_validation"] = validate_output(answer["answer"], new[0].tolist(), eos_ids)
            # 매 답마다 파일을 닫아 런타임 중단 시 Drive 저장 누락을 줄입니다.
            with answers_path.open("a") as f:
                f.write(json.dumps(answer, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            answers.append(answer)
            done.add(r["key"])
            print(f"{len(done)}/{len(rows)} 완료, 누적 {time.monotonic() - start:.0f}초", flush=True)
    except Exception as exc:
        meta.update(status="interrupted", failure_type=type(exc).__name__, completed_pairs=len(done))
        atomic_json(meta_path, meta)
        (args.output / "report.md").write_text(f"# task_22 실행 중단 기록\n\n- 완료: {len(done)}/{len(rows)}\n- 오류 유형: {type(exc).__name__}\n- 성능: 미산출\n- 환경·prompt: run.json\n")
        raise
    meta.update(status="complete", completed_pairs=len(done), finished_at=datetime.now(timezone.utc).isoformat())
    atomic_json(meta_path, meta)
    if args.smoke:
        parsed = {r["key"]: prediction(r) for r in answers}
        valid = all(x[1] == "ok" for x in parsed.values()) and all(a["output_validation"]["status"] == "ok" for a in answers)
        repeated = [parsed[k][2] == parsed[k[:-1] + "2"][2] for k in parsed if k.endswith("|1")]
        result = {"valid_schema": valid, "repeat_pairs": len(repeated), "repeat_exact_matches": sum(repeated),
                  "note": "정답 label 없는 개발용 형식 검사입니다. 성능 평가가 아닙니다."}
        atomic_json(args.output / "smoke.json", result)
        (args.output / "report.md").write_text("# task_22 개발용 smoke test\n\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n\n실제 prompt·model·환경은 run.json, 답은 answers.jsonl에 있습니다.\n")
        if not valid:
            raise RuntimeError("개발용 schema 검사가 실패했습니다. test 실행 전에 원인을 확인하세요.")
        print(result, flush=True)
        return
    result = evaluate(rows, answers)
    atomic_json(args.output / "score.json", result)
    (args.output / "report.md").write_text(report(result, meta))
    print("완료:", args.output / "report.md", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # 모델 초기화 등 inference loop 밖의 실패도 원문 비밀값 없이 기록합니다.
        if FAILURE_OUTPUT is not None:
            out = FAILURE_OUTPUT
            out.mkdir(parents=True, exist_ok=True)
            mp = out / "run.json"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
            meta.update(status="failed", failure_type=type(exc).__name__)
            atomic_json(mp, meta)
            (out / "failure.md").write_text(f"# 실행 실패 기록\n\n- 오류 유형: {type(exc).__name__}\n- 완료한 답은 answers.jsonl에 보존합니다.\n- 최종 baseline은 확정하지 않습니다.\n")
        raise
