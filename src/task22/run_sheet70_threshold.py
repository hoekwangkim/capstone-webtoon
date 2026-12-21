"""시트 포함 epoch20의 validation 경고에 고정 threshold를 적용합니다."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from apply_class_threshold import apply_class_threshold, write_jsonl
from lora_experiment_core import read_jsonl, score_predictions, sha
from run_lora_weighted import adapter_digest, base_sample_digest
from run_threshold import score_row, tensor_sha
from sheet_sft_core import load_sheet_bundle
from threshold_diagnostic import is_error


def main(dataset, trained, output, contract):
    config = json.loads((trained / "run.json").read_text())
    spec = json.loads(contract.read_text())
    thresholds = spec["thresholds"]
    assert thresholds == {"좌우": 4.44, "생성소멸": 1.69}
    assert config["arm"] == "sheet" and config["status"] == "complete" and config["epoch"] == 20
    answers_path = trained / "validation/answers.jsonl"
    adapter = trained / "adapter_epoch20"
    assert sha(answers_path) == spec["answers_sha256"]
    assert sha(adapter / "adapter_model.safetensors") == spec["adapter_sha256"]
    assert sha(dataset / "checksums.json") == spec["dataset_sha256"]
    rows = load_sheet_bundle(dataset, "sheet")["validation"]
    answers = read_jsonl(answers_path)
    assert len(rows) == len(answers) == 16
    assert score_predictions(rows, answers) == json.loads((trained / "validation/score.json").read_text())
    gpu = torch.cuda.get_device_name(0)
    assert any(kind in gpu for kind in ["A100", "H100"])
    settings = config["config"]
    base = AutoModelForImageTextToText.from_pretrained(settings["model"], revision=settings["model_revision"],
            dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=settings["attn_implementation"])
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    model.requires_grad_(False)
    assert adapter_digest(model) == config["final_adapter"]
    assert base_sample_digest(model) == config["base_sample"]
    processor = AutoProcessor.from_pretrained(settings["model"], revision=settings["model_revision"])
    output.mkdir(exist_ok=False)
    margins = {}
    for row, answer in zip(rows, answers, strict=True):
        assert row["id"] == answer["key"] and row["metadata"]["rendered_pixel_sha256"] == answer["image_sha256"]
        if not is_error(answer):
            continue
        messages, images = row["messages"][:1], row["pil_images"]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True)
        batch = processor(text=[prompt], images=images, return_tensors="pt")
        audit = {"sequence_tokens": int(batch["input_ids"].shape[1]), "input_ids_sha256": tensor_sha(batch["input_ids"]),
                 "prompt_text_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                 "pixel_values_sha256": tensor_sha(batch["pixel_values"], True),
                 "images": [{"image_grid_thw": g} for g in batch["image_grid_thw"].tolist()]}
        assert audit["sequence_tokens"] == answer["tokens"]
        score = score_row(model, processor, messages, images, row["id"], answer["answer"], output, audit)
        margins[row["id"]] = score["margin"]
    post, decisions = apply_class_threshold(answers, margins, thresholds)
    write_jsonl(output / "answers.jsonl", post)
    (output / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=2))
    result = {"status":"complete","gpu":gpu,"adapter":config["final_adapter"],"forwards":2*len(margins),
              "after":score_predictions(rows, post),"before":score_predictions(rows, answers)}
    (output / "result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print("고정 threshold 비교 완료", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["dataset","trained","output","contract"]:
        parser.add_argument("--"+key, type=Path, required=True)
    main(**vars(parser.parse_args()))
