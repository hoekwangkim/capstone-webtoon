# 빌린 PC에서 돌린다. 그림 1장 + 질문 1개를 넣고 답을 받는다. 학습 없음.
# 쓰는 법: python lr_infer.py <jobs.jsonl> <그림 폴더> <out.jsonl>
# jobs.jsonl 한 줄: {"id": ..., "image": 파일 이름, "prompt": 질문}
# 설정은 학습 메모리를 잴 때(train_test3.py)와 같다: Qwen3-VL-8B-Instruct, 4bit(nf4, double quant), bf16.
# 답은 sampling 없이 뽑는다. 그림은 크기를 바꾸지 않는다(processor 기본값. 넣는 그림이 모두 기본 상한 아래).
import json, os, sys, time
import torch, transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MID = "Qwen/Qwen3-VL-8B-Instruct"
jobs_path, img_dir, out_path = sys.argv[1:4]
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForImageTextToText.from_pretrained(MID, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16)
proc = AutoProcessor.from_pretrained(MID)
model.eval()
print("versions", "torch", torch.__version__, "transformers", transformers.__version__, flush=True)
jobs = [json.loads(l) for l in open(jobs_path, encoding="utf-8") if l.strip()]
t0 = time.time()
with open(out_path, "w", encoding="utf-8") as f:
    for j in jobs:
        im = Image.open(os.path.join(img_dir, j["image"])).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": j["prompt"]}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=[text], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=12, do_sample=False)
        ans = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        f.write(json.dumps({"id": j["id"], "image": j["image"], "tokens": int(enc["input_ids"].shape[1]), "answer": ans}, ensure_ascii=False) + "\n")
        f.flush()
print("done", len(jobs), "jobs", round(time.time() - t0, 1), "sec", "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
