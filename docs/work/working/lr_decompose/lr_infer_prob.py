# 빌린 PC에서 돌린다. lr_infer.py와 같되, 답의 첫 token에서 선택지마다의 확률도 함께 남긴다.
# 쓰는 법: python lr_infer_prob.py <jobs.jsonl> <그림 폴더> <out.jsonl>
# jobs.jsonl 한 줄: {"id", "image", "prompt", "options": [선택지 글...](없어도 됨), "max_new_tokens": 12(없어도 됨)}
# 확률: 답의 첫 token 분포(전체 어휘 softmax)에서 각 선택지의 첫 token이 받은 확률. 선택지의 첫 token이 서로 달라야 뜻이 있다(시작할 때 출력해 확인).
# model 설정은 lr_infer.py와 같다: Qwen3-VL-8B-Instruct, 4bit(nf4, double quant), bf16, sampling 없음.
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
tok = proc.tokenizer
print("versions", "torch", torch.__version__, "transformers", transformers.__version__, flush=True)
jobs = [json.loads(l) for l in open(jobs_path, encoding="utf-8") if l.strip()]
first = {}
for o in sorted({o for j in jobs for o in j.get("options", [])}):
    ids = tok.encode(o, add_special_tokens=False); first[o] = ids[0]
    print("option", repr(o), "first token id", ids[0], repr(tok.decode([ids[0]])), "of", len(ids), flush=True)
t0 = time.time()
with open(out_path, "w", encoding="utf-8") as f:
    for j in jobs:
        im = Image.open(os.path.join(img_dir, j["image"])).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": j["prompt"]}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=[text], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=j.get("max_new_tokens", 12), do_sample=False, output_scores=True, return_dict_in_generate=True)
        ans = proc.batch_decode(out.sequences[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        p = torch.softmax(out.scores[0][0].float(), dim=-1)
        rec = {"id": j["id"], "image": j["image"], "size": list(im.size), "tokens": int(enc["input_ids"].shape[1]), "answer": ans,
               "top1": round(float(p.max()), 4), "probs": {o: round(float(p[first[o]]), 4) for o in j.get("options", [])}}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
print("done", len(jobs), "jobs", round(time.time() - t0, 1), "sec", "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
