# 실제 오류 시험셋(ADR_데이터_분할 결정 6)의 「판정만」 채점: 판정 단계만 따로 재는 입력과 Colab 노트북을 만든다.
# 쓰는 법: python make_judge_only.py <질문 판, 예 v3> [답 최대 tokens, 기본 160]
# 묶음 3개(점수는 따로 낸다):
#   error   - 정답 13줄. 정답지의 normal_cut·error_cut 그림 전체에 대상 상자를 그린다.
#             상자: 사람이 고른 탐지 번호(human_44_label2.json part2 + label2_44_boxes.json),
#                   「없음」이거나 오류 부위가 상자 밖이면 judge_only_manual_boxes.json("full"이면 그림 전체).
#   nodiff  - 차이 없음 39쌍(real_44_testset.json nodiff_pairs). pipeline과 같은 조각·상자.
#   parting - 사람이 찾은 가르마 좌우 11쌍(real_44_testset.json parting_pairs). pipeline과 같은 조각·상자.
# 노트북은 end2end 판정 노트북과 같은 model·설정(Qwen3-VL-8B 4bit float16, greedy, 그림당 80만 화소 상한)으로 판정하고
#   답을 Drive capstone_colab/end2end/out_judge_<판>_t44only.jsonl에 쓴다.
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "end2end"))
from make_judge_notebook import cell, drive_dir  # noqa: E402

WORK = "44교시 생존 수업"


def items():
    ts = json.load(open(os.path.join(HERE, "real_44_testset.json"), encoding="utf-8"))
    human = {h["row"]: h for h in json.load(open(os.path.join(HERE, "human_44_label2.json"), encoding="utf-8"))["part2"]}
    det = json.load(open(os.path.join(HERE, "label2_44_boxes.json"), encoding="utf-8"))["boxes"]
    man = json.load(open(os.path.join(HERE, "judge_only_manual_boxes.json"), encoding="utf-8"))["boxes"]
    out = []
    for L in ts["lines"]:
        r = str(L["row"])
        side = {}
        for s in ("normal", "error"):
            m = man.get(r, {}).get(s)
            if m is not None:
                box, src = m, "manual"
            else:
                n = human[L["row"]][s]
                assert n != "없음", (r, s)
                box, src = det[r][s][int(n) - 1]["box"], f"det{n}"
            side[s] = {"kind": "cut", "path": L[f"{s}_cut"], "box": box, "box_src": src}
        out.append({"key": f"error|{r}", "group": "error", "row": L["row"], "code": L["code"], "part": L["part"],
                    "prev": side["normal"], "query": side["error"]})
    for g, name in (("nodiff", "nodiff_pairs"), ("parting", "parting_pairs")):
        for p in ts[name]:
            piece = lambda s: {"kind": "piece", "episode": p["episode"], **{k: s[k] for k in ("y0", "y1", "box")}}
            out.append({"key": f"{g}|{p['id']}", "group": g, "id": p["id"], "prev": piece(p["prev"]), "query": piece(p["query"])})
    return out


def main(ver, max_new=160):
    max_new = int(max_new)
    rows = items()
    md = f"""# 44교시 실제 오류 시험셋 「판정만」 판정 (질문 {ver})

- **런타임 → 런타임 유형 변경 → T4 GPU** 를 고른 뒤 위에서부터 실행합니다.
- 입력 {len(rows)}쌍(error·nodiff·parting). 답은 Drive의 `out_judge_{ver}_t44only.jsonl`에 저장되고, 끊기면 다시 실행해도 이미 답한 쌍은 건너뜁니다.
- 마지막 셀의 `RESULT` 줄을 Claude에게 알려 주세요. 끝나면 Disconnect and delete runtime."""
    c1 = """!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install "transformers==5.22.2" accelerate bitsandbytes"""
    c2 = f"""from google.colab import drive
drive.mount('/content/drive')
import os, json, math, time, unicodedata, shutil
DATA = '/content/drive/MyDrive/캡디_웹툰 테스트/webtoon_data'
WORK = '/content/drive/MyDrive/capstone_colab/end2end'
VER = '{ver}'
MAX_NEW = {max_new}
PROMPT = open(f'{{WORK}}/prompts/judge_{{VER}}.txt', encoding='utf-8').read().strip()
OUT = f'{{WORK}}/out_judge_{{VER}}_t44only.jsonl'
PAIRS = [json.loads(l) for l in open(f'{{WORK}}/t44_judge_only.jsonl', encoding='utf-8') if l.strip()]
done = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding='utf-8'):
        try:
            done.add(json.loads(l)['key'])
        except (json.JSONDecodeError, KeyError):
            pass
print('Drive 폴더 있음:', os.path.isdir(DATA), os.path.isdir(WORK), '| 쌍', len(PAIRS), '| 이미 답함', len(done))"""
    c3 = """import torch, transformers
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
Image.MAX_IMAGE_PIXELS = None
MID = 'Qwen/Qwen3-VL-8B-Instruct'
DT = torch.float16
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=DT, bnb_4bit_use_double_quant=True)
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(MID, quantization_config=bnb, device_map={'': 0}, dtype=DT).eval()
proc = AutoProcessor.from_pretrained(MID)
ENV = {'gpu': torch.cuda.get_device_name(0), 'dtype': str(DT), 'torch': torch.__version__, 'transformers': transformers.__version__, 'load_sec': round(time.time() - t, 1)}
print(ENV)"""
    c4 = """MAXPIX = 800_000
N = lambda s: unicodedata.normalize('NFC', s)

def find(base, rel):
    cur = base
    for part in rel.split('/'):
        m = [d for d in os.listdir(cur) if N(d) == N(part)]
        cur = os.path.join(cur, m[0])
    return cur

_ep = {}
def episode(rel):
    if rel not in _ep:
        _ep.clear()
        _ep[rel] = Image.open(find(DATA, rel + '/episode.png')).convert('RGB')
    return _ep[rel]

def render(side):
    if side['kind'] == 'cut':   # 정답지 컷 그림 전체
        piece = Image.open(find(DATA, side['path'])).convert('RGB')
        box = [0, 0, piece.width - 1, piece.height - 1] if side['box'] == 'full' else side['box']
    else:                       # pipeline 조각 (end2end 노트북과 같음)
        im = episode(side['episode'])
        piece = im.crop((0, side['y0'], im.width, side['y1']))
        box = side['box']
    s = min(1.0, math.sqrt(MAXPIX / (piece.width * piece.height)))
    if s < 1:
        piece = piece.resize((max(1, int(piece.width * s)), max(1, int(piece.height * s))), Image.LANCZOS)
    ImageDraw.Draw(piece).rectangle([v * s for v in box], outline=(255, 40, 30), width=4)
    return piece

def judge(r):
    ims = [render(r['prev']), render(r['query'])]
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, add_vision_id=True)
    enc = proc(text=[text], images=ims, return_tensors='pt').to('cuda')
    t = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
    new = out[:, enc['input_ids'].shape[1]:]
    return {'key': r['key'], 'group': r['group'], 'ver': VER, 'sizes': [i.size for i in ims], 'tokens': int(enc['input_ids'].shape[1]),
            'out_tokens': int(new.shape[1]), 'sec': round(time.time() - t, 2), 'answer': proc.batch_decode(new, skip_special_tokens=True)[0].strip()}"""
    c5 = """LOCAL = '/content/' + os.path.basename(OUT)
if os.path.exists(OUT):
    shutil.copyfile(OUT, LOCAL)
elif os.path.exists(LOCAL):
    os.remove(LOCAL)
todo = [r for r in PAIRS if r['key'] not in done]
print('남은 쌍', len(todo))
t0 = time.time()
with open(LOCAL, 'a', encoding='utf-8') as f:
    for k, r in enumerate(todo, 1):
        try:
            row = judge(r)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); row = {'key': r['key'], 'group': r['group'], 'ver': VER, 'error': 'OOM'}
        f.write(json.dumps(row, ensure_ascii=False) + '\\n'); f.flush()
        if k % 10 == 0 or k == len(todo):
            shutil.copyfile(LOCAL, OUT)
            print(f'{k}/{len(todo)}  {(time.time()-t0)/60:.1f}분  Drive에 저장', flush=True)"""
    c6 = """rows = [json.loads(l) for l in open(OUT, encoding='utf-8') if l.strip()]
secs = [r['sec'] for r in rows if 'sec' in r]
print('RESULT', json.dumps({'env': ENV, 'ver': VER, 'pairs': len(PAIRS), 'answered': len({r['key'] for r in rows}),
      'errors': sum('error' in r for r in rows), 'mean_sec': round(sum(secs) / max(1, len(secs)), 2)}, ensure_ascii=False))"""
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [cell("markdown", md)] + [cell("code", c) for c in (c1, c2, c3, c4, c5, c6)]}
    name = f"t44only_judge_{ver}.ipynb"
    json.dump(nb, open(os.path.join(HERE, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "t44_judge_only.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dd = drive_dir()
    shutil.copy(os.path.join(HERE, name), dd)
    shutil.copy(os.path.join(HERE, "t44_judge_only.jsonl"), dd)
    from collections import Counter
    print(dd, name, Counter(r["group"] for r in rows), Counter(r["query"].get("box_src", "piece") for r in rows if r["group"] == "error"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
