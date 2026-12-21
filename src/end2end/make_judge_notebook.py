# end-to-end 기준선 단계 3: 비교 쌍 판정을 Colab에서 돌리는 노트북을 만들고, 노트북이 읽을 파일을 Drive 동기화 폴더에 복사한다.
# 쓰는 법: python make_judge_notebook.py <질문 판, 예 v1> [답 최대 tokens, 기본 120] [단계, 3(기본) 또는 5]
# 단계 5: report_episodes.json의 보고용 회차 쌍만 판정하고, 답을 out_judge_<판>_report.jsonl에 쓴다(개발용 답 파일과 섞지 않음).
# 단계 t44: 실제 오류 시험셋(ADR_데이터_분할 결정 6) 44교시 13회차 쌍만 판정하고, 답을 out_judge_<판>_t44.jsonl에 쓴다.
#   회차 목록은 ../testset/real_44_testset.json의 episodes를 t44_episodes.json으로 Drive에 복사해 읽는다.
# v2는 그림마다 쥔 물건·몸 방향·손 위치를 함께 답해 답이 길어서 220으로 돌렸다.
# Drive 폴더: 내 드라이브/capstone_colab/end2end/ (노트북, pairs_*.jsonl, prompts/judge_<판>.txt)
# 노트북 동작: episode.png에서 앞 등장·검사 등장 조각을 잘라 빨간 테두리를 그리고(그림당 80만 화소 상한, 단계 1),
#   Qwen3-VL-8B-Instruct 4bit(float16)로 판정한다. 쌍마다 답을 out_judge_<판>.jsonl에 바로 덧붙이고, 다시 돌리면 이미 답한 쌍을 건너뛴다.
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def drive_dir():
    for r in glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/My Drive")):
        return os.path.join(r, "capstone_colab", "end2end")
    raise SystemExit("Drive 동기화 폴더를 찾지 못함")


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main(ver, max_new=120, stage="3"):
    max_new = int(max_new)
    stage = str(stage)
    epfile, suffix, what = {"5": ("report_episodes.json", "_report", "보고용"),
                            "t44": ("t44_episodes.json", "_t44", "실제 오류 시험셋(44교시)")}.get(stage, (None, "", "개발용"))
    md = f"""# end-to-end 기준선 단계 {stage}: {what} 비교 쌍 판정 (질문 {ver})

- **런타임 → 런타임 유형 변경 → T4 GPU** 를 고른 뒤 위에서부터 실행합니다.
- 끊기면 위에서부터 다시 실행하면 됩니다. 답은 20쌍마다 Drive의 `out_judge_{ver}{suffix}.jsonl`에 저장되고, 이미 저장된 쌍은 건너뜁니다.
- 마지막 셀의 `RESULT` 줄을 Claude에게 알려 주세요."""
    c1 = """!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install "transformers==5.22.2" accelerate bitsandbytes"""
    c2 = f"""from google.colab import drive
drive.mount('/content/drive')
import os, glob, json, math, time, unicodedata
DATA = '/content/drive/MyDrive/캡디_웹툰 테스트/webtoon_data'
WORK = '/content/drive/MyDrive/capstone_colab/end2end'
VER = '{ver}'
MAX_NEW = {max_new}
PROMPT = open(f'{{WORK}}/prompts/judge_{{VER}}.txt', encoding='utf-8').read().strip()
OUT = f'{{WORK}}/out_judge_{{VER}}{suffix}.jsonl'
EPFILE = {epfile!r}
EPS = set(json.load(open(f'{{WORK}}/{{EPFILE}}', encoding='utf-8'))['episodes']) if EPFILE else None
PAIRS = []
for p in sorted(glob.glob(f'{{WORK}}/pairs_*.jsonl')):
    PAIRS += [r for r in map(json.loads, open(p, encoding='utf-8')) if r['prev'] and (EPS is None or r['episode'] in EPS)]
key = lambda r: f"{{r['episode']}}|{{r['query']['piece']}}|{{r['query']['i']}}"
done = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding='utf-8'):
        try:
            done.add(json.loads(l)['key'])
        except (json.JSONDecodeError, KeyError):
            pass   # 끊길 때 반만 쓴 줄은 건너뛴다
print('Drive 폴더 있음:', os.path.isdir(DATA), os.path.isdir(WORK), '| 비교 쌍', len(PAIRS), '| 이미 답함', len(done))
print(PROMPT)"""
    c3 = """import torch, transformers
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
Image.MAX_IMAGE_PIXELS = None   # episode.png는 세로 25만 px까지 있음
MID = 'Qwen/Qwen3-VL-8B-Instruct'
DT = torch.float16   # T4는 bfloat16이 느림(단계 1)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=DT, bnb_4bit_use_double_quant=True)
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(MID, quantization_config=bnb, device_map={'': 0}, dtype=DT).eval()
proc = AutoProcessor.from_pretrained(MID)
ENV = {'gpu': torch.cuda.get_device_name(0), 'dtype': str(DT), 'torch': torch.__version__, 'transformers': transformers.__version__, 'load_sec': round(time.time() - t, 1)}
print(ENV)"""
    c4 = """MAXPIX = 800_000   # 그림당 크기 상한(단계 1)
N = lambda s: unicodedata.normalize('NFC', s)

def find(base, rel):   # Drive 이름이 NFD일 수 있어 정규화해서 찾는다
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

def render(im, side):
    W = im.width
    piece = im.crop((0, side['y0'], W, side['y1']))
    s = min(1.0, math.sqrt(MAXPIX / (piece.width * piece.height)))
    if s < 1:
        piece = piece.resize((max(1, int(piece.width * s)), max(1, int(piece.height * s))), Image.LANCZOS)
    b = [v * s for v in side['box']]
    ImageDraw.Draw(piece).rectangle(b, outline=(255, 40, 30), width=4)
    return piece

def judge(r):
    im = episode(r['episode'])
    ims = [render(im, r['prev']), render(im, r['query'])]
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, add_vision_id=True)
    enc = proc(text=[text], images=ims, return_tensors='pt').to('cuda')
    t = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
    new = out[:, enc['input_ids'].shape[1]:]
    return {'key': key(r), 'episode': r['episode'], 'query': r['query'], 'prev': r['prev'], 'dist': r['dist'],
            'ver': VER, 'sizes': [i.size for i in ims], 'tokens': int(enc['input_ids'].shape[1]), 'out_tokens': int(new.shape[1]),
            'sec': round(time.time() - t, 2), 'answer': proc.batch_decode(new, skip_special_tokens=True)[0].strip()}"""
    c5 = """import shutil
# Drive 연결은 파일을 열어 둔 채 쓰면 런타임이 끊길 때 Drive에 하나도 안 남는다(2026-11-22 v2 첫 실행에서 300개 잃음).
# 그래서 답은 Colab 로컬 파일에 쓰고, 20쌍마다 Drive로 통째로 복사한다(복사는 파일을 닫으므로 Drive에 올라간다).
LOCAL = '/content/' + os.path.basename(OUT)
if os.path.exists(OUT):
    shutil.copyfile(OUT, LOCAL)
elif os.path.exists(LOCAL):
    os.remove(LOCAL)
todo = [r for r in PAIRS if key(r) not in done]
print('남은 쌍', len(todo))
t0 = time.time()
with open(LOCAL, 'a', encoding='utf-8') as f:
    for k, r in enumerate(todo, 1):
        try:
            row = judge(r)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); row = {'key': key(r), 'episode': r['episode'], 'ver': VER, 'error': 'OOM'}
        f.write(json.dumps(row, ensure_ascii=False) + '\\n'); f.flush()
        done.add(row['key'])
        if k % 20 == 0 or k == len(todo):
            shutil.copyfile(LOCAL, OUT)
            el = time.time() - t0
            print(f'{k}/{len(todo)}  {el/60:.1f}분  남은 예상 {el/k*(len(todo)-k)/60:.0f}분  Drive에 저장  마지막 답: {row.get("answer", row.get("error"))[:80]}', flush=True)"""
    c6 = """rows = [json.loads(l) for l in open(OUT, encoding='utf-8') if l.strip()]
secs = [r['sec'] for r in rows if 'sec' in r]
print('RESULT', json.dumps({'env': ENV, 'ver': VER, 'max_new': MAX_NEW, 'pairs': len(PAIRS), 'answered': len({r['key'] for r in rows}),
      'errors': sum('error' in r for r in rows), 'mean_sec': round(sum(secs) / max(1, len(secs)), 2)}, ensure_ascii=False))"""
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [cell("markdown", md)] + [cell("code", c) for c in (c1, c2, c3, c4, c5, c6)]}
    name = f"stage{stage}_judge_{ver}.ipynb"
    json.dump(nb, open(os.path.join(HERE, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    dd = drive_dir()
    os.makedirs(os.path.join(dd, "prompts"), exist_ok=True)
    shutil.copy(os.path.join(HERE, name), dd)
    shutil.copy(os.path.join(HERE, "prompts", f"judge_{ver}.txt"), os.path.join(dd, "prompts"))
    shutil.copy(os.path.join(HERE, "report_episodes.json"), dd)
    t44 = json.load(open(os.path.join(HERE, "..", "testset", "real_44_testset.json"), encoding="utf-8"))
    json.dump({"note": "make_judge_notebook.py가 real_44_testset.json에서 복사함", "episodes": t44["episodes"]},
              open(os.path.join(dd, "t44_episodes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p in glob.glob(os.path.join(HERE, "pairs_*.jsonl")):
        shutil.copy(p, dd)
    print(dd, sorted(os.listdir(dd)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
