"""캐릭터 시트 동작 확인. 개발용 회차(헬로, 굿바이 11화)만 사용. 채점하지 않음."""
import sys, os, json, time, datetime
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL, EP, OUT, STAGE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
model, processor = load(MODEL)
config = load_config(MODEL)
cuts = sorted(f for f in os.listdir(EP) if f.upper().endswith('.JPEG'))
P = lambda f: os.path.join(EP, f)

def ask(tag, images, text, max_tokens=300):
    prompt = apply_chat_template(processor, config, text, num_images=len(images))
    t = time.time()
    try:
        r = generate(model, processor, prompt, image=[P(i) for i in images],
                     max_tokens=max_tokens, temperature=0.0, verbose=False)
        rec = dict(text=r.text, prompt_tokens=r.prompt_tokens, gen_tokens=r.generation_tokens,
                   peak_mem_gb=round(r.peak_memory, 2))
    except Exception as e:
        rec = dict(error=repr(e)[:500])
    rec.update(tag=tag, images=images, prompt=text, sec=round(time.time() - t, 1),
               at=datetime.datetime.now().isoformat(timespec='seconds'))
    with open(OUT, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(tag, images, rec.get('sec'), rec.get('prompt_tokens'), rec.get('peak_mem_gb'), '|',
          (rec.get('text') or rec.get('error'))[:200].replace('\n', ' '), flush=True)
    return rec.get('text', '')

SHEET_Q = """이 웹툰 컷에 나오는 인물 한 명의 캐릭터 시트를 만드세요. 보이는 것만 적고, 보이지 않으면 "안 보임"이라고 적으세요.
JSON으로만 답하세요:
{"성별": "", "머리 모양": "", "머리색": "", "옷": "", "옷 색": "", "장신구·소품": "", "좌우가 다른 특징": ""}"""

FIND_IMG = """이미지 1은 인물 A의 기준 그림입니다. 이미지 2는 같은 회차의 다른 컷입니다.
인물 A의 시트: {sheet}
이미지 2에 인물 A가 나옵니까? 옷은 장면에 따라 바뀔 수 있습니다.
JSON으로만 답하세요: {{"나옴": "예" 또는 "아니오" 또는 "판단 불가", "근거": "한 문장"}}"""

FIND_TXT = """다음은 인물 A의 시트입니다: {sheet}
이 웹툰 컷에 인물 A가 나옵니까? 옷은 장면에 따라 바뀔 수 있습니다.
JSON으로만 답하세요: {{"나옴": "예" 또는 "아니오" 또는 "판단 불가", "근거": "한 문장"}}"""

FIND_MULTI = """이미지 1은 인물 A, 이미지 2는 인물 B, 이미지 3은 인물 C의 기준 그림입니다. 이미지 4는 같은 회차의 다른 컷입니다.
이미지 4에 A, B, C가 각각 나옵니까?
JSON으로만 답하세요: {"A": "예/아니오/판단 불가", "B": "예/아니오/판단 불가", "C": "예/아니오/판단 불가", "근거": "한 문장"}"""

REFS = {'A': 'SR034236.JPEG', 'B': 'SR034238.JPEG', 'C': 'SR034237.JPEG'}

if STAGE == 't1':
    ask('t1_describe', [cuts[0]], '이 웹툰 컷에 보이는 인물을 한국어 두 문장으로 설명하세요.')
elif STAGE == 'main':
    sheets = {k: ask(f't2_sheet_{k}', [v], SHEET_Q) for k, v in REFS.items()}
    json.dump(sheets, open(OUT + '.sheets.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for k in ('A', 'B'):
        for c in cuts:
            if c == REFS[k]: continue
            ask(f't3_img_{k}', [REFS[k], c], FIND_IMG.format(sheet=sheets[k]), 120)
    for k in ('A', 'B'):
        for c in cuts:
            if c == REFS[k]: continue
            ask(f't4_txt_{k}', [c], FIND_TXT.format(sheet=sheets[k]), 120)
    for c in cuts:
        if c in REFS.values(): continue
        ask('t5_multi', [REFS['A'], REFS['B'], REFS['C'], c], FIND_MULTI, 150)
elif STAGE == 'rerun':
    sheets = json.load(open(OUT.replace('rerun', 'main') + '.sheets.json', encoding='utf-8'))
    for c in cuts:
        if c == REFS['A']: continue
        ask('t6_rerun_img_A', [REFS['A'], c], FIND_IMG.format(sheet=sheets['A']), 120)
    ask('t6_rerun_sheet_A', [REFS['A']], SHEET_Q)
