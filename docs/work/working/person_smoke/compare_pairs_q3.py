"""CCIP로 같은 무리가 된 인물 쌍을 Qwen에 넣어 달라진 점을 묻는다. 개발용 회차만. 채점하지 않음."""
import sys, os, json, time, itertools, datetime
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
W = sys.argv[1]; MODEL = W + '/model_qwen3vl8b'; OUT = W + '/out/compare_qwen3vl8b.jsonl'
model, processor = load(MODEL); config = load_config(MODEL)
G = {'가': ['SR034236_person0', 'SR034243_person0', 'SR034248_person0'],
     '나': ['SR034239_person0', 'SR034245_person0', 'SR034246_person0'],
     '다': ['SR034238_person0', 'SR034247_person0'],
     '라': ['SR034243_person1', 'SR034248_person1']}
same = [(k, a, b) for k, v in G.items() for a, b in itertools.combinations(v, 2)]
diff = [('가-나', 'SR034236_person0', 'SR034239_person0'), ('가-라', 'SR034243_person0', 'SR034243_person1'),
        ('나-다', 'SR034239_person0', 'SR034238_person0'), ('다-라', 'SR034247_person0', 'SR034248_person1')]
Q_DIFF = """두 그림은 같은 웹툰 회차에서 오려 낸 인물입니다. 두 그림의 인물을 비교하세요.
JSON으로만 답하세요:
{"같은 인물": "예/아니오/판단 불가", "머리 모양": "같음/다름/판단 불가", "옷 종류": "같음/다름/판단 불가", "옷 색": "같음/다름/판단 불가", "장신구·소품": "같음/다름/판단 불가", "다른 점 설명": "다른 것이 없으면 '없음'"}"""
P = lambda n: f'{W}/out/crops_person/{n}.jpg'
for run in (1, 2):
    for kind, pairs in (('same_group', same), ('diff_group', diff)):
        for g, a, b in pairs:
            prompt = apply_chat_template(processor, config, Q_DIFF, num_images=2)
            t = time.time()
            r = generate(model, processor, prompt, image=[P(a), P(b)], max_tokens=200, temperature=0.0, verbose=False)
            rec = dict(run=run, kind=kind, group=g, images=[a, b], prompt=Q_DIFF, text=r.text, prompt_tokens=r.prompt_tokens,
                       sec=round(time.time() - t, 1), at=datetime.datetime.now().isoformat(timespec='seconds'))
            open(OUT, 'a', encoding='utf-8').write(json.dumps(rec, ensure_ascii=False) + '\n')
            print(run, kind, g, a[2:8] + a[-1], b[2:8] + b[-1], rec['sec'], r.text.replace('\n', ' ')[:330], flush=True)
