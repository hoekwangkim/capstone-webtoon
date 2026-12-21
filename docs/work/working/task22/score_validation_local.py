"""개발 validation 16쌍 로컬 재채점(구조 정답·정상 오탐·종류 recall, 시트 연결/미연결 분리): python score_validation_local.py <run_dir> [<arm> ...]  (rows = sft_sheet_v1 validation 16)"""
import json, sys
sys.path.insert(0, '/Users/a/capstone-webtoon/docs/work/working/task22')
from pathlib import Path
from lora_experiment_core import score_predictions
O = Path('/Users/a/Documents/Codex/2026-11-26/lo/outputs')
from sheet_sft_core import load_sheet_bundle
rows = load_sheet_bundle(O/'sft_sheet_v1', 'control')['validation']
conn = {c['id'] for c in json.loads((O/'sft_sheet_v1/connections.json').read_text()) if c['split']=='validation' and c.get('sheet_id')}
SAME_FP, OTHER_FP = {'fp_c03','fp_c23','fp_c24'}, {'fp_c20'}
def summ(sub_rows, answers):
    ids = {r['id'] for r in sub_rows}
    s = score_predictions(sub_rows, [a for a in answers if a['key'] in ids])
    d = {x['key']: x for x in s['details']}
    def frac(keys, ok):
        keys = [k for k in keys if k in d]; return f"{sum(ok(d[k]) for k in keys)}/{len(keys)}"
    return {'구조': f"{s['structured_target_hits']}/{s['pairs']}",
            '정상FP': frac(sorted(SAME_FP), lambda x: x['prediction']!='없음'),
            '다른인물FP': frac(sorted(OTHER_FP), lambda x: x['prediction']!='없음'),
            '좌우': frac([k for k,x in d.items() if x['gold']=='좌우'], lambda x: x['prediction']=='좌우'),
            '생성소멸': frac([k for k,x in d.items() if x['gold']=='생성소멸'], lambda x: x['prediction']=='생성소멸'),
            'valid': s['valid_for_reporting']}, s
run = Path(sys.argv[1]); out = {}
for arm in sys.argv[2:] or ['control','sheet']:
    ans = [json.loads(l) for l in (run/arm/'validation/answers.jsonl').read_text().splitlines() if l.strip()]
    a, full = summ(rows, ans); out[f'{arm} 전체'] = a; out[f'{arm} 전체 full'] = full
    out[f'{arm} 시트 연결'] = summ([r for r in rows if r['id'] in conn], ans)[0]
    out[f'{arm} 시트 미연결'] = summ([r for r in rows if r['id'] not in conn], ans)[0]
for k, v in out.items():
    if 'full' not in k: print(k, v)
