"""기존 학습 작품의 새로운 검수 후보를 찾습니다. 정답은 확정하지 않습니다."""
from pathlib import Path
import json,sys,re,collections,hashlib
ROOT=Path('/Users/a/Documents/Codex/2026-11-26/lo')
REPO=Path('/Users/a/capstone-webtoon')
HERE=ROOT/'work/negative_candidates'
HERE.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(REPO/'docs/work/working/task22'))
from build_training_manifest import episode, held_out, resolve
SRC=REPO/'docs/work/working/end2end'
snapshot=json.loads((REPO/'docs/work/working/task22/data_v2/source_snapshot.json').read_text())
meta=[json.loads(x) for x in (ROOT/'outputs/sft_v1/examples.metadata.jsonl').read_text().splitlines()]
valeps={episode(im['path']) for r in meta if r['split']=='validation' for im in r['source_images']}
oldkeys={r['key'] for r in json.loads((SRC/'fp_check_sample.json').read_text())['pairs']}
summary=json.loads((SRC/'pairs_summary.json').read_text())
known=collections.defaultdict(list)
for r in snapshot['rows']:
    if not all(isinstance(y,(int,float)) for y in r['y']):continue
    ep=episode(r['error_path']);y0,y1=map(int,r['y'])
    shift=summary.get(ep.replace('/','_'),{}).get('repeat_y_shift') or 0
    if shift and y0>=shift:y0-=shift;y1-=shift
    known[ep].append((y0,y1,r['row']))
pool=[];excluded=collections.Counter()
for line in (SRC/'out/judge_v3_report.jsonl').read_text().splitlines():
    r=json.loads(line);ep=r['episode']
    if ep in valeps or held_out(ep+'/episode.png',snapshot['aihub_work_exclusions']):excluded['heldout_episode']+=1;continue
    if r['key'] in oldkeys:excluded['already_reviewed']+=1;continue
    try:a=json.loads(r['answer'])
    except:excluded['invalid_prediction']+=1;continue
    if not r['prev'] or a.get('같은인물')!='예':excluded['identity_or_no_reference']+=1;continue
    if any(side['y0']<y1 and side['y1']>y0 for side in [r['prev'],r['query']] for y0,y1,_ in known[ep]):excluded['known_annotation_overlap']+=1;continue
    if any(side['box'][2]-side['box'][0]<60 or side['box'][3]-side['box'][1]<90 for side in [r['prev'],r['query']]):excluded['small_box']+=1;continue
    if any(side['y1']-side['y0']>2000 for side in [r['prev'],r['query']]):excluded['long_panel']+=1;continue
    r['mining_answer']=a
    pool.append(r)
(HERE/'pool.json').write_text(json.dumps(pool,ensure_ascii=False,indent=2))
stats={'pool':len(pool),'excluded':dict(excluded),'validation_episodes':sorted(valeps),
       'kinds':dict(collections.Counter(r['mining_answer'].get('종류') for r in pool)),
       'props':dict(collections.Counter(r['mining_answer'].get('소품') for r in pool))}
(HERE/'mining_audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
print(json.dumps(stats,ensure_ascii=False))
