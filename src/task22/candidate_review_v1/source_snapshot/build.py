"""검수 대기 후보 48쌍과 출처·누수 검사를 묶습니다. SFT는 생성하지 않습니다."""
from pathlib import Path
import json,sys,csv,hashlib,shutil,collections
from PIL import Image
ROOT=Path('/Users/a/Documents/Codex/2026-11-26/lo');HERE=ROOT/'work/negative_candidates'
REPO=Path('/Users/a/capstone-webtoon');OUT=ROOT/'outputs/hard_negative_presence_review_2026-11-27'
OUT.mkdir(exist_ok=True,parents=True);(OUT/'images').mkdir(exist_ok=True)
sys.path.insert(0,str(REPO/'docs/work/working/task22'))
from build_training_manifest import resolve,episode,held_out,pixel_hash
Image.MAX_IMAGE_PIXELS=None
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
DATA=Path(json.loads((ROOT/'work/data_audit/paths.json').read_text())['data'])
selection=json.loads((HERE/'selection.json').read_text())
preview={r['preview_id']:r for r in json.loads((HERE/'preview_index.json').read_text())}
panels={r['id']:r for r in json.loads((HERE/'romance_panels.json').read_text())}
panels['C_R118Q']={'id':'C_R118Q','episode':'공작님의 아이만 필요합니다/ep029','y0':66539,'y1':67815,'size':[690,1276]}
meta=[json.loads(x) for x in (ROOT/'outputs/sft_v1/examples.metadata.jsonl').read_text().splitlines()]
snapshot=json.loads((REPO/'docs/work/working/task22/data_v2/source_snapshot.json').read_text())
valeps={episode(im['path']) for r in meta if r['split']=='validation' for im in r['source_images']}
epgroups={}
for r in meta:
    for im in r['source_images']:
        ep=episode(im['path'])
        assert epgroups.get(ep,r['group_id'])==r['group_id'];epgroups[ep]=r['group_id']
oldkeys={r['key'] for r in json.loads((REPO/'docs/work/working/end2end/fp_check_sample.json').read_text())['pairs']}
source_hashes={};items=[]

def base_item(cid,ep,kind,subtype,note,target='빨간 box 안의 인물'):
    assert ep not in valeps and not held_out(ep+'/episode.png',snapshot['aihub_work_exclusions'])
    path=resolve(DATA,ep+'/episode.png')
    if ep not in source_hashes:source_hashes[ep]=sha(path)
    return dict(id=cid,episode=ep,group_id=epgroups.get(ep,'candidate_ep_'+hashlib.sha256(ep.encode()).hexdigest()[:12]),
                candidate_type=kind,subtype=subtype,selection_note=note,target_description=target,
                source_path=str(path),source_sha256=source_hashes[ep],split_proposal='train',
                human_review_status='pending',ready_for_training=False,images=[],sides=[],
                synthesis_created=False,proposed_target=None)

def add_image(item,src,side,idx):
    dst=OUT/'images'/f'{item["id"]}_{idx}.png';shutil.copy2(src,dst)
    with Image.open(dst) as im:
        w,h=im.size;x0,y0,x1,y1=side['box'];assert 0<=x0<x1<=w and 0<=y0<y1<=h
        info={'path':str(dst.relative_to(OUT)),'size':[w,h],'sha256':sha(dst),'pixel_sha256':pixel_hash(im)}
    item['images'].append(info);item['sides'].append(side)

def existing(pid,cid,kind,subtype,note,prop=None):
    r=preview[pid];assert r['key'] not in oldkeys
    item=base_item(cid,r['episode'],kind,subtype,note)
    item.update(source_key=r['key'],selection_method='기존 v3 예측과 원본 이미지 대조',
                box_provenance='기존 detector box; human 확인 필요',previous_model_answer=r['mining_answer'],preview_id=pid)
    if prop:item['proposed_edit']={'operation':'remove_one_object_or_component','side':'query','prop':prop,'direction':'있음 → 없음','status':'원본 후보; 합성 미실행'}
    for idx,side in enumerate([r['prev'],r['query']]):add_image(item,HERE/'crops'/f'{pid}_{idx}.png',side,idx)
    items.append(item)

# Assistant가 제안한 box입니다. Human 확인 전 확정하지 않습니다.
boxes={
 'C004':(0,.35,1,.73),'C008':(0,.24,1,.89),'C013':(0,.04,1,.98),
 'C017':(.02,.59,.99,.96),'C022':(.23,.28,.98,.88),'C024':(.60,.35,.99,.99),
 'C027':(.03,.05,.66,.94),'C029':(0,.03,1,.98),'C032':(.02,.39,.99,.99),
 'C035':(0,.02,1,.99),'C040':(.02,.37,1,.99),'C042':(.15,.43,.66,.94),
 'C044':(.25,.28,.99,.88),'C051':(0,.30,1,.86),'C_R118Q':(.326,.117,.999,.84)}

def manual(spec,cid,kind):
    item=base_item(cid,'공작님의 아이만 필요합니다/ep029',kind,spec['subtype'],spec['note'],spec['target'])
    item.update(source_key='manual:'+':'.join(spec['pair'])+':'+spec['target'],selection_method='원본 panel 직접 대조',
                box_provenance='assistant 제안 box; human 확인 필요',previous_model_answer=None,preview_id=spec['id'])
    if kind=='synthesis_source':item['proposed_edit']={'operation':'remove_one_object_or_component','side':'query','prop':spec['prop'],'direction':'있음 → 없음','status':'원본 후보; 합성 미실행'}
    for idx,pid in enumerate(spec['pair']):
        p=panels[pid];w,h=p['size'];x0,y0,x1,y1=boxes[pid]
        # C024에서 검은 머리가 아닌 갈색 머리 남성이 target입니다.
        side={'piece':pid,'y0':p['y0'],'y1':p['y1'],'box':[round(x0*w),round(y0*h),round(x1*w),round(y1*h)]}
        source_name='R118_1.png' if pid=='C_R118Q' else f'{pid}.png'
        add_image(item,HERE/'crops'/source_name,side,idx)
    items.append(item)

for n,(pid,(sub,note)) in enumerate(selection['hard'].items(),1):existing(pid,f'HN{n:02}','hard_negative',sub,note)
for n,spec in enumerate(selection['romance_hard'],23):manual(spec,f'HN{n:02}','hard_negative')

real_coords={116:[(22043,23344),(34311,35465)],117:[(40861,42141),(56327,57568)],118:[(58472,59605),(66539,67815)]}
real_boxes={116:[(0,0,690,1301),(45,420,345,1135)],117:[(0,0,690,1280),(0,0,690,1241)],118:[(350,295,690,850),(225,150,690,1060)]}
for n,spec in enumerate(selection['real'],1):
    row=spec['row'];item=base_item(f'PE{n:02}','공작님의 아이만 필요합니다/ep029','real_error_suspect','기존 목록의 생성소멸 의심',spec['note'],spec['target'])
    item.update(source_key=f'annotation_row_{row}',selection_method='기존 annotation 좌표 복원; 원고 SHA256 일치',
                box_provenance='assistant 제안 box; human 확인 필요',sheet_row=row,claimed_prop=spec['prop'],previous_model_answer=None,
                preview_id=f'R{row}')
    for idx,((y0,y1),box) in enumerate(zip(real_coords[row],real_boxes[row])):
        add_image(item,HERE/'crops'/f'R{row}_{idx}.png',dict(y0=y0,y1=y1,box=list(box)),idx)
    items.append(item)
for n,(pid,(sub,prop,note)) in enumerate(selection['synthetic'].items(),4):existing(pid,f'PE{n:02}','synthesis_source',sub,note,prop)
for n,spec in enumerate(selection['romance_synthetic'],17):manual(spec,f'PE{n:02}','synthesis_source')

assert len(items)==48 and len({x['id'] for x in items})==48
assert collections.Counter(x['candidate_type'] for x in items)=={'hard_negative':24,'real_error_suspect':3,'synthesis_source':21}
assert len({(x['episode'],tuple((s['y0'],s['y1'],tuple(s['box'])) for s in x['sides'])) for x in items})==48
assert len({tuple(im['pixel_sha256'] for im in x['images']) for x in items})==48
assert all(not x['ready_for_training'] and x['human_review_status']=='pending' for x in items)
byep=collections.Counter(x['episode'] for x in items)
for item in items:item['same_episode_candidates']=[x['id'] for x in items if x['episode']==item['episode'] and x['id']!=item['id']]
canonical=json.dumps(items,ensure_ascii=False,sort_keys=True,separators=(',',':'))
data={'schema_version':1,'batch_id':'task22_candidates_20261127_v1','manifest_sha256':hashlib.sha256(canonical.encode()).hexdigest(),
      'created_date_kst':'2026-11-27','items':items,'counts':dict(collections.Counter(x['candidate_type'] for x in items)),
      'group_count':len({x['group_id'] for x in items}),'episode_counts':dict(byep)}
(OUT/'manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
with (OUT/'candidate_list.csv').open('w',newline='',encoding='utf-8-sig') as f:
    cols=['id','candidate_type','episode','group_id','target_description','subtype','selection_note','edit_prop','source_key','human_review_status','ready_for_training']
    writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
    for x in items:writer.writerow({k:x.get(k,x.get('proposed_edit',{}).get('prop','') if k=='edit_prop' else '') for k in cols})
audit={'source_sha256':source_hashes,'validation_episodes_excluded':sorted(valeps),'existing_review_keys_excluded':True,
       'unique_pair_images':48,'all_pending':True,'new_synthetic_images':0,'new_sft_rows':0,
       'new_generation_count':0,'data_bundle_checksums_sha256':sha(ROOT/'outputs/sft_v1/checksums.json'),
       'mining_source_sha256':sha(REPO/'docs/work/working/end2end/out/judge_v3_report.jsonl'),
       'same_episode_is_same_group':True,'actual_error_status':'의심 후보; human 확인 필요'}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
template=(HERE/'review.html').read_text()
(OUT/'index.html').write_text(template.replace('/*PAYLOAD*/null',json.dumps(data,ensure_ascii=False).replace('</','<\\/')))
print(json.dumps({'counts':data['counts'],'episodes':len(byep),'groups':data['group_count'],'works':dict(collections.Counter(x['episode'].split('/')[0] for x in items))},ensure_ascii=False))
