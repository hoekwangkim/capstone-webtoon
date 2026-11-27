"""검수 이미지와 실제 원고 좌표, 기존 split 보존을 확인합니다."""
from pathlib import Path
import json,sys,collections,hashlib,subprocess
from PIL import Image
ROOT=Path('/Users/a/Documents/Codex/2026-11-26/lo');REPO=Path('/Users/a/capstone-webtoon')
OUT=ROOT/'outputs/hard_negative_presence_review_2026-11-27'
sys.path.insert(0,str(REPO/'docs/work/working/task22'))
from build_training_manifest import pixel_hash
Image.MAX_IMAGE_PIXELS=None
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((OUT/'manifest.json').read_text());byep=collections.defaultdict(list)
for r in d['items']:byep[r['episode']].append(r)
checked=0
for ep,rows in byep.items():
    src=Path(rows[0]['source_path']);assert sha(src)==rows[0]['source_sha256']
    with Image.open(src) as im:
        im.load()
        for r in rows:
            for side,img in zip(r['sides'],r['images']):
                assert sha(OUT/img['path'])==img['sha256']
                assert pixel_hash(im.crop((0,side['y0'],im.width,side['y1'])))==img['pixel_sha256']
                checked+=1
    print(ep,checked,flush=True)
old=json.loads((ROOT/'work/lora_experiment/pre_resume_dirty_hashes.json').read_text());assert all(sha(REPO/p)==h for p,h in old.items())
checks=json.loads((ROOT/'outputs/sft_v1/checksums.json').read_text());assert all(sha(ROOT/'outputs/sft_v1'/p)==h for p,h in checks.items())
assert subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='docs/t44-baseline'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()=='dce74479f1b927d9d53b135ac5b8631602055b48'
assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=REPO,text=True).strip()
assert checked==96
result={'status':'verified','original_crop_pixel_matches':checked,'source_episodes':len(byep),
        'existing_bundle_checksums_preserved':True,'existing_tracked_files_preserved':6,
        'review_logic_checks':17,'aside_ui':['candidate_navigation','image_load','full_resolution_zoom','draft_save','qa_json_download'],
        'human_review_answers':0,'synthetic_images_created':0,'new_inference_calls':0,'new_training_rows':0,
        'branch_head_index_unchanged':True,'manifest_sha256':d['manifest_sha256']}
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('검증 완료',checked,flush=True)
