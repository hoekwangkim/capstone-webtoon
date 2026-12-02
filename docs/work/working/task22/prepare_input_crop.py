"""Frozen validation의 원래 입력 재현을 검증하고 crop 진단 bundle을 만듭니다."""
import argparse
import json
import shutil
from pathlib import Path
from PIL import Image
from input_crop import POLICY, crop_window, render_view
from lora_experiment_core import sha, read_jsonl
from build_training_manifest import pixel_hash, resolve


def prepare(dataset, data, out):
    if out.exists():raise FileExistsError('기존 진단 입력을 덮어쓰지 않습니다')
    checks=json.loads((dataset/'checksums.json').read_text())
    assert all(sha(dataset/p)==h for p,h in checks.items())
    rows=[r for r in read_jsonl(dataset/'examples.metadata.jsonl') if r['split']=='validation']
    out.mkdir(parents=True);(out/'images').mkdir()
    Image.MAX_IMAGE_PIXELS=None
    records=[];source_cache={};source_hashes={}
    for row in rows:
        rec={'id':row['id'],'group_id':row['group_id'],'sides':[]}
        for idx,side in enumerate(row['source_images']):
            path=resolve(data,side['path'])
            if path not in source_hashes:source_hashes[path]=sha(path)
            assert source_hashes[path]==side['sha256']
            if path not in source_cache:
                source_cache.clear()
                with Image.open(path) as image:source_cache[path]=image.convert('RGB')
            piece=source_cache[path]
            if 'crop' in side:
                c=side['crop'];piece=piece.crop((0,c['y0'],piece.width,c['y1']))
            assert list(piece.size)==side['size'] and pixel_hash(piece)==side['pixel_sha256']
            view=piece.crop(side['view_xyxy']);box=side['box_in_view_xyxy']
            original,original_info=render_view(view,box)
            assert pixel_hash(original)==row['rendered_pixel_sha256'][idx]
            with Image.open(dataset/row['images'][idx]) as frozen:
                assert original.size==frozen.size and original.tobytes()==frozen.convert('RGB').tobytes()
            cropped,crop_info=render_view(view,box,crop_window(view.size,box,POLICY['margin_per_side']))
            info={'source_path':side['path'],'source_sha256':side['sha256'],'view_xyxy':side['view_xyxy'],
                  'box_in_original_view':box, 'original_view_size':list(view.size)}
            for condition,image,details in [('original',original,original_info),('crop',cropped,crop_info)]:
                name=f'images/{row["id"]}_{idx}_{condition}.png'
                if condition=='original':shutil.copy2(dataset/row['images'][idx],out/name)
                else:image.save(out/name)
                info[condition]={**details,'path':name,'file_sha256':sha(out/name),'pixel_sha256':pixel_hash(image)}
            rec['sides'].append(info)
        records.append(rec);print('준비',row['id'],flush=True)
    assert len(records)==16 and len({r['group_id'] for r in records})==7
    manifest={'policy':POLICY,'records':records,'dataset_checksums_sha256':sha(dataset/'checksums.json'),
              'label_access_for_crop':False,'original_render_pixel_matches':32,'test_generation_count':0,
              'note':'metadata의 기존 box만 사용합니다. 이 파일에는 정답·부위·소품 label을 싣지 않습니다.'}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    hashes={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'checksums.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2)+'\n')
    print('진단 입력 준비 완료',len(records),'pair',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','data','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.dataset,a.data,a.out)
