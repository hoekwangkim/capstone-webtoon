"""기존 SFT를 보존하는 시트 학습 입력·누수·loss mask 검사입니다."""
from copy import deepcopy
from pathlib import Path
import json
import hashlib
from lora_experiment_core import load_bundle, assistant_labels, sha

ROLE_NOTE='\n추가 참고: Picture 3이 제공된 경우, Picture 1의 대상 인물을 확인하기 위한 외형 참고 시트입니다. 같은인물 판단에만 참고하세요. 차이·종류·부위·소품은 Picture 1과 Picture 2의 빨간 테두리 안을 기존 기준으로 비교해 판단하세요.'

def forbidden_asset(folder,episode,heldout):
    episode=int(episode)
    return folder not in {'복학왕','사신소년_1부','사신소년_2부'} or episode<1 or (folder,episode) in heldout or folder=='사신소년_2부' and 129<=episode<=155

def make_messages(messages,has_sheet):
    if len(messages)!=2 or messages[0]['role']!='user' or messages[1]['role']!='assistant' or [x['type'] for x in messages[0]['content']]!=['image','image','text']:
        raise ValueError('검증된 두 컷과 사람 정답 입력이 필요합니다')
    result=deepcopy(messages)
    if has_sheet:result[0]['content'].insert(2,{'type':'image'})
    result[0]['content'][-1]['text']+=ROLE_NOTE
    return result

def load_sheet_bundle(root,arm,expected_counts=(70,16)):
    from PIL import Image
    root=Path(root).resolve()
    if arm not in {'control','sheet'}:raise ValueError('control/sheet arm만 허용합니다')
    checks=json.loads((root/'checksums.json').read_text())
    for name,h in checks.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=h:raise ValueError('bundle checksum 또는 경로 불일치')
    base=load_bundle(root/'base',expected_counts);connections={r['id']:r for r in json.loads((root/'connections.json').read_text())}
    assets={r['sheet_id']:r for r in json.loads((root/'sheet_provenance.json').read_text())}
    heldout={tuple(x) for x in json.loads((root/'protocol.json').read_text())['heldout_episodes']}
    for asset in assets.values():
        if not asset['retained'] or any(forbidden_asset(x['folder'],x['episode'],heldout) for x in asset['retained']):raise ValueError('시트에 held-out 출처가 있습니다')
        if sha(root/asset['image'])!=asset['filtered_sha256']:raise ValueError('시트 hash 불일치')
    result={}
    for split,originals in base.items():
        payloads=[json.loads(x) for x in (root/arm/(split+'.jsonl')).read_text().splitlines()]
        if [x['id'] for x in payloads]!=[x['id'] for x in originals]:raise ValueError('기존 ID/split/순서 변경')
        result[split]=[]
        for original,row in zip(originals,payloads,strict=True):
            link=connections[row['id']];pid=link['sheet_id'];has=arm=='sheet' and pid is not None
            expected_images=['base/'+n for n in original['images']]+([assets[pid]['image']] if has else [])
            if row['images']!=expected_images or row['messages']!=make_messages(original['messages'],has):raise ValueError('입력 또는 사람 정답이 변경됐습니다')
            images=[]
            for name in row['images']:
                p=(root/name).resolve()
                if not p.is_relative_to(root) or name not in checks:raise ValueError('검증되지 않은 이미지 경로')
                with Image.open(p) as im:images.append(im.convert('RGB'))
            metadata=deepcopy(original['metadata'])
            pixel_hashes=[hashlib.sha256(f'RGB:{im.width}:{im.height}:'.encode()+im.tobytes()).hexdigest() for im in images]
            if pixel_hashes[:2]!=original['metadata']['rendered_pixel_sha256']:raise ValueError('기존 두 이미지 pixels 변경')
            metadata.update(images=row['images'],rendered_pixel_sha256=pixel_hashes,rendered_sizes=[list(im.size) for im in images])
            result[split].append({**row,'pil_images':images,'metadata':metadata,'sheet_connection':link})
    return result

def encode_sheet_training(processor,row):
    import torch
    messages=row['messages'];expected=sum(x['type']=='image' for x in messages[0]['content'])
    if expected not in {2,3} or len(row['pil_images'])!=expected:raise ValueError('image 수 불일치')
    full=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,add_vision_id=True)
    prefix=processor.apply_chat_template(messages[:1],tokenize=False,add_generation_prompt=True,add_vision_id=True)
    batch=processor(text=[full],images=row['pil_images'],return_tensors='pt')
    prompt=processor(text=[prefix],images=row['pil_images'],return_tensors='pt')
    if len(batch['image_grid_thw'])!=expected or not torch.equal(batch['image_grid_thw'],prompt['image_grid_thw']):raise ValueError('image grid 불일치')
    labels=assistant_labels(batch['input_ids'],prompt['input_ids'])
    if torch.any((labels!=-100)&(batch['input_ids']==processor.image_token_id)):raise ValueError('image token에 loss가 포함됐습니다')
    text=processor.tokenizer.decode(labels[labels!=-100],skip_special_tokens=True).strip()
    if text!=messages[1]['content'][0]['text']:raise ValueError('정답 잘림 또는 prompt loss 유입')
    batch['labels']=labels
    return dict(batch)
