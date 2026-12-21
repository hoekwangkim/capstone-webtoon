"""저장된 adapter의 좌우 편향을 재학습 없이 진단합니다."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import re
import shutil
import traceback

from lora_experiment_core import load_bundle, encode_training, sha
from run_lora_experiment import CONFIG, save, now, generate, adapter_digest, to_cuda
from output_protocol import MODEL_REVISION


def choose_diverse(rows, count):
    """정답·작품·ID만으로 선택하며 model 출력을 참조하지 않습니다."""
    ordered = sorted(rows, key=lambda r: (r['metadata']['work'], r['id']))
    chosen, works, groups = [], set(), set()
    for unique_work in [True, False]:
        for r in ordered:
            m = r['metadata']
            if r['id'] in {x['id'] for x in chosen} or m['group_id'] in groups:
                continue
            if unique_work and m['work'] in works:
                continue
            chosen.append(r)
            works.add(m['work']); groups.add(m['group_id'])
            if len(chosen) == count:
                return chosen
    raise ValueError('독립 group을 가진 진단 표본이 부족합니다')


def probes(rows):
    train = rows['train']
    selected = []
    for label in ['좌우', '생성소멸']:
        selected += choose_diverse([r for r in train if r['metadata']['assistant_target']['종류'] == label], 4)
    selected += choose_diverse([r for r in train if r['metadata']['assistant_target']['같은인물'] == '아니오'], 2)
    selected += choose_diverse([r for r in train if r['metadata']['assistant_target']['같은인물'] == '예' and r['metadata']['assistant_target']['종류'] == '없음'], 2)
    controls = []
    target = {'같은인물':'예','차이':'없음','종류':'없음','부위':'없음','소품':'없음','근거':'동일한 이미지를 두 번 제공했습니다.'}
    for label in ['좌우','생성소멸','없음']:
        for r in choose_diverse([r for r in rows['validation'] if r['metadata']['assistant_target']['종류'] == label], 2):
            m = r['metadata']
            controls.append({**r, 'id':r['id']+'__same_reference',
                'pil_images':[r['pil_images'][0],r['pil_images'][0]],
                'images':[r['images'][0],r['images'][0]],
                'messages':[r['messages'][0],{'role':'assistant','content':[{'type':'text','text':json.dumps(target,ensure_ascii=False)}]}],
                'metadata':{**m,'assistant_target':target,'acceptable_targets':[target],
                    'rendered_pixel_sha256':[m['rendered_pixel_sha256'][0],m['rendered_pixel_sha256'][0]]}})
    assert len(selected)==12 and len(controls)==6
    return selected, controls


def field_groups(processor, row, batch):
    """Tokenizer offset으로 정답 field 값과 나머지 token을 분리합니다."""
    text = row['messages'][1]['content'][0]['text']
    enc = processor.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    actual = batch['labels'][batch['labels'] != -100].tolist()
    assert actual[:len(enc['input_ids'])] == enc['input_ids'], row['id']
    spans=[]
    for match in re.finditer(r'"([^"\\]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', text):
        spans.append((match.group(1),*match.span(2)))
    assert len(spans)==6
    categories=[]
    for start,end in enc['offset_mapping']:
        overlap=[k for k,a,b in spans if start<b and end>a]
        assert len(overlap)<=1
        categories.append(overlap[0] if overlap else 'format_or_eos')
    categories += ['format_or_eos']*(len(actual)-len(categories))
    assert len(categories)==len(actual)
    return categories


def field_losses(model, rows, batches, categories):
    import torch
    records=[]
    model.eval()
    with torch.inference_mode():
        for row,batch,cats in zip(rows,batches,categories,strict=True):
            output=model(**to_cuda(batch),use_cache=False)
            labels=batch['labels'][:,1:].to('cuda')
            losses=torch.nn.functional.cross_entropy(output.logits[:,:-1,:].float().reshape(-1,output.logits.shape[-1]),labels.reshape(-1),ignore_index=-100,reduction='none')
            values=losses[labels.reshape(-1)!=-100].cpu().tolist()
            assert len(values)==len(cats) and all(math.isfinite(x) for x in values)
            sums=defaultdict(float); counts=Counter()
            for cat,value in zip(cats,values,strict=True):sums[cat]+=value;counts[cat]+=1
            records.append({'id':row['id'],'gold':row['metadata']['assistant_target']['종류'],'fields':{k:{'sum_nll':sums[k],'tokens':counts[k],'mean_nll':sums[k]/counts[k]} for k in counts}})
            del output,losses,labels
    totals=defaultdict(float); counts=Counter()
    for r in records:
        for k,v in r['fields'].items():totals[k]+=v['sum_nll'];counts[k]+=v['tokens']
    return {'aggregate':{k:{'sum_nll':totals[k],'tokens':counts[k],'mean_nll':totals[k]/counts[k]} for k in counts},'rows':records}


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--source-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError('기존 진단을 덮어쓰지 않습니다')
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import PeftModel,set_peft_model_state_dict
    from safetensors.torch import load_file
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    source=json.loads((args.source_run/'run.json').read_text());assert source['status']=='complete'
    rows=load_bundle(args.dataset);train,controls=probes(rows)
    args.output.mkdir(parents=True)
    state={'status':'initializing','started_at':now(),'gpu':torch.cuda.get_device_name(0),'source_run':str(args.source_run),'dataset_sha256':sha(args.dataset/'checksums.json'),'script_sha256':sha(__file__),'training_updates':0,
        'plan':{'validation_checkpoints':['epoch1','epoch2'],'train_probe':'epoch3, 4LR+4presence+2same-person normal+2different-person','same_reference':'base+epoch3, 6pairs, duplicated reference image','validation_field_nll':['base','epoch1','epoch2','epoch3']}}
    save(args.output/'run.json',state);shutil.copy2(__file__,args.output/Path(__file__).name)
    save(args.output/'probe_manifest.json',{'train_ids':[r['id'] for r in train],'controls':[{'id':r['id'],'images':r['images'],'sha256':r['metadata']['rendered_pixel_sha256'],'target':r['metadata']['assistant_target']} for r in controls]})
    try:
        torch.manual_seed(CONFIG['seed']);torch.cuda.manual_seed_all(CONFIG['seed']);random.seed(CONFIG['seed'])
        model=AutoModelForImageTextToText.from_pretrained(CONFIG['model'],revision=MODEL_REVISION,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        processor=AutoProcessor.from_pretrained(CONFIG['model'],revision=MODEL_REVISION)
        tokenizer_data=build_token_enforcer_tokenizer_data(processor.tokenizer)
        batches=[encode_training(processor,r) for r in rows['validation']]
        categories=[field_groups(processor,r,b) for r,b in zip(rows['validation'],batches,strict=True)]
        save(args.output/'field_loss_base.json',field_losses(model,rows['validation'],batches,categories))
        generate(model,processor,controls,args.output/'same_reference_base',tokenizer_data)
        model=PeftModel.from_pretrained(model,args.source_run/'adapter_epoch1',is_trainable=False)
        assert not any(p.requires_grad for p in model.parameters())
        metrics=json.loads((args.source_run/'epoch_metrics.json').read_text())
        for epoch in [1,2,3]:
            if epoch!=1:set_peft_model_state_dict(model,load_file(args.source_run/f'adapter_epoch{epoch}'/'adapter_model.safetensors'))
            assert adapter_digest(model)==metrics[epoch-1]['adapter_sha256']
            state['status']=f'epoch{epoch}';save(args.output/'run.json',state)
            save(args.output/f'field_loss_epoch{epoch}.json',field_losses(model,rows['validation'],batches,categories))
            if epoch<3:generate(model,processor,rows['validation'],args.output/f'validation_epoch{epoch}',tokenizer_data)
            else:
                generate(model,processor,train,args.output/'train_probe_epoch3',tokenizer_data)
                generate(model,processor,controls,args.output/'same_reference_epoch3',tokenizer_data)
        state['status']='complete';state['finished_at']=now();save(args.output/'run.json',state)
        print('DIAGNOSIS_COMPLETE '+str(args.output),flush=True)
    except Exception as error:
        state['status']='failed';state['error']=str(error);save(args.output/'run.json',state)
        (args.output/'failure.txt').write_text(traceback.format_exc());raise

if __name__=='__main__':main()
