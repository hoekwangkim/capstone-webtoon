"""동결된 epoch20 adapter에서 원래 입력과 고정 target crop을 비교합니다."""
import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import time
import traceback
from PIL import Image
from input_crop import POLICY, crop_window
from lora_experiment_core import load_bundle, read_jsonl, score_predictions, sha
from longtrain_metrics import comparison_metrics
from run_lora_weighted import save, append, now, adapter_digest, base_sample_digest
from output_protocol import MODEL_REVISION, LMFE_REVISION, MAX_NEW_TOKENS, prefix_function, validate_output


def variant(rows, manifest, inputs, condition):
    byid={r['id']:r for r in manifest['records']}
    assert list(byid)==[r['id'] for r in rows]
    result=[]
    for original in rows:
        r={**original,'metadata':deepcopy(original['metadata']),'pil_images':[],'image_geometry':[]}
        for i,side in enumerate(byid[r['id']]['sides']):
            assert side['crop']['window_in_original_view']==crop_window(side['original_view_size'],side['box_in_original_view'])
            data=side[condition]
            with Image.open(inputs/data['path']) as image:r['pil_images'].append(image.convert('RGB'))
            r['image_geometry'].append(data)
            if condition=='original':assert data['pixel_sha256']==original['metadata']['rendered_pixel_sha256'][i]
        r['metadata']['rendered_pixel_sha256']=[x['pixel_sha256'] for x in r['image_geometry']]
        result.append(r)
    return result


def generate(model, processor, rows, out, tokenizer_data):
    import torch
    out.mkdir();model.eval();model.config.use_cache=True
    eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
    answers=[];patch=int(processor.image_processor.patch_size)
    for index,row in enumerate(rows):
        started=time.monotonic()
        text=processor.apply_chat_template(row['messages'][:1],tokenize=False,add_generation_prompt=True,add_vision_id=True)
        enc=processor(text=[text],images=row['pil_images'],return_tensors='pt').to('cuda')
        grids=enc['image_grid_thw'].cpu().tolist()
        assert len(grids)==2 and 'labels' not in enc
        images=[]
        for grid,geom in zip(grids,row['image_geometry'],strict=True):
            _,gh,gw=grid;pw,ph=gw*patch,gh*patch;rw,rh=geom['rendered_size'];b=geom['box_in_rendered']
            images.append({'image_grid_thw':grid,'processor_size':[pw,ph],
                           'rendered_size':[rw,rh],'target_box_in_processor':[b[0]*pw/rw,b[1]*ph/rh,b[2]*pw/rw,b[3]*ph/rh],
                           'target_size_in_processor':[(b[2]-b[0])*pw/rw,(b[3]-b[1])*ph/rh],
                           'box_area_fraction':geom['box_area_fraction'],'pixel_sha256':geom['pixel_sha256']})
        audit={'key':row['id'],'images':images,'image_tokens':int((enc['input_ids']==processor.image_token_id).sum()),
               'sequence_tokens':int(enc['input_ids'].shape[1]),'prompt_text_sha256':hashlib.sha256(text.encode()).hexdigest(),
               'input_ids_sha256':hashlib.sha256(enc['input_ids'].cpu().numpy().tobytes()).hexdigest(),
               'pixel_values_sha256':hashlib.sha256(enc['pixel_values'].float().cpu().numpy().tobytes()).hexdigest()}
        append(out/'input_audit.jsonl',audit)
        with torch.inference_mode():
            output=model.generate(**enc,do_sample=False,max_new_tokens=MAX_NEW_TOKENS,prefix_allowed_tokens_fn=prefix_function(tokenizer_data))
        ids=output[0,enc['input_ids'].shape[1]:].tolist()
        answer=processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
        rec={'key':row['id'],'answer':answer,'output_validation':validate_output(answer,ids,eos),
             'tokens':int(enc['input_ids'].shape[1]),'out_tokens':len(ids),'finish_token_id':ids[-1] if ids else None,
             'image_sha256':row['metadata']['rendered_pixel_sha256'],'sec':round(time.monotonic()-started,3),'at':now()}
        append(out/'answers.jsonl',rec);answers.append(rec)
        print(f'{out.name}: {index+1}/{len(rows)} {rec["output_validation"]["status"]} {rec["sec"]}s',flush=True)
        del enc,output
    score=score_predictions(rows,answers);metrics=comparison_metrics(rows,score)
    save(out/'score.json',score);save(out/'metrics.json',metrics)
    print('GENERATION_SCORE '+json.dumps({'stage':out.name,**metrics},ensure_ascii=False),flush=True)
    return score,metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','inputs','run','prior-run','contract']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.run.exists():raise FileExistsError('기존 실행을 덮어쓰지 않습니다')
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
    from safetensors.torch import load_file
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    contract=json.loads(a.contract.read_text());prior=json.loads((a.prior_run/'run.json').read_text());cfg=prior['config']
    assert prior['status']=='complete' and prior['selected_checkpoint']['epoch']==20
    assert cfg['model_revision']==MODEL_REVISION and cfg['max_new_tokens']==MAX_NEW_TOKENS
    assert sha(a.prior_run/'run.json')==contract['prior_run_sha256']
    for name,digest in contract['source_sha256'].items():assert sha(Path(__file__).parent/name)==digest,name
    assert sha(a.dataset/'checksums.json')==contract['dataset_checksums_sha256']==prior['dataset_checksums_sha256']
    assert sha(a.inputs/'checksums.json')==contract['input_checksums_sha256']
    for name,digest in json.loads((a.inputs/'checksums.json').read_text()).items():
        path=(a.inputs/name).resolve();assert path.is_relative_to(a.inputs.resolve()) and sha(path)==digest,name
    manifest=json.loads((a.inputs/'manifest.json').read_text());assert manifest['policy']==POLICY==contract['crop_policy']
    rows=load_bundle(a.dataset)['validation']
    assert sha(a.dataset/'judge_v4.txt')==contract['source_sha256']['judge_v4.txt']
    assert sha(a.dataset/'answer_schema.json')==contract['source_sha256']['answer_schema.json']
    checkpoint=a.prior_run/prior['selected_checkpoint']['adapter']
    assert sha(checkpoint/'adapter_model.safetensors')==contract['adapter_file_sha256']
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0)==prior['gpu']
    environment={k:importlib.metadata.version(k) for k in prior['environment']}
    assert environment==prior['environment']
    assert LMFE_REVISION in importlib.metadata.distribution('lm-format-enforcer').read_text('direct_url.json')
    a.run.mkdir(parents=True);code=a.run/'code';code.mkdir()
    for name in contract['source_sha256']:shutil.copy2(Path(__file__).parent/name,code/name)
    shutil.copy2(a.contract,a.run/'contract.json')
    state={'created_at':now(),'status':'initializing','gpu':torch.cuda.get_device_name(0),'environment':environment,
           'fixed_model_config':cfg,'crop_policy':POLICY,'adapter_path':str(checkpoint),'contract_sha256':sha(a.contract),
           'validation_pairs':16,'optimizer_updates':0,'test_generation_count':0,'train_generation_count':0,
           'checkpoint_selection_uses_this_evaluation':False,'new_generation_count':0}
    save(a.run/'run.json',state)
    try:
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);random.seed(cfg['seed'])
        model=AutoModelForImageTextToText.from_pretrained(cfg['model'],revision=MODEL_REVISION,dtype=torch.bfloat16,device_map={'':0},attn_implementation=cfg['attn_implementation'])
        processor=AutoProcessor.from_pretrained(cfg['model'],revision=MODEL_REVISION)
        tokenizer_data=build_token_enforcer_tokenizer_data(processor.tokenizer)
        model=get_peft_model(model,LoraConfig(r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],target_modules=cfg['target_modules'],bias='none',task_type='CAUSAL_LM'))
        set_peft_model_state_dict(model,load_file(checkpoint/'adapter_model.safetensors'))
        model.requires_grad_(False);model.eval()
        state['trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert state['trainable_parameters']==0
        state['adapter_initial_sha256']=adapter_digest(model);state['base_initial_sample_sha256']=base_sample_digest(model)
        assert state['adapter_initial_sha256']==prior['adapter_final_sha256']==contract['adapter_tensor_sha256']
        assert state['base_initial_sample_sha256']==prior['base_sample_final_sha256']
        processor.save_pretrained(a.run/'processor')
        save(a.run/'processor_config.json',processor.image_processor.to_dict())
        state['status']='original_validation';save(a.run/'run.json',state)
        original,metrics=generate(model,processor,variant(rows,manifest,a.inputs,'original'),a.run/'original_validation',tokenizer_data)
        state['new_generation_count']=16
        old={r['key']:r['answer'] for r in read_jsonl(a.prior_run/'epoch20_validation/answers.jsonl')}
        new={r['key']:r['answer'] for r in read_jsonl(a.run/'original_validation/answers.jsonl')}
        state['original_exact_reproduction']=old==new
        state['original_score_reproduction']=original==json.loads((a.prior_run/'epoch20_validation/score.json').read_text())
        save(a.run/'run.json',state)
        assert state['original_exact_reproduction'] and state['original_score_reproduction'], '원래 입력 재현 실패; crop 실행 전 중단합니다'
        state['status']='crop_validation';save(a.run/'run.json',state)
        cropped,crop_metrics=generate(model,processor,variant(rows,manifest,a.inputs,'crop'),a.run/'crop_validation',tokenizer_data)
        state['new_generation_count']=32
        state['adapter_final_sha256']=adapter_digest(model);state['base_final_sample_sha256']=base_sample_digest(model)
        assert state['adapter_initial_sha256']==state['adapter_final_sha256']
        assert state['base_initial_sample_sha256']==state['base_final_sample_sha256']
        assert all(not p.requires_grad for p in model.parameters())
        state.update(status='complete',finished_at=now(),metrics={'original':metrics,'crop':crop_metrics})
        save(a.run/'run.json',state)
        print('입력 crop 비교 완료 '+json.dumps(state['metrics'],ensure_ascii=False),flush=True)
    except Exception as exc:
        state.update(status='failed',failure_type=type(exc).__name__,failure_message=str(exc),failed_at=now())
        save(a.run/'run.json',state);(a.run/'traceback.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
