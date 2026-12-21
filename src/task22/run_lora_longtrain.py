"""고정 train70의 학습량을20epoch로 늘려 train/validation 궤적을 비교합니다."""
import argparse
from collections import Counter
import importlib.metadata
import json
import math
from pathlib import Path
import random
import shutil
import time
import traceback

from lora_experiment_core import load_bundle, encode_training, score_predictions, accumulation_windows, read_jsonl, sha
from decision_weighted_loss import token_weights, weighted_causal_loss, DECISION_WEIGHT
from longtrain_metrics import comparison_metrics
from run_lora_weighted import CONFIG as PRIOR_CONFIG, save, append, now, to_cuda, adapter_digest, base_sample_digest, token_nll
from output_protocol import MODEL_REVISION, LMFE_REVISION, MAX_NEW_TOKENS, prefix_function, validate_output

CONFIG = {**PRIOR_CONFIG, 'epochs':20, 'checkpoint_selection':'fixed_final_epoch20',
          'generation_epochs':[3,10,20], 'class_balance':False,
          'schedule':'cosine_with_3_warmup_updates_over_360_updates',
          'early_stopping':False, 'test_generation_count':0}


def generate(model, processor, rows, out, tokenizer_data):
    """정답 없는 생성입니다. 형식 실패도 남기고 전체 입력의 오답으로 셉니다."""
    import torch
    out.mkdir();model.eval();model.config.use_cache=True
    eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
    answers=[]
    for index,row in enumerate(rows):
        started=time.monotonic()
        text=processor.apply_chat_template(row['messages'][:1],tokenize=False,add_generation_prompt=True,add_vision_id=True)
        enc=processor(text=[text],images=row['pil_images'],return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output=model.generate(**enc,do_sample=False,max_new_tokens=MAX_NEW_TOKENS,prefix_allowed_tokens_fn=prefix_function(tokenizer_data))
        ids=output[0,enc['input_ids'].shape[1]:].tolist()
        answer=processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
        rec={'key':row['id'],'answer':answer,'output_validation':validate_output(answer,ids,eos),
             'tokens':int(enc['input_ids'].shape[1]),'out_tokens':len(ids),'finish_token_id':ids[-1] if ids else None,
             'image_sha256':row['metadata']['rendered_pixel_sha256'],'sec':round(time.monotonic()-started,3),'at':now()}
        append(out/'answers.jsonl',rec);answers.append(rec)
        print(f"{out.name}: {index+1}/{len(rows)} {rec['output_validation']['status']}",flush=True)
        del enc,output
    score=score_predictions(rows,answers);metrics=comparison_metrics(rows,score)
    save(out/'score.json',score);save(out/'metrics.json',metrics)
    print('GENERATION_SCORE '+json.dumps({'stage':out.name,**metrics},ensure_ascii=False),flush=True)
    return score,metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--prior-run',type=Path,required=True)
    args=parser.parse_args()
    if args.run.exists():raise FileExistsError('기존 실행을 덮어쓰지 않습니다')
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor,get_cosine_schedule_with_warmup
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    prior=json.loads((args.prior_run/'run.json').read_text())
    assert prior['status']=='complete' and prior['config']==PRIOR_CONFIG
    rows=load_bundle(args.dataset)
    for key,name in [('dataset_checksums_sha256','checksums.json'),('dataset_train_sha256','train.jsonl'),('dataset_validation_sha256','validation.jsonl')]:
        assert sha(args.dataset/name)==prior[key]
    for name in ['judge_v4.txt','answer_schema.json']:assert sha(args.dataset/name)==sha(Path(__file__).parent/name)
    direct_url=importlib.metadata.distribution('lm-format-enforcer').read_text('direct_url.json')
    assert direct_url and LMFE_REVISION in direct_url
    args.run.mkdir(parents=True);code=args.run/'code';code.mkdir()
    names=['run_lora_longtrain.py','longtrain_metrics.py','test_longtrain_metrics.py','run_lora_weighted.py',
           'decision_weighted_loss.py','test_decision_weighted_loss.py','lora_experiment_core.py','output_protocol.py','evaluate.py','judge_v4.txt','answer_schema.json']
    for name in names:shutil.copy2(Path(__file__).parent/name,code/name)
    state={'created_at':now(),'status':'initializing','config':CONFIG,'gpu':torch.cuda.get_device_name(0),
           'environment':{k:importlib.metadata.version(k) for k in ['torch','transformers','peft','accelerate','pillow','lm-format-enforcer','jsonschema']},
           'dataset_checksums_sha256':sha(args.dataset/'checksums.json'),'dataset_train_sha256':sha(args.dataset/'train.jsonl'),
           'dataset_validation_sha256':sha(args.dataset/'validation.jsonl'),'code_sha256':{p.name:sha(p) for p in code.iterdir()},
           'train_count':70,'validation_count':16,'prior_run':str(args.prior_run),'test_generation_count':0,
           'checkpoint_selection_uses_validation':False,
           'controlled_change':'3→20epoch 학습 예산 및 연결된 cosine schedule 길이; 보고 checkpoint는 사전 지정한 epoch20'}
    assert state['environment']==prior['environment'] and state['gpu']==prior['gpu']
    save(args.run/'run.json',state)
    try:
        torch.manual_seed(CONFIG['seed']);torch.cuda.manual_seed_all(CONFIG['seed']);random.seed(CONFIG['seed'])
        model=AutoModelForImageTextToText.from_pretrained(CONFIG['model'],revision=MODEL_REVISION,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        processor=AutoProcessor.from_pretrained(CONFIG['model'],revision=MODEL_REVISION)
        tokenizer_data=build_token_enforcer_tokenizer_data(processor.tokenizer)
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=CONFIG['lora_dropout'],target_modules=CONFIG['target_modules'],bias='none',task_type='CAUSAL_LM'))
        params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        assert params and all('lora_' in n and '.language_model.layers.' in n for n,p in params)
        state['trainable_parameters']=sum(p.numel() for n,p in params);state['trainable_parameter_names']=[n for n,p in params]
        state['adapter_initial_sha256']=adapter_digest(model)
        assert state['adapter_initial_sha256']==prior['adapter_initial_sha256']
        state['base_sample_initial_sha256']=base_sample_digest(model)
        initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
        initial_rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all())
        previous=prior['selected_checkpoint']
        set_peft_model_state_dict(model,load_file(args.prior_run/previous['adapter']/'adapter_model.safetensors'))
        assert adapter_digest(model)==previous['adapter_sha256']
        state['prior_adapter_sha256']=previous['adapter_sha256'];state['status']='reference_validation';save(args.run/'run.json',state)
        oldscore,_=generate(model,processor,rows['validation'],args.run/'reference_validation',tokenizer_data)
        old={x['key']:x['answer'] for x in read_jsonl(args.prior_run/'lora_validation/answers.jsonl')}
        new={x['key']:x['answer'] for x in read_jsonl(args.run/'reference_validation/answers.jsonl')}
        state['reference_exact_reproduction']=old==new
        assert state['reference_exact_reproduction'] and oldscore==json.loads((args.prior_run/'lora_validation/score.json').read_text())
        state['status']='reference_train';save(args.run/'run.json',state)
        generate(model,processor,rows['train'],args.run/'reference_train',tokenizer_data)
        set_peft_model_state_dict(model,initial);del initial
        assert adapter_digest(model)==state['adapter_initial_sha256']
        torch.set_rng_state(initial_rng[0]);torch.cuda.set_rng_state_all(initial_rng[1])
        state['fresh_adapter_restored']=True
        batches={split:[encode_training(processor,row) for row in records] for split,records in rows.items()}
        masks={split:[{'id':row['id'],'sequence_tokens':int(b['input_ids'].shape[1]),'supervised_tokens':int((b['labels']!=-100).sum())}
                      for row,b in zip(rows[split],bs,strict=True)] for split,bs in batches.items()}
        save(args.run/'loss_mask_audit.json',masks)
        weights=[];audit=[]
        for row,b in zip(rows['train'],batches['train'],strict=True):
            w,cats=token_weights(processor,row,b);weights.append(w)
            audit.append({'id':row['id'],'categories':cats,'supervised_weights':w[b['labels']!=-100].tolist(),
                          'boosted_tokens':int((w==DECISION_WEIGHT).sum()),'total_weight':float(w.sum())})
        save(args.run/'decision_weight_audit.json',audit)
        assert audit==json.loads((args.prior_run/'decision_weight_audit.json').read_text())
        assert masks==json.loads((args.prior_run/'loss_mask_audit.json').read_text())
        processor.save_pretrained(args.run/'processor')
        state['validation_nll_before_training']=token_nll(model,batches['validation'])
        assert abs(state['validation_nll_before_training']-prior['validation_nll_before_training'])<1e-6
        optimizer=torch.optim.AdamW([p for n,p in params],lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
        scheduler=get_cosine_schedule_with_warmup(optimizer,CONFIG['warmup_updates'],360)
        optimizer.zero_grad(set_to_none=True)
        history=[];evaluations=[];exposure=Counter();update=0
        state['status']='training';state['training_started_at']=now();save(args.run/'run.json',state)
        for epoch in range(1,21):
            order=list(range(70));random.Random(CONFIG['seed']+epoch).shuffle(order)
            model.train();model.base_model.model.model.visual.eval();model.config.use_cache=False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            objective=0.;examples=0;raw_nll=0.;tokens=0
            for window in accumulation_windows(order,4):
                started=time.monotonic();window_loss=[]
                for index in window:
                    b=batches['train'][index];n=int((b['labels'][:,1:]!=-100).sum())
                    with torch.autocast('cuda',dtype=torch.bfloat16):result=model(**to_cuda(b),use_cache=False)
                    loss=weighted_causal_loss(result.logits,b['labels'].to('cuda'),weights[index].to('cuda'))
                    if update==0 and examples==0:
                        unweighted=weighted_causal_loss(result.logits,b['labels'].to('cuda'),(b['labels']!=-100).float().to('cuda'))
                        assert torch.allclose(unweighted,result.loss,atol=1e-5,rtol=1e-5)
                        state['unit_weight_loss_verified_gpu']=True;del unweighted
                    value=float(loss.detach());assert math.isfinite(value)
                    (loss/len(window)).backward()
                    window_loss.append(value);objective+=value;examples+=1;raw_nll+=float(result.loss.detach())*n;tokens+=n
                    exposure[rows['train'][index]['id']]+=1;del result,loss
                norm=float(torch.nn.utils.clip_grad_norm_([p for n,p in params],1.,error_if_nonfinite=True))
                if update==0:assert norm>0
                lr=optimizer.param_groups[0]['lr'];optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);update+=1
                append(args.run/'training_steps.jsonl',{'epoch':epoch,'update':update,'lr':lr,'grad_norm':norm,
                    'weighted_objective':sum(window_loss)/len(window),'micro_batches':len(window),'ids':[rows['train'][i]['id'] for i in window],
                    'sec':round(time.monotonic()-started,3),'at':now()})
                if update%6==0:print(f'LONGTRAIN epoch={epoch}/20 update={update}/360 loss={sum(window_loss)/len(window):.5f}',flush=True)
            rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all())
            model.gradient_checkpointing_disable();model.eval()
            point={'epoch':epoch,'updates':update,'validation_token_nll':token_nll(model,batches['validation']),
                   'running_train_token_nll':raw_nll/tokens,'train_weighted_objective':objective/examples}
            if epoch in CONFIG['generation_epochs']:
                adapter=f'adapter_epoch{epoch}';model.save_pretrained(args.run/adapter,safe_serialization=True)
                point.update({'adapter':adapter,'adapter_sha256':adapter_digest(model),'train_eval_token_nll':token_nll(model,batches['train'])})
                save(args.run/'epoch_metrics.json',history+[point])
                generated={}
                for split in ['train','validation']:
                    stage=f'epoch{epoch:02d}_{split}';state.update({'status':stage,'epoch':epoch,'optimizer_updates':update});save(args.run/'run.json',state)
                    _,metrics=generate(model,processor,rows[split],args.run/stage,tokenizer_data);generated[split]=metrics
                evaluations.append({'epoch':epoch,'update':update,'metrics':generated,'adapter':adapter,'adapter_sha256':point['adapter_sha256']})
                save(args.run/'generation_metrics.json',evaluations)
            torch.set_rng_state(rng[0]);torch.cuda.set_rng_state_all(rng[1])
            history.append(point);save(args.run/'epoch_metrics.json',history)
            print('EPOCH_COMPLETE '+json.dumps(point,ensure_ascii=False),flush=True)
            state.update({'status':'training','epoch':epoch,'optimizer_updates':update});save(args.run/'run.json',state)
        state.update({'optimizer_updates':update,'total_microbatches':sum(exposure.values()),'exposures_per_example':dict(exposure),
                      'selected_checkpoint':history[-1],'adapter_final_sha256':adapter_digest(model),'base_sample_final_sha256':base_sample_digest(model)})
        assert update==360 and sum(exposure.values())==1400 and set(exposure.values())=={20}
        assert state['adapter_initial_sha256']!=state['adapter_final_sha256']==history[-1]['adapter_sha256']
        assert state['base_sample_initial_sha256']==state['base_sample_final_sha256']
        state.update({'status':'complete','finished_at':now()});save(args.run/'run.json',state)
        print('LONGTRAIN_COMPLETE '+str(args.run),flush=True)
    except Exception as error:
        state.update({'status':'failed','failed_at':now(),'failure_type':type(error).__name__,'failure_message':str(error)})
        save(args.run/'run.json',state);(args.run/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
