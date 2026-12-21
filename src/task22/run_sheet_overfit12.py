"""시트 포함 Train12건의 구조 정답12/12 도달 여부를 검사하는 한정된 암기 진단입니다."""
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

from lora_experiment_core import score_predictions, accumulation_windows, sha
from sheet_sft_core import load_sheet_bundle, encode_sheet_training as encode_training
from sheet_overfit_subset import select_sheet_overfit
from decision_weighted_loss import token_weights, weighted_causal_loss, DECISION_WEIGHT, DECISION_FIELDS
from class_balanced_loss import class_balance_weights
from overfit_subset import select_subset, manifest_rows, reached_goal
from run_lora_weighted import save, append, now, to_cuda, adapter_digest, base_sample_digest, token_nll
from output_protocol import MODEL_REVISION, LMFE_REVISION, MAX_NEW_TOKENS, prefix_function, validate_output

CONFIG={'model':'Qwen/Qwen3-VL-8B-Instruct','model_revision':MODEL_REVISION,'seed':20261127,
        'dtype':'bfloat16','attn_implementation':'sdpa','quantization':None,
        'lora_rank':8,'lora_alpha':16,'lora_dropout':0.,'weight_decay':0.,
        'target_modules':r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)',
        'batch_size':1,'gradient_accumulation':4,'learning_rate':1e-4,'warmup_updates':3,
        'schedule':'update1=lr/3, update2=2*lr/3, update3 onward=lr',
        'max_updates':180,'evaluation_interval':30,'max_grad_norm':1.,
        'decision_weight':DECISION_WEIGHT,'decision_fields':sorted(DECISION_FIELDS),
        'class_balance':'subset N/(3*n_class), all weights=1',
        'loss':'decision_weighted_assistant_tokens_normalized_per_example',
        'generation':'greedy_schema_constrained','max_new_tokens':MAX_NEW_TOKENS,
        'selection':'first_12_of_12_else_most_structured_hits_then_min_train_nll_then_earliest',
        'scope':'sheet_train_subset_memorization_only','validation_generation_count':0}


def generate_train(model,processor,rows,out,tokenizer_data):
    """정답 없는 generation이며 잘못된 예측은 기록하고 진단을 계속합니다."""
    import torch
    out.mkdir();model.eval();model.config.use_cache=True
    eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
    answers=[]
    for i,row in enumerate(rows):
        started=time.monotonic()
        text=processor.apply_chat_template(row['messages'][:1],tokenize=False,add_generation_prompt=True,add_vision_id=True)
        enc=processor(text=[text],images=row['pil_images'],return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output=model.generate(**enc,do_sample=False,max_new_tokens=MAX_NEW_TOKENS,prefix_allowed_tokens_fn=prefix_function(tokenizer_data))
        ids=output[0,enc['input_ids'].shape[1]:].tolist()
        answer=processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
        rec={'key':row['id'],'answer':answer,'output_validation':validate_output(answer,ids,eos),
             'tokens':enc['input_ids'].shape[1],'out_tokens':len(ids),'finish_token_id':ids[-1] if ids else None,
             'image_sha256':row['metadata']['rendered_pixel_sha256'],'sec':round(time.monotonic()-started,3),'at':now()}
        append(out/'answers.jsonl',rec);answers.append(rec)
        print(f"{out.name}: {i+1}/12 {rec['output_validation']['status']}",flush=True)
        del enc,output
    score=score_predictions(rows,answers);save(out/'score.json',score)
    (out/'report.md').write_text(f"# Train subset 진단\n\n구조 정답 {score['structured_target_hits']}/12, JSON/EOS {score['diagnostics']}. 학습에 사용한 입력의 암기 검사이며 validation/test 성능이 아닙니다.\n")
    return score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--prior-run',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    if args.run.exists():raise FileExistsError('기존 진단을 덮어쓰지 않습니다')
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import LoraConfig,get_peft_model
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    assert torch.cuda.is_available() and any(g in torch.cuda.get_device_name(0) for g in ['A100','H100'])
    prior=json.loads((args.prior_run/'run.json').read_text());assert prior['status']=='complete'
    manifest=json.loads(args.manifest.read_text())
    bundle=load_sheet_bundle(args.dataset,'sheet');rows=select_sheet_overfit(bundle['train'],manifest['ids'])
    assert manifest['rows']==manifest_rows(rows)
    assert manifest['dataset_checksums_sha256']==sha(args.dataset/'checksums.json')
    assert json.loads((args.dataset/'protocol.json').read_text())['base_sft_checksums_sha256']==prior['dataset_checksums_sha256']
    assert manifest['config']==CONFIG
    for name,h in manifest['source_sha256'].items():assert sha(Path(__file__).parent/name)==h
    counts,class_weights=class_balance_weights([r['metadata']['assistant_target']['종류'] for r in rows])
    assert counts=={'좌우':4,'생성소멸':4,'없음':4} and all(w==1 for w in class_weights.values())
    decoder=importlib.metadata.distribution('lm-format-enforcer').read_text('direct_url.json')
    assert decoder and LMFE_REVISION in decoder
    for name in ['judge_v4.txt','answer_schema.json']:
        assert sha(args.dataset/'base'/name)==sha(Path(__file__).parent/name)
    args.run.mkdir(parents=True);code=args.run/'code';code.mkdir()
    sources=list(manifest['source_sha256'])
    for name in sources:shutil.copy2(Path(__file__).parent/name,code/name)
    shutil.copy2(args.manifest,args.run/'subset_manifest.json')
    state={'created_at':now(),'status':'initializing','config':CONFIG,'gpu':torch.cuda.get_device_name(0),
           'environment':{k:importlib.metadata.version(k) for k in ['torch','transformers','peft','accelerate','pillow','lm-format-enforcer','jsonschema']},
           'dataset_checksums_sha256':sha(args.dataset/'checksums.json'),'manifest_sha256':sha(args.manifest),
           'code_sha256':{x.name:sha(x) for x in code.iterdir()},'train_count':12,'class_counts':counts,'class_weights':class_weights,
           'source_run':str(args.prior_run),'validation_used_for_selection':False,'validation_generation_count':0,
           'base_sample_initial_sha256':None}
    assert state['environment']==prior['environment']
    state['input_images_per_example']=3;state['fresh_base_initialization']=True;state['test_generation_count']=0;state['sheet_protocol_sha256']=sha(args.dataset/'protocol.json')
    save(args.run/'run.json',state)
    try:
        torch.manual_seed(CONFIG['seed']);torch.cuda.manual_seed_all(CONFIG['seed']);random.seed(CONFIG['seed'])
        model=AutoModelForImageTextToText.from_pretrained(CONFIG['model'],revision=MODEL_REVISION,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        processor=AutoProcessor.from_pretrained(CONFIG['model'],revision=MODEL_REVISION)
        tokenizer_data=build_token_enforcer_tokenizer_data(processor.tokenizer)
        state['status']='base_train_probe';save(args.run/'run.json',state)
        base=generate_train(model,processor,rows,args.run/'base_train_probe',tokenizer_data)
        state['base_score']={k:v for k,v in base.items() if k!='details'}
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,target_modules=CONFIG['target_modules'],bias='none',task_type='CAUSAL_LM'))
        params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        assert params and all('lora_' in n and '.language_model.layers.' in n for n,p in params)
        state['trainable_parameters']=sum(p.numel() for n,p in params);state['trainable_parameter_names']=[n for n,p in params]
        state['adapter_initial_sha256']=adapter_digest(model)
        state['same_initial_adapter_as_prior']=state['adapter_initial_sha256']==prior['adapter_initial_sha256']
        state['base_sample_initial_sha256']=base_sample_digest(model)
        batches=[encode_training(processor,r) for r in rows];weights=[];audits=[]
        for row,batch in zip(rows,batches,strict=True):
            w,cats=token_weights(processor,row,batch);weights.append(w)
            audits.append({'id':row['id'],'sequence_tokens':int(batch['input_ids'].shape[1]),'supervised_tokens':int((batch['labels']!=-100).sum()),
                           'categories':cats,'supervised_weights':w[batch['labels']!=-100].tolist(),'weight_sum':float(w.sum())})
        save(args.run/'loss_weight_audit.json',audits);processor.save_pretrained(args.run/'processor')
        state['train_token_nll_before']=token_nll(model,batches)
        optimizer=torch.optim.AdamW([p for n,p in params],lr=CONFIG['learning_rate'],weight_decay=0.)
        history=[];update=0;exposure=Counter();goal=False
        state['training_started_at']=now();state['status']='training';save(args.run/'run.json',state)
        for epoch in range(1,CONFIG['max_updates']//3+1):
            order=list(range(12));random.Random(CONFIG['seed']+epoch).shuffle(order)
            for window in accumulation_windows(order,4):
                update+=1;started=time.monotonic();optimizer.zero_grad(set_to_none=True)
                lr=CONFIG['learning_rate']*min(update/CONFIG['warmup_updates'],1.)
                for group in optimizer.param_groups:group['lr']=lr
                model.train();model.base_model.model.model.visual.eval();model.gradient_checkpointing_enable();model.config.use_cache=False
                values=[];raw=[]
                for i in window:
                    batch=batches[i]
                    with torch.autocast('cuda',dtype=torch.bfloat16):result=model(**to_cuda(batch),use_cache=False)
                    loss=weighted_causal_loss(result.logits,batch['labels'].to('cuda'),weights[i].to('cuda'))
                    if update==1 and not values:
                        unweighted=weighted_causal_loss(result.logits,batch['labels'].to('cuda'),(batch['labels']!=-100).float().to('cuda'))
                        assert torch.allclose(unweighted,result.loss,atol=1e-5,rtol=1e-5)
                        state['gpu_unit_weight_loss_matches']=True;del unweighted
                    value=float(loss.detach());assert math.isfinite(value)
                    values.append(value);raw.append(float(result.loss.detach()));exposure[rows[i]['id']]+=1
                    (loss/len(window)).backward();del result,loss
                norm=float(torch.nn.utils.clip_grad_norm_([p for n,p in params],1.,error_if_nonfinite=True))
                if update==1:assert norm>0
                optimizer.step()
                append(args.run/'training_steps.jsonl',{'epoch':epoch,'update':update,'lr':lr,'grad_norm':norm,
                    'weighted_objective':sum(values)/len(values),'unweighted_example_mean_nll':sum(raw)/len(raw),
                    'micro_batches':len(window),'ids':[rows[i]['id'] for i in window],
                    'sec':round(time.monotonic()-started,3),'at':now()})
                if update%3==0:print(f'OVERFIT_TRAIN update={update}/{CONFIG["max_updates"]} loss={sum(values)/len(values):.5f}',flush=True)
                if update%CONFIG['evaluation_interval']==0:
                    state['status']='evaluating_train';state['optimizer_updates']=update;save(args.run/'run.json',state)
                    model.gradient_checkpointing_disable();model.eval();model.config.use_cache=True
                    nll=token_nll(model,batches)
                    folder=f'train_update{update:03d}'
                    score=generate_train(model,processor,rows,args.run/folder,tokenizer_data)
                    adapter=f'adapter_update{update:03d}';model.save_pretrained(args.run/adapter,safe_serialization=True)
                    point={'update':update,'epoch':epoch,'folder':folder,'adapter':adapter,'adapter_sha256':adapter_digest(model),
                           'train_token_nll':nll,'structured_target_hits':score['structured_target_hits'],'valid_for_reporting':score['valid_for_reporting'],
                           'identity_hits':score['identity_hits'],'score':{k:v for k,v in score.items() if k!='details'}}
                    history.append(point);save(args.run/'checkpoints.json',history)
                    print('OVERFIT_CHECKPOINT '+json.dumps({k:point[k] for k in ['update','train_token_nll','structured_target_hits','valid_for_reporting']},ensure_ascii=False),flush=True)
                    goal=reached_goal(score)
                    if goal:break
                    state['status']='training';save(args.run/'run.json',state)
            if goal:break
        selected=history[-1] if goal else min(history,key=lambda p:(-p['structured_target_hits'],p['train_token_nll'],p['update']))
        state.update({'goal_reached':goal,'stop_reason':'structured_12_of_12' if goal else 'max_updates_reached',
                      'optimizer_updates':update,'total_microbatches':sum(exposure.values()),'exposures_per_example':dict(exposure),
                      'selected_checkpoint':selected,'adapter_final_sha256':adapter_digest(model),'base_sample_final_sha256':base_sample_digest(model)})
        assert state['base_sample_initial_sha256']==state['base_sample_final_sha256']
        assert state['adapter_initial_sha256']!=state['adapter_final_sha256']
        state['status']='complete';state['finished_at']=now();save(args.run/'run.json',state)
        print(f'OVERFIT_COMPLETE hits={selected["structured_target_hits"]}/12 updates={update} goal={goal}',flush=True)
    except Exception as error:
        state.update({'status':'failed','failed_at':now(),'failure_type':type(error).__name__,'failure_message':str(error)})
        save(args.run/'run.json',state);(args.run/'failure.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
