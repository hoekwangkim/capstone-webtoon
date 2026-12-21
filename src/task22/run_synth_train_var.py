"""run_synth_train.py를 복사해 변수 하나씩만 바꾸는 실험용 학습기입니다(2026-11-30, 실행 편차·실제 좌우 데이터 양 실험).
- --real-only: 합성 쌍(synth_)을 모두 빼고 실제 70쌍만 학습합니다(stage 7-2).
- --drop-ids: 목록의 train 쌍을 빼고 학습합니다(실제 좌우·손·팔만 허용). update 수는 남은 수로 다시 계산합니다.
- --order-seed: LoRA 초기화 뒤 torch·데이터 순서 seed를 이 값으로 바꿉니다. 초기 adapter는 control과 같게 유지됩니다.
- 둘 다 없으면 run_synth_train.py와 같은 계산입니다. CONFIG는 그대로 두고 바꾼 값은 run.json의 variation에 적습니다."""
import argparse, json, math, random, time
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
from sheet_sft_core import load_sheet_bundle, encode_sheet_training
from run_lora_longtrain import CONFIG as PRIOR_CONFIG, generate
from decision_weighted_loss import token_weights, weighted_causal_loss
from lora_experiment_core import accumulation_windows
from run_lora_weighted import save, append, now, to_cuda, adapter_digest, base_sample_digest

CONFIG = {**PRIOR_CONFIG, 'generation_epochs':[20]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--arm',choices=['control','sheet'],required=True)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--drop-ids',type=Path)
    parser.add_argument('--real-only',action='store_true',help='stage 7-2: 합성(synth_) 352쌍을 빼고 실제 70쌍만 학습')
    parser.add_argument('--order-seed',type=int)
    parser.add_argument('--allow-gpu',default=None,help='control과 GPU 이름이 달라도 이 이름이면 학습(기록에 남김)')
    args=parser.parse_args()
    n_full=sum(1 for x in (args.dataset/'base/train.jsonl').read_text().splitlines() if x.strip())
    rows=load_sheet_bundle(args.dataset,args.arm,(n_full,16))
    assert len(rows['train'])==n_full==422 and len(rows['validation'])==16
    variation={'drop_ids':None,'order_seed':args.order_seed}
    if args.drop_ids:
        drop=set(json.loads(args.drop_ids.read_text())['drop_ids'])
        hit=[r for r in rows['train'] if r['id'] in drop]
        assert len(hit)==len(drop)==14
        for r in hit:
            t=r['metadata']['assistant_target']
            assert not r['id'].startswith('synth') and t['종류']=='좌우' and t['부위']=='손·팔', r['id']
        rows['train']=[r for r in rows['train'] if r['id'] not in drop]
        variation['drop_ids']=sorted(drop)
    variation['real_only']=bool(args.real_only)
    if args.real_only:
        assert not args.drop_ids
        rows['train']=[r for r in rows['train'] if not r['id'].startswith('synth')]
        assert len(rows['train'])==70,len(rows['train'])
    n_train=len(rows['train'])
    total=20*math.ceil(n_train/4)
    assert torch.cuda.is_available() and any(g in torch.cuda.get_device_name() for g in ['A100','H100','RTX PRO 6000'])
    args.run.mkdir(parents=True,exist_ok=False)
    state=dict(arm=args.arm, variation=variation, status='loading', gpu=torch.cuda.get_device_name(), started_at=now(), config=CONFIG, train_examples=n_train, planned_updates=total)
    save(args.run/'run.json',state)
    try:
        torch.manual_seed(CONFIG['seed'])
        torch.cuda.manual_seed_all(CONFIG['seed'])
        random.seed(CONFIG['seed'])
        model=AutoModelForImageTextToText.from_pretrained(CONFIG['model'],revision=CONFIG['model_revision'],dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        processor=AutoProcessor.from_pretrained(CONFIG['model'],revision=CONFIG['model_revision'])
        decoder=build_token_enforcer_tokenizer_data(processor.tokenizer)
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=CONFIG['lora_dropout'],target_modules=CONFIG['target_modules'],bias='none',task_type='CAUSAL_LM'))
        params=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
        assert params and all('lora_' in n and '.language_model.layers.' in n for n,p in params)
        state.update(initial_adapter=adapter_digest(model),base_sample=base_sample_digest(model))
        order_seed=CONFIG['seed'] if args.order_seed is None else args.order_seed
        if args.order_seed is not None:
            torch.manual_seed(args.order_seed);torch.cuda.manual_seed_all(args.order_seed);random.seed(args.order_seed)
        if args.control:
            control=json.loads((args.control/'run.json').read_text())
            assert control['status']=='complete'
            for key in ['initial_adapter','base_sample','gpu','config']:
                if key=='gpu' and args.allow_gpu and state['gpu']==args.allow_gpu and state['gpu']!=control['gpu']:
                    state['gpu_differs_from_control']=control['gpu'];continue  # 담당자 승인 2026-11-30: A100 80GB 허용
                assert state[key]==control[key],key
        batches={'train':[encode_sheet_training(processor,row) for row in rows['train']]}
        weights=[token_weights(processor,row,batch)[0] for row,batch in zip(rows['train'],batches['train'],strict=True)]
        optimizer=torch.optim.AdamW([p for n,p in params],lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
        scheduler=get_cosine_schedule_with_warmup(optimizer,CONFIG['warmup_updates'],total)
        optimizer.zero_grad(set_to_none=True)
        history=[];evaluations=[];exposure=Counter();update=0
        state['status']='training';state['training_started_at']=now();save(args.run/'run.json',state)
        for epoch in range(1,21):
            order=list(range(n_train));random.Random(order_seed+epoch).shuffle(order)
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
                if update%6==0:print(f'SYNTHTRAIN epoch={epoch}/20 update={update}/{total} loss={sum(window_loss)/len(window):.5f}',flush=True)
            state.update(epoch=epoch,optimizer_updates=update)
            save(args.run/'run.json',state)
        assert update==total and len(exposure)==n_train and set(exposure.values())=={20}
        assert state['base_sample']==base_sample_digest(model)
        state.update(status='validation', exposures=dict(exposure),final_adapter=adapter_digest(model))
        assert state['final_adapter']!=state['initial_adapter']
        save(args.run/'run.json',state)
        model.gradient_checkpointing_disable()
        model.save_pretrained(args.run/'adapter_epoch20',safe_serialization=True)
        generate(model,processor,rows['validation'],args.run/'validation',decoder)
        state.update(status='complete',finished_at=now())
        save(args.run/'run.json',state)
    except Exception as error:
        state.update(status='failed',reason=str(error))
        save(args.run/'run.json',state)
        raise

if __name__=='__main__':
    main()
