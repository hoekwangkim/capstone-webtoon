"""B(인물 기준 쪽 칸) 학습: run_synth_train.py와 같은 설정(20 epoch, accumulation 4, lr 1e-4, 같은 seed·초기화)으로
B bundle(sft_sheet_synth_v2_b)을 학습합니다. base와 다른 점은 정답 JSON의 쪽 두 칸, 질문 출력 형식 줄, schema,
판단 항목 가중(×5)에 쪽 두 칸을 넣은 것뿐입니다. 결정: docs/adr/2026-11-30-b-side-fields-format.md"""
import argparse, json, math, random, time
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
from sheet_sft_core import load_sheet_bundle, encode_sheet_training
from run_lora_longtrain import CONFIG as PRIOR_CONFIG, generate
from decision_weighted_loss import weighted_causal_loss
from b_side_core import token_weights_b as token_weights, DECISION_FIELDS_B, SIDE_FIELDS
import hashlib
from lora_experiment_core import accumulation_windows
from run_lora_weighted import save, append, now, to_cuda, adapter_digest, base_sample_digest

CONFIG = {**PRIOR_CONFIG, 'generation_epochs':[20], 'decision_fields':sorted(DECISION_FIELDS_B), 'b_side_fields':list(SIDE_FIELDS)}
# base(train422 A100) run과 같은 초기화·base weight여야 비교가 됩니다.
BASE_INITIAL_ADAPTER='7cec0bd9a0f47afe5024623b904f048d83df27095aebae13b455aa42332b4e0a'
BASE_SAMPLE='904b3665710789ff890b8099eecaafb686651716687d09e60ecedd4486c77dfe'
_sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--arm',choices=['control','sheet'],required=True)
    parser.add_argument('--control',type=Path)
    args=parser.parse_args()
    n_train=sum(1 for x in (args.dataset/'base/train.jsonl').read_text().splitlines() if x.strip())
    rows=load_sheet_bundle(args.dataset,args.arm,(n_train,16))
    assert len(rows['train'])==n_train==422 and len(rows['validation'])==16
    # 생성 제약(lmfe)·형식 검사가 쓰는 schema가 bundle의 B schema와 같아야 합니다.
    assert _sha(Path(__file__).with_name('answer_schema.json'))==_sha(args.dataset/'base/answer_schema.json')
    assert all(list(json.loads(r['messages'][1]['content'][0]['text']))[1:3]==list(SIDE_FIELDS) for r in rows['train'])
    total=20*math.ceil(n_train/4)
    assert torch.cuda.is_available() and any(g in torch.cuda.get_device_name() for g in ['A100','H100','RTX PRO 6000'])
    args.run.mkdir(parents=True,exist_ok=False)
    state=dict(arm=args.arm, status='loading', gpu=torch.cuda.get_device_name(), started_at=now(), config=CONFIG, train_examples=n_train, planned_updates=total)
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
        assert state['initial_adapter']==BASE_INITIAL_ADAPTER and state['base_sample']==BASE_SAMPLE
        if args.control:
            control=json.loads((args.control/'run.json').read_text())
            assert control['status']=='complete'
            for key in ['initial_adapter','base_sample','gpu','config']:
                assert state[key]==control[key],key
        batches={'train':[encode_sheet_training(processor,row) for row in rows['train']]}
        weights=[token_weights(processor,row,batch)[0] for row,batch in zip(rows['train'],batches['train'],strict=True)]
        optimizer=torch.optim.AdamW([p for n,p in params],lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
        scheduler=get_cosine_schedule_with_warmup(optimizer,CONFIG['warmup_updates'],total)
        optimizer.zero_grad(set_to_none=True)
        history=[];evaluations=[];exposure=Counter();update=0
        state['status']='training';state['training_started_at']=now();save(args.run/'run.json',state)
        for epoch in range(1,21):
            order=list(range(n_train));random.Random(CONFIG['seed']+epoch).shuffle(order)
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
                if update%6==0:print(f'BTRAIN epoch={epoch}/20 update={update}/{total} loss={sum(window_loss)/len(window):.5f}',flush=True)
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
