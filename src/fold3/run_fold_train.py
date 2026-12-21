"""3-fold 학습기. task22/run_synth_train_var.py를 복사해 학습 쌍 고르는 부분만 바꿨습니다(2026-12-03).
v2(2026-12-03 task_28 S0, `docs/work/plans/task_28_판정개선_plan.md`):
- 쌍 수 검사: 391 고정 대신 bundle의 fold3_manifest.json(train_pairs·validation_pairs)과 맞춥니다. manifest가 없으면 v1(391)로 봅니다.
- epoch 중단: --schedule-epochs(cosine scheduler 총 update 기준, 기본 20)와 --stop-epoch(실제로 멈추는 epoch, 기본 20)을 나눕니다.
  epoch 7에서 멈춰도 학습률 경로는 20 epoch 학습의 앞 7 epoch와 같습니다. --control을 주면 update마다 control의 learning rate와 같은지 확인합니다.
- checkpoint: --save-epochs(기본 3,7,10,20 중 stop 이하)마다 adapter_epoch{N}·adapter digest·validation 16쌍 답(validation_epoch{N}/)을 남기고
  run.json의 checkpoints에 적습니다(task22/run_lora_longtrain.py의 epoch별 저장 방식). 매 epoch validation token NLL을 epoch_metrics.json에 적습니다.
  epoch 선택 기준(계획서에 미리 고정): 저장한 epoch 중 validation token NLL이 가장 낮은 것 → run.json selected_epoch_by_val_nll.
- LoRA 범위: --lora-scope lang(기존, 언어 attention q·k·v·o) | lang_visual(+ vision block attention qkv·proj).
  lang_visual은 vision 쪽도 train mode로 둡니다(gradient checkpointing·LoRA dropout을 언어 쪽과 같게). trainable 이름·개수를 run.json에 적습니다.
- --smoke: 입력 길이가 가장 긴 4쌍으로 1 update만 하고, gradient(vision LoRA 포함)·peak VRAM·adapter 저장·1쌍 생성을 확인한 뒤 끝냅니다.
- run 폴더는 새로 만듭니다(exist_ok=False). 재실행은 launcher가 attempt 폴더를 새로 줍니다.
- 나머지(CONFIG, loss, LoRA 초기화, validation 생성)는 v1과 같습니다. --order-seed는 그대로(없으면 control과 같은 seed).
v3(2026-12-04, 계획서 Codex 검토 6·7라운드 반영):
- --save-epochs 기본을 7,20으로 바꿉니다. selected_epoch_by_val_nll은 기록만 하고 epoch 선택에 쓰지 않습니다
  (validation 16쌍이 fold A·B의 held-out 작품이고, token NLL은 근거 문구가 대부분이라서).
- --visual-lr: lang_visual에서 vision LoRA만 learning rate를 따로 줍니다(S9 대조군 S9c는 0).
  lang_visual이면 parameter group을 [언어, vision] 둘로 나눕니다(S9·S9c가 같은 구조). lang은 기존처럼 group 하나입니다.
  기록하는 learning rate와 control 비교는 언어 group(0번) 기준입니다.
  vision LoRA digest를 처음·checkpoint·끝에 적고, --visual-lr 0이면 끝까지 처음 값과 같은지 확인합니다.
  smoke는 첫 update의 learning rate가 warmup 때문에 0이라 digest로 못 가려서, group 구조와 group별 기본 learning rate만 확인합니다."""
import argparse, hashlib, json, math, random, time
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
from run_lora_weighted import save, append, now, to_cuda, adapter_digest, base_sample_digest, token_nll

LANG = PRIOR_CONFIG['target_modules']
VISUAL = r"model\.visual\.blocks\.\d+\.attn\.(qkv|proj)"
TARGETS = {'lang': LANG, 'lang_visual': f"({LANG})|({VISUAL})"}
# config에서 조건마다 달라도 되는 칸. 나머지는 control과 같아야 합니다.
VARIABLE_KEYS = {'target_modules', 'lora_scope', 'generation_epochs', 'schedule_epochs', 'stop_epoch', 'visual_learning_rate'}


def scope_of(name):
    if 'lora_' not in name:
        return None
    if '.language_model.layers.' in name and '.self_attn.' in name:
        return 'language'
    if '.visual.blocks.' in name and '.attn.' in name:
        return 'visual'
    return None


def scope_digest(params, scope):
    """한 범위(language|visual) LoRA tensor의 hash. adapter_digest와 같은 방식(이름 순서, float bytes)."""
    h = hashlib.sha256()
    for name, p in sorted(params, key=lambda x: x[0]):
        if scope_of(name) == scope:
            h.update(name.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--arm',choices=['control','sheet'],required=True)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--train-ids',type=Path,required=True)
    parser.add_argument('--order-seed',type=int)
    parser.add_argument('--allow-gpu',default=None,help='control과 GPU 이름이 달라도 이 이름이면 학습(기록에 남김)')
    parser.add_argument('--schedule-epochs',type=int,default=20)
    parser.add_argument('--stop-epoch',type=int,default=20)
    parser.add_argument('--save-epochs',default='7,20')
    parser.add_argument('--lora-scope',choices=list(TARGETS),default='lang')
    parser.add_argument('--visual-lr',type=float,default=None,help='lang_visual에서 vision LoRA learning rate(없으면 언어와 같음, S9c는 0)')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    assert 1<=args.stop_epoch<=args.schedule_epochs
    assert args.visual_lr is None or (args.lora_scope=='lang_visual' and args.visual_lr>=0),'--visual-lr는 lang_visual에서만'
    save_epochs=sorted({int(x) for x in args.save_epochs.split(',') if int(x)<=args.stop_epoch}|{args.stop_epoch})
    CONFIG={**PRIOR_CONFIG,'generation_epochs':save_epochs,'schedule_epochs':args.schedule_epochs,'stop_epoch':args.stop_epoch,
            'lora_scope':args.lora_scope,'target_modules':TARGETS[args.lora_scope]}
    if args.lora_scope=='lang_visual':
        CONFIG['visual_learning_rate']=CONFIG['learning_rate'] if args.visual_lr is None else args.visual_lr
    frozen_visual=args.lora_scope=='lang_visual' and CONFIG['visual_learning_rate']==0
    n_full=sum(1 for x in (args.dataset/'base/train.jsonl').read_text().splitlines() if x.strip())
    mpath=args.dataset/'fold3_manifest.json'
    manifest=json.loads(mpath.read_text()) if mpath.exists() else {'dataset_version':'fold3_v1','train_pairs':391,'validation_pairs':16}
    rows=load_sheet_bundle(args.dataset,args.arm,(n_full,manifest['validation_pairs']))
    assert n_full==manifest['train_pairs'] and len(rows['validation'])==manifest['validation_pairs'],(n_full,manifest)
    spec=json.loads(args.train_ids.read_text())
    keep=set(spec['train_ids'])
    assert not keep & (set(manifest.get('dropped_ambiguous',[]))|set(manifest.get('dropped_review',[]))),'뺀 쌍이 학습 목록에 있습니다'
    rows['train']=[r for r in rows['train'] if r['id'] in keep]
    assert len(rows['train'])==len(keep)==spec['n_train'],(len(rows['train']),len(keep))
    variation={'fold_heldout':spec['fold'],'train_ids_sha256':hashlib.sha256(args.train_ids.read_bytes()).hexdigest(),'order_seed':args.order_seed,
               'dataset_version':manifest['dataset_version']}
    n_train=len(rows['train'])
    per_epoch=math.ceil(n_train/4)
    total=args.schedule_epochs*per_epoch
    stop_updates=args.stop_epoch*per_epoch
    assert torch.cuda.is_available() and any(g in torch.cuda.get_device_name() for g in ['A100','H100','RTX PRO 6000'])
    args.run.mkdir(parents=True,exist_ok=False)
    state=dict(arm=args.arm, variation=variation, status='loading', gpu=torch.cuda.get_device_name(), started_at=now(), config=CONFIG,
               train_examples=n_train, planned_updates=stop_updates, scheduler_total_updates=total, smoke=args.smoke, checkpoints={})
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
        scopes=Counter(scope_of(n) for n,p in params)
        assert params and None not in scopes,'의도하지 않은 trainable parameter가 있습니다'
        assert scopes['language']>0 and (scopes['visual']>0)==(args.lora_scope=='lang_visual'),dict(scopes)
        n_trainable=sum(p.numel() for n,p in params);n_all=sum(p.numel() for p in model.parameters())
        state.update(initial_adapter=adapter_digest(model),base_sample=base_sample_digest(model),
                     trainable={'tensors':dict(scopes),'params':n_trainable,'ratio':n_trainable/n_all,
                                'visual_params':sum(p.numel() for n,p in params if scope_of(n)=='visual'),
                                'names_sha256':hashlib.sha256('\n'.join(n for n,p in params).encode()).hexdigest()})
        if args.lora_scope=='lang_visual':
            state['initial_visual_adapter']=scope_digest(params,'visual')
            state['initial_language_adapter']=scope_digest(params,'language')
        order_seed=CONFIG['seed'] if args.order_seed is None else args.order_seed
        if args.order_seed is not None:
            torch.manual_seed(args.order_seed);torch.cuda.manual_seed_all(args.order_seed);random.seed(args.order_seed)
        control_lr=None
        if args.control:
            control=json.loads((args.control/'run.json').read_text())
            assert control['status']=='complete'
            same_scope=control['config'].get('lora_scope','lang')==args.lora_scope
            for key in ['initial_adapter','base_sample','gpu','config']:
                if key=='initial_adapter' and not same_scope:
                    continue  # LoRA 범위가 다르면 초기 adapter 모양이 다름
                if key=='gpu' and args.allow_gpu and state['gpu']==args.allow_gpu and state['gpu']!=control['gpu']:
                    state['gpu_differs_from_control']=control['gpu'];continue  # 담당자 승인 2026-11-30: A100 80GB 허용
                if key=='config':
                    a={k:v for k,v in state['config'].items() if k not in VARIABLE_KEYS}
                    b={k:v for k,v in control['config'].items() if k not in VARIABLE_KEYS}
                    assert a==b and state['config']['schedule_epochs']==control['config'].get('schedule_epochs',20),'config'
                    continue
                assert state[key]==control[key],key
            steps=args.control/'training_steps.jsonl'
            if steps.exists():
                control_lr=[json.loads(x)['lr'] for x in steps.read_text().splitlines() if x.strip()]
        batches={'train':[encode_sheet_training(processor,row) for row in rows['train']],
                 'validation':[encode_sheet_training(processor,row) for row in rows['validation']]}
        weights=[token_weights(processor,row,batch)[0] for row,batch in zip(rows['train'],batches['train'],strict=True)]
        if args.lora_scope=='lang_visual':
            # S9·S9c가 같은 group 구조를 쓰도록 lang_visual이면 항상 [언어, vision] 두 group. 0번이 언어(기록·control 비교 기준).
            groups=[{'params':[p for n,p in params if scope_of(n)=='language'],'lr':CONFIG['learning_rate']},
                    {'params':[p for n,p in params if scope_of(n)=='visual'],'lr':CONFIG['visual_learning_rate']}]
            assert sum(len(g['params']) for g in groups)==len(params)
            optimizer=torch.optim.AdamW(groups,lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
        else:
            optimizer=torch.optim.AdamW([p for n,p in params],lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
        scheduler=get_cosine_schedule_with_warmup(optimizer,CONFIG['warmup_updates'],total)
        optimizer.zero_grad(set_to_none=True)
        history=[];exposure=Counter();update=0
        visual=model.base_model.model.model.visual

        def train_mode():
            model.train();model.config.use_cache=False
            if args.lora_scope=='lang':visual.eval()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

        if args.smoke:
            # 입력이 가장 긴 4쌍으로 1 update: gradient·VRAM·저장·재로딩용 기록·1쌍 생성
            longest=sorted(range(n_train),key=lambda i:-int(batches['train'][i]['input_ids'].shape[1]))[:4]
            train_mode();torch.cuda.reset_peak_memory_stats()
            for index in longest:
                b=batches['train'][index]
                with torch.autocast('cuda',dtype=torch.bfloat16):result=model(**to_cuda(b),use_cache=False)
                loss=weighted_causal_loss(result.logits,b['labels'].to('cuda'),weights[index].to('cuda'))
                assert math.isfinite(float(loss.detach()));(loss/4).backward();del result,loss
            gnorm={s:math.sqrt(sum(float(p.grad.float().norm())**2 for n,p in params if scope_of(n)==s and p.grad is not None)) for s in ('language','visual')}
            assert gnorm['language']>0 and (gnorm['visual']>0)==(args.lora_scope=='lang_visual'),gnorm
            optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            if args.lora_scope=='lang_visual':
                # 첫 update는 warmup 때문에 learning rate가 0이라 digest로는 못 가림. group 구조와 기본 learning rate를 확인한다.
                state['smoke_group_initial_lr']=[g['initial_lr'] for g in optimizer.param_groups]
                assert state['smoke_group_initial_lr']==[CONFIG['learning_rate'],CONFIG['visual_learning_rate']],state['smoke_group_initial_lr']
                assert {id(p) for p in optimizer.param_groups[1]['params']}=={id(p) for n,p in params if scope_of(n)=='visual'}
            peak=torch.cuda.max_memory_allocated()/2**30
            model.gradient_checkpointing_disable()
            model.save_pretrained(args.run/'adapter_smoke',safe_serialization=True)
            digest=adapter_digest(model)
            generate(model,processor,rows['validation'][:1],args.run/'validation_smoke',decoder)
            state['checkpoints']['smoke']={'adapter':'adapter_smoke','adapter_digest':digest,'updates':1,'validation_dir':'validation_smoke','validation_n':1}
            state.update(status='smoke_complete',finished_at=now(),final_adapter=digest,smoke_grad_norm=gnorm,smoke_peak_vram_gib=round(peak,2),
                         smoke_input_tokens=[int(batches['train'][i]['input_ids'].shape[1]) for i in longest])
            save(args.run/'run.json',state)
            print('SMOKE_DONE '+json.dumps({'scope':args.lora_scope,'visual_lr':CONFIG.get('visual_learning_rate'),'grad':gnorm,'peak_vram_gib':round(peak,2),
                                            'group_initial_lr':state.get('smoke_group_initial_lr'),'trainable':state['trainable']['tensors']}),flush=True)
            return

        state['status']='training';state['training_started_at']=now();save(args.run/'run.json',state)
        for epoch in range(1,args.stop_epoch+1):
            order=list(range(n_train));random.Random(order_seed+epoch).shuffle(order)
            train_mode()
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
                lr=optimizer.param_groups[0]['lr']
                if control_lr is not None and update<len(control_lr):
                    assert lr==control_lr[update],('learning rate가 control과 다릅니다',update,lr,control_lr[update])
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);update+=1
                append(args.run/'training_steps.jsonl',{'epoch':epoch,'update':update,'lr':lr,'grad_norm':norm,
                    'weighted_objective':sum(window_loss)/len(window),'micro_batches':len(window),'ids':[rows['train'][i]['id'] for i in window],
                    'sec':round(time.monotonic()-started,3),'at':now()})
                if update%6==0:print(f'SYNTHTRAIN epoch={epoch}/{args.stop_epoch} update={update}/{stop_updates} loss={sum(window_loss)/len(window):.5f}',flush=True)
            # epoch 끝: validation NLL(매 epoch), 저장 epoch면 adapter·validation 답. 난수 상태는 되돌려 학습 순서에 영향이 없게 함.
            rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all(),random.getstate())
            model.gradient_checkpointing_disable()
            point={'epoch':epoch,'updates':update,'validation_token_nll':token_nll(model,batches['validation']),
                   'running_train_token_nll':raw_nll/tokens,'train_weighted_objective':objective/examples}
            if epoch in save_epochs:
                adapter=f'adapter_epoch{epoch}';model.save_pretrained(args.run/adapter,safe_serialization=True)
                vdir=f'validation_epoch{epoch:02d}'
                point.update(adapter=adapter,adapter_digest=adapter_digest(model))
                if args.lora_scope=='lang_visual':
                    point['visual_adapter_digest']=scope_digest(params,'visual')
                    if frozen_visual:assert point['visual_adapter_digest']==state['initial_visual_adapter'],'vision LoRA가 바뀌었습니다(--visual-lr 0)'
                state.update(status=vdir,epoch=epoch,optimizer_updates=update);save(args.run/'run.json',state)
                generate(model,processor,rows['validation'],args.run/vdir,decoder)
                state['checkpoints'][str(epoch)]={'adapter':adapter,'adapter_digest':point['adapter_digest'],'updates':update,
                                                  'validation_token_nll':point['validation_token_nll'],'validation_dir':vdir,
                                                  'validation_n':len(rows['validation']),
                                                  **({'visual_adapter_digest':point['visual_adapter_digest']} if 'visual_adapter_digest' in point else {})}
            torch.set_rng_state(rng[0]);torch.cuda.set_rng_state_all(rng[1]);random.setstate(rng[2])
            history.append(point);save(args.run/'epoch_metrics.json',history)
            print('EPOCH_COMPLETE '+json.dumps(point,ensure_ascii=False),flush=True)
            state.update(status='training',epoch=epoch,optimizer_updates=update)
            save(args.run/'run.json',state)
        assert update==stop_updates and len(exposure)==n_train and set(exposure.values())=={args.stop_epoch}
        assert state['base_sample']==base_sample_digest(model)
        final=adapter_digest(model)
        assert final!=state['initial_adapter'] and final==state['checkpoints'][str(args.stop_epoch)]['adapter_digest']
        if args.lora_scope=='lang_visual':
            state['final_visual_adapter']=scope_digest(params,'visual')
            assert (state['final_visual_adapter']==state['initial_visual_adapter'])==frozen_visual,'vision LoRA 변화가 --visual-lr와 맞지 않습니다'
        best=min(state['checkpoints'],key=lambda e:state['checkpoints'][e]['validation_token_nll'])
        # 기록만 함(계획서 2026-12-04: epoch는 고르지 않고 미리 정함)
        state.update(status='complete',finished_at=now(),exposures=dict(exposure),final_adapter=final,optimizer_updates=update,
                     selected_epoch_by_val_nll=int(best))
        save(args.run/'run.json',state)
        print('TRAIN_DONE '+json.dumps({'fold':spec['fold'],'scope':args.lora_scope,'stop':args.stop_epoch,'selected_epoch_by_val_nll':int(best),
                                        'val_nll':{e:round(c['validation_token_nll'],4) for e,c in state['checkpoints'].items()}}),flush=True)
    except Exception as error:
        state.update(status='failed',reason=f'{type(error).__name__}: {error}',failed_at=now())
        save(args.run/'run.json',state)
        raise

if __name__=='__main__':
    main()
