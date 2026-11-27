"""동결 모델에서 시트 없는 입력과 검수된 시트 추가 입력을 비교합니다."""
import argparse,hashlib,importlib.metadata,json,random,shutil,traceback
from pathlib import Path
from PIL import Image
from lora_experiment_core import load_bundle,read_jsonl,score_predictions,sha
from longtrain_metrics import comparison_metrics
from run_lora_experiment import save,append,now,generate,adapter_digest
from run_threshold import base_sample_digest,tensor_sha,score_row
from output_protocol import MODEL_REVISION,LMFE_REVISION
from apply_class_threshold import apply_class_threshold
from sheet_context import POLICY,with_sheet,merge_covered


def metrics(rows,score):
    m=comparison_metrics(rows,score)
    m.update(lr_kind_hits=score['by_code']['좌우']['tp'],lr_count=score['by_code']['좌우']['tp']+score['by_code']['좌우']['fn'],binary_recall_fraction=score['binary']['recall_fraction'])
    return m


def save_condition(run,name,rows,answers):
    folder=run/name;folder.mkdir()
    for r in answers:append(folder/'answers.jsonl',r)
    score=score_predictions(rows,answers);m=metrics(rows,score)
    assert score['valid_for_reporting']
    save(folder/'score.json',score);save(folder/'metrics.json',m)
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['dataset','run','prior-run','contract','evidence','sheets']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();assert not a.run.exists(),'기존 run 덮어쓰기 금지'
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
    from safetensors.torch import load_file
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    c=json.loads(a.contract.read_text());prior=json.loads((a.prior_run/'run.json').read_text());cfg=prior['config']
    assert prior['status']=='complete' and prior['selected_checkpoint']['epoch']==20
    assert c['policy']==POLICY and cfg['model_revision']==MODEL_REVISION
    assert sha(a.prior_run/'run.json')==c['prior_run_sha256']
    for n,h in c['source_sha256'].items():assert sha(Path(__file__).parent/n)==h,n
    for n,h in c['evidence_sha256'].items():assert sha(a.evidence/n)==h,n
    for n,h in c['sheet_sha256'].items():assert sha(a.sheets/n)==h,n
    assert sha(a.dataset/'checksums.json')==c['dataset_checksums_sha256']==prior['dataset_checksums_sha256']
    rows=load_bundle(a.dataset)['validation'];assert len(rows)==16
    mapping=c['pair_sheets'];covered=[r for r in rows if r['id'] in mapping];ids=[r['id'] for r in covered]
    assert ids==c['covered_ids'] and len(ids)==9
    checkpoint=a.prior_run/prior['selected_checkpoint']['adapter']
    assert sha(checkpoint/'adapter_model.safetensors')==c['adapter_file_sha256']
    assert torch.cuda.is_available() and c['expected_gpu_family'] in torch.cuda.get_device_name(0)
    assert c['expected_gpu_family']=='A100' and torch.cuda.get_device_name(0)==c['expected_gpu_name']
    env={k:importlib.metadata.version(k) for k in prior['environment']};assert env==prior['environment']
    assert LMFE_REVISION in importlib.metadata.distribution('lm-format-enforcer').read_text('direct_url.json')
    a.run.mkdir();(a.run/'code').mkdir();(a.run/'evidence').mkdir();(a.run/'sheets').mkdir()
    for n in c['source_sha256']:shutil.copy2(Path(__file__).parent/n,a.run/'code'/n)
    for n in c['evidence_sha256']:shutil.copy2(a.evidence/n,a.run/'evidence'/n)
    for n in c['sheet_sha256']:shutil.copy2(a.sheets/n,a.run/'sheets'/n)
    shutil.copy2(a.contract,a.run/'contract.json')
    state={'created_at':now(),'status':'initializing','gpu':torch.cuda.get_device_name(0),'environment':env,'fixed_model_config':cfg,'policy':POLICY,'contract_sha256':sha(a.contract),'covered_ids':ids,'covered_count':9,'uncovered_count':7,'new_generation_count':0,'likelihood_forward_count':0,'optimizer_updates':0,'train_generation_count':0,'test_generation_count':0,'final_adoption':False}
    save(a.run/'run.json',state)
    try:
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);random.seed(cfg['seed'])
        model=AutoModelForImageTextToText.from_pretrained(cfg['model'],revision=MODEL_REVISION,dtype=torch.bfloat16,device_map={'':0},attn_implementation=cfg['attn_implementation'])
        processor=AutoProcessor.from_pretrained(cfg['model'],revision=MODEL_REVISION)
        td=build_token_enforcer_tokenizer_data(processor.tokenizer)
        model=get_peft_model(model,LoraConfig(r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],target_modules=cfg['target_modules'],bias='none',task_type='CAUSAL_LM'))
        set_peft_model_state_dict(model,load_file(checkpoint/'adapter_model.safetensors'))
        model.requires_grad_(False);model.eval();state['trainable_parameters']=sum(x.numel() for x in model.parameters() if x.requires_grad);assert state['trainable_parameters']==0
        state['adapter_initial_sha256']=adapter_digest(model);state['base_initial_sample_sha256']=base_sample_digest(model)
        assert state['adapter_initial_sha256']==prior['adapter_final_sha256']==c['adapter_tensor_sha256']
        assert state['base_initial_sample_sha256']==prior['base_sample_final_sha256']
        processor.save_pretrained(a.run/'processor')
        state['status']='original_validation';save(a.run/'run.json',state)
        score=generate(model,processor,rows,a.run/'original_validation',td)
        original=read_jsonl(a.run/'original_validation/answers.jsonl');state['new_generation_count']=16
        state['original_exact_reproduction']={r['key']:r['answer'] for r in original}=={r['key']:r['answer'] for r in read_jsonl(a.evidence/'original_answers.jsonl')}
        state['original_score_reproduction']=score==json.loads((a.evidence/'original_score.json').read_text())
        state['cross_gpu_reference_note']='A10080 기록과의 재현 여부를 보고하되 A의 두 조건은 같은 A10040에서 새로 비교합니다'
        state['reference_gpu']=prior['gpu']
        old_audits={r['key']:r for r in read_jsonl(a.evidence/'input_audit.jsonl')}
        original_likelihood=a.run/'original_likelihood';original_likelihood.mkdir();original_records=[]
        state['status']='original_likelihood';save(a.run/'run.json',state)
        original_byid={r['key']:r for r in original}
        for row in rows:
            audit=old_audits[row['id']]
            compatible={**audit,'images':[{'image_grid_thw':g} for g in audit['image_grid_thw']]}
            rec=score_row(model,processor,row['messages'][:1],row['pil_images'],row['id'],original_byid[row['id']]['answer'],original_likelihood,compatible)
            if rec is not None:original_records.append(rec);state['likelihood_forward_count']+=2
            save(a.run/'run.json',state)
        fresh_original_margins={r['key']:r['margin'] for r in original_records}

        augmented=[];audits={};audit_folder=a.run/'sheet_input_audit';audit_folder.mkdir()
        for row in covered:
            key=row['id'];sheet=Image.open(a.sheets/mapping[key]).convert('RGB');messages=with_sheet(row['messages'][:1]);images=row['pil_images']+[sheet]
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,add_vision_id=True)
            enc=processor(text=[text],images=images,return_tensors='pt');assert 'labels' not in enc
            grid=enc['image_grid_thw'].tolist();assert len(grid)==3 and grid[:2]==old_audits[key]['image_grid_thw']
            original_patches=sum(int(x.prod()) for x in enc['image_grid_thw'][:2])
            first_two_sha=tensor_sha(enc['pixel_values'][:original_patches],True);assert first_two_sha==old_audits[key]['pixel_values_sha256']
            audit={'key':key,'prompt_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'input_ids_sha256':tensor_sha(enc['input_ids']),'pixel_values_sha256':tensor_sha(enc['pixel_values'],True),'sequence_tokens':int(enc['input_ids'].shape[1]),'images':[{'image_grid_thw':g} for g in grid],'original_pair_pixel_values_sha256':first_two_sha,'sheet_file':mapping[key],'sheet_sha256':sha(a.sheets/mapping[key])}
            audits[key]=audit;append(audit_folder/'inputs.jsonl',audit);append(audit_folder/'prompts.jsonl',{'key':key,'messages':messages,'rendered_prompt':text})
            md={**row['metadata'],'rendered_pixel_sha256':row['metadata']['rendered_pixel_sha256']+[hashlib.sha256(sheet.tobytes()).hexdigest()]}
            augmented.append({'id':key,'metadata':md,'messages':messages,'pil_images':images})
        state['status']='sheet_validation';save(a.run/'run.json',state)
        generate(model,processor,augmented,a.run/'sheet_validation',td)
        report_path=a.run/'sheet_validation/report.md'
        report_path.write_text(report_path.read_text().replace('현재 고정 SFT validation 16건의 판정 평가이며 전체 회차 성능이 아닙니다.',f'현재 시트가 연결된 validation {len(covered)}건의 판정 평가이며 전체 회차 성능이 아닙니다.'))
        answers=read_jsonl(a.run/'sheet_validation/answers.jsonl');state['new_generation_count']+=len(answers)
        state['status']='sheet_likelihood';save(a.run/'run.json',state)
        folder=a.run/'sheet_likelihood';folder.mkdir();byid={r['key']:r for r in answers};records=[]
        for row in augmented:
            rec=score_row(model,processor,row['messages'],row['pil_images'],row['id'],byid[row['id']]['answer'],folder,audits[row['id']])
            if rec is not None:records.append(rec);state['likelihood_forward_count']+=2
            save(a.run/'run.json',state);print('sheet_likelihood '+row['id'],flush=True)
        merged=merge_covered(original,answers,ids)
        old_margins=fresh_original_margins
        original_class,_=apply_class_threshold(original,old_margins,POLICY['thresholds'])
        state['original_threshold_exact_reproduction']={r['key']:r['answer'] for r in original_class}=={r['key']:r['answer'] for r in read_jsonl(a.evidence/'class_answers.jsonl')}
        margins={k:v for k,v in old_margins.items() if k not in ids};margins.update({r['key']:r['margin'] for r in records})
        sheet_class,decisions=apply_class_threshold(merged,margins,POLICY['thresholds'])
        state['metrics']={}
        for name,preds in [('original_raw',original),('sheet_raw',merged),('original_threshold',original_class),('sheet_threshold',sheet_class)]:
            state['metrics'][name]=save_condition(a.run,name,rows,preds)
            state['metrics'][name+'_covered']=save_condition(a.run,name+'_covered',covered,[r for r in preds if r['key'] in ids])
        save(a.run/'sheet_threshold_decisions.json',decisions)
        bm=state['metrics']['original_threshold_covered'];am=state['metrics']['sheet_threshold_covered']
        state['meets_primary_goal']=am['normal_fp']<=bm['normal_fp'] and all(am[k]>=bm[k] for k in ['lr_kind_hits','presence_kind_hits','presence_structured_hits']) and (am['normal_fp']<bm['normal_fp'] or am['structured_hits']>bm['structured_hits'])
        state['adapter_final_sha256']=adapter_digest(model);state['base_final_sample_sha256']=base_sample_digest(model)
        assert state['adapter_initial_sha256']==state['adapter_final_sha256'] and state['base_initial_sample_sha256']==state['base_final_sample_sha256']
        state.update(status='complete',finished_at=now());save(a.run/'run.json',state)
        print('SHEET_CONTEXT_COMPLETE '+json.dumps(state['metrics'],ensure_ascii=False),flush=True)
    except Exception as exc:
        state.update(status='failed',failure_type=type(exc).__name__,failure_message=str(exc),failed_at=now());save(a.run/'run.json',state);(a.run/'traceback.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
