"""동결된 adapter·원래 입력에서 차이 field의 상대 likelihood를 측정합니다."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import traceback
from lora_experiment_core import load_bundle, read_jsonl, sha
from run_lora_experiment import save, append, now, generate, adapter_digest
from output_protocol import MODEL_REVISION, LMFE_REVISION, MAX_NEW_TOKENS
from threshold_diagnostic import POLICY, candidate_text, common_prefix_length, likelihood_margin, suffix_log_probs, summarize_thresholds


def tensor_sha(value, floating=False):
    value=value.detach().cpu()
    if floating:value=value.float()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def base_sample_digest(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if 'lora_' in name:continue
        assert not p.requires_grad
        flat=p.detach().reshape(-1)
        h.update(name.encode());h.update(flat[:16].float().cpu().numpy().tobytes());h.update(flat[-16:].float().cpu().numpy().tobytes())
    return h.hexdigest()


def score_row(model,processor,user_messages,pil_images,key,greedy_answer,out,prior_audit):
    """정답·metadata를 받지 않습니다. 두 후보에는 기존 greedy identity만 사용합니다."""
    import torch
    identity=json.loads(greedy_answer)['같은인물']
    if identity!='예':return None
    assert len(user_messages)==1 and user_messages[0]['role']=='user'
    prompt=processor.apply_chat_template(user_messages,tokenize=False,add_generation_prompt=True,add_vision_id=True)
    original=processor(text=[prompt],images=pil_images,return_tensors='pt')
    assert 'labels' not in original
    audit={'key':key,'prompt_text_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
           'input_ids_sha256':tensor_sha(original['input_ids']),
           'pixel_values_sha256':tensor_sha(original['pixel_values'],True),
           'image_grid_thw':original['image_grid_thw'].tolist(),
           'sequence_tokens':int(original['input_ids'].shape[1])}
    for field in ['prompt_text_sha256','input_ids_sha256','pixel_values_sha256','sequence_tokens']:
        assert audit[field]==prior_audit[field],(key,field)
    assert audit['image_grid_thw']==[x['image_grid_thw'] for x in prior_audit['images']]
    texts=[candidate_text(identity,v) for v in ['있음','없음']]
    candidates=[processor(text=[prompt+t],images=pil_images,return_tensors='pt') for t in texts]
    ids=[c['input_ids'][0].tolist() for c in candidates]
    start=common_prefix_length(*ids);prompt_ids=original['input_ids'][0].tolist()
    assert start>=len(prompt_ids) and all(x[:len(prompt_ids)]==prompt_ids for x in ids),'prompt token 경계 변경'
    prefix=processor.tokenizer.decode(ids[0][len(prompt_ids):start])
    assert '같은인물' in prefix and '차이' in prefix,'차이 field 이전에서 후보가 분기함'
    records=[]
    for value,text,enc,token_ids in zip(['있음','없음'],texts,candidates,ids,strict=True):
        assert 'labels' not in enc
        for name in original:
            if name in {'input_ids','attention_mask','token_type_ids','mm_token_type_ids'}:
                assert torch.equal(original[name],enc[name][:,:original[name].shape[1]]),(key,name)
            else:assert torch.equal(original[name],enc[name]),(key,name)
        suffix=processor.tokenizer.decode(token_ids[start:])
        assert suffix==value+'"',(key,value,suffix)
        enc=enc.to('cuda')
        with torch.inference_mode():
            output=model(**enc,use_cache=False)
            logps=suffix_log_probs(output.logits,enc['input_ids'],start).cpu().tolist()
        records.append({'value':value,'assistant_prefix':text,'full_sequence_tokens':len(token_ids),
                        'suffix_token_ids':token_ids[start:],'suffix_tokens':processor.tokenizer.convert_ids_to_tokens(token_ids[start:]),
                        'suffix_text':suffix,'token_log_probs':logps,'input_ids_sha256':tensor_sha(enc['input_ids']),
                        'logits_positions':[start-1,len(token_ids)-2]})
        del enc,output
    result={'key':key,'identity_from_greedy':identity,'prompt_tokens':len(prompt_ids),'common_prefix_tokens':start,
            'assistant_common_prefix':prefix,'candidates':records,
            'margin':likelihood_margin(records[0]['token_log_probs'],records[1]['token_log_probs'])}
    append(out/'input_audit.jsonl',audit);append(out/'likelihoods.jsonl',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','run','prior-run','contract','prior-input-audit']:p.add_argument('--'+name,type=Path,required=True)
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
    assert contract['policy']==POLICY
    for name,digest in contract['source_sha256'].items():assert sha(Path(__file__).parent/name)==digest,name
    assert sha(a.dataset/'checksums.json')==contract['dataset_checksums_sha256']==prior['dataset_checksums_sha256']
    assert sha(a.prior_input_audit)==contract['prior_input_audit_sha256']
    audits={r['key']:r for r in read_jsonl(a.prior_input_audit)}
    rows=load_bundle(a.dataset)['validation'];assert len(rows)==16
    for name in ['judge_v4.txt','answer_schema.json']:assert sha(a.dataset/name)==contract['source_sha256'][name]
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
           'fixed_model_config':cfg,'policy':POLICY,'adapter_path':str(checkpoint),'contract_sha256':sha(a.contract),
           'validation_pairs':16,'optimizer_updates':0,'test_generation_count':0,'train_generation_count':0,
           'new_generation_count':0,'likelihood_forward_count':0,'final_adoption':False}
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
        state['status']='original_validation';save(a.run/'run.json',state)
        original=generate(model,processor,rows,a.run/'original_validation',tokenizer_data)
        state['new_generation_count']=len(rows)
        answers=read_jsonl(a.run/'original_validation/answers.jsonl')
        state['original_exact_reproduction']={r['key']:r['answer'] for r in answers}=={r['key']:r['answer'] for r in read_jsonl(a.prior_run/'epoch20_validation/answers.jsonl')}
        state['original_score_reproduction']=original==json.loads((a.prior_run/'epoch20_validation/score.json').read_text())
        assert state['original_exact_reproduction'] and state['original_score_reproduction'],'원래 입력 재현 실패'
        state['status']='likelihood_scoring';save(a.run/'run.json',state)
        byid={r['key']:r for r in answers};records=[]
        for i,row in enumerate(rows):
            record=score_row(model,processor,row['messages'][:1],row['pil_images'],row['id'],byid[row['id']]['answer'],a.run,audits[row['id']])
            if record is not None:records.append(record);state['likelihood_forward_count']+=2
            print(f'likelihood: {i+1}/{len(rows)} '+json.dumps({'key':row['id'],'margin':record['margin'] if record else None},ensure_ascii=False),flush=True)
        result=summarize_thresholds(rows,answers,records);save(a.run/'thresholds.json',result)
        state['adapter_final_sha256']=adapter_digest(model);state['base_final_sample_sha256']=base_sample_digest(model)
        assert state['adapter_initial_sha256']==state['adapter_final_sha256']
        assert state['base_initial_sample_sha256']==state['base_final_sample_sha256']
        assert all(not p.requires_grad for p in model.parameters())
        state.update(status='complete',finished_at=now(),selected_candidate=result['selected_candidate'],candidate_count=result['candidate_count'],threshold_count=len(result['rows']))
        save(a.run/'run.json',state)
        print('THRESHOLD_COMPLETE '+json.dumps(state,ensure_ascii=False),flush=True)
    except Exception as exc:
        state.update(status='failed',failure_type=type(exc).__name__,failure_message=str(exc),failed_at=now())
        save(a.run/'run.json',state);(a.run/'traceback.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
