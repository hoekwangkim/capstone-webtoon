"""원래 답 재현 후 고정 모델로 좌우 경고만 2차 검증합니다."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import time
import traceback
from lora_experiment_core import load_bundle, read_jsonl, score_predictions, sha
from longtrain_metrics import comparison_metrics
from run_lora_experiment import save, append, now, generate, adapter_digest
from run_threshold import base_sample_digest, tensor_sha
from output_protocol import MODEL_REVISION, LMFE_REVISION
from apply_class_threshold import apply_class_threshold
from lr_verifier import POLICY, MAX_NEW_TOKENS, build_prompt, prefix_function, validate_output, routed_ids, apply_verification, schema


def metrics(rows, score):
    value = comparison_metrics(rows, score)
    value.update(lr_kind_hits=score['by_code']['좌우']['tp'], lr_count=10,
                 binary_recall_fraction=score['binary']['recall_fraction'])
    return value


def verify_one(model, processor, tokenizer_data, key, images, original_answer, audit, out):
    """Gold·ID 의미를 prompt에 넣지 않고 원래 이미지와 모델의 주장만 받습니다."""
    import torch
    started = time.monotonic()
    prompt = build_prompt(original_answer)
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, add_vision_id=True)
    enc = processor(text=[text], images=images, return_tensors='pt').to('cuda')
    assert 'labels' not in enc
    actual = {'key': key, 'prompt_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
              'input_ids_sha256': tensor_sha(enc['input_ids']),
              'pixel_values_sha256': tensor_sha(enc['pixel_values'], True),
              'image_grid_thw': enc['image_grid_thw'].cpu().tolist(),
              'sequence_tokens': int(enc['input_ids'].shape[1])}
    assert actual['pixel_values_sha256'] == audit['pixel_values_sha256']
    assert actual['image_grid_thw'] == audit['image_grid_thw']
    append(out / 'input_audit.jsonl', actual)
    append(out / 'prompts.jsonl', {'key': key, 'messages': messages, 'rendered_prompt': text})
    eos = model.generation_config.eos_token_id; eos = eos if isinstance(eos, list) else [eos]
    with torch.inference_mode():
        output = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                prefix_allowed_tokens_fn=prefix_function(tokenizer_data))
    ids = output[0, enc['input_ids'].shape[1]:].tolist()
    answer = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
    record = {'key': key, 'answer': answer, 'output_validation': validate_output(answer, ids, eos),
              'tokens': int(enc['input_ids'].shape[1]), 'out_tokens': len(ids),
              'finish_token_id': ids[-1] if ids else None, 'sec': round(time.monotonic()-started, 3), 'at': now()}
    append(out / 'answers.jsonl', record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','run','prior-run','contract','evidence']: p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    assert not a.run.exists(), '기존 실행을 덮어쓰지 않습니다'
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    contract = json.loads(a.contract.read_text())
    prior = json.loads((a.prior_run/'run.json').read_text()); cfg = prior['config']
    assert prior['status']=='complete' and prior['selected_checkpoint']['epoch']==20
    assert sha(a.prior_run/'run.json')==contract['prior_run_sha256']
    assert contract['policy']==POLICY and cfg['model_revision']==MODEL_REVISION
    for name,digest in contract['source_sha256'].items(): assert sha(Path(__file__).parent/name)==digest,name
    for name,digest in contract['evidence_sha256'].items(): assert sha(a.evidence/name)==digest,name
    assert sha(a.dataset/'checksums.json')==contract['dataset_checksums_sha256']==prior['dataset_checksums_sha256']
    rows=load_bundle(a.dataset)['validation']
    checkpoint=a.prior_run/prior['selected_checkpoint']['adapter']
    assert sha(checkpoint/'adapter_model.safetensors')==contract['adapter_file_sha256']
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0)==prior['gpu']
    environment={k:importlib.metadata.version(k) for k in prior['environment']}
    assert environment==prior['environment'],environment
    assert LMFE_REVISION in importlib.metadata.distribution('lm-format-enforcer').read_text('direct_url.json')
    a.run.mkdir(parents=True); code=a.run/'code'; code.mkdir(); evidence=a.run/'evidence'; evidence.mkdir()
    for name in contract['source_sha256']: shutil.copy2(Path(__file__).parent/name,code/name)
    for name in contract['evidence_sha256']: shutil.copy2(a.evidence/name,evidence/name)
    shutil.copy2(a.contract,a.run/'contract.json');save(a.run/'verifier_schema.json',schema())
    state={'created_at':now(),'status':'initializing','gpu':torch.cuda.get_device_name(0),'environment':environment,
           'fixed_model_config':cfg,'policy':POLICY,'contract_sha256':sha(a.contract),'validation_pairs':16,
           'optimizer_updates':0,'train_generation_count':0,'test_generation_count':0,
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
        original_score=generate(model,processor,rows,a.run/'original_validation',tokenizer_data)
        original=read_jsonl(a.run/'original_validation/answers.jsonl');state['new_generation_count']=16
        state['original_exact_reproduction']={r['key']:r['answer'] for r in original}=={r['key']:r['answer'] for r in read_jsonl(evidence/'original_answers.jsonl')}
        state['original_score_reproduction']=original_score==json.loads((evidence/'original_score.json').read_text())
        assert state['original_exact_reproduction'] and state['original_score_reproduction'],'1차 판정 재현 실패'
        margins={r['key']:r['margin'] for r in read_jsonl(evidence/'likelihoods.jsonl')}
        baseline,threshold_decisions=apply_class_threshold(original,margins,POLICY['class_thresholds'])
        assert {r['key']:r['answer'] for r in baseline}=={r['key']:r['answer'] for r in read_jsonl(evidence/'class_answers.jsonl')}
        baseline_score=score_predictions(rows,baseline)
        assert baseline_score==json.loads((evidence/'class_score.json').read_text())
        folder=a.run/'baseline_class';folder.mkdir()
        for rec in baseline:append(folder/'answers.jsonl',rec)
        save(folder/'score.json',baseline_score);baseline_metrics=metrics(rows,baseline_score);save(folder/'metrics.json',baseline_metrics)
        selected=routed_ids(baseline);assert selected==contract['routed_ids'] and len(selected)==12
        state.update(status='left_right_verification',routed_ids=selected,verification_count=0)
        save(a.run/'run.json',state)
        byid={r['id']:r for r in rows};original_byid={r['key']:r for r in original}
        audits={r['key']:r for r in read_jsonl(evidence/'input_audit.jsonl')}
        folder=a.run/'left_right_verification';folder.mkdir();proofs=[]
        for i,key in enumerate(selected):
            record=verify_one(model,processor,tokenizer_data,key,byid[key]['pil_images'],original_byid[key]['answer'],audits[key],folder)
            proofs.append(record);state['new_generation_count']+=1;state['verification_count']+=1
            print(f'lr_verification: {i+1}/{len(selected)} {key} {record["output_validation"]["status"]} {record["sec"]}s',flush=True)
            save(a.run/'run.json',state)
            assert record['output_validation']['status']=='ok','2차 형식 실패는 정상 판정으로 처리하지 않습니다'
        final,decisions=apply_verification(baseline,proofs);folder=a.run/'verified_class';folder.mkdir()
        for rec in final:append(folder/'answers.jsonl',rec)
        save(folder/'decisions.json',decisions)
        final_score=score_predictions(rows,final);final_metrics=metrics(rows,final_score)
        save(folder/'score.json',final_score);save(folder/'metrics.json',final_metrics)
        success=final_metrics['normal_fp']<baseline_metrics['normal_fp'] and all(final_metrics[k]>=baseline_metrics[k] for k in ['lr_kind_hits','presence_kind_hits','presence_structured_hits'])
        state['adapter_final_sha256']=adapter_digest(model);state['base_final_sample_sha256']=base_sample_digest(model)
        assert state['adapter_initial_sha256']==state['adapter_final_sha256'] and state['base_initial_sample_sha256']==state['base_final_sample_sha256']
        state.update(status='complete',finished_at=now(),meets_primary_goal=success,
                     metrics={'baseline':baseline_metrics,'verified':final_metrics})
        save(a.run/'run.json',state)
        print('LR_VERIFICATION_COMPLETE '+json.dumps({'meets_primary_goal':success,'metrics':state['metrics']},ensure_ascii=False),flush=True)
    except Exception as exc:
        state.update(status='failed',failure_type=type(exc).__name__,failure_message=str(exc),failed_at=now())
        save(a.run/'run.json',state);(a.run/'traceback.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
