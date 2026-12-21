"""기존 validation 평가와 같은 bf16 autocast로 field loss를 대조합니다."""
import argparse,json,shutil
from pathlib import Path
from diagnose_lora_bias import field_groups,field_losses
from lora_experiment_core import load_bundle,encode_training,sha
from run_lora_experiment import CONFIG,save,now,adapter_digest
from output_protocol import MODEL_REVISION

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--source-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert not args.output.exists()
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import PeftModel,set_peft_model_state_dict
    from safetensors.torch import load_file
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    rows=load_bundle(args.dataset)['validation']
    args.output.mkdir()
    shutil.copy2(__file__,args.output/Path(__file__).name)
    state={'status':'running','started_at':now(),'autocast':'cuda_bfloat16','training_updates':0,'generation_calls':0,'script_sha256':sha(__file__),'helper_sha256':sha(Path(__file__).with_name('diagnose_lora_bias.py'))}
    save(args.output/'run.json',state)
    model=AutoModelForImageTextToText.from_pretrained(CONFIG['model'],revision=MODEL_REVISION,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    processor=AutoProcessor.from_pretrained(CONFIG['model'],revision=MODEL_REVISION)
    batches=[encode_training(processor,r) for r in rows]
    cats=[field_groups(processor,r,b) for r,b in zip(rows,batches,strict=True)]
    originals=json.loads((args.source_run/'epoch_metrics.json').read_text())
    expected=[json.loads((args.source_run/'run.json').read_text())['validation_nll_before_training']]+[r['validation_token_nll'] for r in originals]
    comparison=[]
    for i,name in enumerate(['base','epoch1','epoch2','epoch3']):
        if i==1:model=PeftModel.from_pretrained(model,args.source_run/'adapter_epoch1',is_trainable=False)
        elif i>1:set_peft_model_state_dict(model,load_file(args.source_run/f'adapter_epoch{i}'/'adapter_model.safetensors'))
        if i:assert adapter_digest(model)==originals[i-1]['adapter_sha256']
        with torch.autocast('cuda',dtype=torch.bfloat16):values=field_losses(model,rows,batches,cats)
        a=values['aggregate'];mean=sum(v['sum_nll'] for v in a.values())/sum(v['tokens'] for v in a.values())
        assert abs(mean-expected[i])<1e-5,(name,mean,expected[i])
        save(args.output/f'field_loss_{name}.json',values)
        comparison.append({'model':name,'mean_nll':mean,'original_nll':expected[i]})
        print(name,mean,flush=True)
    state['status']='complete';state['finished_at']=now();state['comparison']=comparison;save(args.output/'run.json',state)
    print('FIELD_LOSS_VERIFIED',flush=True)
if __name__=='__main__':main()
