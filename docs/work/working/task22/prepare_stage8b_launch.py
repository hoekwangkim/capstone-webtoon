"""stage 8 추가 비교 launch 패키지: 같은 1,486쌍을 ① 학습 전 모델(adapter 없음) ② train70 t70_s2로 이어서 추론합니다(학습 없음).
계획: docs/work/plans/task_22_stage8_end2end_plan.md 「추가 비교 실행 확정」
python prepare_stage8b_launch.py <tag>
- 소스·e2e bundle zip은 stage8_e2e_a100_v1 패키지의 것을 hash 확인 뒤 그대로 씁니다(zip은 복사하지 않고 그 폴더의 것을 읽습니다).
- ①은 run_e2e_base.py 한 번으로 돕니다. 「판정만」 63쌍 기준선 재현 확인을 통과해야 회차 전체 추론을 시작합니다.
- ②는 stage 8과 같은 방식(run_t44_eval_v2.py, 회차별)입니다.
- ①이 실패해도 ②는 돕니다. 둘 다 끝나야 LAUNCH_DONE이고, 하나라도 실패하면 LAUNCH_FAILED에 이유를 남깁니다.
- 끝난 회차는 건너뛰므로 끊긴 뒤 같은 셀을 다시 돌리면 남은 것만 돕니다. GPU 해제·Drive unmount를 하지 않습니다(담당자 지시).
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

TAG = sys.argv[1]
HERE = Path(__file__).resolve().parent
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
S8, S7 = DR / "diagnostics/stage8_e2e_a100_v1", DR / "diagnostics/stage7_a100_v1"
BASELINE = DR.parent / "task22_baseline_v4_json1/runs/t44_a100_bf16_v4_json1_01"
T70 = ["t70_s2", "runs/stage7_a100_v1/t70_s2/train", "runs/stage7_a100_v1/t70_s2/validation_check.json", "70,360"]
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
s8 = json.loads((S8 / "manifest.json").read_text())
s7 = json.loads((S7 / "manifest.json").read_text())
assert sha(S8 / s8["bundle_zip"]) == s8["bundle_zip_sha256"]
assert sha(S7 / s7["t44_zip"]) == s7["t44_zip_sha256"]
assert (DR / T70[1] / "run.json").exists() and (DR / T70[1] / "adapter_epoch20/adapter_model.safetensors").exists()
check = json.loads((DR / T70[2]).read_text())
assert check["passed"] and check.get("name", check["arm"]) == T70[0]
base_run = json.loads((BASELINE / "run.json").read_text())
assert base_run["status"] == "complete" and base_run["completed_pairs"] == 63 and "A100" in base_run["env"]["gpu"]
assert base_run["prompt_sha256"] == s8["sources"]["judge_v4.txt"], "기준선 문구가 패키지의 judge_v4.txt와 다릅니다"
assert base_run["schema_sha256"] == s8["sources"]["answer_schema_v4.json"]
D.mkdir(parents=True)
sources = {}
for n, h in s8["sources"].items():
    assert sha(S8 / n) == h, n
    shutil.copy2(S8 / n, D / n)
    sources[n] = h
shutil.copy2(HERE / "run_e2e_base.py", D / "run_e2e_base.py")
sources["run_e2e_base.py"] = sha(D / "run_e2e_base.py")
shutil.copy2(BASELINE / "answers.jsonl", D / "baseline_t44_answers.jsonl")
sources["baseline_t44_answers.jsonl"] = sha(D / "baseline_t44_answers.jsonl")
assert sum(1 for x in (D / "baseline_t44_answers.jsonl").read_text().splitlines() if x.strip()) == 63
manifest = {"tag": TAG, "sources": sources, "t70": T70, "base_name": "base",
            "e2e_zip": f"diagnostics/stage8_e2e_a100_v1/{s8['bundle_zip']}", "e2e_zip_sha256": s8["bundle_zip_sha256"], "e2e_bundle": s8["bundle"],
            "e2e_summary_sha256": s8["bundle_summary_sha256"], "episodes": s8["episodes"], "pairs": s8["pairs"],
            "judge_zip": f"diagnostics/stage7_a100_v1/{s7['t44_zip']}", "judge_zip_sha256": s7["t44_zip_sha256"], "judge_bundle": s7["t44_bundle"],
            "judge_checksums_sha256": s7["t44_checksums_sha256"],
            "baseline_run": "task22_baseline_v4_json1/runs/t44_a100_bf16_v4_json1_01", "baseline_gpu": base_run["env"]["gpu"],
            "variant": "v4_nosheet", "plan": "docs/work/plans/task_22_stage8_end2end_plan.md",
            "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "팀원 PR approve 전 실행(담당자 지시). 결과는 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
launch = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
d=base/'diagnostics/{TAG}'
root=base/'runs/{TAG}'
lv=Path('/content/t22/var/{TAG}')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'A100' in _gpu,'A100이 아니면 실행하지 않습니다: '+_gpu
_chk=[sys.executable,'-c','import transformers,peft,interegular;from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data;print("env ok",transformers.__version__,peft.__version__)']
if subprocess.run(_chk).returncode!=0:
    _pins=['transformers==5.22.2','peft==0.22.0','accelerate==1.15.0','pillow==11.3.0','jsonschema==4.26.0','interegular==0.3.3','lm-format-enforcer @ https://github.com/noamgat/lm-format-enforcer/archive/817f944fcc8851917c40300a47f62d1defc3ffc3.zip']
    subprocess.run([sys.executable,'-m','pip','install','-q',*_pins[:-1]],check=True)
    subprocess.run([sys.executable,'-m','pip','install','-q','--force-reinstall','--no-deps',_pins[-1]],check=True)
    subprocess.run(_chk,check=True)
def stage(name,script,args):
    n=len(list(root.glob(name+'.log')))+len(list(root.glob(name+'_retry*.log')))
    with (root/(name+('' if n==0 else f'_retry{{n}}')+'.log')).open('x') as log:
        p=subprocess.Popen([sys.executable,'-u',str(lv/script),*args],cwd=lv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        tail=[]
        for line in p.stdout:
            log.write(line);log.flush();tail=(tail+[line])[-40:]
            if line.startswith(('T44_DONE','REPRO_CHECK')) or line.rstrip().endswith('이미 끝남') or (': ' in line and line.split(': ')[1].split('/')[0].isdigit() and int(line.split(': ')[1].split('/')[0])%50==0):print(name,line.rstrip()[:300],flush=True)
        if p.wait()!=0:
            print(''.join(tail)[-3000:],flush=True); raise RuntimeError(name+' 실패')
    (root/(name+'_DONE')).write_text('complete'); print(name,'complete',flush=True)
errors=[]
try:
    assert sha(d/'manifest.json')=='__MANIFEST_SHA__'
    m=json.loads((d/'manifest.json').read_text())
    lv.mkdir(parents=True,exist_ok=True)
    for n,h in m['sources'].items():
        assert sha(d/n)==h,n; shutil.copy2(d/n,lv/n)
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    for zk,bk in (('e2e_zip','e2e_bundle'),('judge_zip','judge_bundle')):
        assert sha(base/m[zk])==m[zk+'_sha256'],zk
        if not (lv/m[bk]).exists():
            with zipfile.ZipFile(base/m[zk]) as zf: zf.extractall(lv)
    assert sha(lv/m['e2e_bundle']/'summary.json')==m['e2e_summary_sha256']
    assert sha(lv/m['judge_bundle']/'checksums.json')==m['judge_checksums_sha256']
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    for f in ('LAUNCH_FAILED','LAUNCH_DONE'):
        if (root/f).exists(): (root/f).rename(root/(f+'_prev_'+str(len(list(root.glob(f+'_prev_*'))))))
except Exception:
    errors.append('setup\\n'+traceback.format_exc())
if not errors:
    try:
        bn=m['base_name']
        if (root/(bn+'_DONE')).exists(): print(bn,'이미 끝남',flush=True)
        else: stage(bn,'run_e2e_base.py',['--name',bn,'--root',str(root),'--judge-bundle',str(lv/m['judge_bundle']),'--plain-prompt',str(lv/'judge_v4.txt'),'--baseline-answers',str(lv/'baseline_t44_answers.jsonl'),'--e2e-bundle',str(lv/m['e2e_bundle']),'--variant',m['variant']])
    except Exception:
        errors.append('base\\n'+traceback.format_exc()); print(errors[-1],flush=True)
    try:
        name,tr,chk,et=m['t70']
        for ep,info in m['episodes'].items():
            st=name+'_'+ep
            if (root/(st+'_DONE')).exists(): print(st,'이미 끝남',flush=True); continue
            b=lv/m['e2e_bundle']/ep
            assert sha(b/'checksums.json')==info['checksums_sha256'],ep
            out=root/name/ep
            if (out/('t44_'+m['variant'])).exists():
                k=len(list(out.glob('_partial_*'))); (out/('t44_'+m['variant'])).rename(out/f'_partial_{{k}}')
            out.mkdir(parents=True,exist_ok=True)
            stage(st,'run_t44_eval_v2.py',['--stage','t44','--config','base','--name',name,'--arm','control','--train-run',str(base/tr),'--expect-train',et,'--out',str(out),'--variant',m['variant'],'--bundle',str(b),'--checks',str(base/chk),'--expect-groups',json.dumps({{'e2e':info['pairs']}})])
    except Exception:
        errors.append('t70\\n'+traceback.format_exc()); print(errors[-1],flush=True)
root.mkdir(exist_ok=True)
if errors:
    (root/'LAUNCH_FAILED').write_text('\\n\\n'.join(errors)); print('LAUNCH_FAILED',[e.split('\\n')[0] for e in errors],flush=True)
else:
    (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',flush=True)
# GPU 해제·Drive unmount 하지 않음(담당자 지시)
'''
launch = launch.replace("__MANIFEST_SHA__", sha(D / "manifest.json"))
compile(launch, "launch.py", "exec")
(D / "launch.py").write_text(launch)
cell = f'''from pathlib import Path
import hashlib
_p=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1/diagnostics/{TAG}/launch.py')
_c=_p.read_bytes()
assert hashlib.sha256(_c).hexdigest()=='{sha(D / "launch.py")}'
exec(compile(_c,str(_p),'exec'))'''
(D / "notebook_cell.py").write_text(cell)
print(json.dumps({k: v for k, v in manifest.items() if k not in ("sources", "episodes")}, ensure_ascii=False, indent=1))
print("---- notebook cell ----")
print(cell)
