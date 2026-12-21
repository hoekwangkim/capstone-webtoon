"""stage 8 launch 패키지: 44교시 13회차 자동 쌍 1,486개를 LoRA 모델 하나로 회차별 추론합니다(학습 없음).
계획: docs/work/plans/task_22_stage8_end2end_plan.md
python prepare_stage8_launch.py <tag> <e2e bundle 폴더> [모델 JSON]
- 소스는 stage7_a100_v1 패키지와 같은 파일을 hash 확인 뒤 그대로 씁니다(실행기 run_t44_eval_v2.py 포함, 고치지 않음).
- 회차마다 bundle이 따로이고 stage도 따로입니다. 끝난 회차는 <회차>_DONE이 남아, 끊긴 뒤 같은 셀을 다시 돌리면 남은 회차만 돕니다.
  끊긴 회차의 답 폴더는 지우지 않고 _partial_N으로 옮긴 뒤 그 회차를 처음부터 다시 돕니다(greedy라 같은 답).
- 모델의 validation 재현 확인은 학습 때 만든 validation_check.json을 그대로 씁니다(stage 7 같은 그림 점검과 같은 방식).
- GPU 해제·Drive unmount를 하지 않습니다(담당자 지시).
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

TAG = sys.argv[1]
BUNDLE = Path(sys.argv[2])
# [이름, 학습 run 폴더, validation_check.json, "train 쌍 수,update 수"] — 계획서 「모델 고르기」: train422 seed 20261201
MODEL = json.loads(sys.argv[3]) if len(sys.argv) > 3 else [
    "seed2", "runs/var_runs_a100_v1/seed2/train", "runs/var_runs_a100_v1/seed2/validation_check.json", "422,2120"]
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
S7 = DR / "diagnostics/stage7_a100_v1"
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
assert (DR / MODEL[1] / "run.json").exists() and (DR / MODEL[1] / "adapter_epoch20/adapter_model.safetensors").exists()
check = json.loads((DR / MODEL[2]).read_text())
assert check["passed"] and check.get("name", check["arm"]) == MODEL[0]
summary = json.loads((BUNDLE / "summary.json").read_text())
episodes = {ep: {"pairs": v["pairs"], "checksums_sha256": v["checksums_sha256"]} for ep, v in sorted(summary["episodes"].items())}
assert sum(v["pairs"] for v in episodes.values()) == summary["pairs"] == 1486 and summary["leak_check"]["clean"] and not summary["box_problems"]
for ep, v in episodes.items():
    assert sha(BUNDLE / ep / "checksums.json") == v["checksums_sha256"], ep
s7 = json.loads((S7 / "manifest.json").read_text())
D.mkdir(parents=True)
sources = {}
for n, h in s7["sources"].items():
    assert sha(S7 / n) == h, n
    shutil.copy2(S7 / n, D / n)
    sources[n] = h
BN = "e2e_t44_v1_bundle"
with tempfile.TemporaryDirectory() as td:
    shutil.copytree(BUNDLE, Path(td) / BN)
    shutil.make_archive(str(D / BN), "zip", root_dir=td, base_dir=BN)
with zipfile.ZipFile(D / (BN + ".zip")) as zf:
    assert all(f"{BN}/{ep}/checksums.json" in zf.namelist() for ep in episodes)
manifest = {"tag": TAG, "sources": sources, "model": MODEL,
            "bundle_zip": BN + ".zip", "bundle_zip_sha256": sha(D / (BN + ".zip")), "bundle": BN,
            "bundle_summary_sha256": sha(BUNDLE / "summary.json"), "episodes": episodes, "pairs": summary["pairs"],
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
    n=len(list(root.glob(name+'*.log')))
    with (root/(name+('' if n==0 else f'_retry{{n}}')+'.log')).open('x') as log:
        p=subprocess.Popen([sys.executable,'-u',str(lv/script),*args],cwd=lv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        tail=[]
        for line in p.stdout:
            log.write(line);log.flush();tail=(tail+[line])[-40:]
            if line.startswith('T44_DONE') or (': ' in line and line.split(': ')[1].split('/')[0].isdigit() and int(line.split(': ')[1].split('/')[0])%50==0):print(name,line.rstrip()[:200],flush=True)
        if p.wait()!=0:
            print(''.join(tail)[-3000:],flush=True); raise RuntimeError(name+' 실패')
    (root/(name+'_DONE')).write_text('complete'); print(name,'complete',flush=True)
try:
    assert sha(d/'manifest.json')=='__MANIFEST_SHA__'
    m=json.loads((d/'manifest.json').read_text())
    lv.mkdir(parents=True,exist_ok=True)
    for n,h in m['sources'].items():
        assert sha(d/n)==h,n; shutil.copy2(d/n,lv/n)
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    assert sha(d/m['bundle_zip'])==m['bundle_zip_sha256']
    if not (lv/m['bundle']).exists():
        with zipfile.ZipFile(d/m['bundle_zip']) as zf: zf.extractall(lv)
    assert sha(lv/m['bundle']/'summary.json')==m['bundle_summary_sha256']
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    name,tr,chk,et=m['model']
    for ep,info in m['episodes'].items():
        st=name+'_'+ep
        if (root/(st+'_DONE')).exists(): print(st,'이미 끝남',flush=True); continue
        b=lv/m['bundle']/ep
        assert sha(b/'checksums.json')==info['checksums_sha256'],ep
        out=root/name/ep
        if (out/('t44_'+m['variant'])).exists():
            k=len(list(out.glob('_partial_*'))); (out/('t44_'+m['variant'])).rename(out/f'_partial_{{k}}')
        out.mkdir(parents=True,exist_ok=True)
        stage(st,'run_t44_eval_v2.py',['--stage','t44','--config','base','--name',name,'--arm','control','--train-run',str(base/tr),'--expect-train',et,'--out',str(out),'--variant',m['variant'],'--bundle',str(b),'--checks',str(base/chk),'--expect-groups',json.dumps({{'e2e':info['pairs']}})])
    (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',flush=True)
except Exception:
    root.mkdir(exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
# GPU 해제·Drive unmount 하지 않음(담당자 지시)
'''
launch = launch.replace("__MANIFEST_SHA__", sha(D / "manifest.json"))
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
