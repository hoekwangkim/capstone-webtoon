"""44교시 LoRA 채점용 Colab launch 패키지를 Drive diagnostics/<tag>/에 만들고 노트북 셀 코드를 출력합니다.
python prepare_t44_eval_launch.py <t44 bundle 폴더> <tag>     예: tag=t44_lora_eval_v1

- 학습 run(sheet_synth_train_a100_v1)의 launch 패키지에 있던 소스를 hash 확인 뒤 그대로 복사하고, run_t44_lora_eval.py만 더합니다.
- launch.py 순서: 패키지 설치(interegular 포함) → hash 검증 → control·sheet validation 16쌍 재현 확인 → 둘 다 통과하면 control·sheet 44교시 63쌍 추론.
- 끝나도 GPU를 해제하지 않습니다(2026-11-29 담당자 지시 "gpu 할당 해제 하지 말고 쭉 가보자"). Drive만 flush합니다. 패키지 설치는 try 밖입니다.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

B, TAG = Path(sys.argv[1]).resolve(), sys.argv[2]
T22 = Path(__file__).resolve().parent
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
TRAIN_TAG = "sheet_synth_train_a100_v1"
D = DR / "diagnostics" / TAG
TRAIN_D = DR / "diagnostics" / TRAIN_TAG
TRAIN_RUN = DR / "runs" / TRAIN_TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
train_manifest = json.loads((TRAIN_D / "manifest.json").read_text())
assert sha(TRAIN_D / train_manifest["zip"]) == train_manifest["zip_sha256"]
D.mkdir(parents=True)
sources = {}
for n, h in train_manifest["sources"].items():  # 학습에 쓴 것과 같은 코드
    assert sha(TRAIN_D / n) == h, n
    shutil.copy2(TRAIN_D / n, D / n)
    sources[n] = h
shutil.copy2(T22 / "run_t44_lora_eval.py", D / "run_t44_lora_eval.py")
sources["run_t44_lora_eval.py"] = sha(D / "run_t44_lora_eval.py")
tmp = Path(tempfile.mkdtemp())
z = tmp / f"{TAG}_bundle.zip"
subprocess.run(["zip", "-qr", str(z), B.name], cwd=B.parent, check=True)
shutil.copy2(z, D / z.name)
arms = {}
for arm in ["control", "sheet"]:
    run = json.loads((TRAIN_RUN / arm / "run.json").read_text())
    arms[arm] = {"run_json_sha256": sha(TRAIN_RUN / arm / "run.json"),
                 "adapter_file_sha256": sha(TRAIN_RUN / arm / "adapter_epoch20/adapter_model.safetensors"),
                 "final_adapter": run["final_adapter"],
                 "validation_answers_sha256": sha(TRAIN_RUN / arm / "validation/answers.jsonl")}
manifest = {"tag": TAG, "sources": sources, "t44_zip": z.name, "t44_zip_sha256": sha(z), "t44_bundle": B.name,
            "t44_bundle_checksums_sha256": sha(B / "checksums.json"),
            "train_tag": TRAIN_TAG, "train_zip": train_manifest["zip"], "train_zip_sha256": train_manifest["zip_sha256"],
            "train_bundle": train_manifest["bundle"], "arms": arms,
            "plan": "docs/work/working/task_22_stage4_t44_test_plan.md",
            "plan_sha256": sha(T22.parents[1] / "docs/work/working/task_22_stage4_t44_test_plan.md"),
            "threshold": None, "training": False,
            "gpu_policy": "A100만 허용, 종료 뒤에도 런타임 유지(담당자 지시 2026-11-29)",
            "approval_note": "팀원 PR approve 전 실행(담당자 결정). 결과는 approve 전까지 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
launch = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
d=base/'diagnostics/{TAG}'
train_d=base/'diagnostics/{TRAIN_TAG}'
train_run=base/'runs/{TRAIN_TAG}'
local=Path('/content/t22/a/b/{TAG}')
local.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=base/'runs/{TAG}'
# 환경 준비: 학습 run과 같은 고정 버전 + interegular(새 A100 런타임에 없어 lmfe import가 실패함, 2026-11-29).
# try 밖에서 실행하므로 여기서 실패하면 GPU를 해제하지 않고 오류만 냅니다(같은 런타임에서 고쳐 다시 실행 가능).
_pins=['transformers==5.22.2','peft==0.22.0','accelerate==1.15.0','pillow==11.3.0','jsonschema==4.26.0','interegular==0.3.3','lm-format-enforcer @ https://github.com/noamgat/lm-format-enforcer/archive/817f944fcc8851917c40300a47f62d1defc3ffc3.zip']
_pip=subprocess.run([sys.executable,'-m','pip','install','-q',*_pins[:-1]],capture_output=True,text=True)
if _pip.returncode==0:
    _pip=subprocess.run([sys.executable,'-m','pip','install','-q','--force-reinstall','--no-deps',_pins[-1]],capture_output=True,text=True)
print(_pip.stdout[-2000:],_pip.stderr[-2000:],flush=True)
assert _pip.returncode==0,'pip 설치 실패'
subprocess.run([sys.executable,'-c','import transformers,peft,accelerate,jsonschema,interegular;from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data;print("env",transformers.__version__,peft.__version__,accelerate.__version__)'],check=True)
_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'A100' in _gpu,'A100이 아니면 실행하지 않습니다: '+_gpu

def run_stage(name,args):
    with (root/(name+'.log')).open('x') as log:
        p=subprocess.Popen([sys.executable,'-u',str(local/'run_t44_lora_eval.py'),*args],cwd=local,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if any(line.startswith(x) for x in ('validation_repro:','t44:','VALIDATION_CHECK','T44_DONE')):print(name,line.rstrip(),flush=True)
        if p.wait()!=0:
            print((root/(name+'.log')).read_text()[-3000:],flush=True)
            raise RuntimeError(name+' 실패 (로그: '+name+'.log)')
    print(name,'complete',flush=True)

try:
    assert sha(d/'manifest.json')=='{sha(D / "manifest.json")}'
    manifest=json.loads((d/'manifest.json').read_text())
    for n,h in manifest['sources'].items():
        assert sha(d/n)==h,n
        shutil.copy2(d/n,local/n)
    for arm,m in manifest['arms'].items():
        assert sha(train_run/arm/'run.json')==m['run_json_sha256'],arm
        assert sha(train_run/arm/'adapter_epoch20/adapter_model.safetensors')==m['adapter_file_sha256'],arm
        assert sha(train_run/arm/'validation/answers.jsonl')==m['validation_answers_sha256'],arm
    for archive,expected in [(d/manifest['t44_zip'],manifest['t44_zip_sha256']),(train_d/manifest['train_zip'],manifest['train_zip_sha256'])]:
        assert sha(archive)==expected,archive.name
        with zipfile.ZipFile(archive) as zf:
            assert all((local/n).resolve().is_relative_to(local) for n in zf.namelist())
            zf.extractall(local)
    assert sha(local/manifest['t44_bundle']/'checksums.json')==manifest['t44_bundle_checksums_sha256']
    root.mkdir(exist_ok=False)
    shutil.copy2(d/'manifest.json',root/'manifest.json')
    (root/'gpu.txt').write_text(_gpu)
    for arm in ['control','sheet']:
        run_stage(arm+'_validation',['--stage','validation','--arm',arm,'--train-run',str(train_run/arm),'--out',str(root/arm),'--dataset',str(local/manifest['train_bundle'])])
    checks=[root/arm/'validation_check.json' for arm in ['control','sheet']]
    gate={{arm:{{k:v for k,v in json.loads(p.read_text()).items() if k!='details'}} for arm,p in zip(['control','sheet'],checks)}}
    (root/'gate.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2))
    print('GATE',json.dumps(gate,ensure_ascii=False),flush=True)
    assert all(g['passed'] for g in gate.values()),'validation 재현 확인 미통과: 44교시 추론을 시작하지 않습니다'
    for arm in ['control','sheet']:
        run_stage(arm+'_t44',['--stage','t44','--arm',arm,'--train-run',str(train_run/arm),'--out',str(root/arm),'--bundle',str(local/manifest['t44_bundle']),'--checks',*map(str,checks)])
    (root/'LAUNCH_DONE').write_text('complete')
    print('LAUNCH_DONE',flush=True)
except Exception:
    root.mkdir(exist_ok=True)
    (root/'LAUNCH_FAILED').write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
finally:
    # GPU는 해제하지 않습니다(담당자 지시 2026-11-29). 결과 파일만 Drive에 반영합니다. 다음 셀에서 drive.mount로 다시 붙이면 됩니다.
    from google.colab import drive
    try:
        drive.flush_and_unmount(timeout_ms=180000)
    except Exception as e:
        print('flush 실패',e,flush=True)
'''
(D / "launch.py").write_text(launch)
cell = f'''from pathlib import Path
import hashlib, subprocess
from google.colab import drive
_g=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
print(_g)
assert 'A100' in _g, 'A100 미할당'
drive.mount('/content/drive')
_p=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1/diagnostics/{TAG}/launch.py')
_c=_p.read_bytes()
assert hashlib.sha256(_c).hexdigest()=='{sha(D / "launch.py")}'
exec(compile(_c,str(_p),'exec'))'''
(D / "notebook_cell.py").write_text(cell)
print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, ensure_ascii=False, indent=1))
print("---- notebook cell ----")
print(cell)
