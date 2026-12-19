"""확대 쌍 20개를 기존 LoRA 6개(train422 control·seed2·seed3, train70 s1·s2·s3)로 추론하는 launch 패키지를 Drive diagnostics/<tag>/에 만든다.
task22/prepare_seed3_hk_launch.py를 줄인 것이다. 학습·validation 재현 단계는 없고 추론만 한다.
- 소스는 seed3_hk_a100_v1 패키지와 같은 파일을 hash 확인 뒤 그대로 복사한다(실행기 run_t44_eval_v2.py 포함).
- 재현 확인은 bundle의 z0(기존 그림) 답을 저장된 44교시 답과 로컬에서 비교한다.
- GPU 해제·Drive unmount를 하지 않는다(담당자 지시, 메모리 2026-11-29).
쓰는 법: python prepare_zoom_launch.py <tag> <bundle 폴더>
"""
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

TAG, BUNDLE = sys.argv[1], Path(sys.argv[2])
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
SRC = DR / "diagnostics/seed3_hk_a100_v1"
D = DR / "diagnostics" / TAG
NAME = TAG + "_bundle"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
sm = json.loads((SRC / "manifest.json").read_text())
D.mkdir(parents=True)
for n, h in sm["sources"].items():
    assert sha(SRC / n) == h, n
    shutil.copy2(SRC / n, D / n)
with tempfile.TemporaryDirectory() as td:
    shutil.copytree(BUNDLE, Path(td) / NAME)
    shutil.make_archive(str(D / NAME), "zip", root_dir=td, base_dir=NAME)
with zipfile.ZipFile(D / (NAME + ".zip")) as zf:
    assert NAME + "/checksums.json" in zf.namelist()
groups = json.loads((BUNDLE / "summary.json").read_text())["groups"]
jobs = [["control", "runs/sheet_synth_train_a100_v1/control", "runs/t44_lora_eval_v1/control/validation_check.json", "422,2120"],
        ["seed2", "runs/var_runs_a100_v1/seed2/train", "runs/var_runs_a100_v1/seed2/validation_check.json", "422,2120"],
        ["seed3", "runs/seed3_hk_a100_v1/seed3/train", "runs/seed3_hk_a100_v1/seed3/validation_check.json", "422,2120"],
        ["t70_s1", "runs/stage7_a100_v1/t70_s1/train", "runs/stage7_a100_v1/t70_s1/validation_check.json", "70,360"],
        ["t70_s2", "runs/stage7_a100_v1/t70_s2/train", "runs/stage7_a100_v1/t70_s2/validation_check.json", "70,360"],
        ["t70_s3", "runs/stage7_a100_v1/t70_s3/train", "runs/stage7_a100_v1/t70_s3/validation_check.json", "70,360"]]
for _, tr, chk, _ in jobs:
    assert (DR / tr / "run.json").exists() and (DR / tr / "adapter_epoch20/adapter_model.safetensors").exists(), tr
    assert json.loads((DR / chk).read_text())["passed"], chk
manifest = {"tag": TAG, "sources": sm["sources"], "zip": NAME + ".zip", "zip_sha256": sha(D / (NAME + ".zip")), "bundle": NAME,
            "checksums_sha256": sha(BUNDLE / "checksums.json"), "expect_groups": groups, "jobs": jobs,
            "plan": "docs/work/working/hand_only/남은_오류_5건_원인분석.md 원인 1 확인", "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "담당자 지시(2026-12-03)로 실행. 결과는 잠정치."}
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
    with (root/(name+'.log')).open('x') as log:
        p=subprocess.Popen([sys.executable,'-u',str(lv/script),*args],cwd=lv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if line.startswith('T44_DONE'):print(name,line.rstrip()[:300],flush=True)
        if p.wait()!=0:
            print((root/(name+'.log')).read_text()[-3000:],flush=True); raise RuntimeError(name+' 실패')
    (root/(name+'_DONE')).write_text('complete'); print(name,'complete',flush=True)
try:
    assert sha(d/'manifest.json')=='__MANIFEST_SHA__'
    m=json.loads((d/'manifest.json').read_text())
    lv.mkdir(parents=True,exist_ok=True)
    for n,h in m['sources'].items():
        assert sha(d/n)==h,n; shutil.copy2(d/n,lv/n)
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    assert sha(d/m['zip'])==m['zip_sha256']
    if not (lv/m['bundle']).exists():
        with zipfile.ZipFile(d/m['zip']) as zf: zf.extractall(lv)
    assert sha(lv/m['bundle']/'checksums.json')==m['checksums_sha256']
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    for name,tr,chk,et in m['jobs']:
        if (root/(name+'_zoom_DONE')).exists(): continue
        (root/name).mkdir(parents=True,exist_ok=True)
        stage(name+'_zoom','run_t44_eval_v2.py',['--stage','t44','--config','base','--name',name,'--arm','control','--train-run',str(base/tr),'--expect-train',et,'--out',str(root/name),'--variant','v4_nosheet','--bundle',str(lv/m['bundle']),'--checks',str(base/chk),'--expect-groups',json.dumps(m['expect_groups'])])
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
print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, ensure_ascii=False, indent=1))
print("---- notebook cell ----")
print(cell)
