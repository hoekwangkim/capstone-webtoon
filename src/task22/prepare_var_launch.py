"""stage 6(실행 편차 seed2, 실제 좌우 절반 half_lr) launch 패키지를 Drive diagnostics/<tag>/에 만듭니다.
python prepare_var_launch.py <tag>      예: tag=var_runs_a100_v1
조건: docs/work/working/task_22_stage6_var_conditions.md
- 소스는 t44_eval2_v1 패키지와 같은 파일(hash 확인)에, 학습기 run_synth_train_var.py·추론기(--expect-train 추가판)·뺄 목록을 더합니다.
- 학습 bundle은 기존 A100 control이 쓴 sft_sheet_synth_v2.zip, 44교시·검증셋 입력은 stage 5 zip을 그대로 씁니다(hash 확인).
- GPU 해제·Drive unmount를 하지 않습니다(담당자 지시).
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

TAG = sys.argv[1]
# 두 번째 인자로 모델 목록(JSON)을 주면 그것만 돌립니다. 없으면 stage 6 첫 실행(half_lr, seed2)과 같습니다.
MODELS = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {
    "half_lr": {"args": ["--drop-ids", "half_lr_drop_ids.json"], "expect_train": "408,2040"},
    "seed2": {"args": ["--order-seed", "20261201"], "expect_train": "422,2120"}}
T22 = Path(__file__).resolve().parent
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
E2, V2, BT = DR / "diagnostics/t44_eval2_v1", DR / "diagnostics/val_v2_eval_v1", DR / "diagnostics/b_side_train_a100_v1"
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
em = json.loads((E2 / "manifest.json").read_text())
vm = json.loads((V2 / "manifest.json").read_text())
bm = json.loads((BT / "manifest.json").read_text())
D.mkdir(parents=True)
sources = {}
for n, h in em["sources"].items():
    assert sha(E2 / n) == h, n
    if n in ("run_t44_eval_v2.py", "answer_schema.json", "run_synth_train_b.py", "b_side_core.py", "judge_v4_b.txt"):
        continue
    shutil.copy2(E2 / n, D / n)
    sources[n] = h
for n in ("run_t44_eval_v2.py", "run_synth_train_var.py", "half_lr_drop_ids.json"):
    shutil.copy2(T22 / n, D / n)
    sources[n] = sha(D / n)
assert sources["answer_schema_v4.json"] == sha(T22 / "answer_schema.json")
for z, src in ((em["t44_zip"], E2), (vm["zip"], V2)):
    shutil.copy2(src / z, D / z)
manifest = {"tag": TAG, "sources": sources,
            "base_zip": bm["base_zip"], "base_zip_sha256": bm["base_zip_sha256"], "base_bundle": bm["base_bundle"],
            "base_checksums_sha256": "b4ff9c7feb412a760404723d4a1493924cfe3e2bc7f9e462f3c5beb20af9341c",
            "t44_zip": em["t44_zip"], "t44_zip_sha256": em["t44_zip_sha256"], "t44_bundle": em["t44_bundle"], "t44_checksums_sha256": em["t44_checksums_sha256"],
            "val_zip": vm["zip"], "val_zip_sha256": vm["zip_sha256"], "val_bundle": vm["bundle"], "val_checksums_sha256": vm["bundle_checksums_sha256"],
            "models": MODELS,
            "plan": "docs/work/working/task_22_stage6_var_conditions.md, docs/work/plans/task_22_stage6_seed3_plan.md", "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "팀원 PR approve 전 실행(담당자 지시). 결과는 잠정치."}
for z, k in ((em["t44_zip"], "t44_zip_sha256"), (vm["zip"], "val_zip_sha256")):
    assert sha(D / z) == manifest[k], z
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
launch = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
d=base/'diagnostics/{TAG}'
root=base/'runs/{TAG}'
ctrl=base/'runs/sheet_synth_train_a100_v1/control'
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
            if line.startswith(('VALIDATION_CHECK','T44_DONE','GENERATION_SCORE')) or ('update=' in line and line.split('update=')[1].split('/')[0] in ('6','510','1020','1530','2034','2118')):print(name,line.rstrip()[:300],flush=True)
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
    for zp,zs,bn,cs in ((base/m['base_zip'],m['base_zip_sha256'],m['base_bundle'],m['base_checksums_sha256']),(d/m['t44_zip'],m['t44_zip_sha256'],m['t44_bundle'],m['t44_checksums_sha256']),(d/m['val_zip'],m['val_zip_sha256'],m['val_bundle'],m['val_checksums_sha256'])):
        assert sha(zp)==zs,zp
        if not (lv/bn).exists():
            with zipfile.ZipFile(zp) as zf: zf.extractall(lv)
        assert sha(lv/bn/'checksums.json')==cs,bn
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    B=str(lv/m['base_bundle'])
    for name,cfg in m['models'].items():
        run=root/name/'train'
        if not (root/(name+'_train_DONE')).exists():
            extra=[a if not a.endswith('.json') else str(lv/a) for a in cfg['args']]
            stage(name+'_train','run_synth_train_var.py',['--dataset',B,'--run',str(run),'--arm','control','--control',str(ctrl),*extra])
        common=['--config','base','--name',name,'--arm','control','--train-run',str(run),'--expect-train',cfg['expect_train']]
        stage(name+'_validation','run_t44_eval_v2.py',['--stage','validation',*common,'--out',str(root/name),'--dataset',B])
        chk=str(root/name/'validation_check.json')
        stage(name+'_t44','run_t44_eval_v2.py',['--stage','t44',*common,'--out',str(root/name),'--variant','v4_nosheet','--bundle',str(lv/m['t44_bundle']),'--checks',chk])
        (root/name/'val2').mkdir(parents=True,exist_ok=True)
        stage(name+'_val2','run_t44_eval_v2.py',['--stage','t44',*common,'--out',str(root/name/'val2'),'--variant','v4_nosheet','--bundle',str(lv/m['val_bundle']),'--checks',chk,'--expect-groups',json.dumps({{'error':16,'nodiff':16}})])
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
