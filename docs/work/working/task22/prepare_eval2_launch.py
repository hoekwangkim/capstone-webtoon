"""B 학습(base_B)이 끝난 뒤 같은 런타임에서 이어 돌릴 launch 패키지를 Drive diagnostics/<tag>/에 만듭니다.
python prepare_eval2_launch.py <t44 bundle_v2 폴더> <tag>      예: tag=t44_eval2_v1

순서(앞 단계가 실패하면 멈춤):
 1. base_B: validation 16쌍 재현 확인(학습 run이 저장한 답과 비교) → 44교시 b_nosheet
 2. sheet(+A, 기존 모델): 44교시 v4_sheet (validation 재현은 2026-11-30 t44_lora_eval_v1에서 통과한 기록을 씀)
 3. A_B(+A+B) 학습(run_synth_train_b --arm sheet --control base_B)
 4. A_B: validation 재현 확인 → 44교시 b_nosheet, b_sheet
- 생성 제약 schema가 질문 형식마다 달라서 로컬 폴더를 둘로 나눕니다(local_b: B schema, local_v4: v4 schema).
- GPU 해제·Drive unmount를 하지 않습니다(담당자 지시).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BV2, TAG = Path(sys.argv[1]).resolve(), sys.argv[2]
T22 = Path(__file__).resolve().parent
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
BTRAIN_D = DR / "diagnostics/b_side_train_a100_v1"
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
bm = json.loads((BTRAIN_D / "manifest.json").read_text())
D.mkdir(parents=True)
sources = {}
for n, h in bm["sources"].items():
    assert sha(BTRAIN_D / n) == h, n
    shutil.copy2(BTRAIN_D / n, D / n)
    sources[n] = h
for n, src in [("run_t44_eval_v2.py", T22 / "run_t44_eval_v2.py"), ("answer_schema_v4.json", T22 / "answer_schema.json")]:
    shutil.copy2(src, D / n)
    sources[n] = sha(D / n)
assert sources["answer_schema.json"] == sha(T22 / "answer_schema_b.json")
tmp = Path(tempfile.mkdtemp())
z = tmp / f"{TAG}_t44_bundle_v2.zip"
subprocess.run(["zip", "-qr", str(z), BV2.name], cwd=BV2.parent, check=True)
shutil.copy2(z, D / z.name)
manifest = {"tag": TAG, "sources": sources, "btrain_manifest_sha256": sha(BTRAIN_D / "manifest.json"),
            "t44_zip": z.name, "t44_zip_sha256": sha(z), "t44_bundle": BV2.name, "t44_checksums_sha256": sha(BV2 / "checksums.json"),
            "plan": "docs/work/working/task_22_stage5_eval2_conditions.md", "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "팀원 PR approve 전 실행(담당자 지시). 결과는 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
launch = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
d=base/'diagnostics/{TAG}'
bd=base/'diagnostics/b_side_train_a100_v1'
broot=base/'runs/b_side_train_a100_v1'
v1root=base/'runs/t44_lora_eval_v1'
a100run=base/'runs/sheet_synth_train_a100_v1'
root=base/'runs/{TAG}'
work=Path('/content/t22/e2/{TAG}'); lb=work/'local_b'; lv=work/'local_v4'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'A100' in _gpu,'A100이 아니면 실행하지 않습니다: '+_gpu
subprocess.run([sys.executable,'-c','import transformers,peft,interegular;from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data;print("env ok")'],check=True)

def stage(name,script,args,cwd):
    with (root/(name+'.log')).open('x') as log:
        p=subprocess.Popen([sys.executable,'-u',str(cwd/script),*args],cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if line.startswith(('VALIDATION_CHECK','T44_DONE','GENERATION_SCORE')) or ('update=' in line and line.split('update=')[1].split('/')[0] in ('6','530','1060','1590','2118')):print(name,line.rstrip()[:300],flush=True)
        if p.wait()!=0:
            print((root/(name+'.log')).read_text()[-3000:],flush=True); raise RuntimeError(name+' 실패')
    (root/(name+'_DONE')).write_text('complete'); print(name,'complete',flush=True)

try:
    assert sha(d/'manifest.json')=='{sha(D / "manifest.json")}'
    m=json.loads((d/'manifest.json').read_text())
    assert sha(bd/'manifest.json')==m['btrain_manifest_sha256']
    bm=json.loads((bd/'manifest.json').read_text())
    assert (broot/'base_B_DONE').exists(), 'base_B 학습이 끝나지 않았습니다'
    for loc in (lb,lv):
        loc.mkdir(parents=True,exist_ok=True)
        for n,h in m['sources'].items():
            assert sha(d/n)==h,n; shutil.copy2(d/n,loc/n)
    shutil.copy2(d/'answer_schema_v4.json',lv/'answer_schema.json')
    # B 학습 bundle(검증 재현·A_B 학습용)
    bz=base/bm['base_zip']; assert sha(bz)==bm['base_zip_sha256']
    pz=bd/bm['patch_zip']; assert sha(pz)==bm['patch_zip_sha256']
    with zipfile.ZipFile(bz) as zf: zf.extractall(lb)
    (lb/bm['base_bundle']).rename(lb/bm['bundle'])
    with zipfile.ZipFile(pz) as zf: zf.extractall(lb)
    assert sha(lb/bm['bundle']/'checksums.json')==bm['bundle_checksums_sha256']
    tz=d/m['t44_zip']; assert sha(tz)==m['t44_zip_sha256']
    for loc in (lb,lv):
        with zipfile.ZipFile(tz) as zf: zf.extractall(loc)
        assert sha(loc/m['t44_bundle']/'checksums.json')==m['t44_checksums_sha256']
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    B=str(lb/bm['bundle']); T=str(lb/m['t44_bundle'])
    # 1. base_B
    stage('base_B_validation','run_t44_eval_v2.py',['--stage','validation','--config','b','--name','base_B','--arm','control','--train-run',str(broot/'base_B'),'--out',str(root/'base_B'),'--dataset',B],lb)
    stage('base_B_t44_b_nosheet','run_t44_eval_v2.py',['--stage','t44','--config','b','--name','base_B','--arm','control','--variant','b_nosheet','--train-run',str(broot/'base_B'),'--out',str(root/'base_B'),'--bundle',T,'--checks',str(root/'base_B'/'validation_check.json')],lb)
    # 2. sheet(+A) + 시트 입력
    (root/'sheet').mkdir(exist_ok=True); shutil.copy2(v1root/'sheet'/'validation_check.json',root/'sheet'/'validation_check_from_v1.json')
    stage('sheet_t44_v4_sheet','run_t44_eval_v2.py',['--stage','t44','--config','base','--name','sheet','--arm','sheet','--variant','v4_sheet','--train-run',str(a100run/'sheet'),'--out',str(root/'sheet'),'--bundle',str(lv/m['t44_bundle']),'--checks',str(root/'sheet'/'validation_check_from_v1.json')],lv)
    # 3. A_B 학습
    if not (broot/'A_B_DONE').exists():
        stage('A_B_train','run_synth_train_b.py',['--dataset',B,'--run',str(broot/'A_B'),'--arm','sheet','--control',str(broot/'base_B')],lb)
        (broot/'A_B_DONE').write_text('complete')
    # 4. A_B
    stage('A_B_validation','run_t44_eval_v2.py',['--stage','validation','--config','b','--name','A_B','--arm','sheet','--train-run',str(broot/'A_B'),'--out',str(root/'A_B'),'--dataset',B],lb)
    for v in ('b_nosheet','b_sheet'):
        stage('A_B_t44_'+v,'run_t44_eval_v2.py',['--stage','t44','--config','b','--name','A_B','--arm','sheet','--variant',v,'--train-run',str(broot/'A_B'),'--out',str(root/'A_B'),'--bundle',T,'--checks',str(root/'A_B'/'validation_check.json')],lb)
    (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',flush=True)
except Exception:
    root.mkdir(exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
# GPU 해제·Drive unmount 하지 않음(담당자 지시)
'''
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
