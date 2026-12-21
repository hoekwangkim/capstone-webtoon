"""검증셋 v2 추가분(32쌍)을 네 모델(control, sheet, base_B, A_B)로 추론하는 launch 패키지를 Drive diagnostics/<tag>/에 만듭니다.
python prepare_val2_launch.py <val_v2 bundle 폴더> <tag>      예: tag=val_v2_eval_v1

- 실행기·소스는 t44_eval2_v1 패키지와 같은 파일(hash 확인)을 씁니다. 생성 설정도 같습니다.
- 각 모델의 validation 16쌍 재현 확인 기록(control·sheet는 t44_lora_eval_v1, base_B·A_B는 t44_eval2_v1)이 통과여야 실행합니다.
- t44_eval2_v1 셀이 끝난 뒤(LAUNCH_DONE) 실행합니다. GPU 해제·Drive unmount를 하지 않습니다.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VB, TAG = Path(sys.argv[1]).resolve(), sys.argv[2]
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
E2 = DR / "diagnostics/t44_eval2_v1"
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
em = json.loads((E2 / "manifest.json").read_text())
D.mkdir(parents=True)
sources = {}
for n, h in em["sources"].items():
    assert sha(E2 / n) == h, n
    if n == "run_t44_eval_v2.py":
        continue
    shutil.copy2(E2 / n, D / n)
    sources[n] = h
# 실행기는 기대 쌍 수 인자(--expect-groups)를 더한 판을 씁니다(생성 호출은 같음).
shutil.copy2(Path(__file__).resolve().parent / "run_t44_eval_v2.py", D / "run_t44_eval_v2.py")
sources["run_t44_eval_v2.py"] = sha(D / "run_t44_eval_v2.py")
tmp = Path(tempfile.mkdtemp())
z = tmp / f"{TAG}_bundle.zip"
subprocess.run(["zip", "-qr", str(z), VB.name], cwd=VB.parent, check=True)
shutil.copy2(z, D / z.name)
manifest = {"tag": TAG, "sources": sources, "zip": z.name, "zip_sha256": sha(z), "bundle": VB.name,
            "bundle_checksums_sha256": sha(VB / "checksums.json"), "pairs": 32,
            "plan": "docs/work/plans/task_22_stage5_val_B_plan.md", "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "팀원 PR approve 전 실행(담당자 지시). 결과는 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
launch = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
d=base/'diagnostics/{TAG}'
root=base/'runs/{TAG}'
work=Path('/content/t22/v2/{TAG}'); lb=work/'local_b'; lv=work/'local_v4'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'A100' in _gpu,'A100이 아니면 실행하지 않습니다: '+_gpu
def stage(name,args,cwd):
    with (root/(name+'.log')).open('x') as log:
        p=subprocess.Popen([sys.executable,'-u',str(cwd/'run_t44_eval_v2.py'),*args],cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if line.startswith('T44_DONE'):print(name,line.rstrip()[:300],flush=True)
        if p.wait()!=0:
            print((root/(name+'.log')).read_text()[-3000:],flush=True); raise RuntimeError(name+' 실패')
    print(name,'complete',flush=True)
try:
    assert sha(d/'manifest.json')=='{sha(D / "manifest.json")}'
    m=json.loads((d/'manifest.json').read_text())
    for loc in (lb,lv):
        loc.mkdir(parents=True,exist_ok=True)
        for n,h in m['sources'].items():
            assert sha(d/n)==h,n; shutil.copy2(d/n,loc/n)
        zp=d/m['zip']; assert sha(zp)==m['zip_sha256']
        with zipfile.ZipFile(zp) as zf: zf.extractall(loc)
        assert sha(loc/m['bundle']/'checksums.json')==m['bundle_checksums_sha256']
    shutil.copy2(d/'answer_schema_v4.json',lv/'answer_schema.json')
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    jobs=[('control','base','control','v4_nosheet',base/'runs/sheet_synth_train_a100_v1/control',base/'runs/t44_lora_eval_v1/control/validation_check.json',lv),
          ('sheet','base','sheet','v4_nosheet',base/'runs/sheet_synth_train_a100_v1/sheet',base/'runs/t44_lora_eval_v1/sheet/validation_check.json',lv),
          ('base_B','b','control','b_nosheet',base/'runs/b_side_train_a100_v1/base_B',base/'runs/t44_eval2_v1/base_B/validation_check.json',lb),
          ('A_B','b','sheet','b_nosheet',base/'runs/b_side_train_a100_v1/A_B',base/'runs/t44_eval2_v1/A_B/validation_check.json',lb)]
    for name,cfg,arm,var,tr,chk,loc in jobs:
        stage(name+'_val2',['--stage','t44','--config',cfg,'--name',name,'--arm',arm,'--variant',var,'--train-run',str(tr),'--out',str(root/name),'--bundle',str(loc/m['bundle']),'--checks',str(chk),'--expect-groups',json.dumps({{'error':16,'nodiff':16}})],loc)
    (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',flush=True)
except Exception:
    root.mkdir(exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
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
