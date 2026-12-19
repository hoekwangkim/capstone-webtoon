"""B 학습 Colab launch 패키지를 Drive diagnostics/<tag>/에 만듭니다.
python prepare_b_train_launch.py <sft_sheet_synth_v2_b 폴더> <tag> <arms: control 또는 control,sheet>

- 학습 bundle 원본 zip(diagnostics/sheet_synth_train_a100_v1/sft_sheet_synth_v2.zip)은 Drive에 있는 것을 hash 확인 뒤 다시 쓰고,
  B에서 바뀐 파일만 patch zip으로 올립니다. 풀고 나서 load_sheet_bundle이 전체 checksum을 다시 검사합니다.
- 소스는 학습 run 패키지와 같은 파일(hash 확인) + run_synth_train_b.py, b_side_core.py. answer_schema.json은 B schema로 바꿉니다
  (output_protocol이 같은 폴더의 answer_schema.json으로 생성 제약을 겁니다).
- GPU를 해제하지 않고, Drive도 unmount하지 않습니다(담당자 지시 2026-11-29·11-30).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

B, TAG, ARMS = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3].split(",")
assert ARMS in (["control"], ["sheet"], ["control", "sheet"])
T22 = Path(__file__).resolve().parent
DR = Path(os.environ.get("T22_DRIVE_ROOT", "/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1"))
TRAIN_D = DR / "diagnostics/sheet_synth_train_a100_v1"
SRC = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_sheet_synth_v2")
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
tm = json.loads((TRAIN_D / "manifest.json").read_text())
assert sha(TRAIN_D / tm["zip"]) == tm["zip_sha256"] and tm["bundle"] == SRC.name
D.mkdir(parents=True)
sources = {}
for n, h in tm["sources"].items():
    assert sha(TRAIN_D / n) == h, n
    if n == "answer_schema.json":
        continue
    shutil.copy2(TRAIN_D / n, D / n)
    sources[n] = h
for n, src in [("answer_schema.json", T22 / "answer_schema_b.json"), ("judge_v4_b.txt", T22 / "judge_v4_b.txt"),
               ("run_synth_train_b.py", T22 / "run_synth_train_b.py"), ("b_side_core.py", T22 / "b_side_core.py")]:
    shutil.copy2(src, D / n)
    sources[n] = sha(D / n)
assert sources["answer_schema.json"] == sha(B / "base/answer_schema.json")
# B에서 바뀐 파일만 patch로
changed = [p.relative_to(B).as_posix() for p in sorted(B.rglob("*")) if p.is_file()
           and (not (SRC / p.relative_to(B)).exists() or sha(p) != sha(SRC / p.relative_to(B)))]
tmp = Path(tempfile.mkdtemp())
z = tmp / f"{B.name}_patch.zip"
subprocess.run(["zip", "-q", str(z), *[f"{B.name}/{c}" for c in changed]], cwd=B.parent, check=True)
shutil.copy2(z, D / z.name)
manifest = {"tag": TAG, "arms": ARMS, "sources": sources, "base_zip": f"diagnostics/sheet_synth_train_a100_v1/{tm['zip']}",
            "base_zip_sha256": tm["zip_sha256"], "base_bundle": SRC.name, "patch_zip": z.name, "patch_zip_sha256": sha(z),
            "patch_files": changed, "bundle": B.name, "bundle_checksums_sha256": sha(B / "checksums.json"),
            "train_examples": 422, "validation_examples": 16, "epoch": 20, "updates_per_arm": 2120,
            "config_same_as": "run_synth_train.CONFIG + decision_fields(쪽 두 칸 포함) + b_side_fields",
            "decision": "docs/adr/2026-11-30-b-side-fields-format.md", "plan": "docs/work/plans/task_22_stage5_val_B_plan.md",
            "gpu_policy": "A100만, 끝나도 런타임 유지·Drive unmount 안 함(담당자 지시)",
            "approval_note": "팀원 PR approve 전 실행(담당자 지시 2026-11-30 「approve 대기 집어치워」). 결과는 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
launch = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1')
d=base/'diagnostics/{TAG}'
local=Path('/content/t22/b/{TAG}')
local.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=base/'runs/{TAG}'
_pins=['transformers==5.22.2','peft==0.22.0','accelerate==1.15.0','pillow==11.3.0','jsonschema==4.26.0','interegular==0.3.3','lm-format-enforcer @ https://github.com/noamgat/lm-format-enforcer/archive/817f944fcc8851917c40300a47f62d1defc3ffc3.zip']
_pip=subprocess.run([sys.executable,'-m','pip','install','-q',*_pins[:-1]],capture_output=True,text=True)
if _pip.returncode==0:
    _pip=subprocess.run([sys.executable,'-m','pip','install','-q','--force-reinstall','--no-deps',_pins[-1]],capture_output=True,text=True)
print(_pip.stdout[-1500:],_pip.stderr[-1500:],flush=True)
assert _pip.returncode==0,'pip 설치 실패'
subprocess.run([sys.executable,'-c','import transformers,peft,interegular;from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data;print("env ok",transformers.__version__,peft.__version__)'],check=True)
_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'A100' in _gpu,'A100이 아니면 실행하지 않습니다: '+_gpu
try:
    assert sha(d/'manifest.json')=='{sha(D / "manifest.json")}'
    m=json.loads((d/'manifest.json').read_text())
    for n,h in m['sources'].items():
        assert sha(d/n)==h,n
        shutil.copy2(d/n,local/n)
    bz=base/m['base_zip']; assert sha(bz)==m['base_zip_sha256']
    pz=d/m['patch_zip']; assert sha(pz)==m['patch_zip_sha256']
    if not (local/m['bundle']).exists():
        with zipfile.ZipFile(bz) as zf:
            assert all((local/n).resolve().is_relative_to(local) for n in zf.namelist()); zf.extractall(local)
        (local/m['base_bundle']).rename(local/m['bundle'])
        with zipfile.ZipFile(pz) as zf:
            assert sorted(n for n in zf.namelist() if not n.endswith('/'))==sorted(m['bundle']+'/'+c for c in m['patch_files']); zf.extractall(local)
    assert sha(local/m['bundle']/'checksums.json')==m['bundle_checksums_sha256']
    root.mkdir(exist_ok=True)
    shutil.copy2(d/'manifest.json',root/'manifest.json')
    (root/'gpu.txt').write_text(_gpu)
    for arm in m['arms']:
        name={{'control':'base_B','sheet':'A_B'}}[arm]
        args=[sys.executable,'-u',str(local/'run_synth_train_b.py'),'--dataset',str(local/m['bundle']),'--run',str(root/name),'--arm',arm]
        if arm=='sheet' and (root/'base_B'/'run.json').exists():args+=['--control',str(root/'base_B')]
        with (root/(name+'.log')).open('x') as log:
            p=subprocess.Popen(args,cwd=local,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in p.stdout:
                log.write(line);log.flush()
                if line.startswith(('GENERATION_SCORE','validation:')) or ('update=' in line and line.split('update=')[1].split('/')[0] in ('6','530','1060','1590','2118')):print(name,line.rstrip()[:300],flush=True)
            if p.wait()!=0:
                print((root/(name+'.log')).read_text()[-3000:],flush=True); raise RuntimeError(name+' 실패')
        (root/(name+'_DONE')).write_text('complete'); print(name,'complete',flush=True)
    print('LAUNCH_DONE',flush=True)
except Exception:
    root.mkdir(exist_ok=True)
    (root/'LAUNCH_FAILED').write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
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
print(json.dumps({k: v for k, v in manifest.items() if k not in ("sources",)}, ensure_ascii=False, indent=1)[:2500])
print("---- notebook cell ----")
print(cell)
