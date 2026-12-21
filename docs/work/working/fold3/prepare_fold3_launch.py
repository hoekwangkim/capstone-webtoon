"""3-fold base 학습·평가 launch 패키지를 Drive diagnostics/<tag>/에 만든다.
fold 순서: C(44교시 회차 전체 시험에 쓸 모델) → A → B. fold마다 (1) run_fold_train.py 학습 (2) validation 16 재현 확인 (3) held-out fold 추론.
- 소스는 seed3_hk_a100_v1 패키지 파일을 hash 확인 뒤 복사하고, run_fold_train.py와 fold별 학습 id 목록을 더한다.
- 학습 설정(CONFIG)·실행기(run_t44_eval_v2.py)는 기존 실험과 같다. 학습 쌍만 fold별로 다르다.
- 한 fold가 실패해도 다음 fold로 넘어간다(FAILED 파일을 남김). 끝난 단계는 _DONE이 있으면 건너뛴다.
- GPU 해제·Drive unmount를 하지 않는다(담당자 지시).
쓰는 법: python prepare_fold3_launch.py <tag> <fold3_v1 폴더>
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

TAG, SRC_DIR = sys.argv[1], Path(sys.argv[2])
HERE = Path(__file__).resolve().parent
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
PKG = DR / "diagnostics/seed3_hk_a100_v1"
D = DR / "diagnostics" / TAG
ORDER = ["C", "A", "B"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
pm = json.loads((PKG / "manifest.json").read_text())
folds = json.loads((SRC_DIR / "folds.json").read_text())
D.mkdir(parents=True)
sources = {}
for n, h in pm["sources"].items():
    assert sha(PKG / n) == h, n
    shutil.copy2(PKG / n, D / n)
    sources[n] = h
shutil.copy2(HERE / "run_fold_train.py", D / "run_fold_train.py")
sources["run_fold_train.py"] = sha(D / "run_fold_train.py")
jobs = []
for F in ORDER:
    d = folds[F]
    n = len(d["train_ids"])
    name = f"train_ids_{F}.json"
    (D / name).write_text(json.dumps({"fold": F, "n_train": n, "train_ids": d["train_ids"]}, ensure_ascii=False))
    sources[name] = sha(D / name)
    jobs.append({"fold": F, "train_ids": name, "expect_train": f"{n},{20 * -(-n // 4)}", "eval_bundle": f"fold3_eval_{F}", "groups": d["groups"]})
zips = {}
with tempfile.TemporaryDirectory() as td:
    for src, nm in [(SRC_DIR / "train_bundle", "fold3_train_bundle")] + [(SRC_DIR / f"eval_{F}", f"fold3_eval_{F}") for F in ORDER]:
        shutil.copytree(src, Path(td) / nm)
        shutil.make_archive(str(D / nm), "zip", root_dir=td, base_dir=nm)
        zips[nm] = {"zip": nm + ".zip", "zip_sha256": sha(D / (nm + ".zip")), "checksums_sha256": sha(src / "checksums.json")}
manifest = {"tag": TAG, "sources": sources, "zips": zips, "train_bundle": "fold3_train_bundle", "jobs": jobs,
            "control": "runs/sheet_synth_train_a100_v1/control",
            "plan": "docs/tech/ADR_데이터_분할.md 결정 8(작품 단위 3-fold), docs/work/working/fold3/",
            "gpu_policy": "A100만, 런타임 유지·unmount 안 함", "approval_note": "담당자 지시(2026-12-03)로 실행. 팀원 approve 전 잠정치."}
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
    if (root/(name+'_DONE')).exists(): print(name,'이미 완료',flush=True); return
    with (root/(name+'.log')).open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',str(lv/script),*args],cwd=lv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if line.startswith(('VALIDATION_CHECK','T44_DONE')) or ('update=' in line and line.split('update=')[1].split('/')[0] in ('6','300','600','900','1200','1260','1320')):print(name,line.rstrip()[:300],flush=True)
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
    for bn,z in m['zips'].items():
        assert sha(d/z['zip'])==z['zip_sha256'],bn
        if not (lv/bn).exists():
            with zipfile.ZipFile(d/z['zip']) as zf: zf.extractall(lv)
        assert sha(lv/bn/'checksums.json')==z['checksums_sha256'],bn
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    B=str(lv/m['train_bundle']); ctrl=base/m['control']
    for j in m['jobs']:
        F=j['fold']; run=root/F/'train'
        try:
            stage(F+'_train','run_fold_train.py',['--dataset',B,'--run',str(run),'--arm','control','--control',str(ctrl),'--allow-gpu',_gpu,'--train-ids',str(lv/j['train_ids'])])
            common=['--config','base','--name','fold'+F,'--arm','control','--train-run',str(run),'--expect-train',j['expect_train']]
            stage(F+'_validation','run_t44_eval_v2.py',['--stage','validation',*common,'--out',str(root/F),'--dataset',B])
            stage(F+'_eval','run_t44_eval_v2.py',['--stage','t44',*common,'--out',str(root/F),'--variant','v4_nosheet','--bundle',str(lv/j['eval_bundle']),'--checks',str(root/F/'validation_check.json'),'--expect-groups',json.dumps(j['groups'])])
        except Exception:
            (root/(F+'_FAILED')).write_text(traceback.format_exc()); print(F,'실패, 다음 fold로',flush=True)
    (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',flush=True)
except Exception:
    root.mkdir(exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
# GPU 해제·Drive unmount 하지 않음(담당자 지시)
'''
launch = launch.replace("__MANIFEST_SHA__", sha(D / "manifest.json"))
(D / "launch.py").write_text(launch)
cell = f'''from google.colab import drive; drive.mount('/content/drive')
from pathlib import Path
import hashlib
_p=Path('/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1/diagnostics/{TAG}/launch.py')
_c=_p.read_bytes()
assert hashlib.sha256(_c).hexdigest()=='{sha(D / "launch.py")}'
exec(compile(_c,str(_p),'exec'))'''
(D / "notebook_cell.py").write_text(cell)
print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, ensure_ascii=False, indent=1))
print("---- notebook cell ----")
print(cell)
