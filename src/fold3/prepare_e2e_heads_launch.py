"""44교시 회차 전체 시험(머리 탐지기 포함 쌍 1,614개)을 fold C 모델로 추론하는 launch 패키지를 만든다.
fold3_base_v1 실행이 끝나 runs/fold3_base_v1/C/train(adapter)과 C/validation_check.json이 있어야 돈다.
회차마다 run_t44_eval_v2.py --stage t44를 한 번씩 부른다(task22 stage 8과 같은 방식). 끝난 회차는 건너뛴다.
쓰는 법: python prepare_e2e_heads_launch.py <tag> <bundle 폴더> <fold3 runs tag> [plan 문구]
  회차 넘어 짝(e2e_cross_bundle)에도 쓴다. zip 안 폴더 이름은 bundle 폴더 이름을 따른다.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

TAG, BUNDLE, FOLD_TAG = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
PKG = DR / "diagnostics" / FOLD_TAG
D = DR / "diagnostics" / TAG
NAME = BUNDLE.name
PLAN = sys.argv[4] if len(sys.argv) > 4 else "44교시 회차 전체 시험, fold C 모델 + 머리 탐지기 쌍"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
pm = json.loads((PKG / "manifest.json").read_text())
D.mkdir(parents=True)
for n, h in pm["sources"].items():
    assert sha(PKG / n) == h, n
    shutil.copy2(PKG / n, D / n)
with tempfile.TemporaryDirectory() as td:
    shutil.copytree(BUNDLE, Path(td) / NAME)
    shutil.make_archive(str(D / NAME), "zip", root_dir=td, base_dir=NAME)
summ = json.loads((BUNDLE / "summary.json").read_text())
jobC = next(j for j in pm["jobs"] if j["fold"] == "C")
manifest = {"tag": TAG, "sources": pm["sources"], "zip": NAME + ".zip", "zip_sha256": sha(D / (NAME + ".zip")), "bundle": NAME,
            "episodes": {ep: {"pairs": v["pairs"], "checksums_sha256": v["checksums_sha256"]} for ep, v in summ["episodes"].items()},
            "train_run": f"runs/{FOLD_TAG}/C/train", "check": f"runs/{FOLD_TAG}/C/validation_check.json", "expect_train": jobC["expect_train"],
            "plan": PLAN, "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "담당자 지시(2026-12-03)로 실행. 잠정치."}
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
def stage(name,args):
    if (root/(name+'_DONE')).exists(): print(name,'이미 완료',flush=True); return
    with (root/(name+'.log')).open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',str(lv/'run_t44_eval_v2.py'),*args],cwd=lv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if line.startswith('T44_DONE'):print(name,line.rstrip()[:200],flush=True)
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
    root.mkdir(exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    for ep,e in m['episodes'].items():
        b=lv/m['bundle']/ep
        assert sha(b/'checksums.json')==e['checksums_sha256'],ep
        (root/ep).mkdir(parents=True,exist_ok=True)
        stage('C_'+ep,['--stage','t44','--config','base','--name','foldC','--arm','control','--train-run',str(base/m['train_run']),'--expect-train',m['expect_train'],'--out',str(root/ep),'--variant','v4_nosheet','--bundle',str(b),'--checks',str(base/m['check']),'--expect-groups',json.dumps({{'e2e':e['pairs']}})])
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
print(json.dumps({k: v for k, v in manifest.items() if k not in ("sources", "episodes")}, ensure_ascii=False, indent=1))
