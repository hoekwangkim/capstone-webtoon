"""task_28 S0 평가기 smoke 재실행 패키지(v4)를 Drive diagnostics/<tag>/에 만든다(2026-12-05, `docs/work/plans/task_28_판정개선_plan.md` S0).
왜: t28_s0s2_v3에서 run_fold_eval.py의 VARIABLE_KEYS에 visual_learning_rate가 빠져 lang_visual·lang_visual_vlr0 adapter를
config 비교(assert)에서 거부했다. 학습기 smoke(1 update → 저장)는 통과했으므로 다시 학습하지 않고, 그 adapter로 평가 smoke만 다시 돌린다.
- v3 패키지(diagnostics/t28_s0s2_v3)의 소스·zip을 v3 manifest hash로 확인해 그대로 쓰고, run_fold_eval.py만 고친 것(fold3/)으로 바꾼다.
- 평가 smoke 3개: lang(고친 eval이 기존 통과 경우를 깨지 않는지), lang_visual, lang_visual_vlr0(S9c). 인자는 v3 launch와 같다.
- v3 학습 smoke run의 run.json·adapter 파일 hash를 manifest에 적고 launch에서 다시 확인한다.
- 셋 다 통과하면 LAUNCH_DONE, 아니면 LAUNCH_INCOMPLETE(LAUNCH_STATUS.json). 예외는 LAUNCH_FAILED.
- 한계: smoke adapter는 warmup 첫 update(LR 0)라 lang_visual과 vlr0의 adapter digest가 같다(7503a1a9…). 이 smoke는 config 비교·재로딩·
  validation 재현만 확인하고, vision LoRA 동결(--visual-lr 0)은 확인하지 않는다(그건 trainer 쪽 assert가 본 학습에서 확인).
- GPU 해제·Drive unmount를 하지 않는다(담당자 지시).
쓰는 법: python prepare_task28_smoke_v4.py <tag>
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

TAG = sys.argv[1]
HERE = Path(__file__).resolve().parent
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
COLAB = "/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1"
BASE_TAG = "t28_s0s2_v3"
BASE_MANIFEST_SHA = "10ebdbe2ce03598370b942965adcffb48342e3d08eca3aeb255d16b7b6e38a7d"   # v3 launch.py가 확인한 값
V3, V3R = DR / "diagnostics" / BASE_TAG, DR / "runs" / BASE_TAG
D = DR / "diagnostics" / TAG
SCOPES = ["lang", "lang_visual", "lang_visual_vlr0"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
assert sha(V3 / "manifest.json") == BASE_MANIFEST_SHA
b = json.loads((V3 / "manifest.json").read_text())
for n, h in b["sources"].items():
    assert sha(V3 / n) == h, n
eval_c = [z for z in b["zips"] if z.endswith("_eval_C")]
assert len(eval_c) == 1
zips_needed = [b["train_bundle"], eval_c[0]]
for z in zips_needed:
    assert sha(V3 / b["zips"][z]["zip"]) == b["zips"][z]["zip_sha256"], z

# 고친 평가기: v3와 VARIABLE_KEYS 한 줄(+주석)만 달라야 한다
old, new = (V3 / "run_fold_eval.py").read_text().splitlines(), (HERE / "run_fold_eval.py").read_text().splitlines()
diff = [(i, a, c) for i, (a, c) in enumerate(zip(old, new)) if a != c]
assert len(new) == len(old) + 1 and new[:18] == old[:18] and new[20:] == old[19:], "run_fold_eval.py 변경이 VARIABLE_KEYS 줄만이 아닙니다"
assert new[19] == old[18].replace('"stop_epoch"}', '"stop_epoch", "visual_learning_rate"}') and new[18].startswith("#"), new[18:20]

train_runs = {}
for sc in SCOPES:
    p = (V3R / f"s0_train_smoke_{sc}_DONE").read_text().strip()
    assert p.startswith(COLAB), p
    loc = DR / p[len(COLAB) + 1:]
    r = json.loads((loc / "run.json").read_text())
    ck = r["checkpoints"]["smoke"]
    assert r["status"] == "smoke_complete" and r["arm"] == "control", sc
    train_runs[sc] = {"path": p, "run_json_sha256": sha(loc / "run.json"),
                      "adapter_sha256": sha(loc / ck["adapter"] / "adapter_model.safetensors"),
                      "adapter_rel": f'{ck["adapter"]}/adapter_model.safetensors', "adapter_digest": ck["adapter_digest"],
                      "lora_scope": r["config"]["lora_scope"], "visual_learning_rate": r["config"].get("visual_learning_rate")}

D.mkdir(parents=True)
shutil.copy2(HERE / "run_fold_eval.py", D / "run_fold_eval.py")
manifest = {"tag": TAG, "plan_kind": "s0_eval_smoke_rerun", "base_package": BASE_TAG, "base_manifest_sha256": BASE_MANIFEST_SHA,
            "replaced": {"run_fold_eval.py": sha(D / "run_fold_eval.py")}, "replaced_reason": "VARIABLE_KEYS에 visual_learning_rate 추가(v3 S0 lang_visual 평가 smoke 실패 원인)",
            "zips_needed": zips_needed, "train_runs": train_runs, "scopes": SCOPES,
            "limit": "smoke adapter는 warmup 첫 update(LR 0)라 lang_visual·vlr0 digest가 같음. vision LoRA 동결은 이 smoke로 확인하지 않음",
            "plan": "docs/work/plans/task_28_판정개선_plan.md S0", "gpu_policy": "A100만, 런타임 유지·unmount 안 함",
            "approval_note": "담당자 지시(2026-12-05 「v4 smoke 재실행」). 팀원 approve 전 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
MSHA = sha(D / "manifest.json")

LAUNCH = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('{COLAB}')
d=base/'diagnostics/{TAG}'
v3=base/'diagnostics/{BASE_TAG}'
root=base/'runs/{TAG}'
lv=Path('/content/t22/var/{TAG}')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
_gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'A100' in _gpu,'A100이 아니면 실행하지 않습니다: '+_gpu
_pin_check="""
import importlib.metadata as md
want={{'transformers':'5.22.2','peft':'0.22.0','accelerate':'1.15.0','pillow':'11.3.0','jsonschema':'4.26.0','interegular':'0.3.3'}}
bad={{k:md.version(k) for k in want if md.version(k)!=want[k]}}
assert '817f944fcc8851917c40300a47f62d1defc3ffc3' in md.distribution('lm-format-enforcer').read_text('direct_url.json'),'lmfe'
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
assert not bad,bad
print('env ok pinned')
"""
if subprocess.run([sys.executable,'-c',_pin_check]).returncode!=0:
    _pins=['transformers==5.22.2','peft==0.22.0','accelerate==1.15.0','pillow==11.3.0','jsonschema==4.26.0','interegular==0.3.3','lm-format-enforcer @ https://github.com/noamgat/lm-format-enforcer/archive/817f944fcc8851917c40300a47f62d1defc3ffc3.zip']
    subprocess.run([sys.executable,'-m','pip','install','-q',*_pins[:-1]],check=True)
    subprocess.run([sys.executable,'-m','pip','install','-q','--force-reinstall','--no-deps',_pins[-1]],check=True)
    subprocess.run([sys.executable,'-c',_pin_check],check=True)
SHOW=('SMOKE_DONE','EVAL_DONE','TRAIN_DONE','EPOCH_COMPLETE')
def stage(name,script,make_args):
    done=root/(name+'_DONE')
    if done.exists(): print(name,'이미 완료',done.read_text(),flush=True); return Path(done.read_text())
    (root/name).mkdir(parents=True,exist_ok=True)
    k=1+sum(1 for x in (root/name).iterdir() if x.name.startswith('attempt'))
    att=root/name/f'attempt{{k}}'
    with (root/(name+'.log')).open('a') as log:
        log.write(f'=== {{name}} {{att}}\\n')
        p=subprocess.Popen([sys.executable,'-u',str(lv/script),*make_args(att)],cwd=lv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            log.write(line);log.flush()
            if line.startswith(SHOW):print(name,line.rstrip()[:300],flush=True)
        if p.wait()!=0:
            print((root/(name+'.log')).read_text()[-3000:],flush=True); raise RuntimeError(name+' 실패')
    done.write_text(str(att)); print(name,'complete',att,flush=True); return att
def safe(name,fn):
    try: return fn()
    except Exception:
        (root/(name+'_FAILED')).write_text(traceback.format_exc()); print(name,'실패, 다음 단계로',flush=True); return None
try:
    assert sha(d/'manifest.json')=='{MSHA}'
    m=json.loads((d/'manifest.json').read_text())
    assert sha(v3/'manifest.json')==m['base_manifest_sha256']
    b=json.loads((v3/'manifest.json').read_text())
    lv.mkdir(parents=True,exist_ok=True)
    for n,h in b['sources'].items():
        if n in m['replaced']: continue
        assert sha(v3/n)==h,n; shutil.copy2(v3/n,lv/n)
    for n,h in m['replaced'].items():
        assert sha(d/n)==h,n; shutil.copy2(d/n,lv/n)
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    for bn in m['zips_needed']:
        z=b['zips'][bn]
        assert sha(v3/z['zip'])==z['zip_sha256'],bn
        if not (lv/bn).exists():
            with zipfile.ZipFile(v3/z['zip']) as zf: zf.extractall(lv)
        assert sha(lv/bn/'checksums.json')==z['checksums_sha256'],bn
    root.mkdir(parents=True,exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    B=str(lv/b['train_bundle']); P=b['prompt_sha256']; evC=str(lv/m['zips_needed'][1])
    for sc in m['scopes']:
        t=m['train_runs'][sc]; tr=Path(t['path'])
        def _ev(sc=sc,t=t,tr=tr):
            assert sha(tr/'run.json')==t['run_json_sha256'] and sha(tr/t['adapter_rel'])==t['adapter_sha256'],sc+' 학습 smoke 파일이 패키지 때와 다릅니다'
            stage(f's0_eval_smoke_{{sc}}','run_fold_eval.py',lambda a:['--bundle',evC,'--out',str(a),'--name','smoke_'+sc,'--train-run',str(tr),'--adapter-epoch','smoke','--dataset',B,'--ids',str(lv/'smoke_ids_C.json'),'--expect-n','1','--expect-prompt-sha',P])
        safe('s0_eval_smoke_'+sc,_ev)
    status={{sc:(root/f's0_eval_smoke_{{sc}}_DONE').exists() for sc in m['scopes']}}
    status['complete']=all(status.values())
    (root/'LAUNCH_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=1))
    if status['complete']:
        (root/'LAUNCH_INCOMPLETE').unlink(missing_ok=True); (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',status,flush=True)
    else:
        (root/'LAUNCH_INCOMPLETE').write_text(json.dumps(status,ensure_ascii=False)); print('LAUNCH_INCOMPLETE',status,flush=True)
except Exception:
    root.mkdir(parents=True,exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
# GPU 해제·Drive unmount 하지 않음(담당자 지시)
'''
(D / "launch.py").write_text(LAUNCH)
compile(LAUNCH, "launch.py", "exec")
CELL = f"""from google.colab import drive; drive.mount('/content/drive')
from pathlib import Path
import hashlib
_p=Path('{COLAB}/diagnostics/{TAG}/launch.py')
_c=_p.read_bytes()
assert hashlib.sha256(_c).hexdigest()=='{sha(D / "launch.py")}'
exec(compile(_c,str(_p),'exec'))
"""
(D / "notebook_cell.py").write_text(CELL)
print(json.dumps({"package": str(D), "manifest_sha256": MSHA, "launch_sha256": sha(D / "launch.py"), "replaced": manifest["replaced"],
                  "train_runs": {k: {"digest": v["adapter_digest"][:12], "visual_lr": v["visual_learning_rate"]} for k, v in train_runs.items()}},
                 ensure_ascii=False, indent=1))
