"""task_28 S9c·S9(vision encoder LoRA와 그 대조군, epoch 7) launch 패키지를 Drive diagnostics/<tag>/에 만든다(2026-12-05, 계획서 S9c·S9).
- 계획서: S9 = --lora-scope lang_visual, S9c = 같은 구성에 --visual-lr 0. 둘 다 20 epoch cosine schedule로 가다 epoch 7에서 멈춤
  (--schedule-epochs 20 --stop-epoch 7 --save-epochs 7). S9는 S9c와 비교하고, S5는 뺐다(2026-12-05 담당자 「S5 빼고 진행」).
- 코드: v3 패키지(diagnostics/t28_s0s2_v3)의 소스·학습기(run_fold_train.py, S0 smoke를 통과한 그 파일)·bundle zip을 v3 manifest hash로 확인해 쓰고,
  평가기만 v4(diagnostics/t28_s0_v4, VARIABLE_KEYS에 visual_learning_rate를 넣은 것)로 바꾼다. v3 평가기는 lang_visual adapter를 거부한다.
- 순서: fold C → A → B. fold마다 S9c 학습 → S9c 평가 → S9 학습(--control S9c run) → S9 평가.
  S9 학습은 --control로 S9c와 initial_adapter·base_sample·GPU·config(VARIABLE_KEYS 밖)·update별 언어 learning rate가 같은지 학습기 안에서 확인한다.
  S9c가 그 fold에서 실패하면 S9는 돌지 않는다(짝이 없으면 해석할 수 없음).
- 학습기 안의 검사(run_fold_train.py v3): S9c는 vision LoRA digest가 처음·checkpoint·끝에서 같아야 하고, S9는 끝에서 달라야 한다.
- 평가: 평가 쌍 전부, S2와 같은 질문(--expect-prompt-sha = 정본). 답은 score_fold3.py가 읽는 <cond>/<F>/t44_v4_nosheet/answers.jsonl에 둔다.
- 단계마다 새 attempt 폴더, 끝난 단계는 건너뛴다(v3·S3·S7과 같음). 두 조건·3 fold 답 수·key가 맞고 run.json 검사가 맞으면 LAUNCH_DONE.
- 만들 때 검사: v3·v4 manifest hash, 학습기 = v3 것, 평가기 = v4 것, fixture(두 조건 폴더 모양 가짜 답)를 score_fold3.py가 fold 셋·286쌍으로 읽음.
- GPU 해제·Drive unmount를 하지 않는다.
쓰는 법: python prepare_task28_s9.py <tag> [fold3_v3 폴더]
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

TAG = sys.argv[1]
SRC_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3")
HERE = Path(__file__).resolve().parent
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
COLAB = "/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1"
BASE_TAG, BASE_MANIFEST_SHA = "t28_s0s2_v3", "10ebdbe2ce03598370b942965adcffb48342e3d08eca3aeb255d16b7b6e38a7d"
EVAL_TAG = "t28_s0_v4"
V3, V4 = DR / "diagnostics" / BASE_TAG, DR / "diagnostics" / EVAL_TAG
D = DR / "diagnostics" / TAG
COND = {"S9c": {"out_dir": "S9c_lora", "extra": ["--visual-lr", "0"], "visual_frozen": True},
        "S9": {"out_dir": "S9_vision", "extra": [], "visual_frozen": False}}
TRAIN_ARGS = ["--arm", "control", "--lora-scope", "lang_visual", "--schedule-epochs", "20", "--stop-epoch", "7", "--save-epochs", "7"]
EPOCH = "7"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jl = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")

assert sha(V3 / "manifest.json") == BASE_MANIFEST_SHA
b = json.loads((V3 / "manifest.json").read_text())
for n, h in b["sources"].items():
    assert sha(V3 / n) == h, n
v4 = json.loads((V4 / "manifest.json").read_text())
assert v4["base_manifest_sha256"] == BASE_MANIFEST_SHA
EVAL_SHA = v4["replaced"]["run_fold_eval.py"]
assert sha(V4 / "run_fold_eval.py") == EVAL_SHA
assert sha(HERE / "run_fold_eval.py") == EVAL_SHA, "로컬 평가기가 v4 것과 다릅니다"
TRAIN_SHA = b["sources"]["run_fold_train.py"]
assert sha(HERE / "run_fold_train.py") == TRAIN_SHA, "로컬 학습기가 S0 smoke를 통과한 v3 것과 다릅니다"
src = (HERE / "run_fold_train.py").read_text()
for need in ("--visual-lr", "--stop-epoch", "--schedule-epochs", "vision LoRA가 바뀌었습니다", "learning rate가 control과 다릅니다"):
    assert need in src, need
FOLDS = b["folds"]
VER = b["train_bundle"].replace("_train_bundle", "")
for F in FOLDS:
    z = b["zips"][f"{VER}_eval_{F}"]
    assert sha(SRC_DIR / f"eval_{F}/checksums.json") == z["checksums_sha256"], F
    assert b["sources"][f"train_ids_{F}.json"] == sha(V3 / f"train_ids_{F}.json")


def fixture_check():
    """두 조건 폴더 모양 가짜 답을 score_fold3.py가 fold 셋·286쌍으로 읽는지."""
    sys.path.insert(0, str(HERE))
    import score_fold3
    dummy = json.dumps({"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음", "근거": "fixture"}, ensure_ascii=False)
    got = {}
    with tempfile.TemporaryDirectory() as td:
        for c, v in COND.items():
            for F in FOLDS:
                p = Path(td) / v["out_dir"] / F / "t44_v4_nosheet"
                p.mkdir(parents=True)
                ids = [r["id"] for r in jl(SRC_DIR / f"eval_{F}/t44.metadata.jsonl")]
                (p / "answers.jsonl").write_text("".join(json.dumps({"key": i, "answer": dummy}, ensure_ascii=False) + "\n" for i in ids))
            out = score_fold3.main(Path(td) / v["out_dir"], SRC_DIR, (), Path(td) / f"{c}.json", expect_n=b["n_total"])
            assert out["folds_scored"] == sorted(FOLDS) and out["n_pairs"] == b["n_total"], out["n_pairs"]
            got[c] = out["n_pairs"]
    return got


FIXTURE = fixture_check()
D.mkdir(parents=True)
manifest = {"tag": TAG, "plan_kind": "s9c_s9_vision_lora", "base_package": BASE_TAG, "base_manifest_sha256": BASE_MANIFEST_SHA,
            "eval_package": EVAL_TAG, "eval_manifest_sha256": sha(V4 / "manifest.json"),
            "runner": {"run_fold_train.py": TRAIN_SHA, "run_fold_eval.py": EVAL_SHA,
                       "note": "학습기는 v3(S0 smoke 통과), 평가기는 v4(lang_visual adapter config 비교 고침)"},
            "conditions": COND, "train_args": TRAIN_ARGS, "adapter_epoch": EPOCH,
            "folds": FOLDS, "n_eval": b["n_eval"], "n_total": b["n_total"], "train_bundle": b["train_bundle"],
            "prompt_sha256": b["prompt_sha256"], "fixture_score_check": FIXTURE,
            "plan": "docs/work/plans/task_28_판정개선_plan.md S9c·S9", "gpu_policy": "A100만, 런타임 해제·unmount 안 함",
            "approval_note": "2026-12-05 담당자 「S5 빼고 진행」. 계획서상 S9 본 학습 전 멈춤 → 실행은 담당자 지시 뒤. 팀원 approve 전 잠정치."}
(D / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
MSHA = sha(D / "manifest.json")

LAUNCH = f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, traceback
base=Path('{COLAB}')
d=base/'diagnostics/{TAG}'
v3=base/'diagnostics/{BASE_TAG}'
v4=base/'diagnostics/{EVAL_TAG}'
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
SHOW=('EVAL_DONE','TRAIN_DONE','EPOCH_COMPLETE')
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
    assert sha(v3/'manifest.json')==m['base_manifest_sha256'] and sha(v4/'manifest.json')==m['eval_manifest_sha256']
    b=json.loads((v3/'manifest.json').read_text())
    lv.mkdir(parents=True,exist_ok=True)
    for n,h in b['sources'].items():
        assert sha(v3/n)==h,n; shutil.copy2(v3/n,lv/n)
    shutil.copy2(v4/'run_fold_eval.py',lv/'run_fold_eval.py')
    assert sha(lv/'run_fold_train.py')==m['runner']['run_fold_train.py'] and sha(lv/'run_fold_eval.py')==m['runner']['run_fold_eval.py']
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    for bn,z in b['zips'].items():
        assert sha(v3/z['zip'])==z['zip_sha256'],bn
        if not (lv/bn).exists():
            with zipfile.ZipFile(v3/z['zip']) as zf: zf.extractall(lv)
        assert sha(lv/bn/'checksums.json')==z['checksums_sha256'],bn
    root.mkdir(parents=True,exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    B=str(lv/m['train_bundle']); P=m['prompt_sha256']; ver=m['train_bundle'].replace('_train_bundle','')
    ev=lambda F:str(lv/f'{{ver}}_eval_{{F}}')
    def train(c,F,control=None):
        extra=list(m['conditions'][c]['extra'])+(['--control',str(control)] if control else [])
        return stage(f'{{c}}_train_{{F}}','run_fold_train.py',lambda a:['--dataset',B,'--run',str(a),'--train-ids',str(lv/f'train_ids_{{F}}.json'),*m['train_args'],*extra])
    def evaluate(c,F,tr):
        a=stage(f'{{c}}_eval_{{F}}','run_fold_eval.py',lambda a:['--bundle',ev(F),'--out',str(a/'t44_v4_nosheet'),'--name',f'{{c}}_{{F}}','--train-run',str(tr),
                 '--adapter-epoch',m['adapter_epoch'],'--dataset',B,'--expect-n',str(m['n_eval'][F]),'--expect-prompt-sha',P])
        link=root/m['conditions'][c]['out_dir']/F/'t44_v4_nosheet'; link.mkdir(parents=True,exist_ok=True)
        for n in ['answers.jsonl','run.json']:
            if (a/'t44_v4_nosheet'/n).exists(): shutil.copy2(a/'t44_v4_nosheet'/n,link/n)
        (link/'source.txt').write_text(str(a)); (link/'train_run.txt').write_text(str(tr))
    # fold마다 S9c 학습 → S9c 평가 → S9 학습(--control S9c) → S9 평가. S9c 학습이 없으면 S9는 돌지 않는다.
    for F in m['folds']:
        trc=safe(f'S9c_train_{{F}}',lambda F=F: train('S9c',F))
        if trc is None: continue
        safe(f'S9c_eval_{{F}}',lambda F=F,trc=trc: evaluate('S9c',F,trc))
        trv=safe(f'S9_train_{{F}}',lambda F=F,trc=trc: train('S9',F,control=trc))
        if trv is not None: safe(f'S9_eval_{{F}}',lambda F=F,trv=trv: evaluate('S9',F,trv))
    def keys_of(p):
        return [json.loads(x)['key'] for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    status={{'answers':{{}},'train':{{}}}}
    for c,v in m['conditions'].items():
        status['answers'][c]={{}}
        for F in m['folds']:
            want=[json.loads(x)['id'] for x in (Path(ev(F))/'t44.metadata.jsonl').read_text().splitlines() if x.strip()]
            got=keys_of(root/v['out_dir']/F/'t44_v4_nosheet'/'answers.jsonl')
            status['answers'][c][F]={{'n':len(got),'want':m['n_eval'][F],'ok':len(got)==len(set(got))==m['n_eval'][F] and set(got)==set(want)}}
    for F in m['folds']:
        r={{}}
        for c in m['conditions']:
            dn=root/f'{{c}}_train_{{F}}_DONE'
            r[c]=json.loads((Path(dn.read_text())/'run.json').read_text()) if dn.exists() else None
        s={{'S9c':r['S9c'] is not None,'S9':r['S9'] is not None}}
        if r['S9c'] and r['S9']:
            a,v_=r['S9c'],r['S9']
            s.update(complete=a['status']==v_['status']=='complete',
                     same_initial_adapter=a['initial_adapter']==v_['initial_adapter'],
                     same_initial_visual=a['initial_visual_adapter']==v_['initial_visual_adapter'],
                     s9c_visual_frozen=a['final_visual_adapter']==a['initial_visual_adapter'],
                     s9_visual_changed=v_['final_visual_adapter']!=v_['initial_visual_adapter'],
                     stop_epoch=[a['config']['stop_epoch'],v_['config']['stop_epoch']],
                     visual_lr=[a['config']['visual_learning_rate'],v_['config']['visual_learning_rate']],
                     gpu=[a['gpu'],v_['gpu']])
            s['ok']=all(s[k] for k in ('complete','same_initial_adapter','same_initial_visual','s9c_visual_frozen','s9_visual_changed')) and s['stop_epoch']==[7,7]
        else:
            s['ok']=False
        status['train'][F]=s
    status['total']={{c:sum(status['answers'][c][F]['n'] for F in m['folds']) for c in m['conditions']}}
    ok=all(status['answers'][c][F]['ok'] for c in m['conditions'] for F in m['folds']) and all(status['train'][F]['ok'] for F in m['folds'])
    status['complete']=ok
    (root/'LAUNCH_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=1))
    if ok:
        assert all(t==m['n_total'] for t in status['total'].values()); (root/'LAUNCH_INCOMPLETE').unlink(missing_ok=True)
        (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',json.dumps(status['total']),flush=True)
    else:
        (root/'LAUNCH_INCOMPLETE').write_text(json.dumps(status,ensure_ascii=False)); print('LAUNCH_INCOMPLETE',json.dumps(status,ensure_ascii=False)[:1500],flush=True)
except Exception:
    root.mkdir(parents=True,exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
# GPU 해제·Drive unmount 하지 않음
'''
compile(LAUNCH, "launch.py", "exec")
(D / "launch.py").write_text(LAUNCH)
LSHA = sha(D / "launch.py")
CELL = (f"from google.colab import drive; drive.mount('/content/drive'); import hashlib; from pathlib import Path; "
        f"_p=Path('{COLAB}/diagnostics/{TAG}/launch.py'); _c=_p.read_bytes(); "
        f"assert hashlib.sha256(_c).hexdigest()=='{LSHA}'; exec(compile(_c,str(_p),'exec'))")
(D / "notebook_cell.py").write_text(CELL)
print(json.dumps({"package": str(D), "manifest_sha256": MSHA, "launch_sha256": LSHA, "fixture": FIXTURE,
                  "runner": {"train": TRAIN_SHA[:12], "eval": EVAL_SHA[:12]}}, ensure_ascii=False, indent=1))
