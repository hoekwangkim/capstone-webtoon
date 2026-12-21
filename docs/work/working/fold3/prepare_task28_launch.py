"""task_28 실험 launch 패키지를 Drive diagnostics/<tag>/에 만든다(`docs/work/plans/task_28_판정개선_plan.md`).
plan s0s2: S0 smoke(adapter 없는 평가기 1쌍, 학습기 lang·lang_visual 1 update → 저장 → 재로딩 → 1쌍 추론) + S2(학습하지 않은 Qwen zero-shot 평가 쌍 전부 + 재현 42쌍).
- 소스: fold3_base_v1 패키지 파일을 hash 확인 뒤 복사하고, 새 run_fold_train.py·run_fold_eval.py와 fold3 bundle(v3 = 286쌍, 2026-12-04)의 학습 id 목록으로 바꾼다.
- 단계마다 새 attempt 폴더(root/<단계>/attemptN)에 쓰고, 끝나면 root/<단계>_DONE에 그 경로를 적는다. 끝난 단계는 건너뛴다.
v3(2026-12-04, 계획서 Codex 검토 6~8라운드 반영, tag t28_s0s2_v3부터):
- adapter 없는 평가기 smoke(s0_zs_smoke)가 실패하면 S2로 가지 않는다(LAUNCH_FAILED). S2와 같은 코드라서.
- 학습기 smoke(lang, lang_visual, lang_visual + --visual-lr 0 = S9c)는 실패해도 S2를 계속한다(S2는 학습 코드를 안 씀). <단계>_FAILED와 완료 표시에 남긴다.
- S2 답은 root/S2_zeroshot/<F>/t44_v4_nosheet/answers.jsonl(score_fold3.py가 읽는 모양)에 둔다. v2는 S2_zeroshot/<F>/answers.jsonl이라 채점기가 못 읽었다.
- LAUNCH_DONE은 smoke 전부 통과, fold별 답 수·key가 평가 쌍과 같음(합 N_TOTAL), 재현 14쌍씩일 때만 쓴다. 아니면 LAUNCH_INCOMPLETE. 상세는 LAUNCH_STATUS.json.
- 패키지를 만들 때 같은 폴더 모양의 fixture(평가 쌍 전부에 「차이 없음」 답)를 score_fold3.py로 채점해 A·B·C·N_TOTAL쌍이 읽히는지 확인한다.
- 패키지 버전이 pin과 다르면 pin으로 설치한다(기존 launcher는 import 성공만 확인했음).
- GPU 해제·Drive unmount를 하지 않는다(담당자 지시).
쓰는 법: python prepare_task28_launch.py <tag> <fold3_v3 폴더> s0s2
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

TAG, SRC_DIR, PLAN = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
assert PLAN == "s0s2", PLAN
HERE = Path(__file__).resolve().parent
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
PKG = DR / "diagnostics/fold3_base_v1"
D = DR / "diagnostics" / TAG
FOLDS = ["C", "A", "B"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")
pm = json.loads((PKG / "manifest.json").read_text())
folds = json.loads((SRC_DIR / "folds.json").read_text())
FM = json.loads((SRC_DIR / "train_bundle/fold3_manifest.json").read_text())
assert FM["dataset_version"] == "fold3_v3" and FM["train_pairs"] == sum(folds[F]["n"] for F in FOLDS), FM["dataset_version"]
VER = FM["dataset_version"].replace("_", "")   # zip·폴더 이름 앞머리(fold3v3)
S2_DIR = "S2_zeroshot"
N_TOTAL = sum(folds[F]["n"] for F in FOLDS)


def fixture_check():
    """launch가 만들 S2 폴더 모양 그대로 가짜 답을 만들어 score_fold3.py가 fold 셋·N_TOTAL쌍을 읽는지 확인한다(GPU 없음)."""
    sys.path.insert(0, str(HERE))
    import score_fold3
    dummy = json.dumps({"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음", "근거": "fixture"}, ensure_ascii=False)
    with tempfile.TemporaryDirectory() as td:
        for F in FOLDS:
            p = Path(td) / S2_DIR / F / "t44_v4_nosheet"
            p.mkdir(parents=True)
            ids = [json.loads(x)["id"] for x in (SRC_DIR / f"eval_{F}/t44.metadata.jsonl").read_text().splitlines() if x.strip()]
            (p / "answers.jsonl").write_text("".join(json.dumps({"key": i, "answer": dummy}, ensure_ascii=False) + "\n" for i in ids))
        out = score_fold3.main(Path(td) / S2_DIR, SRC_DIR, (), Path(td) / "fixture_scores.json", expect_n=N_TOTAL)
    assert out["folds_scored"] == sorted(FOLDS) and out["n_pairs"] == N_TOTAL, out["n_pairs"]
    return {"n_pairs": out["n_pairs"], "folds": out["folds_scored"]}


FIXTURE = fixture_check()
D.mkdir(parents=True)
sources = {}
for n, h in pm["sources"].items():
    if n.startswith("train_ids_") or n == "run_fold_train.py":
        continue
    assert sha(PKG / n) == h, n
    shutil.copy2(PKG / n, D / n)
    sources[n] = h
for n in ["run_fold_train.py", "run_fold_eval.py"]:
    shutil.copy2(HERE / n, D / n)
    sources[n] = sha(D / n)
for F in FOLDS:
    d = folds[F]
    name = f"train_ids_{F}.json"
    (D / name).write_text(json.dumps({"fold": F, "n_train": len(d["train_ids"]), "train_ids": d["train_ids"]}, ensure_ascii=False))
    sources[name] = sha(D / name)

# 질문 정본 hash(judge_v4.txt + ROLE_NOTE, bundle control 입력 그대로). run_fold_eval.prompt_hash와 같은 계산.
hs = set()
for F in FOLDS:
    for x in (SRC_DIR / f"eval_{F}/v4_nosheet/t44.inference.jsonl").read_text().splitlines():
        hs.add(hashlib.sha256(json.dumps(json.loads(x)["messages"][0], ensure_ascii=False, sort_keys=True).encode()).hexdigest())
assert len(hs) == 1
PROMPT_SHA = hs.pop()

# 재현 확인 42쌍: fold마다 오류 7·정상 7, id의 sha256 순서로 고정(정답 내용은 보지 않고 묶음만 씀)
ids = {}
for F in FOLDS:
    meta = [json.loads(x) for x in (SRC_DIR / f"eval_{F}/t44.metadata.jsonl").read_text().splitlines()]
    pick = []
    for g in ("error", "nodiff"):
        pick += sorted([m["id"] for m in meta if m["group"] == g], key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:7]
    ids[f"repro_ids_{F}.json"] = pick
    if F == "C":
        ids["smoke_ids_C.json"] = [pick[-1]]   # 정상 쌍 하나
for n, v in ids.items():
    (D / n).write_text(json.dumps(v, ensure_ascii=False))
    sources[n] = sha(D / n)

zips = {}
with tempfile.TemporaryDirectory() as td:
    for src, nm in [(SRC_DIR / "train_bundle", f"{VER}_train_bundle")] + [(SRC_DIR / f"eval_{F}", f"{VER}_eval_{F}") for F in FOLDS]:
        shutil.copytree(src, Path(td) / nm)
        shutil.make_archive(str(D / nm), "zip", root_dir=td, base_dir=nm)
        zips[nm] = {"zip": nm + ".zip", "zip_sha256": sha(D / (nm + ".zip")), "checksums_sha256": sha(src / "checksums.json")}
n_eval = {F: folds[F]["n"] for F in FOLDS}
manifest = {"tag": TAG, "plan_kind": PLAN, "sources": sources, "zips": zips, "train_bundle": f"{VER}_train_bundle", "prompt_sha256": PROMPT_SHA,
            "dataset_version": FM["dataset_version"], "dataset_manifest": FM,
            "n_eval": n_eval, "n_total": N_TOTAL, "folds": FOLDS, "s2_dir": S2_DIR, "fixture_score_check": FIXTURE,
            "smokes": ["s0_zs_smoke(필수)", "lang", "lang_visual", "lang_visual_vlr0(S9c)"],
            "pins": {"transformers": "5.22.2", "peft": "0.22.0", "accelerate": "1.15.0", "pillow": "11.3.0", "jsonschema": "4.26.0", "interegular": "0.3.3",
                     "lm-format-enforcer": "817f944fcc8851917c40300a47f62d1defc3ffc3"},
            "plan": "docs/work/plans/task_28_판정개선_plan.md S0 smoke + S2",
            "gpu_policy": "A100만, 런타임 유지·unmount 안 함", "approval_note": "담당자 지시(2026-12-03 「일단 돌려」)로 실행. 팀원 approve 전 잠정치."}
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
    root.mkdir(parents=True,exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    B=str(lv/m['train_bundle']); P=m['prompt_sha256']; ev=lambda F:str(lv/f'{VER}_eval_{{F}}')
    # S0-1 adapter 없는 평가기 1쌍. S2와 같은 코드라 실패하면 S2로 가지 않는다(safe 없음 → LAUNCH_FAILED).
    stage('s0_zs_smoke','run_fold_eval.py',lambda a:['--bundle',ev('C'),'--out',str(a),'--name','zs_smoke','--ids',str(lv/'smoke_ids_C.json'),'--expect-n','1','--expect-prompt-sha',P])
    # S0-2·3·4 학습기 smoke(lang, lang_visual, lang_visual+vision LR 0 = S9c) → 저장 → 재로딩 → 1쌍 추론.
    # S2는 학습 코드를 쓰지 않으므로 실패해도 S2는 계속하고, 마지막 완료 표시에서 실패로 남긴다.
    for sc,extra in [('lang',[]),('lang_visual',[]),('lang_visual_vlr0',['--visual-lr','0'])]:
        def _smoke(sc=sc,extra=extra):
            scope='lang' if sc=='lang' else 'lang_visual'
            tr=stage(f's0_train_smoke_{{sc}}','run_fold_train.py',lambda a:['--dataset',B,'--run',str(a),'--arm','control','--train-ids',str(lv/'train_ids_C.json'),'--lora-scope',scope,*extra,'--smoke'])
            stage(f's0_eval_smoke_{{sc}}','run_fold_eval.py',lambda a:['--bundle',ev('C'),'--out',str(a),'--name','smoke_'+sc,'--train-run',str(tr),'--adapter-epoch','smoke','--dataset',B,'--ids',str(lv/'smoke_ids_C.json'),'--expect-n','1','--expect-prompt-sha',P])
        safe('s0_smoke_'+sc,_smoke)
    # S2 zero-shot 평가 쌍 전부. score_fold3.py가 읽는 <runs>/<F>/t44_v4_nosheet/answers.jsonl 모양으로 root/{S2_DIR}에 둔다.
    for F in m['folds']:
        def _zs(F=F):
            a=stage(f's2_zs_{{F}}','run_fold_eval.py',lambda a:['--bundle',ev(F),'--out',str(a/'t44_v4_nosheet'),'--name','zs_'+F,'--expect-n',str(m['n_eval'][F]),'--expect-prompt-sha',P])
            link=root/'{S2_DIR}'/F/'t44_v4_nosheet'; link.mkdir(parents=True,exist_ok=True)
            for n in ['answers.jsonl','run.json']:
                if (a/'t44_v4_nosheet'/n).exists(): shutil.copy2(a/'t44_v4_nosheet'/n,link/n)
            (link/'source.txt').write_text(str(a))
        safe('s2_zs_'+F,_zs)
    # S2 재현 42쌍(같은 입력 다시)
    for F in m['folds']:
        safe(f's2_repro_{{F}}',lambda F=F: stage(f's2_repro_{{F}}','run_fold_eval.py',lambda a:['--bundle',ev(F),'--out',str(a),'--name','repro_'+F,'--ids',str(lv/f'repro_ids_{{F}}.json'),'--expect-n','14','--expect-prompt-sha',P]))
    # 완료 표시: smoke 전부 통과 + fold별 답 수·key가 평가 쌍과 같음 + 재현 14쌍씩일 때만 LAUNCH_DONE. 아니면 LAUNCH_INCOMPLETE.
    def keys_of(p):
        return [json.loads(x)['key'] for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    status={{'smoke':{{}},'s2':{{}},'repro':{{}}}}
    for sc in ['lang','lang_visual','lang_visual_vlr0']:
        status['smoke'][sc]=(root/f's0_eval_smoke_{{sc}}_DONE').exists()
    for F in m['folds']:
        want=[json.loads(x)['id'] for x in (Path(ev(F))/'t44.metadata.jsonl').read_text().splitlines() if x.strip()]
        got=keys_of(root/'{S2_DIR}'/F/'t44_v4_nosheet'/'answers.jsonl')
        status['s2'][F]={{'n':len(got),'want':m['n_eval'][F],'ok':len(got)==len(set(got))==m['n_eval'][F] and set(got)==set(want)}}
        rd=root/f's2_repro_{{F}}_DONE'
        rn=len(keys_of(Path(rd.read_text())/'answers.jsonl')) if rd.exists() else 0
        status['repro'][F]={{'n':rn,'ok':rn==14}}
    ok=all(status['smoke'].values()) and all(v['ok'] for v in status['s2'].values()) and all(v['ok'] for v in status['repro'].values())
    status['complete']=ok; status['s2_total']=sum(v['n'] for v in status['s2'].values())
    (root/'LAUNCH_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=1))
    if ok:
        assert status['s2_total']=={N_TOTAL}; (root/'LAUNCH_INCOMPLETE').unlink(missing_ok=True)
        (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',status,flush=True)
    else:
        (root/'LAUNCH_INCOMPLETE').write_text(json.dumps(status,ensure_ascii=False)); print('LAUNCH_INCOMPLETE',status,flush=True)
except Exception:
    root.mkdir(parents=True,exist_ok=True); (root/'LAUNCH_FAILED').write_text(traceback.format_exc()); print(traceback.format_exc(),flush=True)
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
