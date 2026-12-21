"""task_28 S7(정답을 쓰지 않는 인물 box crop 286쌍 zero-shot) launch 패키지를 Drive diagnostics/<tag>/에 만든다(2026-12-05, 계획서 S7).
- 입력: build_s7_crop_bundle.py가 만든 crop bundle(기본 fold3_v3_s7crop_matched). 그림만 S2와 다르고 질문 파일은 S2 bundle과 바이트까지 같다.
- S2와 같은 설정: v3 패키지(diagnostics/t28_s0s2_v3)의 소스·run_fold_eval.py를 v3 manifest hash로 확인해 그대로 쓰고,
  S2와 같은 인자(--prompt-file 없음, --expect-prompt-sha = S2 정본 hash)로 돈다. 바뀌는 것은 --bundle 하나뿐이다.
- 만들 때 검사:
  ① 로컬 fold3_v3 eval checksums = v3 zip 기록(같은 쌍·같은 질문 파일을 기준으로 만들었는지), crop bundle의 질문 파일 = fold3_v3 것(바이트), id 순서 같음.
  ② crop bundle checksums = crop manifest 기록(만든 뒤 안 바뀜), prompt_sha256 = v3 정본.
  ③ v3 run_fold_eval.load_bundle로 crop bundle 3 fold를 다 읽고 prompt hash = 정본(그림 pixel hash 검사 포함).
  ④ launch가 만들 S7_crop/<F>/t44_v4_nosheet 모양의 가짜 답을 score_fold3.py가 fold 셋·286쌍으로 읽는다.
- 실행: C → A → B. 단계마다 새 attempt 폴더, 끝난 단계는 건너뛴다(v3·S3와 같음). 3 fold 답 수·key가 맞으면 LAUNCH_DONE, 아니면 LAUNCH_INCOMPLETE.
- GPU 해제·Drive unmount를 하지 않는다.
쓰는 법: python prepare_task28_s7.py <tag> [crop bundle 폴더] [fold3_v3 폴더]
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

TAG = sys.argv[1]
CROP = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3_s7crop_matched")
SRC_DIR = Path(sys.argv[3] if len(sys.argv) > 3 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3")
HERE = Path(__file__).resolve().parent
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
COLAB = "/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1"
BASE_TAG = "t28_s0s2_v3"
BASE_MANIFEST_SHA = "10ebdbe2ce03598370b942965adcffb48342e3d08eca3aeb255d16b7b6e38a7d"
V3 = DR / "diagnostics" / BASE_TAG
D = DR / "diagnostics" / TAG
OUT_DIR = "S7_crop"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jl = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")

assert sha(V3 / "manifest.json") == BASE_MANIFEST_SHA
b = json.loads((V3 / "manifest.json").read_text())
for n, h in b["sources"].items():
    assert sha(V3 / n) == h, n
FOLDS = b["folds"]
VER = b["train_bundle"].replace("_train_bundle", "")
cm = json.loads((CROP / "s7_crop_manifest.json").read_text())

# ① 같은 쌍·같은 질문 파일
for F in FOLDS:
    z = b["zips"][f"{VER}_eval_{F}"]
    assert sha(SRC_DIR / f"eval_{F}/checksums.json") == z["checksums_sha256"], F
    assert sha(CROP / f"eval_{F}/v4_nosheet/t44.inference.jsonl") == sha(SRC_DIR / f"eval_{F}/v4_nosheet/t44.inference.jsonl"), F
    assert [r["id"] for r in jl(CROP / f"eval_{F}/t44.metadata.jsonl")] == [r["id"] for r in jl(SRC_DIR / f"eval_{F}/t44.metadata.jsonl")], F
# ② 만든 뒤 안 바뀜, 정본 hash
for F in FOLDS:
    assert sha(CROP / f"eval_{F}/checksums.json") == cm["eval_checksums_sha256"][F], F
assert cm["prompt_sha256"] == b["prompt_sha256"] and cm["n_pairs"] == b["n_total"]
# ③ 평가기로 읽기
sys.path.insert(0, str(V3))
import run_fold_eval as rfe  # noqa: E402
assert sha(Path(rfe.__file__)) == b["sources"]["run_fold_eval.py"]
for F in FOLDS:
    rows, missing = rfe.load_bundle(CROP / f"eval_{F}")
    assert not missing and len(rows) == b["n_eval"][F] and rfe.prompt_hash(rows) == b["prompt_sha256"], F
    del rows


def fixture_check():
    """④ S7_crop/<F>/t44_v4_nosheet 모양 가짜 답을 score_fold3.py가 fold 셋·286쌍으로 읽는지."""
    sys.path.insert(0, str(HERE))
    import score_fold3
    dummy = json.dumps({"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음", "근거": "fixture"}, ensure_ascii=False)
    with tempfile.TemporaryDirectory() as td:
        for F in FOLDS:
            p = Path(td) / OUT_DIR / F / "t44_v4_nosheet"
            p.mkdir(parents=True)
            ids = [r["id"] for r in jl(SRC_DIR / f"eval_{F}/t44.metadata.jsonl")]
            (p / "answers.jsonl").write_text("".join(json.dumps({"key": i, "answer": dummy}, ensure_ascii=False) + "\n" for i in ids))
        out = score_fold3.main(Path(td) / OUT_DIR, SRC_DIR, (), Path(td) / "fixture.json", expect_n=b["n_total"])
        assert out["folds_scored"] == sorted(FOLDS) and out["n_pairs"] == b["n_total"], out["n_pairs"]
        return out["n_pairs"]


FIXTURE = fixture_check()
D.mkdir(parents=True)
zips = {}
with tempfile.TemporaryDirectory() as td:
    for F in FOLDS:
        nm = f"s7crop_eval_{F}"
        shutil.copytree(CROP / f"eval_{F}", Path(td) / nm)
        shutil.make_archive(str(D / nm), "zip", root_dir=td, base_dir=nm)
        zips[nm] = {"zip": nm + ".zip", "zip_sha256": sha(D / (nm + ".zip")), "checksums_sha256": sha(CROP / f"eval_{F}/checksums.json")}
files = {}
for n in ("s7_crop_manifest.json", "s7_crop_stats.json"):
    shutil.copy2(CROP / n, D / n)
    files[n] = sha(D / n)
manifest = {"tag": TAG, "plan_kind": "s7_person_crop", "base_package": BASE_TAG, "base_manifest_sha256": BASE_MANIFEST_SHA,
            "runner": {"run_fold_eval.py": b["sources"]["run_fold_eval.py"], "note": "v3 그대로(S2와 같은 코드·같은 인자, --bundle만 다름)"},
            "crop": {k: cm[k] for k in ("dataset_version", "mode", "margin_per_side", "outline", "resample", "builder_sha256", "input_crop_sha256",
                                        "view_vs_s2_mad_max", "hk_match_mad_max", "fallback_from_s2_render")},
            "zips": zips, "files": files, "folds": FOLDS, "n_eval": b["n_eval"], "n_total": b["n_total"],
            "prompt_sha256": b["prompt_sha256"], "fixture_score_check": FIXTURE, "out_dir": OUT_DIR,
            "plan": "docs/work/plans/task_28_판정개선_plan.md S7", "gpu_policy": "A100만, 런타임 해제·unmount 안 함",
            "approval_note": "준비만 함(2026-12-05 담당자 「그렇게 진행해」: S7은 GPU 없이 준비까지). 실행은 담당자가 crop 방식을 확인한 뒤. 팀원 approve 전 잠정치."}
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
SHOW=('EVAL_DONE',)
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
        assert sha(v3/n)==h,n; shutil.copy2(v3/n,lv/n)
    assert sha(lv/'run_fold_eval.py')==m['runner']['run_fold_eval.py']
    for n,h in m['files'].items():
        assert sha(d/n)==h,n
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    for bn,z in m['zips'].items():
        assert sha(d/z['zip'])==z['zip_sha256'],bn
        if not (lv/bn).exists():
            with zipfile.ZipFile(d/z['zip']) as zf: zf.extractall(lv)
        assert sha(lv/bn/'checksums.json')==z['checksums_sha256'],bn
    root.mkdir(parents=True,exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    ev=lambda F:str(lv/f's7crop_eval_{{F}}')
    # S2와 같은 인자, --bundle만 crop bundle. 질문 hash는 run_fold_eval이 모델을 올리기 전에 확인한다(--expect-prompt-sha).
    for F in m['folds']:
        def _run(F=F):
            a=stage(f's7_crop_{{F}}','run_fold_eval.py',lambda a:['--bundle',ev(F),'--out',str(a/'t44_v4_nosheet'),'--name','s7crop_'+F,'--expect-n',str(m['n_eval'][F]),'--expect-prompt-sha',m['prompt_sha256']])
            link=root/m['out_dir']/F/'t44_v4_nosheet'; link.mkdir(parents=True,exist_ok=True)
            for n in ['answers.jsonl','run.json']:
                if (a/'t44_v4_nosheet'/n).exists(): shutil.copy2(a/'t44_v4_nosheet'/n,link/n)
            (link/'source.txt').write_text(str(a))
        safe(f's7_crop_{{F}}',_run)
    def keys_of(p):
        return [json.loads(x)['key'] for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    status={{}}
    for F in m['folds']:
        want=[json.loads(x)['id'] for x in (Path(ev(F))/'t44.metadata.jsonl').read_text().splitlines() if x.strip()]
        got=keys_of(root/m['out_dir']/F/'t44_v4_nosheet'/'answers.jsonl')
        status[F]={{'n':len(got),'want':m['n_eval'][F],'ok':len(got)==len(set(got))==m['n_eval'][F] and set(got)==set(want)}}
    status['total']=sum(status[F]['n'] for F in m['folds'])
    ok=all(status[F]['ok'] for F in m['folds'])
    status['complete']=ok
    (root/'LAUNCH_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=1))
    if ok:
        assert status['total']==m['n_total']; (root/'LAUNCH_INCOMPLETE').unlink(missing_ok=True)
        (root/'LAUNCH_DONE').write_text('complete'); print('LAUNCH_DONE',status,flush=True)
    else:
        (root/'LAUNCH_INCOMPLETE').write_text(json.dumps(status,ensure_ascii=False)); print('LAUNCH_INCOMPLETE',status,flush=True)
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
                  "zips": {k: v["zip_sha256"][:12] for k, v in zips.items()}, "runner": b["sources"]["run_fold_eval.py"][:12]},
                 ensure_ascii=False, indent=1))
