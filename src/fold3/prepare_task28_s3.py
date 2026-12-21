"""task_28 S3(base model 프롬프트 후보 2개 zero-shot) launch 패키지를 Drive diagnostics/<tag>/에 만든다(2026-12-05, `docs/work/plans/task_28_판정개선_plan.md` S3).
- 후보: fold3/s3_prompts/의 cand1_order·cand2_same_spot v2(2026-12-05 담당자 확정, `docs/work/working/task_28_판정개선_stage_S2b.md`).
- S2와 같은 쌍·같은 설정: v3 패키지(diagnostics/t28_s0s2_v3)의 소스·eval zip을 v3 manifest hash로 확인해 그대로 쓴다. run_fold_eval.py도 v3 그대로다
  (S2를 돌린 코드. 고친 VARIABLE_KEYS 줄은 --train-run이 있을 때만 쓰이므로 zero-shot에는 영향 없음). 바뀌는 것은 --prompt-file 하나뿐이다.
- 만들 때 검사:
  ① 로컬 fold3_v3 bundle의 eval checksums가 v3 zip 기록과 같다(후보 prompt hash를 같은 입력으로 계산했는지).
  ② make_s3_prompts.py를 다시 돌려 manifest가 글자까지 그대로다(정본 복원·고정 줄·전제 문구 검사를 지금 파일로 다시 통과).
  ③ 정본 prompt_sha256 = v3 manifest prompt_sha256(S2 기준선과 같은 정본), 후보 파일 hash = s3_prompts manifest.
  ④ launch가 만들 S3_<후보>/<F>/t44_v4_nosheet 모양의 가짜 답을 score_fold3.py가 fold 셋·286쌍으로 읽는다.
- 실행 순서: cand1_order(C·A·B) → cand2_same_spot(C·A·B). unit이 모자라 중간에 끊겨도 앞 후보는 온전히 남도록 후보 단위로 돈다.
- 재현 확인은 하지 않는다(S2에서 42/42 같음). 단계마다 새 attempt 폴더, 끝난 단계는 건너뛴다(v3와 같음).
- 6개 단계가 모두 답 수·key가 평가 쌍과 같으면 LAUNCH_DONE, 아니면 LAUNCH_INCOMPLETE(LAUNCH_STATUS.json). 예외는 LAUNCH_FAILED.
- GPU 해제·Drive unmount를 하지 않는다.
쓰는 법: python prepare_task28_s3.py <tag> [fold3_v3 폴더]
"""
import hashlib
import json
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path

TAG = sys.argv[1]
SRC_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3")
HERE = Path(__file__).resolve().parent
SP = HERE / "s3_prompts"
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
COLAB = "/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1"
BASE_TAG = "t28_s0s2_v3"
BASE_MANIFEST_SHA = "10ebdbe2ce03598370b942965adcffb48342e3d08eca3aeb255d16b7b6e38a7d"
V3 = DR / "diagnostics" / BASE_TAG
D = DR / "diagnostics" / TAG
CANDS = ["cand1_order", "cand2_same_spot"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")

assert sha(V3 / "manifest.json") == BASE_MANIFEST_SHA
b = json.loads((V3 / "manifest.json").read_text())
for n, h in b["sources"].items():
    assert sha(V3 / n) == h, n
FOLDS = b["folds"]
VER = b["train_bundle"].replace("_train_bundle", "")
zips_needed = [f"{VER}_eval_{F}" for F in FOLDS]
for z in zips_needed:
    assert sha(V3 / b["zips"][z]["zip"]) == b["zips"][z]["zip_sha256"], z
    # ① 로컬 bundle = v3 zip 안의 bundle
    assert sha(SRC_DIR / f"eval_{z[-1]}" / "checksums.json") == b["zips"][z]["checksums_sha256"], z

# ② 후보 파일을 지금 상태로 다시 만들어 manifest가 그대로인지(검사 3개 다시 통과)
before = (SP / "manifest.json").read_bytes()
subprocess.run([sys.executable, str(SP / "make_s3_prompts.py"), str(SRC_DIR)], check=True, capture_output=True)
assert (SP / "manifest.json").read_bytes() == before, "make_s3_prompts.py를 다시 돌리니 manifest가 바뀌었습니다"
sm = json.loads(before)
assert sm["edits_sha256"] == sha(SP / "edits.json")
# ③ 정본 = S2 정본, 후보 파일 hash
assert sm["canonical"]["prompt_sha256"] == b["prompt_sha256"], "후보의 정본이 S2 정본과 다릅니다"
cands = {}
for c in CANDS:
    e = sm["candidates"][c]
    assert sha(SP / e["file"]) == e["text_sha256"] == hashlib.sha256((SP / e["file"]).read_text(encoding="utf-8").encode()).hexdigest(), c
    cands[c] = {"file": e["file"], "text_sha256": e["text_sha256"], "prompt_sha256": e["prompt_sha256"], "aim": e["aim"],
                "diff": e["diff"], "chars_added": e["chars_added"]}
assert len({v["prompt_sha256"] for v in cands.values()} | {b["prompt_sha256"]}) == 3


def fixture_check():
    """④ launch가 만들 S3_<후보> 폴더 모양 그대로 가짜 답을 만들어 score_fold3.py가 fold 셋·286쌍을 읽는지 확인한다."""
    sys.path.insert(0, str(HERE))
    import score_fold3
    dummy = json.dumps({"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음", "근거": "fixture"}, ensure_ascii=False)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for c in CANDS:
            for F in FOLDS:
                p = Path(td) / f"S3_{c}" / F / "t44_v4_nosheet"
                p.mkdir(parents=True)
                ids = [json.loads(x)["id"] for x in (SRC_DIR / f"eval_{F}/t44.metadata.jsonl").read_text().splitlines() if x.strip()]
                (p / "answers.jsonl").write_text("".join(json.dumps({"key": i, "answer": dummy}, ensure_ascii=False) + "\n" for i in ids))
            out = score_fold3.main(Path(td) / f"S3_{c}", SRC_DIR, (), Path(td) / f"fixture_{c}.json", expect_n=b["n_total"])
            assert out["folds_scored"] == sorted(FOLDS) and out["n_pairs"] == b["n_total"], (c, out["n_pairs"])
            res[c] = out["n_pairs"]
    return res


FIXTURE = fixture_check()
D.mkdir(parents=True)
files = {}
for c in CANDS:
    for n in (cands[c]["file"], cands[c]["diff"]):
        shutil.copy2(SP / n, D / n)
        files[n] = sha(D / n)
for n, dst in [("edits.json", "s3_edits.json"), ("manifest.json", "s3_prompts_manifest.json"), ("canonical.txt", "canonical.txt")]:
    shutil.copy2(SP / n, D / dst)
    files[dst] = sha(D / dst)
manifest = {"tag": TAG, "plan_kind": "s3_prompt_candidates", "base_package": BASE_TAG, "base_manifest_sha256": BASE_MANIFEST_SHA,
            "runner": {"run_fold_eval.py": b["sources"]["run_fold_eval.py"], "note": "v3 그대로(S2와 같은 코드)"},
            "zips_needed": zips_needed, "files": files, "candidates": cands, "order": CANDS, "folds": FOLDS,
            "n_eval": b["n_eval"], "n_total": b["n_total"], "canonical_prompt_sha256": b["prompt_sha256"],
            "fixture_score_check": FIXTURE, "out_dirs": {c: f"S3_{c}" for c in CANDS},
            "plan": "docs/work/plans/task_28_판정개선_plan.md S3", "gpu_policy": "A100만, 런타임 해제·unmount 안 함",
            "approval_note": "담당자 지시(2026-12-05 「둘 다 v2로 확정」「S3 패키지 시작」). 팀원 approve 전 잠정치."}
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
        assert sha(d/n)==h,n; shutil.copy2(d/n,lv/n)
    shutil.copy2(lv/'answer_schema_v4.json',lv/'answer_schema.json')
    for bn in m['zips_needed']:
        z=b['zips'][bn]
        assert sha(v3/z['zip'])==z['zip_sha256'],bn
        if not (lv/bn).exists():
            with zipfile.ZipFile(v3/z['zip']) as zf: zf.extractall(lv)
        assert sha(lv/bn/'checksums.json')==z['checksums_sha256'],bn
    root.mkdir(parents=True,exist_ok=True); shutil.copy2(d/'manifest.json',root/'manifest.json'); (root/'gpu.txt').write_text(_gpu)
    ev=lambda F:str(lv/f'{VER}_eval_{{F}}')
    # 후보 단위로: cand1 C·A·B → cand2 C·A·B. 질문 hash는 run_fold_eval이 모델을 올리기 전에 확인한다(--expect-prompt-sha).
    for c in m['order']:
        cf=m['candidates'][c]
        assert sha(lv/cf['file'])==cf['text_sha256'],c
        for F in m['folds']:
            def _run(c=c,cf=cf,F=F):
                a=stage(f's3_{{c}}_{{F}}','run_fold_eval.py',lambda a:['--bundle',ev(F),'--out',str(a/'t44_v4_nosheet'),'--name',f'{{c}}_{{F}}','--expect-n',str(m['n_eval'][F]),'--expect-prompt-sha',cf['prompt_sha256'],'--prompt-file',str(lv/cf['file'])])
                link=root/m['out_dirs'][c]/F/'t44_v4_nosheet'; link.mkdir(parents=True,exist_ok=True)
                for n in ['answers.jsonl','run.json']:
                    if (a/'t44_v4_nosheet'/n).exists(): shutil.copy2(a/'t44_v4_nosheet'/n,link/n)
                (link/'source.txt').write_text(str(a))
            safe(f's3_{{c}}_{{F}}',_run)
    # 완료 표시: 후보·fold마다 답 수·key가 평가 쌍과 같을 때만 LAUNCH_DONE
    def keys_of(p):
        return [json.loads(x)['key'] for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    status={{}}
    for c in m['order']:
        status[c]={{}}
        for F in m['folds']:
            want=[json.loads(x)['id'] for x in (Path(ev(F))/'t44.metadata.jsonl').read_text().splitlines() if x.strip()]
            got=keys_of(root/m['out_dirs'][c]/F/'t44_v4_nosheet'/'answers.jsonl')
            status[c][F]={{'n':len(got),'want':m['n_eval'][F],'ok':len(got)==len(set(got))==m['n_eval'][F] and set(got)==set(want)}}
        status[c]['total']=sum(v['n'] for k,v in status[c].items() if k in m['folds'])
    ok=all(status[c][F]['ok'] for c in m['order'] for F in m['folds'])
    status['complete']=ok
    (root/'LAUNCH_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=1))
    if ok:
        assert all(status[c]['total']==m['n_total'] for c in m['order']); (root/'LAUNCH_INCOMPLETE').unlink(missing_ok=True)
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
                  "candidates": {c: {"text": v["text_sha256"][:12], "prompt": v["prompt_sha256"][:12]} for c, v in cands.items()},
                  "runner": b["sources"]["run_fold_eval.py"][:12]}, ensure_ascii=False, indent=1))
