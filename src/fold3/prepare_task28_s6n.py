"""task_28 S6 후속(정상 쌍 box) launch 패키지를 Drive diagnostics/<tag>/에 만든다(2026-12-06, 담당자 「정상 쌍 box 실험」).
prepare_task28_s6.py를 옮겨 조건 하나(S6N_mark)·정상 175쌍으로 바꾼 것이다.
- 입력: build_s6_roi_bundle.py --mode mark --group nodiff --labels s6n_box_labels.json이 만든 fold3_v3_s6n_mark
  (S7 그림 + make_s6_normal_boxes.py가 정한 자리에 파란 테두리, S6A와 같은 그림 방식).
- S2·S7과 같은 설정: v3 패키지(diagnostics/t28_s0s2_v3)의 소스·run_fold_eval.py를 v3 manifest hash로 확인해 그대로 쓰고,
  같은 인자(--prompt-file 없음, --expect-prompt-sha = S2 정본 hash)로 돈다. 바뀌는 것은 --bundle과 --expect-n(fold별 S6 쌍 수)뿐이다.
- 만들 때 검사:
  ① bundle checksums = s6_manifest 기록, 쌍·fold가 s6n_box_labels.json과 같음, 질문 줄 = fold3_v3 줄(바이트).
  ② v3 run_fold_eval.load_bundle로 3개 bundle을 다 읽고 prompt hash = 정본.
  ③ launch가 만들 <out_dir>/<F>/t44_v4_nosheet 모양의 가짜 답을 score_fold3.py가 bundle 폴더(folds.json)를 data로 175쌍 읽는다.
- 실행: C·A·B. 단계마다 새 attempt 폴더, 끝난 단계는 건너뛴다(S7과 같음). 3단계 답 수·key가 맞으면 LAUNCH_DONE.
- launch는 GPU 해제·Drive unmount를 하지 않는다. notebook_cell.py가 launch 뒤에 flush_and_unmount → runtime.unassign()을 한다
  (대기열은 화면 연결이 끊기면 사라져서 한 셀에 넣음, 2026-12-06 S6에서 확인).
쓰는 법: python prepare_task28_s6n.py <tag> [s6n mark bundle] [fold3_v3]
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

TAG = sys.argv[1]
OUTS = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs")
BUNDLES = {"S6N_mark": Path(sys.argv[2]) if len(sys.argv) > 2 else OUTS / "fold3_v3_s6n_mark"}
SRC_DIR = Path(sys.argv[3] if len(sys.argv) > 3 else OUTS / "fold3_v3")
PREFIX = {"S6N_mark": "s6nmark"}
HERE = Path(__file__).resolve().parent
DR = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1")
COLAB = "/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1"
BASE_TAG = "t28_s0s2_v3"
BASE_MANIFEST_SHA = "10ebdbe2ce03598370b942965adcffb48342e3d08eca3aeb255d16b7b6e38a7d"
V3 = DR / "diagnostics" / BASE_TAG
D = DR / "diagnostics" / TAG
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jl = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
if D.exists():
    raise SystemExit(f"이미 있습니다: {D}")

assert sha(V3 / "manifest.json") == BASE_MANIFEST_SHA
b = json.loads((V3 / "manifest.json").read_text())
for n, h in b["sources"].items():
    assert sha(V3 / n) == h, n
FOLDS = b["folds"]
LABELS = HERE / "s6n_box_labels.json"
want = {(x["fold"], x["id"]) for x in json.loads(LABELS.read_text())["labels"]}
N_TOTAL = len(want)
assert N_TOTAL == 175
sm = {c: json.loads((p / "s6_manifest.json").read_text()) for c, p in BUNDLES.items()}
N_EVAL = sm["S6N_mark"]["n_eval"]

# ① 만든 뒤 안 바뀜, 같은 쌍, 질문 줄 바이트
src_lines = {}
for F in FOLDS:
    for x in (SRC_DIR / f"eval_{F}/v4_nosheet/t44.inference.jsonl").read_text(encoding="utf-8").splitlines(keepends=True):
        if x.strip():
            src_lines[(F, json.loads(x)["id"])] = x
for c, p in BUNDLES.items():
    assert sm[c]["n_eval"] == N_EVAL and sm[c]["prompt_sha256"] == b["prompt_sha256"] and sm[c]["labels_sha256"] == sha(LABELS) and sm[c]["group"] == "nodiff", c
    got = set()
    for F in FOLDS:
        assert sha(p / f"eval_{F}/checksums.json") == sm[c]["eval_checksums_sha256"][F], (c, F)
        ids = [r["id"] for r in jl(p / f"eval_{F}/t44.metadata.jsonl")]
        got |= {(F, i) for i in ids}
        lines = [x for x in (p / f"eval_{F}/v4_nosheet/t44.inference.jsonl").read_text(encoding="utf-8").splitlines(keepends=True) if x.strip()]
        assert [json.loads(x)["id"] for x in lines] == ids and all(x == src_lines[(F, json.loads(x)["id"])] for x in lines), (c, F)
    assert got == want, c
# ② 평가기로 읽기
sys.path.insert(0, str(V3))
import run_fold_eval as rfe  # noqa: E402
assert sha(Path(rfe.__file__)) == b["sources"]["run_fold_eval.py"]
for c, p in BUNDLES.items():
    for F in FOLDS:
        rows, missing = rfe.load_bundle(p / f"eval_{F}")
        assert not missing and len(rows) == N_EVAL[F] and rfe.prompt_hash(rows) == b["prompt_sha256"], (c, F)
        del rows


def fixture_check(c):
    """③ <out_dir>/<F>/t44_v4_nosheet 모양 가짜 답을 score_fold3.py가 175쌍으로 읽는지."""
    sys.path.insert(0, str(HERE))
    import score_fold3
    dummy = json.dumps({"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음", "근거": "fixture"}, ensure_ascii=False)
    with tempfile.TemporaryDirectory() as td:
        for F in FOLDS:
            q = Path(td) / c / F / "t44_v4_nosheet"
            q.mkdir(parents=True)
            ids = [r["id"] for r in jl(BUNDLES[c] / f"eval_{F}/t44.metadata.jsonl")]
            (q / "answers.jsonl").write_text("".join(json.dumps({"key": i, "answer": dummy}, ensure_ascii=False) + "\n" for i in ids))
        out = score_fold3.main(Path(td) / c, BUNDLES[c], (), Path(td) / "fixture.json", expect_n=N_TOTAL)
        assert out["folds_scored"] == sorted(FOLDS) and out["n_pairs"] == N_TOTAL, out["n_pairs"]
        return out["n_pairs"]


FIXTURE = {c: fixture_check(c) for c in BUNDLES}
D.mkdir(parents=True)
zips, files = {}, {}
with tempfile.TemporaryDirectory() as td:
    for c, p in BUNDLES.items():
        for F in FOLDS:
            nm = f"{PREFIX[c]}_eval_{F}"
            shutil.copytree(p / f"eval_{F}", Path(td) / nm)
            shutil.make_archive(str(D / nm), "zip", root_dir=td, base_dir=nm)
            zips[nm] = {"zip": nm + ".zip", "zip_sha256": sha(D / (nm + ".zip")), "checksums_sha256": sha(p / f"eval_{F}/checksums.json")}
for c, p in BUNDLES.items():
    for n in ("s6_manifest.json", "s6_stats.json", "folds.json"):
        dst = f"{PREFIX[c]}_{n}"
        shutil.copy2(p / n, D / dst)
        files[dst] = sha(D / dst)
manifest = {"tag": TAG, "plan_kind": "s6_nodiff_box", "base_package": BASE_TAG, "base_manifest_sha256": BASE_MANIFEST_SHA,
            "runner": {"run_fold_eval.py": b["sources"]["run_fold_eval.py"], "note": "v3 그대로(S2·S7과 같은 코드·같은 인자, --bundle·--expect-n만 다름)"},
            "conditions": {c: {"out_dir": c, "prefix": PREFIX[c], "mode": sm[c]["mode"], "builder_sha256": sm[c]["builder_sha256"],
                               "summary": sm[c]["summary"]} for c in BUNDLES},
            "labels_sha256": sha(LABELS), "template_labels_sha256": sha(HERE / "s6_roi_labels.json"),
            "zips": zips, "files": files, "folds": FOLDS, "n_eval": N_EVAL, "n_total": N_TOTAL,
            "prompt_sha256": b["prompt_sha256"], "fixture_score_check": FIXTURE,
            "plan": "docs/work/working/task_28_판정개선_stage_S6.md 다음 단계 1(정상 쌍 box)",
            "gpu_policy": "A100만. launch는 해제 안 함, notebook_cell.py 끝에서 flush_and_unmount → runtime.unassign()",
            "approval_note": "2026-12-06 담당자 「정상 쌍 box 실험」. box 자리는 팀원이 그린 S6 ROI 40쌍을 틀로 씀. 팀원 approve 전 잠정치."}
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
    ev=lambda c,F:str(lv/f"{{m['conditions'][c]['prefix']}}_eval_{{F}}")
    # S2·S7과 같은 인자, --bundle·--expect-n만 다름. 질문 hash는 run_fold_eval이 모델을 올리기 전에 확인한다(--expect-prompt-sha).
    for c in m['conditions']:
        for F in m['folds']:
            def _run(c=c,F=F):
                nm=f"{{c}}_{{F}}"
                a=stage(nm,'run_fold_eval.py',lambda a:['--bundle',ev(c,F),'--out',str(a/'t44_v4_nosheet'),'--name',nm,'--expect-n',str(m['n_eval'][F]),'--expect-prompt-sha',m['prompt_sha256']])
                link=root/m['conditions'][c]['out_dir']/F/'t44_v4_nosheet'; link.mkdir(parents=True,exist_ok=True)
                for n in ['answers.jsonl','run.json']:
                    if (a/'t44_v4_nosheet'/n).exists(): shutil.copy2(a/'t44_v4_nosheet'/n,link/n)
                (link/'source.txt').write_text(str(a))
            safe(f"{{c}}_{{F}}",_run)
    def keys_of(p):
        return [json.loads(x)['key'] for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    status={{}}
    for c in m['conditions']:
        status[c]={{}}
        for F in m['folds']:
            want=[json.loads(x)['id'] for x in (Path(ev(c,F))/'t44.metadata.jsonl').read_text().splitlines() if x.strip()]
            got=keys_of(root/m['conditions'][c]['out_dir']/F/'t44_v4_nosheet'/'answers.jsonl')
            status[c][F]={{'n':len(got),'want':m['n_eval'][F],'ok':len(got)==len(set(got))==m['n_eval'][F] and set(got)==set(want)}}
        status[c]['total']=sum(status[c][F]['n'] for F in m['folds'])
    ok=all(status[c][F]['ok'] for c in m['conditions'] for F in m['folds'])
    status['complete']=ok
    (root/'LAUNCH_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=1))
    if ok:
        assert all(status[c]['total']==m['n_total'] for c in m['conditions']); (root/'LAUNCH_INCOMPLETE').unlink(missing_ok=True)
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
CELL = (f"try: from google.colab import drive; drive.mount('/content/drive'); import hashlib; from pathlib import Path; "
        f"_p=Path('{COLAB}/diagnostics/{TAG}/launch.py'); _c=_p.read_bytes(); "
        f"assert hashlib.sha256(_c).hexdigest()=='{LSHA}'; exec(compile(_c,str(_p),'exec'))\n"
        "except Exception as e: print('S6N cell error', e)\n"
        "from google.colab import drive, runtime\n"
        "try: drive.flush_and_unmount(timeout_ms=600000)\n"
        "except Exception as e: print(e)\n"
        "runtime.unassign()")
(D / "notebook_cell.py").write_text(CELL)
print(json.dumps({"package": str(D), "manifest_sha256": MSHA, "launch_sha256": LSHA, "fixture": FIXTURE, "n_eval": N_EVAL,
                  "zips": {k: v["zip_sha256"][:12] for k, v in zips.items()}, "runner": b["sources"]["run_fold_eval.py"][:12]},
                 ensure_ascii=False, indent=1))
