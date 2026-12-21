"""S3 프롬프트 후보를 완성형 파일로 만든다(task_28 계획서 S3, 2026-12-04 Codex 검토 8라운드 반영).
- 정본 = bundle 평가 입력에 실제로 들어가는 질문 글(judge_v4.txt + ROLE_NOTE). 세 fold 입력의 질문이 모두 같아야 한다.
- edits.json의 바꿀 곳을 정본에 적용한다. anchor는 정본에 정확히 한 번 나와야 한다.
- 검사: ① 후보에서 바꾼 것을 되돌리면 정본과 글자까지 같다(바꾼 곳이 edits.json뿐임).
        ② JSON 양식 줄과 ROLE_NOTE 줄(「추가 참고:」)이 정본과 같다.
        ③ 「차이가 있다」 전제 문구가 없다(지난_실험_함정.md 6번).
- run_fold_eval.py --prompt-file은 질문 글 전체를 파일 내용으로 바꾸므로, 파일에는 질문 전체를 쓴다(끝 줄바꿈 없음, 정본과 같게).
- 출력: canonical.txt, <후보>.txt, <후보>.diff, manifest.json(글 hash와 run_fold_eval이 쓰는 prompt_sha256, --expect-prompt-sha 값).
쓰는 법: python make_s3_prompts.py [fold3_v3 폴더]
"""
import difflib
import glob
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3")
PACKAGE_PROMPT_SHA = "59e0ea13"   # Drive diagnostics/t28_s0s2_v2 manifest의 정본 prompt_sha256 앞자리
PREMISE = ["차이가 있습니다", "오류가 있습니다", "반드시 차이", "반드시 오류", "차이가 있는 쌍", "오류가 있는 쌍", "차이를 찾으세요", "오류를 찾으세요"]
sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()


def prompt_sha(message0, text):
    """run_fold_eval.prompt_hash와 같은 방식: 그림 2개 + 질문 글로 된 messages[0]의 JSON hash."""
    m = {**message0, "content": message0["content"][:2] + [{"type": "text", "text": text}]}
    return sha(json.dumps(m, ensure_ascii=False, sort_keys=True))


def once(text, anchor, what):
    n = text.count(anchor)
    assert n == 1, f"{what}: anchor가 {n}번 나옵니다: {anchor!r}"


def apply(text, edits):
    for e in edits:
        once(text, e["anchor"], "적용")
        if e["op"] == "replace":
            text = text.replace(e["anchor"], e["text"])
        elif e["op"] == "insert_before":
            text = text.replace(e["anchor"], e["text"] + e["anchor"])
        elif e["op"] == "insert_after":
            text = text.replace(e["anchor"], e["anchor"] + e["text"])
        else:
            raise ValueError(e["op"])
    return text


def revert(text, edits):
    for e in reversed(edits):
        if e["op"] == "replace":
            once(text, e["text"], "되돌리기")
            text = text.replace(e["text"], e["anchor"])
        else:
            joined = e["text"] + e["anchor"] if e["op"] == "insert_before" else e["anchor"] + e["text"]
            once(text, joined, "되돌리기")
            text = text.replace(joined, e["anchor"])
    return text


rows = [json.loads(l) for f in sorted(glob.glob(str(BUNDLE / "eval_*/v4_nosheet/t44.inference.jsonl"))) for l in open(f, encoding="utf-8")]
assert rows, BUNDLE
texts = {r["messages"][0]["content"][2]["text"] for r in rows}
assert len(texts) == 1, "fold 입력마다 질문 글이 다릅니다"
canon = texts.pop()
msg0 = rows[0]["messages"][0]
assert len({json.dumps(r["messages"][0]["content"][:2], sort_keys=True) for r in rows}) == 1, "그림 칸 모양이 입력마다 다릅니다"
canon_psha = prompt_sha(msg0, canon)
assert canon_psha.startswith(PACKAGE_PROMPT_SHA), canon_psha
fixed = [l for l in canon.splitlines() if l.startswith('{"같은인물"') or l.startswith("추가 참고:")]
assert len(fixed) == 2

spec_path = HERE / "edits.json"
spec = json.loads(spec_path.read_text(encoding="utf-8"))
(HERE / "canonical.txt").write_text(canon, encoding="utf-8")
manifest = {"bundle": str(BUNDLE), "canonical": {"file": "canonical.txt", "text_sha256": sha(canon), "prompt_sha256": canon_psha},
            "edits_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(), "candidates": {}}
for name, c in spec["candidates"].items():
    for e in c["edits"]:
        once(canon, e["anchor"], name)
    text = apply(canon, c["edits"])
    assert revert(text, c["edits"]) == canon, f"{name}: 되돌려도 정본이 아닙니다"
    for line in fixed:
        assert text.count(line) == 1, f"{name}: 고정 줄이 바뀌었습니다: {line[:20]}"
    bad = [p for p in PREMISE if p in text]
    assert not bad, f"{name}: 전제 문구 {bad}"
    (HERE / f"{name}.txt").write_text(text, encoding="utf-8")
    diff = "".join(difflib.unified_diff(canon.splitlines(True), text.splitlines(True), "canonical.txt", f"{name}.txt"))
    (HERE / f"{name}.diff").write_text(diff, encoding="utf-8")
    manifest["candidates"][name] = {"file": f"{name}.txt", "aim": c["aim"], "edits": len(c["edits"]), "text_sha256": sha(text),
                                    "prompt_sha256": prompt_sha(msg0, text), "diff": f"{name}.diff",
                                    "chars_added": len(text) - len(canon)}
    assert (HERE / f"{name}.txt").read_text(encoding="utf-8") == text
(HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=1))
