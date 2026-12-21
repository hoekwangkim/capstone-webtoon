"""3-fold 학습·평가 bundle을 만든다(ADR_데이터_분할 결정 8, 2026-12-03 담당자 결정: 작품 단위 fold).
- 데이터: 얼굴이 보이는 쌍 391개 = 학습 422쌍 중 323 + 44교시 37(가르마 제외) + 히어로킬러 31.
  제외 목록은 hand_only/hand_only_result.jsonl의 exclude=true(2026-12-02 담당자 확정).
  v2(2026-12-03 task_28 S0): drop_ambiguous.json의 쌍(괴물 93·94)도 학습·평가에서 뺀다 → 389쌍.
  v3(2026-12-04): 팀원 O/X 검토에서 X로 정한 쌍(review_drop.json, 니똥꼬 판정 103쌍)도 뺀다 → 286쌍.
  평가 metadata에 그림마다 좌표(geometry)를 남긴다: 렌더 그림의 빨간 box(모든 쌍) + 원본 좌표(train422·44교시만, 히어로킬러는 없음).
  train_bundle/fold3_manifest.json에 쌍 수·뺀 쌍을 적고, 학습기는 이 값으로 쌍 수를 검사한다.
- fold: A = 소녀의 세계, 복학왕 / B = 신의 탑, 사신소년 1·2부, 공작님의 아이만 필요합니다 / C = 하렘의 남자들, 44교시, 히어로킬러.
출력
  <out>/train_bundle/  sft_sheet_synth_v2와 같은 구조(base/, control/, sheets/ ...). base/train.jsonl에 391쌍 전부, validation 16쌍은 그대로.
                       학습기 run_fold_train.py가 --train-ids로 fold별 학습 쌍을 고른다. control arm만 만든다(시트 arm 없음).
  <out>/eval_<F>/      held-out fold F의 평가 bundle(run_t44_eval_v2.py --stage t44 --variant v4_nosheet 형식).
  <out>/folds.json     fold별 쌍 id 목록.
44교시·히어로킬러 오류 쌍의 학습 정답(부위·소품·근거)은 정답지·xlsx 문장을 보고 Claude가 학습 형식으로 옮겼다(사람 확인 아님). 아래 HK_TARGET, T44 참고.
쓰는 법: python build_fold3_bundle.py <out>   (그림이 들어가므로 레포 밖에 만든다)
"""
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
T22 = HERE.parent / "task22"
sys.path.insert(0, str(T22))
from sheet_sft_core import make_messages  # noqa: E402

O = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs")
SRC = O / "sft_sheet_synth_v2"
T44 = O / "t44_lora_eval_v1/bundle_v2"
HK = O / "hk_eval_v1/bundle"
RESULT = HERE.parent / "hand_only/hand_only_result.jsonl"
DROP = json.loads((HERE / "drop_ambiguous.json").read_text(encoding="utf-8"))["drop"]
REVIEW = json.loads((HERE / "review_drop.json").read_text(encoding="utf-8"))["drop"]   # 팀원 검토 X(2026-12-04)
N_PAIRS = 389 - len(REVIEW)
TESTSET = HERE.parent / "testset/real_44_testset.json"
FOLDS = {"A": ["소녀의 세계", "복학왕"],
         "B": ["신의 탑", "사신소년_1부", "사신소년_2부", "공작님의 아이만 필요합니다"],
         "C": ["하렘의 남자들", "44교시 생존 수업", "히어로킬러"]}
NO_ERROR = {"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음", "근거": "좌우·생성소멸 범위에서 확인된 오류가 없습니다."}
# 히어로킬러 합성 오류: xlsx 「위치」「변경 내용」을 학습 정답 형식으로 옮김(Claude, 2026-12-03)
HK_TARGET = {
    "hk_ep005_syn": ("생성소멸", "소품", "금색 고리 귀걸이", "오른쪽 귀의 금색 고리 귀걸이: 없음 → 있음"),
    "hk_ep015_syn": ("생성소멸", "소품", "별 펜던트", "목걸이 끝의 별 펜던트: 있음 → 없음"),
    "hk_ep027_syn": ("좌우", "소품", "휘장 브로치", "휘장 브로치: 인물 기준 오른가슴 → 왼가슴"),
    "hk_ep040_syn": ("생성소멸", "소품", "눈썹 링", "오른쪽 눈썹 링: 3개 → 2개"),
    "hk_ep056_syn": ("좌우", "소품", "허리 나이프", "허리 나이프: 오른쪽 1·왼쪽 2 → 오른쪽 2·왼쪽 1"),
    "hk_ep080_syn": ("생성소멸", "소품", "원형 소품", "원형 소품 아래의 돌기 두 개: 있음 → 없음"),
    "hk_ep093_syn": ("생성소멸", "상의", "없음", "왼쪽 어깨끈: 있음 → 없음"),
    "hk_ep108_syn": ("생성소멸", "얼굴", "없음", "오른쪽 눈 아래 흰 번개 표식: 있음 → 없음"),
    "hk_ep132_syn": ("좌우", "얼굴", "없음", "얼굴 흉터 방향: 인물 기준 왼뺨~오른입가 → 반대 방향"),
    "hk_ep144_syn": ("생성소멸", "소품", "모자 금속 장식", "모자 챙 앞쪽의 은색 금속 장식: 없음 → 있음"),
    "hk_ep168_syn": ("생성소멸", "상의", "없음", "왼쪽 옷깃의 금색 테두리: 있음 → 없음"),
    "hk_ep180_syn": ("좌우", "얼굴", "없음", "눈동자 색: 오른눈 파랑·왼눈 초록 → 오른눈 초록·왼눈 파랑"),
    "hk_ep192_syn": ("좌우", "없음", "없음", "그림 전체: 원래 방향 → 좌우 반전"),
    "hk_ep204_syn": ("좌우", "손·팔", "없음", "팔 위치: 인물 기준 오른팔 위·왼팔 아래 → 왼팔 위·오른팔 아래"),
    "hk_ep216_syn": ("좌우", "머리", "없음", "쉼표 앞머리: 인물 기준 왼쪽 → 오른쪽"),
    "hk_ep228_syn": ("좌우", "손·팔", "검", "검을 잡은 손: 인물 기준 오른손 → 왼손"),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pixel_hash(im):
    return hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode() + im.tobytes()).hexdigest()


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def wj(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def red_box(im):
    """렌더 그림에 그린 인물 box(255,40,30) 좌표. measure_box_size.py와 같은 규칙."""
    a = np.asarray(im.convert("RGB"))
    m = (a[:, :, 0] == 255) & (a[:, :, 1] == 40) & (a[:, :, 2] == 30)
    rows, cols = np.where(m.sum(1) >= 20)[0], np.where(m.sum(0) >= 20)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]


def target(kind, part, prop, why):
    return {"같은인물": "예", "차이": "있음", "종류": kind, "부위": part, "소품": prop, "근거": why}


def main(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    res = {(r["set"], r["pair_id"]): r for r in jl(RESULT)}
    work_fold = {w: f for f, ws in FOLDS.items() for w in ws}
    lines = {f"error|{r['row']}": r for r in json.loads(TESTSET.read_text(encoding="utf-8"))["lines"]}

    tb = out / "train_bundle"
    shutil.copytree(SRC, tb, ignore=shutil.ignore_patterns("sheet"))  # 시트 arm은 만들지 않는다(control만)
    base = tb / "base"
    meta_all = jl(base / "examples.metadata.jsonl")
    train_rows = {r["id"]: r for r in jl(base / "train.jsonl")}
    ctrl_rows = {r["id"]: r for r in jl(tb / "control/train.jsonl")}
    prompt_user = next(iter(train_rows.values()))["messages"][0]
    keep_meta, keep_train, keep_ctrl, fold_of, info, geom, dropped, reviewed_out = [], [], [], {}, {}, {}, [], []

    # 1) 기존 학습 422쌍 중 얼굴이 보이는 쌍
    for m in meta_all:
        if m["split"] == "validation":
            keep_meta.append(m)
            continue
        if res[("train", m["id"])]["exclude"] or m["id"] in REVIEW:
            for n in m["images"]:
                (base / n).unlink()
            if m["id"] in REVIEW:
                reviewed_out.append(m["id"])
            continue
        keep_meta.append(m)
        keep_train.append(train_rows[m["id"]])
        keep_ctrl.append(ctrl_rows[m["id"]])
        assert m["id"] not in DROP
        geom[m["id"]] = [{"source": s["path"], "source_size": s["size"], "view_xyxy": s["view_xyxy"], "box_in_view_xyxy": s["box_in_view_xyxy"]}
                         for s in m["source_images"]]
        fold_of[m["id"]] = work_fold[m["work"]]
        info[m["id"]] = {"work": m["work"], "error": m["assistant_target"]["차이"] == "있음",
                         "real": not m["id"].startswith("synth_"), "src": "train422"}

    # 2) 44교시·히어로킬러(시험셋이던 쌍)를 학습 형식으로 넣는다
    def add(src_root, m, set_name, work, tgt, real):
        sid = m["id"]
        if res[(set_name, sid)]["exclude"]:
            return
        new_id = "t44_" + sid.replace("|", "_") if set_name == "t44" else sid
        if new_id in DROP:
            dropped.append(new_id)
            return
        if new_id in REVIEW:
            reviewed_out.append(new_id)
            return
        names, phash = [], []
        for i, n in enumerate(m["images"]):
            name = f"images/{new_id}_{i}.png"
            shutil.copy2(src_root / n, base / name)
            with Image.open(base / name) as im:
                phash.append(pixel_hash(im.convert("RGB")))
            names.append(name)
        assert phash == m["rendered_pixel_sha256"], sid
        ep = m["sides"][0]["source"].split("/")[1] if set_name == "t44" else m["episode"]
        md = {"id": new_id, "source_pair_id": sid, "split": "train", "group_id": f"fold3_{work}/{ep}", "work": work,
              "sheet_rows": [], "leakage_keys": [f"episode:{work}/{ep}"] + [f"pixel:{h}" for h in phash],
              "class_label": "error" if tgt["차이"] == "있음" else "normal", "assistant_target": tgt, "acceptable_targets": [tgt],
              "label_provenance": f"{set_name} 시험셋 정답을 학습 형식으로 옮김(부위·소품·근거는 Claude가 정답 문장에서 씀, 2026-12-03)",
              "box_provenance": "시험셋 bundle의 box 그대로", "images": names, "rendered_pixel_sha256": phash,
              "ready_for_training": True, "sft_input_ready": True}
        msgs = [prompt_user, {"role": "assistant", "content": [{"type": "text", "text": json.dumps(tgt, ensure_ascii=False)}]}]
        keep_meta.append(md)
        keep_train.append({"id": new_id, "images": names, "messages": msgs})
        keep_ctrl.append({"id": new_id, "images": ["base/" + n for n in names], "messages": make_messages(msgs, False)})
        fold_of[new_id] = work_fold[work]
        info[new_id] = {"work": work, "error": tgt["차이"] == "있음", "real": real, "src": set_name}
        if set_name == "t44":
            geom[new_id] = [{k: s[k] for k in ("source", "source_size", "box", "scale", "rendered_size")} for s in m["sides"]]
        else:
            geom[new_id] = [{"source": None, "note": "히어로킬러: 원본 좌표 없음(렌더 빨간 box만)"} for _ in m["images"]]

    for m in jl(T44 / "t44.metadata.jsonl"):
        if m["group"] == "parting":
            continue
        if res[("t44", m["id"])]["exclude"]:
            continue
        if m["group"] == "error":
            L = lines[m["id"]]
            tgt = target(L["code"], L["part"], L["prop"] or "없음", L["what"])
        else:
            tgt = NO_ERROR
        add(T44, m, "t44", "44교시 생존 수업", tgt, True)
    for m in jl(HK / "t44.metadata.jsonl"):
        if res[("hk", m["id"])]["exclude"]:
            continue
        tgt = target(*HK_TARGET[m["id"]]) if m["group"] == "error" else NO_ERROR
        add(HK, m, "hk", "히어로킬러", tgt, m["group"] != "error")

    assert sorted(dropped) == sorted(DROP), (dropped, DROP)
    assert sorted(reviewed_out) == sorted(REVIEW), set(REVIEW) - set(reviewed_out)
    assert len(keep_train) == N_PAIRS and not (set(DROP) | set(REVIEW)) & {r["id"] for r in keep_train}
    (tb / "fold3_manifest.json").write_text(json.dumps({"dataset_version": "fold3_v3", "train_pairs": len(keep_train),
        "validation_pairs": sum(m["split"] == "validation" for m in keep_meta), "dropped_ambiguous": sorted(DROP),
        "dropped_review": sorted(REVIEW), "review_drop_sha256": sha(HERE / "review_drop.json"),
        "note": "얼굴 보이는 391쌍 - 괴물 93·94(2026-12-03) - 팀원 검토 X 103쌍(2026-12-04, 니똥꼬 판정). "
                "검증셋 48쌍은 3-fold에 넣지 않음(ADR_데이터_분할 결정 8)."},
        ensure_ascii=False, indent=1), encoding="utf-8")
    # 기존 파일 형식 그대로 쓰고 checksum을 다시 만든다
    wj(base / "examples.metadata.jsonl", keep_meta)
    wj(base / "train.jsonl", keep_train)
    wj(base / "train.inference.jsonl", [{**r, "messages": r["messages"][:1]} for r in keep_train])
    wj(tb / "control/train.jsonl", keep_ctrl)
    conns = {c["id"]: c for c in json.loads((tb / "connections.json").read_text(encoding="utf-8"))}
    new_conns = [conns[r["id"]] if r["id"] in conns else
                 {"id": r["id"], "split": "train", "class_label": None, "kind": None, "reference_character": None, "sheet_id": None,
                  "mapping_provenance": "fold3: 시트 연결 없음", "mapping_human_reviewed": False, "original_label_unchanged": True}
                 for r in keep_train]
    new_conns += [c for c in conns.values() if c["split"] == "validation"]
    (tb / "connections.json").write_text(json.dumps(new_conns, ensure_ascii=False, indent=1), encoding="utf-8")
    (base / "held_targets.jsonl").write_text("", encoding="utf-8")
    bfiles = sorted(p for p in base.rglob("*") if p.is_file() and p.name != "checksums.json")
    (base / "checksums.json").write_text(json.dumps({p.relative_to(base).as_posix(): sha(p) for p in bfiles}, indent=1))
    rfiles = sorted(p for p in tb.rglob("*") if p.is_file() and p != tb / "checksums.json")
    (tb / "checksums.json").write_text(json.dumps({p.relative_to(tb).as_posix(): sha(p) for p in rfiles}, indent=1))

    # 3) held-out fold 평가 bundle
    ctrl_by_id = {r["id"]: r for r in keep_ctrl}
    meta_by_id = {m["id"]: m for m in keep_meta}
    folds = {}
    for F in FOLDS:
        ids = [i for i in fold_of if fold_of[i] == F]
        folds[F] = {"works": FOLDS[F], "ids": ids, "n": len(ids),
                    "error": sum(info[i]["error"] for i in ids), "real_error": sum(info[i]["error"] and info[i]["real"] for i in ids),
                    "train_ids": [i for i in fold_of if fold_of[i] != F]}
        ev = out / f"eval_{F}"
        (ev / "images").mkdir(parents=True)
        (ev / "v4_nosheet").mkdir()
        em, ei = [], []
        for i in ids:
            m = meta_by_id[i]
            names, g = [], []
            for k, n in enumerate(m["images"]):
                name = f"images/{i}_{k}.png"
                shutil.copy2(base / n, ev / name)
                names.append(name)
                with Image.open(ev / name) as im:
                    g.append({**geom[i][k], "rendered_size": [im.width, im.height], "box_rendered_xyxy": red_box(im)})
            grp = "error" if info[i]["error"] else "nodiff"
            em.append({"id": i, "group": grp, "work": info[i]["work"], "real": info[i]["real"], "src": info[i]["src"], "images": names,
                       "rendered_pixel_sha256": m["rendered_pixel_sha256"],
                       "rendered_raw_sha256": [hashlib.sha256(Image.open(ev / n).convert("RGB").tobytes()).hexdigest() for n in names],
                       "assistant_target": m["assistant_target"], "geometry": g})
            ei.append({"id": i, "group": grp, "images": names, "messages": ctrl_by_id[i]["messages"][:1]})
        wj(ev / "t44.metadata.jsonl", em)
        wj(ev / "v4_nosheet/t44.inference.jsonl", ei)
        files = sorted(p for p in ev.rglob("*") if p.is_file() and p.name != "checksums.json")
        (ev / "checksums.json").write_text(json.dumps({p.relative_to(ev).as_posix(): sha(p) for p in files}, indent=1))
        folds[F]["groups"] = dict(Counter(x["group"] for x in em))
    all_ids = [i for F in folds for i in folds[F]["ids"]]
    assert len(all_ids) == len(set(all_ids)) == N_PAIRS
    gone = set(DROP) | set(REVIEW)
    assert not gone & set(all_ids) and not any(gone & set(folds[F]["train_ids"]) for F in folds)
    (out / "folds.json").write_text(json.dumps(folds, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({F: {k: v for k, v in d.items() if k not in ("ids", "train_ids")} | {"train": len(d["train_ids"])}
                      for F, d in folds.items()}, ensure_ascii=False, indent=1))
    print("train_bundle train", len(keep_train), "validation", sum(m["split"] == "validation" for m in keep_meta))


if __name__ == "__main__":
    main(sys.argv[1])
