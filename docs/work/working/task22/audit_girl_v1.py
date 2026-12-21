"""소녀의 세계 합성 데이터(2026-11-28 수정본 형식)를 감사하고 synth_audit manifest와 같은 형식으로 씁니다.

형식(팀원 수정본 xlsx, 사례 S132~S215)
- 메모: '기준 영역 [x0,y0,x1,y1]'은 '기준 영역 원고'(원본보관/epXXX/ref_episode.png, 없으면 원본보관/epXXX/episode.png) 기준,
  '수정 영역 [...]'과 '오류 위치 시작/끝 y'는 '수정 전 원고'(원본보관/epXXX/episode.png, 회차 일부 page) 기준입니다.
- normal_cut = 수정 전 원고의 [시작 y, 끝 y) 가로 crop, error_cut = 같은 크기의 수정본.

검사
1. normal_cut이 수정 전 원고의 목록 y에서 그대로 잘린 crop인지(픽셀 일치), error_cut과 크기가 같은지
2. 수정 영역이 컷 안에 있는지, 기준 영역 crop이 팀원 ref_cut.png와 같은 그림인지(평균 절대 차이)
3. error_cut과 normal_cut의 차이가 수정 영역(+4px) 밖에 있는지
   - 모든 사례에서 수정 영역 밖에 저진폭 차이(최대 3~19)가 넓게 있습니다. 기존 3작품은 0픽셀입니다.
   - 차이 >16 픽셀이 수정 영역 밖에 없는 사례는 '정리본'을 씁니다: normal_cut에 수정 영역(+4px)만 error_cut에서 옮긴 이미지.
     모델이 저진폭 잡음 유무로 오류를 맞히는 지름길을 막기 위함입니다. Drive 원본은 바꾸지 않고 --out 아래에 씁니다.
4. 누수: 기존 SFT(file/pixel hash·회차), 시험셋 작품, Drive 다른 폴더 파일 hash, 신규 데이터 내 중복
정답: 종류·부위·소품은 목록 값, 근거는 '무엇이 어떻게'에서 편집 동사를 판정 문장으로 바꾼 template입니다(사람 검수 없음).
정상 pair: 팀원 확인 후 업로드(사용자 확인 2026-11-28)를 근거로, 오류 pair가 학습 가능인 사례만 정상 label을 줍니다.
사용: python audit_girl_v1.py --drive <webtoon_data> --outputs <산출물 루트> --xlsx <수정본 xlsx> --out <새 디렉터리>
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

import audit_synth_v1 as A
from apply_synth_user_confirmation import CONFIRMATION, NORMAL_GOLD

WORK, WDIR = "소녀의 세계", "소녀의세계"
PAD = 4
ADD = r"붙였|붙인|추가|넣었|넣은|그렸|그린|생기|달았|생성"
REMOVE = r"지우|지웠|제거|없앴|없애|복원|사라|뺐|빼고|덮었"


def find_at_y(page, cut, y):
    h, w = cut.shape[:2]
    if y < 0 or y + h > page.shape[0] or w > page.shape[1]:
        return None
    for x in range(page.shape[1] - w + 1):
        if np.array_equal(page[y, x:x + w], cut[0]) and np.array_equal(page[y:y + h, x:x + w], cut):
            return x
    return None


def reason_text(code, prop, how):
    how = (how or "").strip()
    if code == "생성소멸":
        if re.search(ADD, how):
            return f"{prop}: 기준 컷에는 없고 검사 컷에는 있음"
        if re.search(REMOVE, how):
            return f"{prop}: 기준 컷에는 있고 검사 컷에는 없음"
        return None
    if code == "좌우":
        return f"{prop}: 기준 컷과 검사 컷에서 좌우 위치가 반대"
    return None


def main(drive, outputs, xlsx, out):
    out.mkdir(exist_ok=False)
    A.WORK_DIRS = {**A.WORK_DIRS, WORK: WDIR}  # Drive 기존 파일 hash에서 이 작품 폴더 제외
    keys, drive_files = A.existing_keys(outputs, drive)
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    manifest, checks = [], {}
    clean_root = out / "clean_cuts"
    for i, r in enumerate(wb["목록"].iter_rows(values_only=True), 1):
        r = tuple(A.nfc(v) if isinstance(v, str) else v for v in r)
        if i == 1 or r[0] != WORK:
            continue
        memo = r[10] or ""
        sid = re.match(r"(S\d+)", memo).group(1)
        ep = re.search(r"(ep\d+)", r[2]).group(1)
        epdir = f"{WDIR}/{ep}"
        ck = {"issues": [], "notes": []}
        code, part, prop, how, loc = r[4], r[6], r[7], r[8], r[13]
        rb = re.search(r"기준 영역 \[([\d, ]+)\]", memo)
        eb = re.search(r"수정 영역 \[([\d, ]+)\]", memo)
        rb = [int(x) for x in rb.group(1).split(",")] if rb else None
        eb = [int(x) for x in eb.group(1).split(",")] if eb else None
        y0, y1 = int(r[11]), int(r[12])
        orig_rel = f"{WDIR}/원본보관/{ep}/episode.png"
        ref_rel = f"{WDIR}/원본보관/{ep}/ref_episode.png"
        if not (drive / ref_rel).exists():
            ref_rel = orig_rel
            ck["notes"].append("ref_episode.png 없음: 기준 영역을 수정 전 원고 page에서 자름")
        n_rel, e_rel = f"{epdir}/normal_cut.png", f"{epdir}/error_cut.png"
        if code not in A.CODES or "정상 pair 제외" in (loc or ""):
            ck["issues"].append(f"팀원 표시 '{loc}'(오류코드 {code}): 학습 대상 아님")
        for p in [n_rel, e_rel, orig_rel]:
            if not (drive / p).exists():
                ck["issues"].append(f"파일 없음 {p}")
        if rb is None or eb is None:
            ck["issues"].append("메모에 기준 영역·수정 영역 좌표 없음")
        ref_obj = q_obj = n_obj = None
        if not ck["issues"]:
            page = A.load_rgb(drive / orig_rel)
            nrm, err = A.load_rgb(drive / n_rel), A.load_rgb(drive / e_rel)
            refsrc = A.load_rgb(drive / ref_rel)
            if nrm.shape != err.shape:
                ck["issues"].append("normal·error 크기 다름")
            if nrm.shape[0] != y1 - y0:
                ck["issues"].append(f"컷 높이 {nrm.shape[0]} ≠ 목록 y구간 {y1 - y0}")
            x0 = find_at_y(page, nrm, y0)
            if x0 is None:
                ck["issues"].append("normal_cut이 수정 전 원고의 목록 y 위치 crop과 불일치")
            if not (0 <= rb[0] < rb[2] <= refsrc.shape[1] and 0 <= rb[1] < rb[3] <= refsrc.shape[0]):
                ck["issues"].append("기준 영역 좌표가 원고 밖")
            if not ck["issues"]:
                h, w = nrm.shape[:2]
                ex = [eb[0] - x0, eb[1] - y0, eb[2] - x0, eb[3] - y0]
                if not (0 <= ex[0] < ex[2] <= w and 0 <= ex[1] < ex[3] <= h):
                    ck["issues"].append("수정 영역이 컷 밖")
                if ref_rel == orig_rel and rb[1] < y1 and y0 < rb[3] and rb[0] < x0 + w and x0 < rb[2]:
                    ck["issues"].append("기준 영역이 검사 컷과 겹침")
            if not ck["issues"]:
                ref = refsrc[rb[1]:rb[3], rb[0]:rb[2]]
                rc_p = drive / f"{epdir}/ref_cut.png"
                if rc_p.exists():
                    rc = A.load_rgb(rc_p)
                    ck["ref_cut_mad"] = float(np.abs(rc.astype(int) - ref.astype(int)).mean()) if rc.shape == ref.shape else None
                    if ck["ref_cut_mad"] is None or ck["ref_cut_mad"] > 0.2:
                        ck["issues"].append(f"기준 영역 crop이 팀원 ref_cut.png와 다름(평균 차이 {ck['ref_cut_mad']})")
                d = np.abs(err.astype(int) - nrm.astype(int)).max(axis=2)
                inside = np.zeros(d.shape, bool)
                inside[max(0, ex[1] - PAD):ex[3] + PAD, max(0, ex[0] - PAD):ex[2] + PAD] = True
                ck.update(changed_pixels=int((d > 0).sum()), outside_pixels=int(((d > 0) & ~inside).sum()),
                          outside_max=int(d[~inside].max()), outside_gt16=int(((d > 16) & ~inside).sum()),
                          inside_gt16=int(((d > 16) & inside).sum()))
                if ck["inside_gt16"] == 0:
                    ck["issues"].append("수정 영역 안 뚜렷한 변경(>16) 없음")
                if ck["outside_gt16"]:
                    ck["issues"].append(f"수정 영역 밖 뚜렷한 변경 {ck['outside_gt16']}픽셀(>16)")
            if not ck["issues"]:
                clean = nrm.copy()
                clean[inside] = err[inside]
                cp = clean_root / epdir / "error_cut.png"
                cp.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(clean).save(cp)
                Image.fromarray(nrm).save(cp.parent / "normal_cut.png")  # prep_box가 같은 폴더의 normal_cut을 읽음
                cd = np.any(clean != nrm, axis=2)
                ys, xs = np.nonzero(cd)
                ck["clean_change_bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                ref_obj = {"source": ref_rel, "P": "기준 영역", "box_in_episode_xyxy": rb,
                           "pixel_sha256": A.psha(ref), "other_refs": []}
                q_obj = {"path": str(cp), "file_sha256": A.fsha(cp), "pixel_sha256": A.psha(clean), "size": [w, h],
                         "derived_from": {"path": e_rel, "file_sha256": A.fsha(drive / e_rel), "pixel_sha256": A.psha(err),
                                          "rule": f"normal_cut + 수정 영역(+{PAD}px)만 error_cut에서 복사"}}
                n_obj = {"path": n_rel, "file_sha256": A.fsha(drive / n_rel), "pixel_sha256": A.psha(nrm), "size": [w, h]}
                ck["ref_pixel_sha"] = ref_obj["pixel_sha256"]
        checks[sid] = ck
        why = reason_text(code, prop, how)
        label_q = []
        if code in A.CODES and part not in A.PARTS:
            label_q.append(f"부위 '{part}'가 schema 값이 아님")
        if code in A.CODES and why is None:
            label_q.append("'무엇이 어떻게'에서 생성·소멸 방향을 읽지 못함")
        notes = list(ck["notes"])
        if len(prop or "") > 24:
            notes.append(f"소품명 {len(prop)}자 > schema 24자, 축약 필요")
        if "이름 미확인" in (r[5] or ""):
            notes.append("인물 이름 미확인")
        base = {"case_id": sid, "xlsx_row": i, "work": WORK, "episode": ep, "episode_dir": epdir,
                "group_id": f"girlsworld_{ep}",
                "target": {"person": r[5], "종류": code, "부위": part, "소품": prop, "change": why, "change_raw": how},
                "cut_y_range_in_episode": [y0, y1],
                "label_evidence": {"production": "팀원 제작 합성(제작 의도로 정답 지정)",
                                   "user_approval": "팀원 수정본 xlsx 2026-11-28 '위치 확인': " + str(loc),
                                   "context_review": "문맥 재검수 기록 없음(이 작품은 메모에 기준 근거 문장만 있음)",
                                   "context_note": memo.split("\n")[1] if "\n" in memo else ""},
                "box": {"status": "확인 필요", "reason": "대상 인물 box 없음. 변경 영역 bbox만 정리본 diff로 산출",
                        "change_bbox_in_check_cut": ck.get("clean_change_bbox")},
                "leakage": [], "duplicates": []}
        manifest.append({**base, "pair_id": f"synth_{sid}_E", "pair_kind": "합성 오류", "reference_cut": ref_obj,
                         "check_cut": q_obj or {"path": e_rel},
                         "gold_candidate": {"같은인물": "예", "차이": "있음", "종류": code, "부위": part,
                                            "소품": prop if part == "소품" else "없음"},
                         "_issues": ck["issues"] + label_q, "notes": notes})
        manifest.append({**base, "pair_id": f"synth_{sid}_N", "pair_kind": "원본 정상 후보", "reference_cut": ref_obj,
                         "check_cut": n_obj or {"path": n_rel}, "gold_candidate": None,
                         "_issues": list(ck["issues"]), "notes": notes})

    # 누수·중복
    dup = defaultdict(list)
    for m in manifest:
        for k in ["check", "ref"]:
            obj = m["check_cut"] if k == "check" else (m["reference_cut"] or {})
            if obj.get("pixel_sha256") and not (k == "ref" and m["pair_kind"] == "원본 정상 후보"):
                dup[obj["pixel_sha256"]].append(f"{m['pair_id']}:{k}")
    for m in manifest:
        hits = []
        if f"episode:{WORK}/{m['episode']}" in keys:
            hits.append("기존 SFT 같은 회차")
        objs = [m["check_cut"], m["reference_cut"] or {}, m["check_cut"].get("derived_from") or {}]
        for o in objs:
            if o.get("file_sha256") and (f"file:{o['file_sha256']}" in keys or o["file_sha256"] in drive_files):
                hits.append(f"file hash가 기존 SFT·Drive 다른 파일과 같음 {o.get('path')}")
            if o.get("pixel_sha256") and f"pixel:{o['pixel_sha256']}" in keys:
                hits.append(f"pixel hash가 기존 SFT와 같음 {o.get('path')}")
        m["leakage"] = hits
        m["duplicates"] = sorted({x for o in objs if o.get("pixel_sha256") for x in dup.get(o["pixel_sha256"], [])
                                  if not x.startswith(m["pair_id"])} - {f"{m['pair_id'][:-1]}{s}:ref" for s in "EN"})
    e_ready = set()
    for m in manifest:
        issues = m.pop("_issues")
        if m["leakage"] or m["duplicates"]:
            m["tier"], m["reasons"] = "중복·누수로 제외", m["leakage"] + [f"중복 {m['duplicates']}"] * bool(m["duplicates"])
        elif m["pair_kind"] == "합성 오류":
            m["tier"] = "추가 확인 필요" if issues else "학습 입력 생성 가능"
            m["reasons"] = issues
            if not issues:
                e_ready.add(m["case_id"])
    for m in manifest:
        if m["pair_kind"] != "원본 정상 후보" or m.get("tier") == "중복·누수로 제외":
            continue
        if m["case_id"] in e_ready:
            m.update(tier="학습 입력 생성 가능", reasons=[], gold_candidate=dict(NORMAL_GOLD))
            m["label_evidence"]["normal_confirmation"] = CONFIRMATION
        else:
            m.update(tier="추가 확인 필요", reasons=["같은 사례의 오류 pair가 학습 가능이 아님"])
    seen = {}
    for m in manifest:
        k = ((m["reference_cut"] or {}).get("pixel_sha256"), m["check_cut"].get("pixel_sha256"))
        m["unique_pair_key"] = f"{(k[0] or 'none')[:16]}|{(k[1] or 'none')[:16]}"
        m["duplicate_of"] = seen.get(k)
        seen.setdefault(k, m["pair_id"])
    tiers = {"학습 입력 생성 가능": "ready", "추가 확인 필요": "needs_check", "중복·누수로 제외": "excluded"}
    for t, name in tiers.items():
        (out / f"manifest_{name}.jsonl").write_text(
            "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest if m["tier"] == t))
    (out / "manifest_all.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest))
    (out / "cut_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    counts = defaultdict(Counter)
    for m in manifest:
        counts[f"{m['pair_kind']}|{m['target']['종류'] if m['pair_kind'] == '합성 오류' else '정상'}"][m["tier"]] += 1
    outside = [c["outside_max"] for c in checks.values() if "outside_max" in c]
    summary = {"xlsx": str(xlsx), "xlsx_sha256": A.fsha(xlsx), "cases": len(checks),
               "pair_counts": {k: dict(v) for k, v in sorted(counts.items())},
               "issues": {k: v["issues"] for k, v in checks.items() if v["issues"]},
               "outside_lowamp": {"cases_measured": len(outside), "max_diff_distribution": dict(sorted(Counter(outside).items()))},
               "existing_reference": {"sft_keys": len(keys), "drive_other_png_hashes": len(drive_files)}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ["cases", "pair_counts", "issues", "outside_lowamp"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["drive", "outputs", "xlsx", "out"]:
        p.add_argument("--" + a, type=Path, required=True)
    main(**vars(p.parse_args()))
