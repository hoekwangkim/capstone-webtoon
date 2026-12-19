"""팀원 신규 합성 데이터(합성오류_목록.xlsx + 작품별 _합성 폴더)를 감사하고 3분류 manifest를 만듭니다.

원본(Drive)과 기존 SFT는 읽기만 합니다. 새 파일은 --out 아래에만 씁니다.
사용: python audit_synth_v1.py --drive <webtoon_data> --outputs <산출물 루트> --out <새 디렉터리>

pair 정의
- E(오류 pair): 기준 컷 = 메모의 '회차 내 기준컷'(원본보관 episode에서 좌표로 자른 독립 미수정 컷), 검사 컷 = error_cut
- N(정상 pair 후보): 기준 컷 = 같은 독립 기준컷, 검사 컷 = normal_cut. 사람 전 범위 검수 근거가 없으면 정상 label을 주지 않습니다.
xlsx의 '비교 대상'(normal_cut↔error_cut)은 같은 컷의 편집 전후라 기존 SFT(서로 다른 두 컷)와 형식이 달라 학습 pair로 쓰지 않고 대응 검사에만 씁니다.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

import numpy as np
import openpyxl
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
WORK_DIRS = {"공작님의 아이만 필요합니다": "공작님의 아이만 필요합니다_합성",
             "하렘의 남자들": "하렘의 남자들_합성", "신의 탑": "신의 탑_2부_합성"}
PARTS = {"머리", "얼굴", "상의", "하의", "손·팔", "신발", "소품", "없음"}
CODES = {"좌우", "생성소멸"}
TEST_WORKS = {"44교시 생존 수업", "히어로킬러"}


def nfc(s):
    return unicodedata.normalize("NFC", s)


def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def psha(arr):
    h, w = arr.shape[:2]
    return hashlib.sha256(f"RGB:{w}:{h}:".encode() + np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_rgb(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def dhash(arr, n=8):
    im = Image.fromarray(arr).convert("L").resize((n + 1, n), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return int("".join("1" if x else "0" for x in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def drive_path(drive, win):
    parts = PureWindowsPath(win).parts
    i = next(k for k, s in enumerate(parts) if s in WORK_DIRS.values())
    return drive.joinpath(*parts[i:]), nfc("/".join(parts[i:]))


CTX = r"문맥 재검수\((\d+)\): ([^\n]+)\n([^\n]*)"
RECORD_SPLIT = r"\n\s*(?:수정 전 기록|이전 기록|이전 제작·검토 기록)"
REF_LINE = r"(?:회차 내 기준컷|회차 내 (?:별도 )?미수정 비교|미수정 기준)"


def latest_context(memo, top, loc):
    """2026-11-28 이후 메모는 최신 기록이 맨 위에 있고 이전 기록이 아래에 이어집니다.
    최신 기록의 문맥 판정을 먼저 쓰고, 없으면 팀원이 적은 현재 상태('위치 확인' 열)로 판단합니다.
    - 검토·재승인 대기, 판정 보류 → 그대로 보류
    - 기존 이미지·대상 유지 → 이전 문맥 판정 그대로(팀원 기록: 사용자 승인을 새 독립 검증 통과로 바꾸지 않음)
    - 사용자 승인 완료 + 별도 미수정 근거 확보 → 적합(보류 사유였던 독립 기준컷을 팀원이 확보하고 승인함)
    - 그 외(근거 보완만 있고 승인 표기 없음 등) → 승인 표기 없음으로 보류"""
    m = re.search(CTX, top)
    if m:
        return m.group(2).strip(), m.group(3).strip(), f"최신 기록 문맥 재검수 {m.group(1)}"
    old = re.search(CTX, memo)
    loc = loc or ""
    if re.search(r"검토 대기|재승인 대기", loc):
        return "팀원 검토 대기", loc, "팀원 최신 상태(위치 확인 열)"
    if "판정 보류" in loc:
        return "판정 보류", loc, "팀원 최신 상태(위치 확인 열)"
    if "기존 이미지·대상 유지" in loc and old:
        return old.group(2).strip(), old.group(3).strip(), f"기존본 유지 승인, 이전 문맥 재검수 {old.group(1)} 판정 유지"
    if "사용자 승인 완료" in loc and "별도 미수정 근거 확보" in loc:
        return "적합", loc, "팀원 최신 상태(위치 확인 열): 사용자 승인 완료·별도 미수정 근거 확보"
    return "승인 표기 없음", loc, "팀원 최신 상태(위치 확인 열)"


def parse_rows(xlsx, latest=False):
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    eps = {}
    for r in list(wb["회차목록"].iter_rows(values_only=True))[1:]:
        if r[0]:
            eps[(nfc(r[0]), str(r[1]))] = {"original_sha": r[4], "group": r[6], "status": r[7], "final": r[8]}
    rows = []
    for i, r in enumerate(wb["목록"].iter_rows(values_only=True), 1):
        r = tuple(nfc(v) if isinstance(v, str) else v for v in r)
        if i == 1 or not any(v is not None for v in r):
            continue
        if latest and r[0] not in WORK_DIRS:
            continue  # 형식이 다른 작품(소녀의 세계)은 별도 감사
        memo = r[10] or ""
        sid = re.match(r"(S\d+)", memo).group(1)
        if latest:
            top = re.split(RECORD_SPLIT, memo)[0]
            verdict, note, source = latest_context(memo, top, r[13])
            lines = [ln for ln in top.split("\n") if re.search(REF_LINE, ln)]
            if not any(re.search(r"P\d+ ?\[", ln) for ln in lines):
                lines = re.findall(r"회차 내 기준컷: ([^\n]+)", memo)[:1]
            ref = " / ".join(lines)
            sha = re.search(r"(?:원본|원고) SHA-256:? ([0-9a-f]{64})", top) or \
                re.search(r"(?:원본|원고) SHA-256:? ([0-9a-f]{64})", memo)
        else:
            ctx = re.search(CTX, memo)
            verdict, note, source = ctx.group(2).strip(), ctx.group(3).strip(), None
            ref = re.search(r"회차 내 기준컷: ([^\n]+)", memo).group(1)
            sha = re.search(r"(?:원본|원고) SHA-256 ([0-9a-f]{64})", memo)
        refs = [{"P": m.group(1), "box": [int(x) for x in m.group(2).split(",")]}
                for m in re.finditer(r"(P\d+) ?\[([\d, ]+)\]" if latest else r"(P\d+) \[([\d, ]+)\]", ref)]
        rows.append({"xlsx_row": i, "case_id": sid, "work": r[0], "episode_label": str(r[1]),
                     "error_win": r[2], "normal_win": r[3], "code": r[4], "person": r[5], "part": r[6],
                     "prop": r[7], "change": r[8], "y0": int(r[11]), "y1": int(r[12]), "location_check": r[13],
                     "context_verdict": verdict, "context_note": note, "context_source": source,
                     "ref_text": ref, "refs": refs, "memo_original_sha": sha.group(1) if sha else None,
                     "name_unconfirmed": "이름 미확인" in memo,
                     "episode_meta": eps.get((r[0], "0.0" if str(r[1]) == "프롤로그" else str(r[1])))})
    return rows


def existing_keys(outputs, drive):
    """기존 SFT(train/validation/보류) leakage key와 Drive의 비합성 PNG file hash."""
    keys = {}
    base = outputs / "sft_sheet_v1/base"
    for name in ["examples.metadata.jsonl", "held_targets.jsonl"]:
        for line in (base / name).read_text().splitlines():
            m = json.loads(line)
            for k in m["leakage_keys"]:
                keys.setdefault(nfc(k), set()).add(f"{m.get('split', 'held')}:{m['id']}")
    drive_files = {}
    for p in drive.rglob("*.png"):
        rel = nfc(p.relative_to(drive).as_posix())
        if rel.split("/")[0] in WORK_DIRS.values():
            continue
        drive_files.setdefault(fsha(p), []).append(rel)
    return keys, drive_files


def locate(orig, cut, y0):
    """cut이 orig[y0:y0+h]의 어느 x에 있는지 찾습니다. 없으면 None."""
    h, w = cut.shape[:2]
    if y0 < 0 or y0 + h > orig.shape[0] or w > orig.shape[1]:
        return None
    strip = orig[y0:y0 + h]
    for x in range(orig.shape[1] - w + 1):
        if np.array_equal(strip[0, x:x + w], cut[0]) and np.array_equal(strip[:, x:x + w], cut):
            return x
    return None


def main(drive, outputs, out, xlsx=None, latest_record=False):
    out.mkdir(exist_ok=False)
    xlsx = xlsx or drive / "합성오류_목록.xlsx"
    rows = parse_rows(xlsx, latest_record)
    keys, drive_files = existing_keys(outputs, drive)
    heldout = {(nfc(x[0]), x[1]) for x in json.loads((outputs / "sft_sheet_v1/protocol.json").read_text())["heldout_episodes"]}
    sft_eps = {k.split(":", 1)[1]: v for k, v in keys.items() if k.startswith("episode:")}

    # 파일 목록
    inventory = {}
    for wd in WORK_DIRS.values():
        for p in sorted((drive / wd).rglob("*.png")):
            inventory[nfc(p.relative_to(drive).as_posix())] = p
    listed = set()
    by_episode = defaultdict(list)
    for r in rows:
        ep_path, ep_rel = drive_path(drive, r["error_win"])
        np_path, np_rel = drive_path(drive, r["normal_win"])
        r["error_rel"], r["normal_rel"] = ep_rel, np_rel
        r["episode_dir"] = ep_rel.rsplit("/", 1)[0]
        listed.update([ep_rel, np_rel])
        by_episode[r["episode_dir"]].append(r)

    cut_files = {k for k in inventory if re.search(r"/(error|normal)_cut(_\d+)?\.png$", k)}
    files_only = sorted(cut_files - listed)
    listed_only = sorted(k for k in listed if k not in inventory)

    # 회차 단위 검사
    episode_checks = {}
    cut_info = {}
    for epdir, cases in sorted(by_episode.items()):
        wd, ep = epdir.split("/")
        orig_rel, final_rel = f"{wd}/원본보관/{ep}/episode.png", f"{epdir}/episode.png"
        ec = {"original": orig_rel, "final": final_rel, "issues": []}
        orig = final = None
        if orig_rel in inventory:
            ec["original_file_sha"] = fsha(inventory[orig_rel])
            orig = load_rgb(inventory[orig_rel])
            ec["size"] = [orig.shape[1], orig.shape[0]]
        else:
            ec["issues"].append("원본보관 episode 없음")
        if final_rel in inventory:
            ec["final_file_sha"] = fsha(inventory[final_rel])
            final = load_rgb(inventory[final_rel])
        else:
            ec["issues"].append("최종 episode 없음")
        listed_sha = {c["episode_meta"]["original_sha"] for c in cases if c["episode_meta"]} | \
                     {c["memo_original_sha"] for c in cases if c["memo_original_sha"]}
        ec["listed_original_sha"] = sorted(listed_sha)
        if orig is not None and ec["original_file_sha"] not in listed_sha:
            ec["issues"].append("원본보관 SHA가 목록 SHA와 다름")
        if orig is not None and final is not None:
            if orig.shape != final.shape:
                ec["issues"].append("원본·최종 episode 크기 다름")
            else:
                rows_changed = np.flatnonzero(np.any(orig != final, axis=(1, 2)))
                allowed = np.zeros(orig.shape[0], bool)
                for c in cases:
                    allowed[c["y0"]:c["y1"]] = True
                outside = rows_changed[~allowed[rows_changed]]
                ec["changed_rows"] = int(rows_changed.size)
                ec["changed_rows_outside_listed"] = int(outside.size)
                if outside.size:
                    ec["issues"].append(f"목록 y구간 밖 변경 {outside.size}행(첫 y={int(outside[0])})")
        for c in cases:
            ci = {"issues": [], "notes": []}
            n_p, e_p = inventory.get(c["normal_rel"]), inventory.get(c["error_rel"])
            if n_p is None or e_p is None:
                ci["issues"].append("목록의 컷 파일 없음")
                cut_info[c["case_id"]] = ci
                continue
            nrm, err = load_rgb(n_p), load_rgb(e_p)
            ci.update({"normal_file_sha": fsha(n_p), "error_file_sha": fsha(e_p),
                       "normal_pixel_sha": psha(nrm), "error_pixel_sha": psha(err),
                       "size": [nrm.shape[1], nrm.shape[0]], "normal_dhash": dhash(nrm), "error_dhash": dhash(err)})
            if nrm.shape != err.shape:
                ci["issues"].append("normal·error 크기 다름")
            else:
                d = np.any(nrm != err, axis=2)
                ys, xs = np.nonzero(d)
                ci["changed_pixels"] = int(d.sum())
                if d.sum() == 0:
                    ci["issues"].append("normal·error 픽셀 동일(합성 변경 없음)")
                else:
                    ci["change_bbox_in_cut"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if nrm.shape[0] != c["y1"] - c["y0"]:
                ci["issues"].append(f"컷 높이 {nrm.shape[0]} ≠ 목록 y구간 {c['y1'] - c['y0']}")
            if orig is not None:
                x = locate(orig, nrm, c["y0"])
                ci["normal_x0_in_original"] = x
                if x is None:
                    ci["issues"].append("normal_cut이 원본보관 episode의 목록 y구간 crop과 불일치")
                elif final is not None and orig.shape == final.shape:
                    if not np.array_equal(final[c["y0"]:c["y0"] + nrm.shape[0], x:x + nrm.shape[1]], err):
                        ci["issues"].append("error_cut이 최종 episode 같은 위치 crop과 불일치")
            refs = []
            for ref in c["refs"]:
                x0, y0, x1, y1 = ref["box"]
                rr = dict(ref)
                if orig is None or not (0 <= x0 < x1 <= orig.shape[1] and 0 <= y0 < y1 <= orig.shape[0]):
                    rr["issue"] = "기준컷 좌표가 episode 밖"
                else:
                    crop = orig[y0:y1, x0:x1]
                    rr["pixel_sha"] = psha(crop)
                    rr["dhash"] = dhash(crop)
                    rr["size"] = [x1 - x0, y1 - y0]
                    if final is not None and orig.shape == final.shape and not np.array_equal(final[y0:y1, x0:x1], crop):
                        rr["issue"] = "기준컷 구간이 최종 episode에서 변경됨"
                    own = y0 < c["y1"] and c["y0"] < y1
                    other = [o["case_id"] for o in cases if o is not c and y0 < o["y1"] and o["y0"] < y1]
                    if own:
                        rr["issue"] = "기준컷이 검사 컷 자신과 y구간 겹침"
                    elif other:
                        rr["issue"] = f"기준컷이 다른 합성 대상 {','.join(other)}과 y구간 겹침"
                refs.append(rr)
            ci["refs"] = refs
            cut_info[c["case_id"]] = ci
        episode_checks[epdir] = ec
        del orig, final

    # 중복 (신규 데이터 내부)
    dup = defaultdict(list)
    for c in rows:
        ci = cut_info[c["case_id"]]
        for kind in ["normal", "error"]:
            if f"{kind}_pixel_sha" in ci:
                dup[("cut", ci[f"{kind}_pixel_sha"])].append(f"{c['case_id']}:{kind}")
        for rr in ci.get("refs", []):
            if "pixel_sha" in rr:
                dup[("ref", rr["pixel_sha"])].append(f"{c['case_id']}:{rr['P']}")
    dup_groups = {f"{k[0]}:{k[1][:12]}": v for k, v in dup.items() if len(v) > 1}
    near = []
    items = [(f"{c['case_id']}:normal", cut_info[c["case_id"]].get("normal_dhash")) for c in rows]
    items = [x for x in items if x[1] is not None]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if bin(items[i][1] ^ items[j][1]).count("1") <= 4:
                near.append([items[i][0], items[j][0], bin(items[i][1] ^ items[j][1]).count("1")])

    # 그룹: 원본 그룹(회차 단위). 하렘 프롤로그·9화 연결 그룹은 목록에 적힌 이름을 그대로 씁니다.
    def group_of(c):
        g = c["episode_meta"]["group"] if c["episode_meta"] else None
        return g or f"auto_{c['episode_dir']}"

    def gid(c):
        return group_of(c)

    # 누수
    def leak_of(c, ci):
        hits = []
        work, epn = c["work"], c["episode_dir"].split("/")[1]
        if work in TEST_WORKS:
            hits.append(f"예약 시험셋 작품 {work}")
        num = int(re.sub(r"\D", "", epn) or -1) if epn != "ep_prologue" else None
        if num is not None and (work, num) in heldout:
            hits.append(f"기존 validation 회차 {work} ep{num:03d}")
        ek = f"{work}/{epn}"
        if ek in sft_eps:
            hits.append(f"기존 SFT 회차 {ek}: {sorted(sft_eps[ek])}")
        for kind in ["normal_file_sha", "error_file_sha"]:
            if ci.get(kind) and f"file:{ci[kind]}" in keys:
                hits.append(f"{kind} = 기존 SFT {sorted(keys['file:' + ci[kind]])}")
            if ci.get(kind) in drive_files:
                hits.append(f"{kind} = Drive 기존 파일 {drive_files[ci[kind]]}")
        for kind in ["normal_pixel_sha", "error_pixel_sha"]:
            if ci.get(kind) and f"pixel:{ci[kind]}" in keys:
                hits.append(f"{kind} = 기존 SFT {sorted(keys['pixel:' + ci[kind]])}")
        for rr in ci.get("refs", []):
            if rr.get("pixel_sha") and f"pixel:{rr['pixel_sha']}" in keys:
                hits.append(f"기준컷 {rr['P']} = 기존 SFT {sorted(keys['pixel:' + rr['pixel_sha']])}")
        ec = episode_checks[c["episode_dir"]]
        for k in ["original_file_sha", "final_file_sha"]:
            if ec.get(k) in drive_files:
                hits.append(f"{k} = Drive 기존 파일 {drive_files[ec[k]]}")
        return hits

    manifest = []
    for c in rows:
        ci = cut_info[c["case_id"]]
        ec = episode_checks[c["episode_dir"]]
        leaks = leak_of(c, ci)
        dups = [k for k, v in dup_groups.items() if any(x.startswith(c["case_id"] + ":") for x in v)]
        common_issues = list(ec["issues"]) + ci["issues"]
        good_refs = [r for r in ci.get("refs", []) if "issue" not in r and "pixel_sha" in r]
        ref_issues = [f"{r['P']}: {r['issue']}" for r in ci.get("refs", []) if "issue" in r]
        label_q = []
        if c["code"] not in CODES:
            label_q.append(f"정답 종류 '{c['code']}'가 좌우/생성소멸이 아님")
        if c["part"] not in PARTS:
            label_q.append(f"부위 '{c['part']}'가 schema 값이 아님")
        if c["code"] == "좌우" and not re.search(r"왼|오른", c["change"]):
            label_q.append("좌우인데 변경 설명에 왼/오른 표기 없음")
        if c["code"] == "생성소멸" and not re.search(r"있음|없음|\d+\s*(개|줄|쌍|장|겹)", c["change"]):
            label_q.append("생성소멸인데 변경 설명에 있음/없음·개수 표기 없음")
        notes = []
        if len(c["prop"] or "") > 24:
            notes.append(f"소품명 {len(c['prop'])}자 > schema 24자, 축약 필요")
        if c["name_unconfirmed"]:
            notes.append("인물 이름 미확인(외형 별칭)")
        base = {"case_id": c["case_id"], "xlsx_row": c["xlsx_row"], "work": c["work"],
                "episode": c["episode_label"], "episode_dir": c["episode_dir"], "group_id": gid(c),
                "target": {"person": c["person"], "종류": c["code"], "부위": c["part"], "소품": c["prop"],
                           "change": c["change"]},
                "cut_y_range_in_episode": [c["y0"], c["y1"]],
                "label_evidence": {"production": "팀원 제작 합성(제작 의도로 정답 지정)",
                                   "user_approval": "2026-11-27 사용자(팀원) 승인 기록",
                                   "context_review": (f"{c['context_source']}: {c['context_verdict']}" if c.get("context_source")
                                                      else f"문맥 재검수 20261127: {c['context_verdict']}(검수 주체 미기재)"),
                                   "context_note": c["context_note"]},
                "box": {"status": "확인 필요", "reason": "대상 인물 box 없음(metadata.json·검토자료 미업로드). 변경 영역 bbox만 픽셀 diff로 산출",
                        "change_bbox_in_check_cut": ci.get("change_bbox_in_cut")},
                "leakage": leaks, "duplicates": dups}
        ref = good_refs[0] if good_refs else None
        ref_obj = ({"source": ec["original"], "P": ref["P"], "box_in_episode_xyxy": ref["box"],
                    "pixel_sha256": ref["pixel_sha"], "other_refs": [r["P"] for r in good_refs[1:]]} if ref else None)
        # E pair
        e_reasons = []
        if leaks:
            e_tier = "중복·누수로 제외"
            e_reasons += leaks
        elif any(d.startswith("cut:") for d in dups):
            e_tier = "중복·누수로 제외"
            e_reasons.append(f"신규 데이터 내 동일 컷 {dups}")
        else:
            if c["context_verdict"] != "적합":
                e_reasons.append(f"문맥 재검수 {c['context_verdict']}")
            if ref is None:
                e_reasons.append("독립 기준컷 없음" + (f"({'; '.join(ref_issues)})" if ref_issues else f"({c['ref_text'][:30]})"))
            e_reasons += common_issues + label_q
            e_tier = "추가 확인 필요" if e_reasons else "학습 입력 생성 가능"
        manifest.append({**base, "pair_id": f"synth_{c['case_id']}_E", "pair_kind": "합성 오류",
                         "reference_cut": ref_obj,
                         "check_cut": {"path": c["error_rel"], "file_sha256": ci.get("error_file_sha"),
                                       "pixel_sha256": ci.get("error_pixel_sha"), "size": ci.get("size")},
                         "gold_candidate": {"같은인물": "예", "차이": "있음", "종류": c["code"], "부위": c["part"],
                                            "소품": c["prop"] if c["part"] == "소품" else "없음"},
                         "tier": e_tier, "reasons": e_reasons, "notes": notes + ref_issues})
        # N pair
        n_reasons = []
        if leaks:
            n_tier = "중복·누수로 제외"
            n_reasons += leaks
        elif any(d.startswith("cut:") for d in dups):
            n_tier = "중복·누수로 제외"
            n_reasons.append(f"신규 데이터 내 동일 컷 {dups}")
        else:
            n_reasons.append("정상 label 근거 없음: 기준컷↔normal_cut 전 범위(좌우·생성소멸) 사람 검수 기록 없음")
            if ref is None:
                n_reasons.append("독립 기준컷 없음")
            n_reasons += common_issues
            n_tier = "추가 확인 필요"
        manifest.append({**base, "pair_id": f"synth_{c['case_id']}_N", "pair_kind": "원본 정상 후보",
                         "reference_cut": ref_obj,
                         "check_cut": {"path": c["normal_rel"], "file_sha256": ci.get("normal_file_sha"),
                                       "pixel_sha256": ci.get("normal_pixel_sha"), "size": ci.get("size")},
                         "gold_candidate": None, "tier": n_tier, "reasons": n_reasons, "notes": ref_issues})

    # 고유 pair: (기준컷 pixel, 검사컷 pixel)
    seen = {}
    for m in manifest:
        k = ((m["reference_cut"] or {}).get("pixel_sha256"), m["check_cut"]["pixel_sha256"])
        m["unique_pair_key"] = f"{(k[0] or 'none')[:16]}|{(k[1] or 'none')[:16]}"
        m["duplicate_of"] = seen.get(k)
        seen.setdefault(k, m["pair_id"])

    tiers = {"학습 입력 생성 가능": "ready", "추가 확인 필요": "needs_check", "중복·누수로 제외": "excluded"}
    for t, name in tiers.items():
        (out / f"manifest_{name}.jsonl").write_text(
            "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest if m["tier"] == t))
    (out / "manifest_all.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest))

    counts = defaultdict(Counter)
    for m in manifest:
        counts[f"{m['work']}|{m['pair_kind']}|{m['target']['종류'] if m['pair_kind'] == '합성 오류' else '정상'}"][m["tier"]] += 1
    file_counts = {}
    for wd in WORK_DIRS.values():
        fs = [k for k in inventory if k.startswith(wd + "/")]
        file_counts[wd] = {"total_png": len(fs),
                           "error_cut": sum("/error_cut" in k for k in fs),
                           "normal_cut": sum("/normal_cut" in k for k in fs),
                           "final_episode": sum(k.endswith("/episode.png") and "/원본보관/" not in k for k in fs),
                           "original_episode": sum("/원본보관/" in k for k in fs)}
    summary = {"xlsx": str(xlsx), "xlsx_sha256": fsha(xlsx), "rows": len(rows), "file_counts": file_counts,
               "listed_only": listed_only, "files_only": files_only,
               "episodes_without_rows": sorted({k.rsplit("/", 1)[0] for k in inventory if "/원본보관/" not in k} - set(by_episode)),
               "duplicate_groups": dup_groups, "near_duplicate_normal_cuts_dhash_le4": near,
               "episode_issues": {k: v["issues"] for k, v in episode_checks.items() if v["issues"]},
               "pair_counts": {k: dict(v) for k, v in sorted(counts.items())},
               "unique_pairs": len(seen), "total_pairs": len(manifest),
               "existing_reference": {"sft_keys": len(keys), "drive_nonsynth_png_hashes": len(drive_files)},
               "context_verdicts": {f"{a}|{b}": n for (a, b), n in
                                    Counter((c["work"], c["context_verdict"]) for c in rows).items()}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (out / "episode_checks.json").write_text(json.dumps(episode_checks, ensure_ascii=False, indent=2) + "\n")
    (out / "cut_checks.json").write_text(json.dumps(cut_info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ["rows", "file_counts", "listed_only", "files_only", "pair_counts",
                                              "episode_issues", "duplicate_groups", "unique_pairs"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drive", type=Path, required=True)
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--xlsx", type=Path, help="기본값: <drive>/합성오류_목록.xlsx")
    p.add_argument("--latest-record", action="store_true",
                   help="2026-11-28 이후 누적 메모 형식: 최신 기록 기준으로 문맥 판정·기준컷을 읽고 WORK_DIRS 밖 작품은 건너뜀")
    main(**vars(p.parse_args()))
