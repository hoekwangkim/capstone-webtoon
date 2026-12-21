# 캐릭터 시트 만들기 (task_15): 인물마다 씨앗 그림과 CCIP 거리가 가까운 그림을 골라 "후보 폴더"를 만든다.
# 쓰는 법: python rank.py <인물ID> [<인물ID> ...]   (dghs-imgutils 가상환경: ~/Downloads/ccip_eval/venv)
# 입력: people.json(인물의 작품 폴더), seeds.json(씨앗 그림), detect_<작품폴더>_epNNN.jsonl(이 폴더와 ../ccip_eval)
# 정답 보호: 오류 y 범위(앞뒤 100px)와 겹치는 그림, y 없는 오류 줄이 있는 회차의 그림은 후보 폴더에 복사하지 않는다(make_sheet.safe).
#   후보 폴더만 보면 오류 컷을 볼 일이 없다. ~/Downloads/sheet_make/crops·boxes는 오류 컷이 섞여 있으니 열지 않는다.
# 출력(레포 밖): ~/Downloads/sheet_make/cand/<인물ID>/
#   NN_<작품폴더>_epNNN_<그림>.jpg (가까운 순 상위 TOP개), _sheetK.jpg (번호를 적은 한눈 그림, 12개씩), cand.json
# 특징값: ccip-caformer 기본 model. 회차마다 ~/Downloads/sheet_make/feat/<태그>.npz에 저장해 다시 쓴다.
import glob
import json
import os
import shutil
import sys

import numpy as np
from imgutils.metrics import ccip_batch_differences, ccip_extract_feature
from PIL import Image, ImageDraw, ImageFont

from make_sheet import CROPS, DETECT, FONT, HERE, safe

BASE = os.path.expanduser("~/Downloads/sheet_make")
TOP, MIN_SIDE = 48, 120


def crop_path(tag, name):
    return next(os.path.join(c, tag, name) for c in CROPS if os.path.exists(os.path.join(c, tag, name)))


def episodes(folders):
    out = {}
    for d in DETECT:
        for f in glob.glob(os.path.join(d, "detect_*.jsonl")):
            tag = os.path.basename(f)[7:-6]
            fol, ep = tag.rsplit("_ep", 1)
            if fol in folders and tag not in out:
                out[tag] = (fol, int(ep), f)
    return out


def safe_crops(fol, ep, jsonl):
    rows = []
    for line in open(jsonl):
        j = json.loads(line)
        for p in j["persons"]:
            b = p["box"]
            if min(b[2] - b[0], b[3] - b[1]) < MIN_SIDE:
                continue
            y0, y1 = j["y0"] + b[1], j["y0"] + b[3]
            if safe(fol, ep, y0, y1)[0]:
                rows.append((p["crop"], y0, y1, b[2] - b[0], b[3] - b[1]))
    return rows


def feats(tag, names):
    os.makedirs(os.path.join(BASE, "feat"), exist_ok=True)
    f = os.path.join(BASE, "feat", tag + ".npz")
    have = {}
    if os.path.exists(f):
        z = np.load(f)
        have = dict(zip(z["names"].tolist(), z["feats"]))
    miss = [n for n in names if n not in have]
    for n in miss:
        have[n] = np.asarray(ccip_extract_feature(Image.open(crop_path(tag, n)).convert("RGB")))
    if miss:
        np.savez(f, names=np.array(list(have)), feats=np.stack(list(have.values())))
    return [have[n] for n in names]


def main(pids):
    people = {p["인물ID"]: p for p in json.load(open(os.path.join(HERE, "people.json")))["인물"]}
    seeds = json.load(open(os.path.join(HERE, "seeds.json")))["씨앗"]
    font = ImageFont.truetype(FONT, 26)
    for pid in pids:
        P = people[pid]
        sd = [np.asarray(ccip_extract_feature(Image.open(os.path.join(BASE, "seed", pid, s + ".jpg")).convert("RGB")))
              for s in seeds[pid]["그림"]]
        if not sd:
            print(f"{pid}: 씨앗 없음, 건너뜀")
            continue
        allc, skipped = [], []
        for tag, (fol, ep, jsonl) in sorted(episodes(P["폴더"]).items()):
            if safe(fol, ep, 0, 0)[1] == "y 없는 오류 줄이 있는 회차":
                skipped.append(tag)
                continue
            rows = safe_crops(fol, ep, jsonl)
            if not rows:
                continue
            fs = feats(tag, [r[0] for r in rows])
            diff = np.asarray(ccip_batch_differences(sd + fs))[: len(sd), len(sd):]
            for r, dist in zip(rows, diff.min(axis=0)):
                allc.append({"폴더": fol, "회차": ep, "그림": r[0][:-4], "거리": round(float(dist), 3),
                             "y": [int(r[1]), int(r[2])], "크기": [int(r[3]), int(r[4])]})
        allc.sort(key=lambda c: c["거리"])
        out = os.path.join(BASE, "cand", pid)
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        top = allc[:TOP]
        tiles = []
        for k, c in enumerate(top, 1):
            name = f"{k:02d}_{c['폴더']}_ep{c['회차']:03d}_{c['그림']}.jpg"
            shutil.copy(crop_path(f"{c['폴더']}_ep{c['회차']:03d}", c["그림"] + ".jpg"), os.path.join(out, name))
            c["파일"] = name
            tiles.append((f"{k:02d}", Image.open(os.path.join(out, name)).convert("RGB")))
        T = 300
        for s in range(0, len(tiles), 12):
            part = tiles[s:s + 12]
            sheet = Image.new("RGB", (4 * T, 3 * (T + 36)), "white")
            dr = ImageDraw.Draw(sheet)
            for k, (lab, im) in enumerate(part):
                im = im.copy()
                im.thumbnail((T - 8, T - 8))
                x, y = (k % 4) * T, (k // 4) * (T + 36)
                sheet.paste(im, (x + 4, y + 4))
                dr.text((x + 6, y + T), lab, fill="red", font=font)
            sheet.save(os.path.join(out, f"_sheet{s // 12 + 1}.jpg"), quality=85)
        json.dump({"인물": P["이름"], "인물ID": pid, "씨앗": seeds[pid]["그림"], "뺀 회차(y 없는 오류 줄)": skipped,
                   "후보 수(정답 보호 뒤)": len(allc), "후보": top}, open(os.path.join(out, "cand.json"), "w"),
                  ensure_ascii=False, indent=1)
        print(f"{pid} {P['이름']}: 안전한 그림 {len(allc)}개 중 상위 {len(top)}개 → {out}  (뺀 회차 {skipped})")


if __name__ == "__main__":
    main(sys.argv[1:])
