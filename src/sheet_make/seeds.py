# 캐릭터 시트 만들기 (task_15): 인물마다 "씨앗 그림"(이 인물이 확실한 그림) 후보를 뽑는다.
# 쓰는 법: python seeds.py   (dghs-imgutils 가상환경: ~/Downloads/ccip_eval/venv)
# 왜: 회차에서 그 인물의 그림을 CCIP 거리로 찾으려면 기준이 되는 그림이 필요하다.
# 어디서: 정답지 「비교 대상」의 정상 컷(normal_cut.png). 오류가 없는 컷이라 봐도 된다(계획서 오염 방지 규칙 4).
#   정답지에서는 「인물」과 「비교 대상」 칸만 읽는다. 오류 컷과 오류 내용은 읽지 않는다.
# 출력(레포 밖): ~/Downloads/sheet_make/seed/<인물ID>/<정답지 행>_<번호>.jpg 와 번호를 적은 한눈 그림 _all.jpg
#   사람이(또는 Claude가) 한눈 그림을 보고 그 인물인 그림을 seeds.json에 적는다.
import json
import math
import os

from imgutils.detect import detect_person
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

from make_sheet import ANSWER, DRIVE, FONT, HERE, nfc

OUT = os.path.expanduser("~/Downloads/sheet_make/seed")


def main():
    import glob
    path = [p for p in glob.glob(os.path.join(DRIVE, "*.xlsx")) if nfc(os.path.basename(p)) == ANSWER][0]
    rows = list(load_workbook(path, read_only=True, data_only=True)["목록"].iter_rows(values_only=True))
    h = [str(c) for c in rows[0]]
    iw, ip, ic = h.index("작품"), h.index("인물"), h.index("비교 대상")
    people = json.load(open(os.path.join(HERE, "people.json")))["인물"]
    font = ImageFont.truetype(FONT, 28)
    for P in people:
        d = os.path.join(OUT, P["인물ID"])
        os.makedirs(d, exist_ok=True)
        tiles = []
        for n, r in enumerate(rows[1:], 2):
            r = list(r) + [None] * len(h)
            if not r[iw] or P["이름"] not in nfc(r[ip] or ""):
                continue
            rel = nfc(r[ic] or "")
            f = os.path.join(DRIVE, "webtoon_data", rel)
            if not rel.endswith(".png") or not os.path.exists(f):
                print(f"{P['이름']} 행 {n}: 정상 컷 파일 없음 ({rel})")
                continue
            im = Image.open(f).convert("RGB")
            for i, (box, _, score) in enumerate(detect_person(im)):
                name = f"{n}_{i}"
                c = im.crop(tuple(int(v) for v in box))
                c.save(os.path.join(d, name + ".jpg"), quality=92)
                tiles.append((name, c))
        if not tiles:
            continue
        cols = 6
        T = 260
        sheet = Image.new("RGB", (cols * T, math.ceil(len(tiles) / cols) * (T + 40)), "white")
        dr = ImageDraw.Draw(sheet)
        for k, (name, c) in enumerate(tiles):
            c.thumbnail((T - 10, T - 10))
            x, y = (k % cols) * T, (k // cols) * (T + 40)
            sheet.paste(c, (x + 5, y + 5))
            dr.text((x + 5, y + T), name, fill="red", font=font)
        sheet.save(os.path.join(d, "_all.jpg"), quality=85)
        print(f"{P['이름']}: 후보 {len(tiles)}개 → {d}/_all.jpg")


if __name__ == "__main__":
    main()
