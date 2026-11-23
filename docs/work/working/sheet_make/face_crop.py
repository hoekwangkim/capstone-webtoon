# 캐릭터 시트 만들기 (task_15): 얼굴 그림에서 얼굴만 남길 상자를 구해 시트 JSON에 적는다.
# 쓰는 법: python face_crop.py <시트 JSON> [그림 파일 이름 ...]  (이름을 주면 그 그림만 다시 잡는다)   (dghs-imgutils가 있는 가상환경: ~/Downloads/ccip_eval/venv)
# 왜: 인물 탐지 상자는 상반신까지 들어가 옷이 보인다. 결정 13으로 옷은 회차 시트가 맡으므로 작품 시트 얼굴 그림에서 옷을 줄인다.
# 방법: imgutils detect_faces 기본값으로 가장 큰 얼굴을 찾고, 머리 모양이 보이게 위 70%·좌우 40%·아래 15% 여유를 더한다.
#   얼굴을 못 찾으면 상자를 적지 않고 알린다(그 그림은 원래 그림을 그대로 쓴다). 사람이 JSON의 "얼굴 상자"를 고쳐도 된다.
import json
import sys

from imgutils.detect import detect_faces
from PIL import Image

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from make_sheet import folder, locate  # noqa: E402

UP, SIDE, DOWN = 0.7, 0.4, 0.15


def main(spec_path, only=()):
    spec = json.load(open(spec_path))
    for g in spec["그림"]:
        if g["종류"].startswith("전신") or (only and g["파일"] not in only):
            continue
        _, _, path = locate(folder(spec, g), g["회차"], g["그림"])
        im = Image.open(path).convert("RGB")
        faces = detect_faces(im)
        if not faces:
            g.pop("얼굴 상자", None)
            print(f"ep{g['회차']} {g['그림']} {g['종류']}: 얼굴 못 찾음 → 원래 그림 사용")
            continue
        (x0, y0, x1, y1), _, score = max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
        w, h = x1 - x0, y1 - y0
        box = [max(0, int(x0 - SIDE * w)), max(0, int(y0 - UP * h)), min(im.width, int(x1 + SIDE * w)), min(im.height, int(y1 + DOWN * h))]
        g["얼굴 상자"] = box
        print(f"ep{g['회차']} {g['그림']} {g['종류']}: 얼굴 {score:.2f} {[int(v) for v in (x0, y0, x1, y1)]} → 상자 {box} (그림 {im.size})")
    json.dump(spec, open(spec_path, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
