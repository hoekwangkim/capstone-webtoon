"""최종보고서 그림 생성기 (2026-12-18).

수치는 아래 출처의 값을 그대로 옮겼습니다. 출처와 다르면 출처를 믿습니다.
- 286쌍 조건 비교·S6: docs/work/report/task_28_report.md
- 44교시 학습 전후·구성 비교·회차 전체: docs/work/report/task_22_report.md
- 데이터 감소: docs/work/working/fold3/데이터_한장표.md

원고 그림이 들어간 fig01~03, fig12는 레포 밖 bundle(fold3_v3)과 데모 영상에서 만듭니다.

사용: /opt/anaconda3/bin/python make_figures.py --bundle <outputs/fold3_v3> --demo <demo.mp4>
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"
REPO = HERE.parents[2]
ROI = REPO / "docs/work/working/fold3/s6_roi_labels.json"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"

font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

C_BASE = "#9aa5b1"   # 학습 전·기준
C_MAIN = "#2f6fd6"   # 최종 모델
C_ACC = "#e0802b"    # 강조
C_BAD = "#c8423b"


def pil_font(size, bold=False):
    return ImageFont.truetype(FONT_PATH, size, index=6 if bold else 0)


# ---------- 원고 그림 예시 ----------

def load_meta(bundle):
    meta = {}
    for f in bundle.glob("eval_*/t44.metadata.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                m["_dir"] = f.parent
                meta[m["id"]] = m
    return meta


def pair_panel(m, roi, title, sub, height=620):
    """기준 컷·검사 컷을 나란히 놓고, 정답 위치(노란 box)와 확대 그림을 붙입니다."""
    imgs = [Image.open(m["_dir"] / p).convert("RGB") for p in m["images"]]
    pad, gap = 30, 40
    scaled, boxes = [], []
    for im, b in zip(imgs, roi):
        s = height / im.height
        im2 = im.resize((round(im.width * s), height), Image.LANCZOS)
        d = ImageDraw.Draw(im2)
        bb = [round(v * s) for v in b]
        d.rectangle([bb[0] - 4, bb[1] - 4, bb[2] + 4, bb[3] + 4], outline=(255, 200, 0), width=6)
        scaled.append(im2)
        boxes.append(b)
    zoom = 300
    crops = []
    for im, b in zip(imgs, boxes):
        w, h = b[2] - b[0], b[3] - b[1]
        side = max(w, h) * 1.6 + 20
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        box = [max(0, cx - side / 2), max(0, cy - side / 2), min(im.width, cx + side / 2), min(im.height, cy + side / 2)]
        c = im.crop([round(v) for v in box])
        s = zoom / max(c.size)
        crops.append(c.resize((round(c.width * s), round(c.height * s)), Image.LANCZOS))
    top_w = sum(i.width for i in scaled) + gap
    W = max(top_w, 2 * zoom + gap) + 2 * pad
    H = pad + 70 + height + 50 + zoom + 60 + pad
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    d.text((pad, pad), title, fill=(20, 20, 20), font=pil_font(34, True))
    d.text((pad, pad + 44), sub, fill=(90, 90, 90), font=pil_font(22))
    x = (W - top_w) // 2
    y = pad + 80
    labels = ["기준 컷", "검사 컷"]
    xs = []
    for im, lab in zip(scaled, labels):
        canvas.paste(im, (x, y))
        d.text((x, y + height + 8), lab, fill=(40, 40, 40), font=pil_font(24, True))
        xs.append(x)
        x += im.width + gap
    y2 = y + height + 50
    x = (W - (crops[0].width + crops[1].width + gap)) // 2
    for c, lab in zip(crops, labels):
        canvas.paste(c, (x, y2))
        d.rectangle([x - 2, y2 - 2, x + c.width + 2, y2 + c.height + 2], outline=(255, 200, 0), width=4)
        d.text((x, y2 + c.height + 8), f"{lab} 확대", fill=(40, 40, 40), font=pil_font(22))
        x += c.width + gap
    return canvas


def examples(bundle):
    meta = load_meta(bundle)
    roi = {l["id"]: l["roi"] for l in json.loads(ROI.read_text(encoding="utf-8"))["labels"]}
    specs = [
        ("fig01_real_lr.png", "err_92846e30a78d4fde_r61",
         "실제 오류 · 좌우", "사신소년 2부 — 허리 검집이 인물 기준 오른쪽에서 왼쪽으로 바뀜"),
        ("fig02_real_gs.png", "t44_error_95",
         "실제 오류 · 생성소멸", "44교시 생존 수업 — 목 아래 단추가 사라짐. 사람이 표시한 부위는 검사 컷에서 16×22px"),
        ("fig03a_synth_gs.png", "synth_S178_E",
         "합성 오류 · 생성소멸", "소녀의 세계 — 안경을 지운 합성 오류"),
        ("fig03b_synth_lr.png", "synth_S060_E",
         "합성 오류 · 좌우", "하렘의 남자들 — 가슴 훈장을 반대쪽으로 옮긴 합성 오류"),
    ]
    for name, pid, title, sub in specs:
        pair_panel(meta[pid], roi[pid], title, sub).save(FIG / name, optimize=True)
    # 합성 두 장을 한 그림으로
    a, b = Image.open(FIG / "fig03a_synth_gs.png"), Image.open(FIG / "fig03b_synth_lr.png")
    W = a.width + b.width + 20
    c = Image.new("RGB", (W, max(a.height, b.height)), "white")
    c.paste(a, (0, 0)); c.paste(b, (a.width + 20, 0))
    c.save(FIG / "fig03_synth.png", optimize=True)
    (FIG / "fig03a_synth_gs.png").unlink(); (FIG / "fig03b_synth_lr.png").unlink()


def demo_frame(demo):
    import cv2
    cap = cv2.VideoCapture(str(demo))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    for sec, name in [(24.5, "fig12_demo_episode.png"), (38.0, "fig13_demo_pair.png")]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, frame = cap.read()
        if ok:
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(FIG / name, optimize=True)
    cap.release()


# ---------- 구조도 ----------

def fig_pipeline():
    """12/2 구조도(gen4.py)를 문구만 고쳐 다시 렌더합니다. 원본 파일은 고치지 않습니다."""
    src = REPO / "docs/work/working/end2end/pipeline_diagram_src"
    code = (src / "gen4.py").read_text(encoding="utf-8")
    old = "놓친 오류 13개 중 7개가 여기서 빠짐"
    assert code.count(old) == 1
    with tempfile.TemporaryDirectory() as td:
        for f in src.glob("*.jpg"):
            shutil.copy(f, td)
        (Path(td) / "gen.py").write_text(code.replace(old, "정답 오류 13개 중 7개가 여기서 빠짐"), encoding="utf-8")
        subprocess.run([sys.executable, "gen.py"], cwd=td, check=True)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1600,900", f"--user-data-dir={td}/prof", f"--screenshot={FIG / 'fig04_pipeline.png'}",
                        f"file://{td}/pipeline4.html"], check=True, capture_output=True, timeout=90)


# ---------- 그래프 ----------

def bar_labels(ax, bars, fmt="{:.0f}", dy=0.5):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=9)


def fig_data_flow():
    steps = ["처음 모음\n(~11/29)", "얼굴 안 보이는\n쌍 제외 (12/2)", "모호한 괴물\n2쌍 제외 (12/3)", "팀원 검토로\n제외 (12/4)"]
    err = [253, 181, 179, 111]
    nor = [260, 210, 210, 175]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = range(len(steps))
    b1 = ax.bar(x, err, color=C_ACC, label="오류 쌍")
    b2 = ax.bar(x, nor, bottom=err, color=C_BASE, label="정상 쌍")
    for i in x:
        ax.text(i, err[i] / 2, str(err[i]), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        ax.text(i, err[i] + nor[i] / 2, str(nor[i]), ha="center", va="center", color="white", fontsize=10)
        ax.text(i, err[i] + nor[i] + 8, f"{err[i] + nor[i]}쌍", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(list(x)); ax.set_xticklabels(steps, fontsize=9)
    ax.set_ylim(0, 580); ax.set_ylabel("쌍 수")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("평가 데이터가 줄어든 과정 (쌍 단위)", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "fig05_data_flow.png"); plt.close(fig)


def fig_funnel():
    steps = ["정답 오류", "검사 컷에서\n인물 탐지", "오류 인물이\nbox로 잡힘", "같은 인물\n앞 컷과 짝", "판정 모델\n「있음」"]
    vals = [13, 9, 6, 5, 2]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    colors = [C_BASE, C_BAD, C_BAD, C_ACC, C_MAIN]
    bars = ax.bar(range(5), vals, color=colors)
    bar_labels(ax, bars, dy=0.2)
    for i in range(1, 5):
        lost = vals[i - 1] - vals[i]
        ax.annotate(f"-{lost}", xy=(i - 0.5, max(vals[i - 1], vals[i]) + 1.2), ha="center", color=C_BAD, fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels(steps, fontsize=9)
    ax.set_ylim(0, 16); ax.set_ylabel("남은 오류 (줄)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("회차 전체 실행에서 오류가 빠지는 단계 (44교시 13회차, 12/1)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig06_funnel.png"); plt.close(fig)


def fig_t44_train():
    # 시트로 학습한 모델(+A, +A+B)은 시트 없이 시험한 값과 시트를 넣고 시험한 값을 따로 보여 줍니다(task_22_stage5_result.md).
    names = ["학습 전", "학습 1회", "학습 2회", "학습 3회", "가설 A", "가설 A\n(시험도 시트)", "가설 B", "A+B", "A+B\n(시험도 시트)"]
    yes = [3, 9, 5, 6, 5, 6, 6, 7, 7]
    fp = [19, 7, 6, 6, 7, 9, 16, 16, 11]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2))
    cols = [C_BASE, C_MAIN, C_MAIN, C_MAIN] + [C_ACC] * 5
    for ax, v, t, top in [(axes[0], yes, "오류 쌍에 「있음」 (/13)", 13), (axes[1], fp, "정상 쌍에 잘못 「있음」 (/39)", 39)]:
        bars = ax.bar(range(9), v, color=cols, zorder=2)
        bar_labels(ax, bars, dy=top * 0.01)
        ax.set_xticks(range(9)); ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylim(0, top * 1.0 if top == 13 else 24); ax.set_title(t, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhspan(5, 9, color=C_MAIN, alpha=0.08, zorder=0)
    axes[0].set_yticks([0, 3, 6, 9, 12])
    axes[0].text(8.4, 9.2, "같은 설정 세 번의 범위 5~9", ha="right", fontsize=8, color=C_MAIN)
    fig.suptitle("44교시 52쌍: 학습 전후와 가설 A·B 비교", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig07_t44_train.png"); plt.close(fig)


def fig_conditions():
    names = ["학습\n안 함", "LoRA\n20 epoch\n(최종)", "질문\n수정 1", "질문\n수정 2", "인물만\n잘라 넣기", "LoRA\n7 epoch", "7 epoch +\n그림 encoder"]
    P = [0.404, 0.478, 0.458, 0.442, 0.407, 0.354, 0.476]
    R = [0.360, 0.396, 0.243, 0.306, 0.450, 0.153, 0.180]
    F = [0.381, 0.433, 0.318, 0.362, 0.427, 0.214, 0.261]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.26
    x = list(range(len(names)))
    ax.bar([i - w for i in x], P, w, color="#8fb3ea", label="precision")
    ax.bar(x, R, w, color=C_ACC, label="recall")
    bf = ax.bar([i + w for i in x], F, w, color=C_MAIN, label="F1")
    for b in bf:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.559, color=C_BAD, ls="--", lw=1)
    ax.text(6.6, 0.567, "모두 「있음」 F1 0.559", color=C_BAD, ha="right", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 0.68)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.5)
    ax.set_title("286쌍의 조건별 성능", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig08_conditions.png"); plt.close(fig)


def fig_real_vs_synth():
    groups = ["실제 오류 17쌍\n「있음」 답", "실제 오류 17쌍\n근거까지 맞음", "합성 오류 94쌍\n근거까지 맞음"]
    zs = [13, 7, 4]
    lo = [2, 0, 12]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    w = 0.36
    x = list(range(3))
    b1 = ax.bar([i - w / 2 for i in x], zs, w, color=C_BASE, label="학습하지 않은 모델")
    b2 = ax.bar([i + w / 2 for i in x], lo, w, color=C_MAIN, label="최종 모델 (LoRA)")
    bar_labels(ax, b1, dy=0.2); bar_labels(ax, b2, dy=0.2)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, 16); ax.set_ylabel("쌍 수")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("실제 오류와 합성 오류에서 갈린 결과 (286쌍 중)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig09_real_vs_synth.png"); plt.close(fig)


def fig_location():
    names = ["원본 그림", "인물 부분만", "인물 부분 +\n위치 표시", "정답 위치\n확대"]
    gs = [0, 1, 8, 7]
    lr = [4, 4, 4, 3]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.36
    x = list(range(4))
    b1 = ax.bar([i - w / 2 for i in x], gs, w, color=C_ACC, label="생성소멸 20쌍")
    b2 = ax.bar([i + w / 2 for i in x], lr, w, color=C_MAIN, label="좌우 20쌍")
    bar_labels(ax, b1, dy=0.15); bar_labels(ax, b2, dy=0.15)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 11); ax.set_ylabel("근거까지 맞은 쌍")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("볼 위치를 알려 주면? (오류 40쌍, 학습하지 않은 모델)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig10_location.png"); plt.close(fig)


def fig_proposal():
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.axis("off"); ax.set_xlim(-0.15, 10.05); ax.set_ylim(0, 4.2)

    def box(x, y, w, h, text, fc):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#555", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#3a62c4", lw=1.6))

    ax.text(0, 3.95, "(a) 지금 구조", fontsize=10, fontweight="bold")
    box(0.0, 2.6, 1.9, 1.0, "기준 컷·검사 컷\n(CCIP 최근접 1컷)", "#f2f2f2")
    box(2.6, 2.6, 3.4, 1.0, "Qwen3-VL이 한 번에\n차이 찾기 + 오류 판단", "#cfe0f7")
    box(6.7, 2.6, 3.2, 1.0, "오류 여부·종류·근거", "#f2f2f2")
    arrow(1.95, 3.1, 2.55, 3.1); arrow(6.05, 3.1, 6.65, 3.1)
    ax.text(0, 2.05, "(b) 검토 중인 구조", fontsize=10, fontweight="bold")
    box(0.0, 0.3, 1.9, 1.3, "기준 컷 선정\n비교 부위가 잘 보이는\n같은 인물 컷", "#f2f2f2")
    box(2.4, 0.3, 2.3, 1.3, "차이 후보 찾기\nDINOv2 대응 부위\n비교 → 후보 영역", "#fde3c8")
    box(5.2, 0.3, 2.3, 1.3, "VLM 검증\n후보 영역 + 전체 장면\n가림·시점·행동인가?", "#cfe0f7")
    box(8.0, 0.3, 1.9, 1.3, "위치·확대 그림·근거\n(어려우면 보류)", "#f2f2f2")
    arrow(1.95, 0.95, 2.35, 0.95); arrow(4.75, 0.95, 5.15, 0.95); arrow(7.55, 0.95, 7.95, 0.95)
    fig.tight_layout(); fig.savefig(FIG / "fig11_proposal.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, help="fold3_v3 bundle 폴더")
    ap.add_argument("--demo", type=Path, help="demo.mp4")
    ap.add_argument("--pipeline", action="store_true", help="구조도도 다시 렌더(Chrome 필요)")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    fig_data_flow(); fig_funnel(); fig_t44_train(); fig_conditions(); fig_real_vs_synth(); fig_location(); fig_proposal()
    if a.pipeline:
        fig_pipeline()
    if a.bundle:
        examples(a.bundle)
    if a.demo:
        demo_frame(a.demo)


if __name__ == "__main__":
    main()
