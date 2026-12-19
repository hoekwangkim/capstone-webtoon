# CCIP filter weight 시각화 + feature vector 분석 그림을 만든다.
# 쓰는 법: python plot_ccip.py <ccip_eval out 폴더>   (matplotlib·sklearn 있는 python, 예: /opt/anaconda3/bin/python)
# 입력: model_feat.onnx(HF 캐시), <out>/feat/ccip_vectors.npz(extract_ccip_feats.py), <out>/feat/<tag>.npz(거리표)
# 출력: 이 폴더의 ccip_*.png, ccip_stats.json
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score

import onnx_weights as ow

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
ONNX = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--deepghs--ccip_onnx/snapshots/*/ccip-caformer-24-randaug-pruned/model_feat.onnx"))[0]
SKIP = {"MULTI", "UNSURE", "NOT_PERSON", ""}
stats = {}


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def norm01(a):
    a = a - a.min()
    return a / (a.max() + 1e-12)


# ---------- 1. filter weight ----------
I, N = ow.load(ONNX)
W = I["backbone.caformer.downsample_layers.0.conv.weight"]  # (64,3,7,7)
B = I["backbone.caformer.downsample_layers.0.conv.bias"]
order = np.argsort(-np.linalg.norm(W.reshape(64, -1), axis=1))
fig, axes = plt.subplots(8, 8, figsize=(9, 9.6))
for ax, k in zip(axes.flat, order):
    ax.imshow(norm01(W[k].transpose(1, 2, 0)), interpolation="nearest")
    ax.set_title(f"#{k} |w|={np.linalg.norm(W[k]):.2f}", fontsize=6)
    ax.axis("off")
fig.suptitle("CCIP stem conv filter 64개 (3×7×7, stride 4) — L2 norm 큰 순, 필터별 min-max 정규화", fontsize=10)
save(fig, "ccip_filters_stem_rgb.png")

# 채널별로 따로 (색 정보 vs 명암 정보 구분용)
fig, axes = plt.subplots(3, 16, figsize=(14, 3.2))
v = np.abs(W[order[:16]]).max()
for j, k in enumerate(order[:16]):
    for c, cn in enumerate("RGB"):
        ax = axes[c, j]
        ax.imshow(W[k, c], cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0: ax.set_ylabel(cn)
        if c == 0: ax.set_title(f"#{k}", fontsize=7)
fig.suptitle("norm 상위 16개 stem filter의 R/G/B 채널 (빨강=+, 파랑=-, 공통 스케일)", fontsize=10)
save(fig, "ccip_filters_stem_channels.png")

# 필터 성격 통계: 채널 간 상관(높으면 명암/edge, 낮으면 색 대비)
cc = []
for k in range(64):
    r, g, b = W[k].reshape(3, -1)
    cc.append(np.mean([np.corrcoef(r, g)[0, 1], np.corrcoef(g, b)[0, 1], np.corrcoef(r, b)[0, 1]]))
cc = np.array(cc)
stats["stem"] = dict(n=64, norm_min=float(np.linalg.norm(W.reshape(64, -1), axis=1).min()),
                     norm_max=float(np.linalg.norm(W.reshape(64, -1), axis=1).max()),
                     channel_corr_gt_0_8=int((cc > 0.8).sum()), channel_corr_lt_0_3=int((cc < 0.3).sum()))

# depthwise 7×7 (stage 0~3 첫 블록)
dws = [k for k in I if k.endswith("token_mixer.dwconv.weight")]
pick = [k for k in dws if ".0.token_mixer" in k][:2]
fig, axes = plt.subplots(len(pick), 1, figsize=(12, 2.6 * len(pick)))
for ax, k in zip(np.atleast_1d(axes), pick):
    D = I[k][:, 0]  # (C,7,7)
    D = D[np.argsort(-np.abs(D).reshape(len(D), -1).sum(1))][:64]
    tile = np.zeros((4 * 8, 16 * 8)) + np.nan
    for i, d in enumerate(D):
        r, c = divmod(i, 16)
        tile[r * 8:r * 8 + 7, c * 8:c * 8 + 7] = d / (np.abs(d).max() + 1e-12)
    ax.imshow(tile, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(f"{k.replace('backbone.caformer.', '')}  (|w| 합 상위 64개, 커널별 정규화)", fontsize=9)
    ax.axis("off")
save(fig, "ccip_filters_dwconv.png")

# ---------- 2. stem activation (디버깅용) ----------
d = np.load(os.path.join(OUT, "feat", "ccip_vectors.npz"))
F, tags, ids = d["feats"], d["tag"], d["id"]
pick_i = int(np.where((ids == "P01") & (d["face_visible"] == "1") & (tags == "사신소년_2부_ep058"))[0][0])
img = Image.open(os.path.join(OUT, "crops", tags[pick_i], d["crop"][pick_i] + ".jpg")).convert("RGB").resize((384, 384), Image.BILINEAR)
x = (np.asarray(img, np.float32) / 255).transpose(2, 0, 1)
x = (x - np.array([0.48145466, 0.4578275, 0.40821073])[:, None, None]) / np.array([0.26862954, 0.26130258, 0.27577711])[:, None, None]
xp = np.pad(x, ((0, 0), (2, 2), (2, 2)))
from numpy.lib.stride_tricks import sliding_window_view
win = sliding_window_view(xp, (3, 7, 7))[0, ::4, ::4]  # (96,96,3,7,7)
act = np.einsum("hwcij,kcij->khw", win, W) + B[:, None, None]
fig, axes = plt.subplots(3, 7, figsize=(14, 6.4))
axes[0, 0].imshow(img); axes[0, 0].set_title(f"입력 {tags[pick_i]}/{d['crop'][pick_i]}", fontsize=7)
top = np.argsort(-act.std(axis=(1, 2)))[:20]
for ax, k in zip(list(axes.flat)[1:], top):
    ax.imshow(act[k], cmap="magma"); ax.set_title(f"filter #{k}", fontsize=7)
for ax in axes.flat: ax.axis("off")
fig.suptitle("stem conv 출력(96×96) — 반응 분산 큰 20개. numpy로 직접 계산(전처리 imgutils와 동일, stride 4·padding 2는 ONNX 노드 속성으로 확인)", fontsize=10)
save(fig, "ccip_stem_activation.png")

# ---------- 3. feature vector ----------
TAGS = list(dict.fromkeys(tags))
# 복학왕 회차 파일은 같은 내용이 두 번 이어 붙어 있다 → evaluate.py와 같이 piece_range.json 범위만 쓴다
SPANS = json.load(open(os.path.join(HERE, "..", "ccip_eval", "piece_range.json")))
in_range = lambda t, c: any(a <= int(c[1:4]) <= b for a, b in SPANS.get(t, [[1, 10 ** 9]]))
KEEP = np.array([in_range(t, c) for t, c in zip(tags, d["crop"])])
WORK = lambda t: t.rsplit("_ep", 1)[0]
thr = json.load(open(os.path.join(HERE, "..", "ccip_eval", "thresholds.json")))
default_thr = float(d["threshold"])
fig_e, ax_e = plt.subplots(2, 2, figsize=(17, 11))
fig_h, ax_h = plt.subplots(2, 2, figsize=(13, 8))
stats["episodes"] = {}
for t, ae, ah in zip(TAGS, ax_e.flat, ax_h.flat):
    m_all = np.where(tags == t)[0]
    dist = np.load(os.path.join(OUT, "feat", t + ".npz"))
    assert list(dist["names"]) == list(d["crop"][m_all])
    sel = np.where(KEEP[m_all])[0]
    m = m_all[sel]
    X, lab = F[m], ids[m]
    Dm = dist["diff"][np.ix_(sel, sel)]
    ok = np.array([l not in SKIP for l in lab])
    # t-SNE on L2-normalized vectors
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Z = TSNE(2, perplexity=min(30, len(m) // 4), init="pca", random_state=0, metric="cosine").fit_transform(Xn)
    top = [k for k, _ in __import__("collections").Counter(lab[ok]).most_common(8)]
    cmap = plt.get_cmap("tab10")
    for j, k in enumerate(top):
        s = lab == k
        ae.scatter(Z[s, 0], Z[s, 1], s=22, color=cmap(j), label=f"{k} ({s.sum()})")
    rest = ok & ~np.isin(lab, top)
    ae.scatter(Z[rest, 0], Z[rest, 1], s=14, color="lightgray", label=f"기타 인물 ({rest.sum()})")
    ae.scatter(Z[~ok, 0], Z[~ok, 1], s=22, marker="x", color="black", label=f"MULTI/UNSURE/NOT_PERSON ({(~ok).sum()})")
    ae.set_title(f"{t}  t-SNE (cosine)", fontsize=10); ae.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ae.set_xticks([]); ae.set_yticks([])
    # same vs diff 거리 분포 (CCIP metric model 출력)
    iu = np.triu_indices(len(m), 1)
    both = ok[iu[0]] & ok[iu[1]]
    same = (lab[iu[0]] == lab[iu[1]])[both]
    dv = Dm[iu][both]
    Xc = Xn[iu[0]][both]; Yc = Xn[iu[1]][both]
    cosd = 1 - (Xc * Yc).sum(1)
    bins = np.linspace(0, max(0.6, np.quantile(dv, 0.99)), 60)
    ah.hist(dv[~same], bins, alpha=.6, density=True, label=f"다른 캐릭터 ({(~same).sum()}쌍)")
    ah.hist(dv[same], bins, alpha=.6, density=True, label=f"같은 캐릭터 ({same.sum()}쌍)")
    ah.axvline(default_thr, color="k", ls="--", lw=1, label=f"기본 기준값 {default_thr:.3f}")
    ah.axvline(thr[WORK(t)]["tA"], color="r", ls=":", lw=1.2, label=f"작품 기준값 tA {thr[WORK(t)]['tA']} (방식 A, dev F1 최대)")
    ah.set_title(f"{t}  CCIP difference", fontsize=10); ah.legend(fontsize=7)
    # 1-NN 정확도 (자기 자신 제외)
    Dk = Dm[np.ix_(ok, ok)].copy(); np.fill_diagonal(Dk, np.inf)
    nn = lab[ok][Dk.argmin(1)]
    Cs = Xn[ok] @ Xn[ok].T; np.fill_diagonal(Cs, -np.inf)
    nn_cos = lab[ok][Cs.argmax(1)]
    # 같은 ID가 회차 안에 하나뿐인 crop은 1-NN으로 맞힐 수 없으므로 뺀다
    cnt = __import__("collections").Counter(lab[ok])
    pair = np.array([cnt[l] >= 2 for l in lab[ok]])
    pca = PCA().fit(Xn)
    lin = np.polyfit(cosd, dv, 1)
    stats["episodes"][t] = dict(
        n=int(len(m)), n_labeled=int(ok.sum()), n_chars=int(len(set(lab[ok]))),
        auc_ccip_diff=round(float(roc_auc_score(same, -dv)), 3), auc_cosine=round(float(roc_auc_score(same, -cosd)), 3),
        same_median=round(float(np.median(dv[same])), 3), diff_median=round(float(np.median(dv[~same])), 3),
        same_le_default_thr=round(float((dv[same] <= default_thr).mean()), 3), diff_le_default_thr=round(float((dv[~same] <= default_thr).mean()), 3),
        n_singleton=int((~pair).sum()),
        nn1_acc_ccip=round(float((nn == lab[ok])[pair].mean()), 3), nn1_acc_cosine=round(float((nn_cos == lab[ok])[pair].mean()), 3),
        diff_vs_cos_fit=[round(float(lin[0]), 4), round(float(lin[1]), 4)],
        min_nn_diff_lt_0_01=int((np.where(np.eye(len(m), dtype=bool), 9, Dm).min(1) < 0.01).sum()),
        pca_dims_90pct_in_sample=int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1))
fig_e.suptitle("CCIP feature vector (768차원) t-SNE — 색 = 사람이 붙인 캐릭터 ID", fontsize=12)
fig_h.suptitle("같은/다른 캐릭터 쌍의 CCIP difference 분포 (MULTI·UNSURE·NOT_PERSON 제외)", fontsize=12)
save(fig_e, "ccip_feat_tsne.png"); save(fig_h, "ccip_feat_distance.png")

# norm·보이는 조건별 비교 — 작품마다 거리 스케일이 달라 작품별로 나눈다
nrm = np.linalg.norm(F, axis=1)
nearest_same = np.full(len(F), np.nan)
for t in TAGS:
    m_all = np.where(tags == t)[0]
    sel = np.where(KEEP[m_all])[0]
    m = m_all[sel]
    Dm = np.load(os.path.join(OUT, "feat", t + ".npz"))["diff"][np.ix_(sel, sel)]
    for a, i in enumerate(m):
        if ids[i] in SKIP: continue
        s_ = [b for b, j in enumerate(m) if j != i and ids[j] == ids[i]]
        if s_: nearest_same[i] = Dm[a, s_].min()
works = list(dict.fromkeys(WORK(t) for t in TAGS))
fig, axes = plt.subplots(len(works), 2, figsize=(13, 4.2 * len(works)))
stats["visibility_by_work"] = {}
for w, (a0, a1) in zip(works, axes):
    wm = KEEP & np.array([WORK(t) == w for t in tags])
    groups = {"얼굴 보임": d["face_visible"] == "1", "얼굴 안 보임": d["face_visible"] == "0", "뒷모습": d["back_view"] == "1",
              "MULTI": ids == "MULTI", "NOT_PERSON": ids == "NOT_PERSON"}
    groups = {k: g & wm for k, g in groups.items() if (g & wm).sum()}
    a0.boxplot([nrm[g] for g in groups.values()], labels=[f"{k}\n({g.sum()})" for k, g in groups.items()])
    a0.set_title(f"{w} — feature vector L2 norm (정규화 전)", fontsize=10)
    g2 = {k: groups[k] & ~np.isnan(nearest_same) for k in ["얼굴 보임", "얼굴 안 보임", "뒷모습"]}
    a1.boxplot([nearest_same[g] for g in g2.values()], labels=[f"{k}\n({g.sum()})" for k, g in g2.items()])
    a1.axhline(default_thr, color="k", ls="--", lw=1)
    a1.set_title(f"{w} — 같은 캐릭터 중 가장 가까운 crop까지 거리 (점선 = 기본 기준값)", fontsize=10)
    stats["visibility_by_work"][w] = dict(
        norm_median={k: [int(g.sum()), round(float(np.median(nrm[g])), 1)] for k, g in groups.items()},
        nearest_same_median={k: [int(g.sum()), round(float(np.median(nearest_same[g])), 3)] for k, g in g2.items()})
save(fig, "ccip_feat_norm_visibility.png")
json.dump(stats, open(os.path.join(HERE, "ccip_stats.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False, indent=1))
