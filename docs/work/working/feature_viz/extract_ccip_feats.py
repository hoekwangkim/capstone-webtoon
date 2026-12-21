# CCIP feature vector를 crop마다 다시 뽑아 레포 밖 npz로 저장한다(기존 feat/*.npz에는 거리표만 있음).
# 쓰는 법: <ccip venv python> extract_ccip_feats.py <ccip_eval out 폴더>
# 조건: dghs-imgutils(ccip_eval venv), 기본 model ccip-caformer-24-randaug-pruned, size 384
import csv, os, sys, time
import numpy as np
from PIL import Image
from imgutils.metrics import ccip_batch_extract_features, ccip_default_threshold

TAGS = ["복학왕_ep111", "복학왕_ep263", "사신소년_2부_ep058", "사신소년_2부_ep128"]
here = os.path.dirname(os.path.abspath(__file__))
lab_dir = os.path.join(here, "..", "ccip_eval")
out = sys.argv[1]
rows = []
for tag in TAGS:
    for r in csv.DictReader(open(os.path.join(lab_dir, f"labels_{tag}.csv"), encoding="utf-8")):
        rows.append(dict(tag=tag, **r))
t = time.time()
feats = []
for i in range(0, len(rows), 16):
    ims = [Image.open(os.path.join(out, "crops", r["tag"], r["crop"] + ".jpg")).convert("RGB") for r in rows[i:i + 16]]
    feats.append(np.asarray(ccip_batch_extract_features(ims), np.float32))
F = np.concatenate(feats)
keys = ["tag", "crop", "id", "minor", "outfit", "back_view", "face_visible", "multi_ids"]
np.savez(os.path.join(out, "feat", "ccip_vectors.npz"), feats=F, threshold=float(ccip_default_threshold()),
         **{k: np.array([r.get(k) or "" for r in rows]) for k in keys})
print(F.shape, f"{time.time() - t:.0f}s", "threshold", float(ccip_default_threshold()))
