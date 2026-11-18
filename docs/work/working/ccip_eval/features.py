# 오린 그림마다 CCIP 특징값을 뽑아 거리 표를 저장한다. (계획서 단계 3, 4)
# 쓰는 법: python features.py <태그(예: 사신소년_2부_ep058)> <그림 출력 폴더(레포 밖)>
# 조건: dghs-imgutils 0.19.0, ccip-caformer-24-randaug-pruned (기본 model). 결과는 레포 밖 <출력 폴더>/feat/<태그>.npz
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from imgutils.metrics import ccip_batch_differences, ccip_default_threshold, ccip_extract_feature


def main(tag, out_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    names = [p["crop"][:-4] for r in map(json.loads, open(os.path.join(here, f"detect_{tag}.jsonl"))) for p in r["persons"]]
    t = time.time()
    feats = [ccip_extract_feature(Image.open(os.path.join(out_dir, "crops", tag, n + ".jpg")).convert("RGB")) for n in names]
    diff = np.asarray(ccip_batch_differences(feats), dtype=np.float32)
    sec = time.time() - t
    # 같은 그림 5개를 다시 뽑아 값이 같은지 본다 (함정 10번)
    re = max(float(np.abs(np.asarray(ccip_extract_feature(Image.open(os.path.join(out_dir, "crops", tag, n + ".jpg")).convert("RGB")))
                                 - np.asarray(feats[i])).max()) for i, n in list(enumerate(names))[:5])
    os.makedirs(os.path.join(out_dir, "feat"), exist_ok=True)
    np.savez(os.path.join(out_dir, "feat", tag + ".npz"), names=np.array(names), diff=diff)
    iu = np.triu_indices(len(names), 1)
    print(f"{tag} | 그림 {len(names)} | {sec:.0f}초 | 거리 중간 {np.median(diff[iu]):.3f} 최소 {diff[iu].min():.3f} 최대 {diff[iu].max():.3f}"
          f" | 기본 기준값 {float(ccip_default_threshold()):.3f} 이하인 쌍 {(diff[iu] <= float(ccip_default_threshold())).mean():.1%} | 다시 뽑았을 때 최대 차이 {re:.2e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
