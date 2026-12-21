# CCIP filter weight · feature vector 분석 (2026-12-11)

쌍 매칭에 쓰는 CCIP(`ccip-caformer-24-randaug-pruned`, dghs-imgutils 기본 model)의 가중치와 출력 벡터를 들여다본 기록입니다. 숫자는 `ccip_stats.json`에 있습니다.

- 모델: HF `deepghs/ccip_onnx` snapshot `eb2acdd29af1703388d3d0c04221add322bc9110`, `model_feat.onnx`
- 실행 환경: dghs-imgutils 0.19.0, onnxruntime 1.31.1(CPU), 입력 384×384. t-SNE `random_state=0`, perplexity 30(회차 crop 수/4가 더 작으면 그 값). 1회 실행

## 다시 돌리기

```bash
/Users/a/Downloads/ccip_eval/venv/bin/python extract_ccip_feats.py /Users/a/Downloads/ccip_eval/out   # 577장, CPU 약 2분
/opt/anaconda3/bin/python plot_ccip.py /Users/a/Downloads/ccip_eval/out                              # 그림 7장 + ccip_stats.json
```

- `onnx_weights.py`: onnx 패키지 없이 ONNX initializer를 읽는 파서(protobuf wire format 직접 해석)
- 입력 crop·라벨: `../ccip_eval/` 4회차(복학왕 ep111·ep263, 사신소년 2부 ep058·ep128). 복학왕은 회차 파일에 같은 내용이 두 번 붙어 있어 `piece_range.json` 범위만 씁니다(evaluate.py와 같음).

## 확인한 것

| 그림 | 내용 |
|---|---|
| `ccip_filters_stem_rgb.png` | 첫 conv 64개(3×7×7, stride 4). 대부분 색 대비가 섞인 작은 무늬이고, 깔끔한 Gabor형 edge는 드묾(필터별 min-max 정규화라 색이 과장돼 보일 수 있어 채널 상관을 따로 셈). norm 하위(#31 초록, #26 하늘색, #25 주황, #19 보라)는 거의 단색 = 색 검출기 |
| `ccip_filters_stem_channels.png` | R/G/B 채널을 따로. 채널 간 상관 > 0.8(명암형)은 4개, < 0.3(색 대비형)은 32개 (확인) |
| `ccip_filters_dwconv.png` | stage 0·1 첫 블록 depthwise 7×7. stage 0은 대부분 가운데-주변 대비(center-surround) 점 무늬, stage 1은 가로·세로·대각선 선 무늬가 많아짐 |
| `ccip_stem_activation.png` | crop 1장에 첫 conv를 numpy로 직접 적용. 선화(외곽선)에 반응하는 필터와 머리색·피부색 영역에 반응하는 필터(#46, #26, #25, #31)로 갈림. stride 4·padding 2는 ONNX Conv 노드 속성으로 확인 |
| `ccip_feat_tsne.png` | 768차원 벡터 t-SNE. 주연(P01·P02 등)은 뚜렷이 뭉치고, MULTI·UNSURE는 군집 사이에 흩어짐 |
| `ccip_feat_distance.png` | 같은/다른 캐릭터 쌍의 CCIP difference 분포. 빨간 점선 tA는 `evaluate.py` 방식 A의 기준값(dev 회차 F1 최대) |
| `ccip_feat_norm_visibility.png` | 벡터 norm과 같은 캐릭터 최근접 거리를 얼굴 보임 여부별로, 작품별로 나눠서 |

회차별 수치(MULTI·UNSURE·NOT_PERSON 제외, 복학왕은 중복 제거 후):

| 회차 | crop | 캐릭터 | AUC(같은/다른) | 같은 쌍 중앙값 | 다른 쌍 중앙값 | 기본 기준값 0.178 이하 비율 (같은 / 다른) | 1-NN 정확도 (혼자인 캐릭터 제외) |
|---|---|---|---|---|---|---|---|
| 복학왕 ep111 | 64 | 6 | 0.843 | 0.098 | 0.191 | 0.90 / 0.42 | 0.86 (1개 제외) |
| 복학왕 ep263 | 109 | 25 | 0.905 | 0.078 | 0.161 | 0.99 / 0.61 | 0.89 (11개 제외) |
| 사신소년 2부 ep058 | 132 | 5 | 0.877 | 0.139 | 0.261 | 0.69 / 0.11 | 0.97 (0개 제외) |
| 사신소년 2부 ep128 | 120 | 18 | 0.960 | 0.124 | 0.320 | 0.76 / 0.06 | 0.95 (9개 제외) |

## 해석

1. **CCIP difference = 0.5 × (1 − cosine similarity)** 입니다. 4회차 모두 선형 fit 기울기 0.5, 절편 0, 상관 1.0 (확인). 따라서 `model_metrics.onnx`는 cosine 거리를 반으로 줄일 뿐이고, 기준값 0.178은 cosine 유사도 0.643과 같습니다.
2. **작품마다 거리 축의 스케일이 다릅니다.** 복학왕은 다른 캐릭터끼리도 거리가 가까워(중앙값 0.16~0.19) 기본 기준값으로는 다른 캐릭터 쌍의 42~61%가 같다고 나옵니다. 사신소년은 반대로 같은 캐릭터 쌍의 24~32%를 놓칩니다. 작품별 기준값(tA 0.135 / 0.195)을 따로 둔 근거가 분포에서도 보입니다 (추론: 복학왕은 그림체가 단순하고 캐릭터끼리 색 구성이 비슷해서일 수 있음 — 확인 필요).
3. **얼굴이 안 보이면 벡터 norm이 작아지고 같은 캐릭터와도 멀어집니다.** 두 작품에서 따로 봐도 같은 방향입니다 (확인).

   | 작품 | norm 중앙값 (얼굴 보임 / 안 보임 / NOT_PERSON) | 같은 캐릭터 최근접 거리 중앙값 (얼굴 보임 / 안 보임 / 뒷모습) |
   |---|---|---|
   | 복학왕 | 153 / 124 / 91 | 0.039 / 0.094 / 0.069 |
   | 사신소년 2부 | 156 / 108 / 74 | 0.048 / 0.081 / 0.076 |

   얼굴 안 보임·뒷모습 crop은 표본이 10~44개로 적고, crop 크기 차이(작은 crop을 384로 키움)는 통제하지 않았습니다. 무엇에 기대 매칭하는지(옷·머리색 등)는 이 분석으로 알 수 없습니다 — 확인 필요.
4. 분산 90%가 PCA 18~23차원에 들어갑니다. 다만 회차당 crop 60~130장·캐릭터 5~25명으로 fit한 값이라 표본 수와 등장인물 수에 묶여 있고, 768차원 벡터 자체의 유효 차원으로 일반화할 수 없습니다.

## 주의

- 복학왕 중복을 빼지 않으면 ep111 1-NN 정확도가 1.0으로 부풀려집니다(같은 그림이 거리 0.001로 짝지어짐).
- 1-NN·AUC는 회차 안에서만 계산했습니다. 회차를 넘는 매칭은 보지 않았습니다.
- 중복 구간을 뺀 뒤에도 최근접 거리 < 0.01인 crop이 복학왕 ep111·ep263에 4개씩, 사신소년 ep058에 2개 남아 있습니다(반복 컷 또는 겹친 검출로 보임 — 확인 필요). 1-NN을 약간 올립니다.
- Qwen3-VL-8B vision encoder 분석은 아직 하지 않았습니다(로컬에는 config만 있고 가중치가 없음). 로컬 Qwen3-VL-2B는 vision tower 크기가 달라(depth 24·hidden 1024 vs 27·1152) 대신 쓸 수 없습니다.
