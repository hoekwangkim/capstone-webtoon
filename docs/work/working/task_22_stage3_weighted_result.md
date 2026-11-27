# 판단 field loss ×5 LoRA 비교 — 2026-11-27

이 문서는 이번 실행의 조건·관측·해석을 기록합니다. 구현 동작이 다르면 코드를 믿고 원시 실행 기록을 확인합니다.

**데이터를 그대로 두고 판단 field의 상대 loss weight만 5로 높여 재학습했습니다. 정상 오탐과 생성소멸 recall은 개선되지 않았습니다. 이번 설정을 기존 LoRA보다 나은 모델로 채택하지 않습니다.** (원시 출력·소스 확인)

F1은 66.67%→71.43%로 올랐지만, 기존에 놓쳤던 좌우 1건(`err_5ea67ac1ac7b8507_r6`)까지 좌우로 답한 데서 발생한 상승입니다. 새 모델은 validation16건 모두에 같은 판단 구조(같은인물 예·차이 있음·좌우·손/팔·소품 없음)를 냈습니다. 정상3건과 다른 인물1건을 모두 오탐했고 생성소멸2건도 좌우로 오분류했습니다. 이 validation에서 항상 좌우라고 답하는 규칙과 동일한 종류 예측이므로 높은 정확도 목표를 달성한 결과로 해석하지 않습니다.

이번 고정 조건에서는 **모든 판단 field의 loss를 함께 5배 가중하는 것만으로는 좌우 편향을 해결하지 못했습니다.** Loss 구현과 실제 parameter 갱신이 검증됐으므로 학습이 실행되지 않아 생긴 결과는 아닙니다. 다만 원인이 오직 데이터 불균형인지, 추가 학습·다른 weight·checkpoint 기준으로 달라지는지는 확인하지 않았습니다. 다음 후보는 train에서만 종류별 contribution을 조정하는 단일 변수 실험이며, 이번에는 추가 실행하지 않았습니다. (추론)

## 무엇만 바꿨는가

- 기존 run: `sft_v1_a100_lora_r8_01`, 새 run: `sft_v1_a100_lora_w5_01`.
- Aside의 기존 A100 runtime에서 실행했습니다. 시작 2026-11-27 02:12:19 KST, 완료 2026-11-27 02:20:35 KST입니다.
- `같은인물`, `차이`, `종류`, `부위`, `소품` **값 token**의 상대 weight를 1→5로 올렸습니다. 근거 문장·JSON 형식·EOS는 1, prompt·image는 0입니다. Field 이름 등 JSON 형식 token은 가중하지 않습니다.
- Example별 `L = Σ(wᵢ × CEᵢ) / Σwᵢ`를 적용했습니다. 전체 loss를 단순히 5배 곱하거나 특정 example을 5회 sampling한 것이 아닙니다. 정규화 때문에 절대 gradient가 모두 5배가 되는 것도 아닙니다.
- 기존 LoRA를 이어 학습하지 않고, **같은 base 및 같은 초기 adapter**에서 다시 시작했습니다. 5는 사전 고정한 첫 실험값이며 최적값으로 주장하지 않습니다.
- Dataset, split, 이미지, label, prompt, JSON decoder, seed, sampling, optimizer/scheduler, learning rate, LoRA rank, 3 epoch, checkpoint 선택 기준을 유지했습니다.
- Checkpoint 선택은 기존과 동일한 **unweighted validation token NLL 최소**입니다. 이번에도 epoch3가 선택됐습니다. 결과를 보고 선택 기준이나 weight를 다시 바꾸지 않았습니다.

## 데이터와 공통 실행 조건

- Train70: 좌우35·생성소멸9·오류 없음26(같은 인물 정상24·다른 인물2).
- Validation16: 좌우10·생성소멸2·오류 없음4(같은 인물 정상3·다른 인물1), 7group. 기존 group split을 유지했습니다.
- 보류 row23/24/43 제외 및 정상30의 기존 사람 검수를 그대로 반영했습니다. 재검수·재labeling·새 data 추가는 없습니다.
- Dataset checksums SHA256: `6a1ea0e493421e3d983c671ce9a4d5dbc076ad6a29a0dc663044a8739adc5638`.
- Qwen/Qwen3-VL-8B-Instruct, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NVIDIA A100-SXM4-80GB, bf16, 양자화 없음, SDPA.
- Decoder attention q/k/v/o LoRA r8/alpha16/dropout0.05, trainable 7,667,712개. Vision/base는 동결했습니다.
- Seed20261127, batch1×accumulation4, lr1e-4, cosine/warmup3, weight decay0.01, 3epoch/54update/210microbatch.
- 이미지 순서 reference→query, 기존 red box 및 `judge_v4.txt`, greedy schema-constrained JSON, max_new_tokens1024를 고정했습니다. Inference에 정답은 전달하지 않았습니다.
- Base validation16의 원시 답변 문자열이 이전 실험과 모두 일치했고, GPU/environment·초기 adapter digest도 일치했습니다.

## 기존 LoRA와 핵심 비교

주요 P/R/F1은 **오류 종류 일치 micro**입니다. 종류가 틀리면 예측 종류의 FP와 정답 종류의 FN으로 계산합니다. 정상 FP는 오류가 없는 pair를 오류로 판단한 수입니다.

| 지표 | 기존 LoRA | 판단 field ×5 |
|---|---:|---:|
| Precision | 60.00% | 62.50% |
| Recall | 75.00% | 83.33% |
| F1 | 66.67% | 71.43% |
| TP / FP / FN | 9 / 6 / 3 | 10 / 6 / 2 |
| 같은 인물 정상 FP | 3/3 (100.00%) | 3/3 (100.00%) |
| 다른 인물 FP | 1/1 (100.00%) | 1/1 (100.00%) |
| 생성소멸 recall | 0/2 (0.00%) | 0/2 (0.00%) |
| 좌우 recall | 9/10 (90.00%) | 10/10 (100.00%) |
| 같은인물 판정 일치 | 15/16 | 15/16 |
| 구조 정답 일치 | 8/16 | 9/16 |
| JSON·EOS 통과 | 16/16 | 16/16 |

F1 차이는 +4.76 percentage points입니다. 구조 일치는 같은인물·차이·종류·부위·소품의 복수 유효 정답을 허용하며, 자유 문장인 근거의 정확성은 포함하지 않습니다.

예측 분포: 기존 `{'좌우': 15, '없음': 1}`, 가중 `{'좌우': 16}`입니다.

| 오류 종류 | 기존 TP/FP/FN | 가중 TP/FP/FN | 기존 F1 | 가중 F1 |
|---|---|---|---:|---:|
| 좌우 | 9 / 6 / 1 | 10 / 6 / 0 | 72.00% | 76.92% |
| 생성소멸 | 0 / 0 / 2 | 0 / 0 / 2 | 0.00% | 0.00% |

예측이 없는 종류의 precision 분모는 0이며 정의되지 않습니다. Scorer의 0 표시를 recall 분모와 혼동하지 않습니다. 생성소멸 recall 분모는 실제 오류 2건입니다.

오류 종류를 무시한 binary F1은 기존 81.48%→가중 85.71%이며, 가중 TP/FP/FN/TN은 12/4/0/0입니다. Binary 지표만으로 생성소멸 구분 성능을 주장할 수 없습니다.

참고 base P/R/F1은 54.55%/50.00%/52.17%입니다. 이번 효과의 비교 대상은 기존 LoRA입니다.

## Pair별 결과

정답과 원시 model 출력을 비교했습니다. Label을 사후 변경하지 않았습니다. 전체 JSON과 근거 문장은 `paired_predictions.json`에 보존했습니다.

| Pair ID | 기존 정답 종류 | 기존 LoRA | 가중 LoRA | 변경된 판단 field |
|---|---|---|---|---|
| `err_1558ee470e0925a8_r5` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_5ea67ac1ac7b8507_r6` | 좌우 | 없음 | 좌우 | 차이, 종류, 부위 |
| `err_ffef96ee3f1b8606_r37` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r45` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r46` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r47` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r48_49` | 생성소멸 | 좌우 | 좌우 | 없음 |
| `err_59f9245c9dbc51ab_r57_58` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_59f9245c9dbc51ab_r59` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_2f85f995b82ca562_r62_63` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_2f85f995b82ca562_r64` | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d8ea8aaf9bc0df72_r111` | 생성소멸 | 좌우 | 좌우 | 없음 |
| `fp_c03` | 없음 | 좌우 | 좌우 | 없음 |
| `fp_c20` | 없음 / 다른 인물 | 좌우 | 좌우 | 없음 |
| `fp_c23` | 없음 | 좌우 | 좌우 | 없음 |
| `fp_c24` | 없음 | 좌우 | 좌우 | 없음 |

## 동일 이미지 control

이전 진단과 같은 reference 이미지 두 장을 넣는 6건을 사용했습니다. 원래 SFT 데이터나 split을 바꾸지 않은 별도 진단 입력입니다.

| Model | 오류를 잘못 예측한 수 |
|---|---:|
| Base (이전 진단) | 0/6 |
| 기존 LoRA (이전 진단) | 4/6 |
| 판단 field ×5 | 4/6 |

이는 입력 두 장에 시각적 차이가 전혀 없는 상황의 sanity check입니다. 실제 정상 pair와 다른 입력이므로 validation FP와 합쳐 성능으로 제시하지 않습니다. 이 결과만으로 vision 입력이 끊겼는지 단정할 수도 없습니다.

## 학습 및 검증 기록

| Epoch | 기존 train NLL | 기존 validation NLL | 가중 train NLL(비가중) | 가중 validation NLL(비가중) | 가중 학습 objective |
|---|---:|---:|---:|---:|---:|
| 1 | 0.675496 | 0.264463 | 0.790705 | 0.382105 | 0.739352 |
| 2 | 0.228836 | 0.190809 | 0.300474 | 0.228592 | 0.297301 |
| 3 | 0.190546 | 0.185210 | 0.232767 | 0.218467 | 0.242896 |

기존 NLL과 가중 objective는 정의가 다르므로 숫자 크기만 직접 비교하지 않습니다. 기존 조건과의 NLL 비교에는 비가중 열을 사용합니다.

- Local·GPU unit test4개 통과: weight1 기존 CE/gradient 일치, causal shift, 상대 gradient, prompt mask/잘못된 weight 거부를 검사했습니다.
- 실제 processor86건 가중치 검사 및 train70건 GPU weight audit를 통과했습니다. Prompt/image0, 판단 값5, 나머지 assistant1을 확인했습니다.
- GPU 첫 batch에서 weight1 custom loss와 기존 model loss의 일치를 확인했습니다.
- 기존과 같은 data checksum, 86개 mask, 초기 adapter, non-loss config, 환경, learning-rate schedule, accumulation 순서를 독립 확인했습니다.
- 54update/210microbatch, 유한 loss/gradient, nonzero gradient, adapter 갱신, 저장된 선택 adapter tensor digest를 확인했습니다.
- Base weight의 동결 설정과 표본 hash 일치를 확인했습니다. 전체 base weight hash 검사는 아닙니다.
- Base16·가중 LoRA16·control6의 image hash, JSON/EOS, 독립 재채점이 모두 일치했습니다. 검증 상세는 `verification.json`입니다.

## 해석 범위

이 수치는 checkpoint 선택에 사용한 validation16건의 개발 결과입니다. 정상3건·생성소멸2건은 매우 작은 표본이며 7group 내 파생 입력도 있어 일반화 성능으로 확정하지 않습니다. 독립 final test나 전체 회차→컷 분리→인물 매칭→오류 탐지의 end-to-end 성능이 아닙니다. 비교 컷과 red box가 제공됐고 일부 오류 box는 assistant 지정입니다.

이번 1회 비교는 고정 seed·설정에서 weight5 적용의 관측입니다. 다른 weight나 여러 seed의 결과를 확인하지 않았습니다. 근거 loss가 주요 원인이라는 가설 전체를 입증하거나 반박할 수 없으며, 모든 판단 field의 가중과 minority 종류 구분을 강화하는 것은 서로 다른 개입입니다. (추론)

## 보존 위치

- 실행 결과·epoch1/2/3 adapter·processor·code snapshot·비교 원시 답: `outputs/lora_weighted_v1/` 및 ZIP.
- 선택 adapter: `adapter_epoch3/`. 기존 LoRA 파일과 기존 SFT bundle을 보존했습니다.
- 사용자용 보고서: `outputs/lora_weighted_comparison_2026-11-27.md`.
- 프로젝트 보고서: `docs/work/working/task_22_stage3_weighted_result.md`.
- 프로젝트의 작은 실행 기록: `docs/work/working/task22/experiments/sft_v1_a100_lora_w5_01/`.
- ADR: `docs/adr/2026-11-27-decision-weighted-loss.md`.
- 실행 notebook: https://colab.research.google.com/drive/1g40LQ89uGJaCS-Jp7E5U34EApisTjJBZ 의 추가 cell12. `launch_weighted.py`는 같은 runtime의 기존 준비 파일을 재사용하므로 새 runtime의 독립 bootstrap 파일은 아닙니다.
- 기존 tracked 변경6개를 보존했습니다. Commit/push 및 fixed-test 재평가는 하지 않았습니다.
