# 판단 field ×5 + class-balanced loss 비교 — 2026-11-27

이 문서는 이번 실행의 조건과 관측을 기록합니다. 구현 동작이 다르면 코드를 믿고 원시 실행 기록을 확인합니다.

**판단 field ×5를 유지하고 class-balanced loss만 추가한 실험을 완료했습니다. 종류 기준 생성소멸 recall은 0/2→1/2로 올랐지만, 정상 FP는3/3 그대로이고 전체 종류 일치 F1은 field5-only의71.43%→64.29%로 떨어졌습니다. 개선 모델로 채택하지 않습니다.** (원시 출력·소스 확인)

예측 분포는 좌우16/16에서 좌우12·생성소멸4로 바뀌었습니다. 그러나 오류 없음 예측은 여전히0건입니다. 생성소멸 예측4건 중 종류가 맞은 것은1건이고 나머지3건은 FP입니다. 같은 인물 정상3건과 다른 인물1건을 모두 오류로 판단했습니다. 좌우 recall은 field5-only의10/10→8/10, 최초 LoRA의9/10→8/10입니다. 최초 LoRA와 비교한 F1도66.67%→64.29%로 낮아졌습니다.

**생성소멸1/2는 종류만 맞힌 점수입니다.** `err_d8ea8aaf9bc0df72_r111`의 정답은 나이프의 소멸인데, 모델은 손·팔의 손목 패턴 소멸을 설명하고 소품은 없다고 답했습니다. 종류는 일치하지만 부위·소품은 틀려 구조 정답으로 인정되지 않습니다. 다른 생성소멸 pair인 `r48_49`는 여전히 좌우로 분류했습니다. 따라서 생성소멸의 구조 정답은0/2이며, 실제 목표 오류를 제대로 찾는 능력이 개선됐다고 단정할 수 없습니다. 기존 정답지를 기준으로 비교했으며 새 정답을 만들지 않았습니다.

추가 생성소멸 FP는 원래 좌우 오류인 `r5`, `r47`과 정상 `fp_c24`입니다. 모델은 각각 흉터·검 장식·책의 소멸을 주장했습니다. 이 설명은 현재 정답과 일치하지 않으며, 새로운 실제 오류의 발견으로 취급하지 않습니다.

동일 이미지를 두 번 넣는 control에서는 FP가4/6→3/6으로 줄었습니다. 다만 실제 서로 다른 컷의 정상 pair3건은 모두 오탐하므로, 이 control 개선을 실제 정상 판별 성능의 개선으로 대체하지 않습니다.

이번 조건에서 class weighting은 답변 종류의 분포를 바꿨지만 정상 구분과 목표 소품 판정까지 개선하지 못했습니다. 데이터 불균형이 유일한 원인이라고 확정할 수 없습니다. 다음에는 가중치를 계속 탐색하기 전에 작은 균형 subset에서 정답 구조를 학습할 수 있는지 확인하는 진단이 후보입니다. 이번에는 추가 실험을 실행하지 않았습니다. (추론)

## 단일 변경과 고정 조건

- 새 run: `sft_v1_a100_lora_w5_cb_01`. Aside의 A100 runtime에서 시작 2026-11-27 02:29:01 KST, 완료 2026-11-27 02:37:21 KST, status complete입니다.
- 직접 대조군은 field5-only `sft_v1_a100_lora_w5_01`입니다. 최초 LoRA `sft_v1_a100_lora_r8_01`도 함께 비교합니다.
- `같은인물/차이/종류/부위/소품` 값 token weight5, 나머지 assistant token1, prompt/image0을 유지했습니다.
- 기존 field-weighted example loss를 계산한 뒤 **정답 종류별 class weight만 곱했습니다**. 공식은 `Lᵢ = [70/(3×n_class)] × [Σ token_weight × CE / Σ token_weight]`입니다.
- Accumulation에서는 example 수로 평균합니다. Batch1에서 class weight를 다시 분모에 넣어 상쇄하지 않습니다. Oversampling, 새 data, split 이동, label 수정은 없습니다.

| Train 정답 종류 | 수량 | Class weight | 종류별 weight 합 |
|---|---:|---:|---:|
| 좌우 | 35 | 0.666666667 | 23.333333 |
| 생성소멸 | 9 | 2.592592593 | 23.333333 |
| 없음 | 26 | 0.897435897 | 23.333333 |

가중치의 합을 맞춘 것이며 실제 loss·gradient 합이나 예측 수가 같아진다는 보장은 없습니다. 오류 없음26건은 같은 인물 정상24건과 다른 인물2건입니다. Class weight는 train에서만 계산했고 validation 비율이나 결과는 계산에 사용하지 않았습니다.

- Train70/validation16, validation은 좌우10·생성소멸2·같은 인물 정상3·다른 인물1, 7group입니다. 보류 row23/24/43 제외, 정상30의 기존 사람 검수와 원본 group split을 유지했습니다.
- Qwen/Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NVIDIA A100-SXM4-80GB, bf16/SDPA, 양자화 없음입니다.
- Decoder q/k/v/o LoRA r8/alpha16/dropout0.05, trainable 7,667,712개, vision/base 동결입니다.
- 같은 base와 같은 초기 adapter에서 시작했습니다. 기존 adapter를 이어 학습하지 않았습니다. Seed20261127, 순서/sampling, batch1×accumulation4, lr1e-4/cosine/warmup3, weight decay0.01, 3epoch/54update/210microbatch를 유지했습니다.
- Reference→query 이미지 순서, red box, `judge_v4.txt`, schema-constrained greedy JSON/max_new_tokens1024를 고정했습니다. Inference에 정답은 전달하지 않았습니다.
- Checkpoint는 기존과 동일하게 **unweighted validation token NLL 최소**로 선택했습니다. 이번 선택은 epoch3입니다. Generation 점수를 보고 checkpoint를 바꾸지 않았습니다.
- Dataset checksums SHA256: `6a1ea0e493421e3d983c671ce9a4d5dbc076ad6a29a0dc663044a8739adc5638`.

## Validation 비교

P/R/F1은 **오류 종류 일치 micro**입니다. 종류가 틀리면 예측 종류의 FP와 정답 종류의 FN으로 계산합니다. 정상/다른 인물 FP는 별도 분모로 표시합니다.

| 지표 | 최초 LoRA | Field ×5 | Field ×5 + class-balanced |
|---|---:|---:|---:|
| Precision | 60.00% | 62.50% | 56.25% |
| Recall | 75.00% | 83.33% | 75.00% |
| F1 | 66.67% | 71.43% | 64.29% |
| 두 오류 종류 macro F1(보조) | 36.00% | 38.46% | 53.03% |
| TP / FP / FN | 9 / 6 / 3 | 10 / 6 / 2 | 9 / 7 / 3 |
| 같은 인물 정상 FP | 3/3 (100.00%) | 3/3 (100.00%) | 3/3 (100.00%) |
| 다른 인물 FP | 1/1 (100.00%) | 1/1 (100.00%) | 1/1 (100.00%) |
| 생성소멸 recall | 0/2 (0.00%) | 0/2 (0.00%) | 1/2 (50.00%) |
| 좌우 recall | 9/10 (90.00%) | 10/10 (100.00%) | 8/10 (80.00%) |
| 생성소멸 구조 정답 | 0/2 | 0/2 | 0/2 |
| 구조 정답 일치 | 8/16 | 9/16 | 7/16 |
| 같은인물 판정 일치 | 15/16 | 15/16 | 15/16 |
| JSON·EOS 통과 | 16/16 | 16/16 | 16/16 |

F1 차이는 field5-only 대비 -7.14pp, 최초 LoRA 대비 -2.38pp입니다. 보조 macro F1은 기존 scorer의 좌우·생성소멸 F1 평균이며 정상 class의 F1은 포함하지 않습니다. 선택 기준으로 사용하지 않았습니다. 구조 정답은 같은인물·차이·종류·부위·소품의 복수 유효 target을 허용하며 자유 근거 문장 정확성은 포함하지 않습니다.

| Model | 예측 종류 분포 |
|---|---|
| original | {'좌우': 15, '없음': 1} |
| field5 | {'좌우': 16} |
| balanced | {'생성소멸': 4, '좌우': 12} |

| 종류 | 최초 TP/FP/FN | Field5 TP/FP/FN | Class-balanced TP/FP/FN |
|---|---|---|---|
| 좌우 | 9/6/1 | 10/6/0 | 8/4/2 |
| 생성소멸 | 0/0/2 | 0/0/2 | 1/3/1 |

예측 수0인 종류의 precision은 정의되지 않습니다. Scorer의 0 표시는 실제 분모0을 대체한 값입니다. 생성소멸 recall 분모는 정답 오류2건입니다.

| Binary 지표(종류 무시) | 최초 LoRA | Field5 | Class-balanced |
|---|---:|---:|---:|
| precision | 73.33% | 75.00% | 75.00% |
| recall | 91.67% | 100.00% | 100.00% |
| f1 | 81.48% | 85.71% | 85.71% |

Binary 점수가 높아도 오류 종류를 맞혔다고 해석하지 않습니다.

## Pair별 출력

기존 정답과 원시 출력을 대조했습니다. 전체 JSON과 근거 문장은 `paired_predictions.json`에 저장했습니다.

| ID | 정답 종류 | 최초 LoRA | Field5 | Class-balanced | Field5 대비 바뀐 field |
|---|---|---|---|---|---|
| `err_1558ee470e0925a8_r5` | 좌우 | 좌우 | 좌우 | 생성소멸 | 종류 |
| `err_5ea67ac1ac7b8507_r6` | 좌우 | 없음 | 좌우 | 좌우 | 없음 |
| `err_ffef96ee3f1b8606_r37` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r45` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r46` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d78271741521fb5e_r47` | 좌우 | 좌우 | 좌우 | 생성소멸 | 종류, 부위, 소품 |
| `err_d78271741521fb5e_r48_49` | 생성소멸 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_59f9245c9dbc51ab_r57_58` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_59f9245c9dbc51ab_r59` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_2f85f995b82ca562_r62_63` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_2f85f995b82ca562_r64` | 좌우 | 좌우 | 좌우 | 좌우 | 없음 |
| `err_d8ea8aaf9bc0df72_r111` | 생성소멸 | 좌우 | 좌우 | 생성소멸 | 종류 |
| `fp_c03` | 없음 | 좌우 | 좌우 | 좌우 | 없음 |
| `fp_c20` | 없음 / 다른 인물 | 좌우 | 좌우 | 좌우 | 없음 |
| `fp_c23` | 없음 | 좌우 | 좌우 | 좌우 | 없음 |
| `fp_c24` | 없음 | 좌우 | 좌우 | 생성소멸 | 종류, 부위, 소품 |

## 동일 이미지 control

이전과 동일한 ID·이미지 hash의 reference 복제6건을 사용했습니다. 원래 SFT 데이터 변경 없이 시각적 차이가 전혀 없는 입력의 오탐을 확인한 진단입니다. Validation FP와 합산하지 않습니다.

| Model | Control FP |
|---|---:|
| original | 4/6 |
| field5 | 4/6 |
| balanced | 3/6 |

이 결과만으로 vision 입력이 끊겼는지 단정할 수 없습니다.

## 학습 기록

| Model | Epoch | Train token NLL(비가중) | Validation token NLL(비가중) | Class-balanced objective | 선택 |
|---|---:|---:|---:|---:|---|
| original | 1 | 0.675496 | 0.264463 | — |  |
| original | 2 | 0.228836 | 0.190809 | — |  |
| original | 3 | 0.190546 | 0.185210 | — | 선택 |
| field5 | 1 | 0.790705 | 0.382105 | — |  |
| field5 | 2 | 0.300474 | 0.228592 | — |  |
| field5 | 3 | 0.232767 | 0.218467 | — | 선택 |
| balanced | 1 | 0.807219 | 0.425577 | 0.816614 |  |
| balanced | 2 | 0.330833 | 0.248688 | 0.392105 |  |
| balanced | 3 | 0.255241 | 0.239603 | 0.316628 | 선택 |

가중 objective와 비가중 NLL은 정의가 다르므로 값의 크기를 서로 직접 비교하지 않습니다.

## 검증 및 실행 기록

- Local·Colab unit test9개 통과: 종류별 coefficient 합/평균, batch1 및 accumulation gradient 가중치 보존, weight1 기존 loss 일치, causal shift와 prompt mask를 확인했습니다.
- 실제 train70개 class label/weight와 사전 계산이 일치했습니다. Token-level field5 audit 및 전체86건 mask도 직전 실험과 같습니다.
- Base16 답변 원문, 초기 adapter digest, 환경/GPU, data checksum, learning-rate schedule와 accumulation 순서가 직전 실험과 일치했습니다.
- 54update/210microbatch, 유한 loss/gradient와 실제 adapter 갱신을 확인했습니다. 저장한 epoch1/2/3 adapter 모두의 tensor digest를 검사했습니다.
- Base 동결 설정과 표본 hash를 확인했습니다. 전체 base weight hash 검사는 아닙니다.
- Base16·학습 후16·control6의 JSON/EOS와 image hash 검사 및 독립 재채점이 일치했습니다. 상세는 `verification.json`입니다.
- 첫 Colab 실행은 새 launcher의 Drive 동기화 지연으로 학습 전 FileNotFoundError가 났고, 같은 셀을 다시 실행해 정상 완료했습니다. 이 실패에서 optimizer update는0입니다. `execution_attempts.json`에 남겼습니다.
- Archive 전송 검사에서 epoch2의 로컬 사본이16,777,216byte로 잘린 것을 발견했습니다. 완전한 Drive 원본30,713,512byte를 다시 읽어 복구한 뒤3개 adapter digest와 전체 JSON 파일 검사를 통과했습니다. 학습 원본이나 점수를 수정한 것이 아니며 `verification.json`에 기록했습니다.

## 해석 범위

이 수치는 checkpoint 선택과 후속 설계에 사용한 validation16/7group의 개발 결과입니다. 정상3·생성소멸2는 작은 표본이며 group 내 파생 example도 있습니다. 독립 final test나 전체 회차→컷 분리→인물 매칭→오류 탐지 성능이 아닙니다. 비교 컷과 red box가 제공됐고 일부 오류 box는 assistant 지정입니다.

이번 한 seed의 결과로 class imbalance가 유일한 원인이라고 확정하지 않습니다. 여러 seed·다른 weight·learning rate·학습 길이는 이번 범위에서 실험하지 않았습니다. 결과를 본 뒤 추가 tuning하지 않았고 고정 test를 새로 실행하지 않았습니다.

## 보존 위치

- 사용자용 보고서: `outputs/lora_class_balanced_comparison_2026-11-27.md`.
- 프로젝트 보고서: `docs/work/working/task_22_stage3_class_balanced_result.md`.
- 전체 결과·3개 adapter·processor·code snapshot·비교 원시 답: `outputs/lora_balanced_v1/` 및 ZIP. 선택 adapter는 run.json의 selected_checkpoint를 따릅니다.
- 프로젝트 작은 기록: `docs/work/working/task22/experiments/sft_v1_a100_lora_w5_cb_01/`.
- ADR: `docs/adr/2026-11-27-class-balanced-loss.md`.
- Aside 실행 notebook: https://colab.research.google.com/drive/1g40LQ89uGJaCS-Jp7E5U34EApisTjJBZ 의 cell13. Launcher는 같은 runtime의 이전 준비 파일을 재사용하므로 독립 fresh-runtime bootstrap은 아닙니다.
- 기존 data·두 LoRA 실험과 기존 tracked 변경6개를 보존했습니다. Commit/push 없음. 사용자의 연결 runtime을 삭제하지 않았습니다.
