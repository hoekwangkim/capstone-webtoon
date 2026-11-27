# 첫 LoRA 실험 결과 — 2026-11-27

이 문서는 이번 실행의 재현 정보와 해석을 기록합니다. 구현 동작이 다르면 코드를 믿고 원시 실행 기록을 확인합니다.

**Validation base 평가, LoRA 학습 3 epoch, 학습 후 validation 비교를 완료했습니다. F1은 상승했지만 좌우 오류로 예측이 쏠려, 높은 정확도 목표를 달성한 모델로 판단하지 않습니다.**

## 실행 조건과 완료 근거

- Run: `sft_v1_a100_lora_r8_01`, status `complete`.
- 시작 2026-11-27 01:36:15 KST, 완료 2026-11-27 01:43:44 KST.
- GPU: NVIDIA A100-SXM4-80GB, bf16, 양자화 없음, SDPA. Aside의 기존 연결 runtime을 사용했습니다.
- Model: Qwen/Qwen3-VL-8B-Instruct, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- Train 70 = 좌우35 + 생성소멸9 + 오류 없음26(같은 인물 정상24, 다른 인물2).
- Validation 16 = 좌우10 + 생성소멸2 + 오류 없음4(같은 인물 정상3, 다른 인물1). Train32 group/validation7 group, 기존 split 유지.
- 보류 annotation row23/24/43 제외를 유지했습니다. 정상30의 기존 사람 검수 결과를 사용했고 재검수하지 않았습니다.
- 이미지 순서 reference→query, red box, prompt `judge_v4.txt`, JSON schema, greedy decoding 조건을 학습 전후 고정했습니다. Inference에 정답은 전달하지 않았습니다.
- LoRA r8/alpha16/dropout0.05, decoder attention q/k/v/o projection만 학습했습니다. Vision/base는 동결했습니다.
- Trainable parameter 7,667,712개 / 총 8,774,791,408개 (0.0874%).
- Batch1 × gradient accumulation4, 3 epoch, 54 optimizer update, 210 microbatch. Learning rate1e-4, cosine, warmup3 update, weight decay0.01, seed20261127.
- Assistant target token만 loss에 반영, image·prompt token mask, truncation 없음.
- Epoch별 validation token NLL이 가장 낮은 epoch3을 선택했습니다. Generation 점수로 checkpoint를 골라 바꾸지 않았습니다.

## Validation 성능

주요 지표는 **오류 종류 일치 micro**입니다. 종류가 틀리면 해당 예측의 FP와 실제 종류의 FN으로 계산합니다.

| 지표 | Base | LoRA epoch3 |
|---|---:|---:|
| Precision | 54.55% | 60.00% |
| Recall | 50.00% | 75.00% |
| F1 | 52.17% | 66.67% |
| TP / FP / FN | 6 / 5 / 6 | 9 / 6 / 3 |
| JSON·EOS 정상 | 16/16 | 16/16 |
| 구조 정답 일치 | 1/16 | 8/16 |
| 같은인물 판정 일치 | 12/16 | 15/16 |

F1 변화는 **+14.49 percentage points**입니다. 구조 일치는 같은인물·차이·종류·부위·소품을 비교하고 복수 유효 target을 허용합니다. 자유 문장인 `근거`의 정확성은 포함하지 않으므로 8/16을 설명 전체가 맞은 비율로 읽으면 안 됩니다.

| 오류 유무 기준 | Base | LoRA |
|---|---:|---:|
| Precision | 72.73% (8/11) | 73.33% (11/15) |
| Recall | 66.67% (8/12) | 91.67% (11/12) |
| F1 | 69.57% | 81.48% |
| TP / FP / FN / TN | 8 / 3 / 4 / 1 | 11 / 4 / 1 / 0 |

| 종류 | Base TP/FP/FN | Base F1 | LoRA TP/FP/FN | LoRA F1 |
|---|---|---:|---|---:|
| 좌우 | 6/4/4 | 60.00% | 9/6/1 | 72.00% |
| 생성소멸 | 0/1/2 | 0.00% | 0/0/2 | 0.00% |

LoRA는 생성소멸 예측을 한 번도 하지 않았습니다. 저장 scorer는 예측 분모가 0인 precision을 0으로 표시하지만, 실제 분수는 0/0으로 정의되지 않습니다. 생성소멸 recall은 명확히 0/2입니다.

## 해석과 남은 문제

- **좌우 편향:** 16건 중 15건에 같은 구조 답변(같은인물 예·차이 있음·좌우·손/팔·소품 없음)을 냈습니다. 나머지 1건은 오류 없음을 예측했습니다. (원시 출력 확인)
- **오탐 악화:** 같은 인물 정상3건을 모두 오탐했고 다른 인물1건도 좌우 오류로 잘못 판단했습니다. 오류 없음4건의 FP가 base3→LoRA4로 늘었습니다. 기존 정상 label을 바꾸지 않았습니다.
- **종류 구분 실패:** 생성소멸2건 모두 좌우로 예측했습니다. 오류가 있다는 사실을 맞혀도 실제 오류 종류는 틀렸습니다.
- **점수 해석 제한:** 이 validation에는 좌우10/16건이 있습니다. 사후 해석용으로 항상 좌우라고 답하는 단순 규칙을 계산하면 TP10/FP6/FN2, micro F1 71.43%입니다. 이번 LoRA의 66.67%가 그보다 낮으므로, base 대비 상승만으로 충분한 탐지 능력을 입증하지 못합니다. 이 규칙은 학습·checkpoint 선택에 사용하지 않았습니다.
- **근거 문장 한계:** r45/r46/r57_58은 구조 field가 맞아도 근거의 손 방향이 정답 설명과 반대입니다. 근거를 제외한 구조 점수만으로 시각적 이해를 단정할 수 없습니다.
- **원인 확인 필요:** 데이터 불균형(train 좌우35/생성소멸9), 작은 표본, target 문구 반복, 학습 강도 등이 후보입니다. 이번 한 실험만으로 원인을 특정하거나 과적합으로 확정하지 않습니다. Validation loss 감소와 오탐 감소는 별개입니다. (추론)

대표 사례:

| ID | 관측 |
|---|---|
| `err_1558ee470e0925a8_r5` | Base는 다른 인물로 답해 오류를 놓쳤고, LoRA는 기존 정답의 좌우·손/팔 구조와 일치했습니다. 기준 손 확대와 검사 인물 이미지가 실제 첨부된 것을 확인했습니다. |
| `err_d78271741521fb5e_r48_49` | 기존 정답은 검/검집 생성소멸입니다. 입력 검사 컷의 대상은 전화기를 들고 있지만, LoRA 근거는 검 잡은 손이 바뀌었다고 했습니다. 두 입력 이미지를 직접 대조했고, 생성소멸을 좌우로 오분류한 사례입니다. |
| `fp_c20` | 기존 사람 검수 정답은 다른 인물입니다. Base는 맞혔으나 LoRA는 같은 인물·좌우 오류로 바뀌었습니다. 정상 데이터 재검수 없이 저장된 정답과 출력을 비교했습니다. |

## Loss 및 학습 검증

| Epoch | Train token NLL | Validation token NLL |
|---|---:|---:|
| 학습 전 | — | 1.028036 |
| 1 | 0.675496 | 0.264463 |
| 2 | 0.228836 | 0.190809 |
| 3 | 0.190546 | 0.185210 |

- 새 unit test7개 통과, 실제 Qwen processor 전체86건 loss mask 검사 통과.
- 학습 전후 validation16건씩 ID/이미지 hash/JSON/EOS 검사와 local 독립 재채점 일치.
- 54 update, 210 microbatch, 각 epoch 마지막 2개 example의 accumulation 처리 확인.
- 첫 backward의 nonzero gradient, 학습 전후 adapter hash 변경 확인.
- 모든 trainable parameter가 decoder LoRA임을 확인했고 base parameter 표본 hash는 일치했습니다. 표본 hash를 전체 base weight hash 검사라고 부르지 않습니다.
- 선택 adapter의 저장 tensor digest와 실행 중 digest 일치. Epoch3이 최소 validation NLL인 것도 독립 확인했습니다.
- GPU 최대 allocated memory 약22.0GiB. Adapter parameter는 실제로 업데이트됐습니다.

## 결과 사용 범위와 다음 실험 제안

이 수치는 **checkpoint 선택에 사용한 validation16건의 개발 결과**입니다. 독립 최종 test, 전체 회차 입력→컷 분리→인물 매칭→오류 탐지의 end-to-end 성능이 아닙니다. 사람이 선택한 비교 컷과 red box를 제공했으며 일부 오류 box는 assistant 지정입니다. 같은 group의 파생 example이 있고 validation은 7group이므로 16개 완전히 독립된 표본처럼 일반화하지 않습니다.

다음 실험은 생성소멸·정상·다른 인물의 구분 개선을 우선합니다. 먼저 **train 안에서만** label별 sampling 균형을 바꾸는 단일 변수 실험을 검토하고, 기존 validation과 inference 조건을 유지해 정상 오탐·종류별 recall을 함께 비교할 수 있습니다. 오류 예측 비율, 오류 없음4건의 FP, 생성소멸2건의 recall을 확인해야 합니다. Learning rate·epoch·데이터 구성을 동시에 바꾸지 않습니다. 아직 후속 실험을 실행하거나 validation 사례를 train으로 옮기지 않았습니다.

## 저장 위치

- 프로젝트 코드: `/Users/a/capstone-webtoon/docs/work/working/task22/`.
- 이 보고서의 프로젝트 사본: `docs/work/working/task_22_stage3_result.md`.
- 전체 실행 결과·3개 adapter·processor·원시 답·code snapshot: `outputs/lora_experiment_v1/`와 같은 이름의 ZIP.
- 선택 adapter: `outputs/lora_experiment_v1/adapter_epoch3/`.
- Drive: `capstone_colab/task22_lora_sft_v1/runs/sft_v1_a100_lora_r8_01`.
- 실제 실행 notebook: https://colab.research.google.com/drive/1g40LQ89uGJaCS-Jp7E5U34EApisTjJBZ (끝에 추가한 준비·실행 셀). 배포용 notebook은 `outputs/validation_lora_v1.ipynb`입니다.
- 고정 test를 새로 실행하지 않았고 기존 baseline 결과를 덮어쓰지 않았습니다. 기존 tracked 변경6개를 보존했습니다. Commit/push 없음.
- Colab 실험 subprocess는 정상 종료됐습니다. 사용자가 미리 연결해 둔 runtime 자체는 재시작·삭제하지 않았습니다.
