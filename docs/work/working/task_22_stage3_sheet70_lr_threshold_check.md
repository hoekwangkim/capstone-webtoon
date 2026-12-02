# 시트 학습 모델 · 좌우 threshold 단독 조정 판정

- Issue: #22
- 계획서: `docs/work/plans/task_22_plan.md`
- 범위: **개발 validation 16쌍**에서의 판단입니다. 독립 test 성능이 아닙니다.

## 결론

**좌우 threshold 하나만 조절해서는 좌우 recall 8/10과 생성소멸 recall 1/2를 모두 유지하면서 fp_c24를 제거할 수 없습니다.** fp_c24의 margin(5.374999264)이 raw에서 맞힌 좌우 8건 중 최소 margin(r62_63, 1.499999672)보다 커서 `m_FP < threshold ≤ m_min` 구간이 비어 있습니다. (확인)

fp_c24를 제거하면 좌우 recall은 최대 **4/10**입니다. 생성소멸 recall 1/2는 유지됩니다. 이때 반드시 놓치는 좌우 정답은 r62_63·r45·r37·r46 네 건입니다. (확인)

## 세 조건 비교

생성소멸 threshold는 ②·③ 모두 1.69로 고정했습니다. Threshold는 raw 예측 종류로 고릅니다.

| 조건 | 좌우 threshold | 생성소멸 threshold | fp_c24 판정 | 같은 인물 정상 오탐 | 좌우 recall | 생성소멸 recall | 구조 정답 |
|---|---:|---:|---|---:|---:|---:|---:|
| ① threshold 적용 전 (raw) | 없음 | 없음 | 좌우 (오탐) | 1/3 | 8/10 | 1/2 | 10/16 |
| ② 기존 | 4.44 | 1.69 | 좌우 (오탐 유지) | 1/3 | 5/10 | 1/2 | 8/16 |
| ③ fp_c24 제거 · 좌우 최대 보존 | 5.374999264255821 | 1.69 | 없음 (제거) | 0/3 | 4/10 | 1/2 | 8/16 |

- ③의 좌우 threshold는 `math.nextafter(m_FP, math.inf)`입니다. fp_c24를 보류하는 가장 작은 double 값이어서, margin이 m_FP보다 큰 경고는 모두 남습니다. 따라서 fp_c24를 제거하는 모든 좌우 threshold 가운데 4/10이 상한입니다. (확인)
- 다른 인물 정상 fp_c20은 ① 1/1 → ②·③ 0/1입니다. 같은 인물 정상 3건(fp_c03·fp_c23·fp_c24) 분모에는 넣지 않았습니다.
- ③의 구조 정답 8/16은 r46이 빠지고(−1) fp_c24가 맞게 바뀐(+1) 결과입니다.
- r111은 정답이 생성소멸인데 raw 예측이 좌우(margin 10.375)여서 ①②③ 모두 좌우 경고로 남습니다. 좌우 recall 분모 10건에는 들어가지 않습니다.

## fp_c24와 실제 좌우 오류 10건

`기존 판정`은 raw 예측 종류의 threshold(좌우 4.44, 생성소멸 1.69)를 적용한 결과입니다. 경고는 `margin ≥ threshold`일 때 유지됩니다. 표의 margin은 소수 9자리까지 적었고, 판정은 반올림 전 값으로 했습니다.

| pair ID | 정답 종류 | raw 예측 종류 | 저장 margin | ② 기존 판정 | ③ 판정 |
|---|---|---|---:|---|---|
| fp_c24 | 없음 | 좌우 | 5.374999264 | 유지 (오탐) | 보류 |
| err_1558ee470e0925a8_r5 | 좌우 | 좌우 | 6.874998367 | 유지 | 유지 |
| err_5ea67ac1ac7b8507_r6 | 좌우 | 없음 (같은인물 아니오) | 미산출 | raw 누락 | raw 누락 |
| err_ffef96ee3f1b8606_r37 | 좌우 | 좌우 | 2.874999553 | 보류 | 보류 |
| err_d78271741521fb5e_r45 | 좌우 | 좌우 | 2.374999642 | 보류 | 보류 |
| err_d78271741521fb5e_r46 | 좌우 | 좌우 | 5.374999204 | 유지 | 보류 |
| err_d78271741521fb5e_r47 | 좌우 | 좌우 | 8.374998214 | 유지 | 유지 |
| err_59f9245c9dbc51ab_r57_58 | 좌우 | 없음 | 미산출 | raw 누락 | raw 누락 |
| err_59f9245c9dbc51ab_r59 | 좌우 | 좌우 | 7.999999289 | 유지 | 유지 |
| err_2f85f995b82ca562_r62_63 | 좌우 | 좌우 | 1.499999672 | 보류 | 보류 |
| err_2f85f995b82ca562_r64 | 좌우 | 좌우 | 7.499998829 | 유지 | 유지 |

r6·r57_58은 raw 답이 이미 오류 없음이어서 likelihood를 계산하지 않았습니다. Threshold로 되살릴 수 없으므로 어떤 조건에서도 좌우 recall 상한은 8/10입니다.

## 구간 판정

- m_FP = 5.37499926425582 (fp_c24)
- m_min = 1.4999996721746243 (err_2f85f995b82ca562_r62_63)
- m_FP < m_min 이 거짓이므로 구간이 없습니다.

fp_c24보다 margin이 낮은 좌우 정답은 r62_63(1.50), r45(2.37), r37(2.87), r46(5.374999204) 네 건입니다. 앞의 세 건은 기존 4.44에서도 이미 보류됐고, ③에서 r46이 추가로 빠집니다.

## 주의: fp_c24와 r46은 사실상 동점

| | 저장 margin | 값 token 2개의 차이 | 닫는 따옴표 token 차이 |
|---|---:|---:|---:|
| fp_c24 | 5.374999264 | 4.625 | +0.750 |
| err_d78271741521fb5e_r46 | 5.374999204 | 5.375 | 0.000 |

- 두 margin의 차이는 6.0×10⁻⁸입니다. 반올림하면 둘 다 5.375입니다. Token log prob이 0.125 단위로 끊겨 있어(예: −23.125, −23.5) bf16 logits에서 나온 값으로 보입니다. 따라서 이 순서는 수치 잡음 수준이며, 다른 GPU나 batch로 다시 계산하면 바뀔 수 있습니다. (추론, 확인 필요)
- 순서가 뒤집혀 r46이 남더라도 좌우 recall은 5/10입니다. r62_63·r45·r37은 m_FP보다 2.5 이상 낮기 때문에 결론은 바뀌지 않습니다. (확인)
- 저장 margin에는 `있음"`/`없음"` 뒤 닫는 따옴표 token의 log prob(두 후보 모두 약 −23)이 들어 있습니다. 이 항을 빼고 값 token 2개만 비교해도 m_FP = 4.625가 r62_63(0.75)·r45(1.25)·r37(2.00)보다 커서 구간이 없습니다. 좌우 recall 상한은 5/10입니다. 공식 판정은 저장 margin을 기준으로 합니다. (확인)

## 실험 기록

- 모델과 버전: 새 추론과 학습은 하지 않았습니다. 대상은 Qwen3-VL-8B-Instruct + 시트 포함 train 70 LoRA epoch 20 adapter(`sheet_train70_v1/sheet/adapter_epoch20`, final adapter digest `b4c114ef…7ce9`)의 저장 출력입니다.
- 실행 횟수: GPU 0회. 로컬 CPU 재채점 1회입니다.
- 입력: `sheet_train70_v1/sheet/validation/answers.jsonl`(raw 16답), `sft_sheet_v1/base/examples.metadata.jsonl`(validation 16건 정답·허용 정답), `sheet70_threshold_v1/{likelihoods.jsonl, decisions.json, result.json}`. 모두 outputs 루트 `/Users/a/Documents/Codex/2026-11-26/lo/outputs` 기준입니다.
- 검증: 16쌍의 ID 순서가 metadata·answers·decisions에서 일치합니다. decisions.json의 margin 12개가 likelihoods.jsonl 값과 같습니다. 기존 `apply_class_threshold`·`score_predictions`로 ①②를 다시 계산한 결과가 저장된 `result.json`의 before·after와 완전히 같습니다. (확인)
- 스크립트: `docs/work/working/task22/analysis/sheet70_lr_threshold_check.py`
- 출력: `outputs/sheet70_lr_threshold_check_v1/`의 `result.json`, `score_condition3.json`, `decisions_condition3.json`. 기존 원시 결과, adapter, 모델 설정은 수정하지 않았습니다.

## 남은 문제·확인 필요

- 저장 margin으로는 fp_c24와 좌우 정답 4건이 분리되지 않습니다. 좌우 threshold 하나로 오탐 제거와 recall 유지를 동시에 할 수 없다는 뜻입니다.
- fp_c24와 r46의 순서를 같은 환경에서 재계산해도 유지되는지는 확인하지 않았습니다(확인 필요). 이 순서로는 결론이 바뀌지 않습니다.
- 이 판정은 반복 사용한 개발 validation 16쌍의 관측입니다. Threshold를 이 16쌍에 맞춰 고르면 과적합되므로, 이 값을 최종 설정으로 쓸 근거가 되지 않습니다.

## 다음 단계 제안

보류를 제안합니다. 좌우 threshold 조정만으로는 목표를 달성할 수 없음을 확인했으므로, 같은 방향으로 threshold 값을 더 찾는 작업은 의미가 없습니다. 다음 방향(신규 데이터 반영, B 실험 등)은 승인자가 정합니다.
