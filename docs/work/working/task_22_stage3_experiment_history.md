# LoRA 실험 누적 비교 보고서 — 2026-11-28 갱신

코드와 다르면 코드를 믿어라. 이 문서는 보존된 실험 결과를 모은 시점별 보고서입니다. 기존 실험은 보존된 원시 답으로 다시 채점했고, 11/28 추가한 A 비교는 A100 40GB에서 새 추론을 수행했습니다. A에서 추가 학습은 하지 않았습니다.

**지금까지의 실험은 두 개가 아닙니다.** 직전 보고서의 두 열은 마지막 좌우2차검증의 적용 전·후였습니다. 여기에는 같은 validation16건의 **기존 주요9조건과 중간 checkpoint4개, 추가 character sheet(A) 비교**, 별도 train70·overfitting12·동일 이미지 control을 함께 정리했습니다. 조건 수를 새 학습 실행 횟수로 세면 안 됩니다. Base는 학습 전 기준이며 threshold는 저장된 출력의 후처리입니다.

## 같은 validation16건의 주요 결과

| 조건 | 정상 오탐 ↓ | 좌우 recall ↑ | 생성소멸 recall ↑ | 생성소멸 구조 ↑ | 전체 구조 ↑ | 종류 micro F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Base | 3/3 | 6/10 | 0/2 | 0/2 | 1/16 | 52.17% |
| 최초 LoRA · 3 epoch | 3/3 | 9/10 | 0/2 | 0/2 | 8/16 | 66.67% |
| 판단 field loss ×5 · 3 epoch | 3/3 | 10/10 | 0/2 | 0/2 | 9/16 | 71.43% |
| Field ×5 + class-balanced loss | 3/3 | 8/10 | 1/2 | 0/2 | 7/16 | 64.29% |
| Field ×5 · 20 epoch | 3/3 | 9/10 | 1/2 | 1/2 | 9/16 | 74.07% |
| 20 epoch + target 중심 crop | 3/3 | 9/10 | 1/2 | 1/2 | 8/16 | 74.07% |
| 20 epoch + 공통 threshold 1.69 | 2/3 | 9/10 | 1/2 | 1/2 | 10/16 | 76.92% |
| 20 epoch + 좌우4.44 / 생성소멸1.69 **· 현재 비교 기준** | 1/3 | 9/10 | 1/2 | 1/2 | 11/16 | 80.00% |
| 분리 threshold + 좌우 2차 검증 | 0/3 | 0/10 | 1/2 | 1/2 | 4/16 | 15.38% |

Validation 구성은 좌우10·생성소멸2·같은 인물 정상3·다른 인물1, 총16쌍/7group입니다. 정상 오탐은 같은 인물 정상3건만 집계하며 다른 인물1건은 제외합니다. 종류 recall과 구조 정답은 다릅니다. 구조는 같은인물·차이·종류·부위·소품5개 field가 모두 맞아야 하며, 자유 문장 근거의 정확성은 포함하지 않습니다. (원시 답·고정 정답 재채점 확인)

**현재 비교 기준은 epoch20 + 좌우4.44/생성소멸1.69입니다.** 이 검증 표에서 정상 오탐1/3, 좌우9/10, 생성소멸1/2, 구조11/16입니다. 높은 정확도 목표를 달성했거나 독립 test에서 검증된 최종 모델이라는 뜻은 아닙니다. 좌우2차검증은 정상 오탐을0으로 만들었지만 좌우 recall을0으로 떨어뜨려 미채택했습니다.

## A · character sheet 비교 완료 — 2026-11-28 추가

**A는 A100 40GB에서 완료했으며 미채택입니다.** 기존 A10080의16개 raw answer·score·threshold 판정이 그대로 재현됐습니다. 시트를 사용할 수 있는9쌍만 새로 추론하고 미지원7쌍은 대조군 예측을 유지했습니다. 시트 없이 학습한 모델에 시트와 역할 설명을 추가한 추론 진단이며, 시트를 포함한 재학습 실험이 아닙니다.

동일9쌍의 직접 비교(좌우7·생성소멸1·같은 인물 정상1):

| 조건 | 정상 오탐 | 좌우 recall | 생성소멸 recall | 전체 구조 | 종류 micro F1 |
|---|---:|---:|---:|---:|---:|
| 시트 없음·threshold 없음 | 1/1 | 6/7 | 1/1 | 6/9 | 87.50% |
| 시트 추가·threshold 없음 | 1/1 | 4/7 | 0/1 | 3/9 | 57.14% |
| 시트 없음·고정 threshold | 0/1 | 6/7 | 1/1 | 7/9 | 93.33% |
| 시트 추가·고정 threshold | 0/1 | 0/7 | 0/1 | 1/9 | 0.00% |

전체16쌍에서의 동작(시트 미지원7쌍 보존):

| 조건 | 정상 오탐 | 좌우 recall | 생성소멸 recall | 전체 구조 | 종류 micro F1 |
|---|---:|---:|---:|---:|---:|
| 시트 없음·threshold 없음 | 3/3 | 9/10 | 1/2 | 9/16 | 74.07% |
| 시트 추가·threshold 없음 | 3/3 | 7/10 | 0/2 | 6/16 | 56.00% |
| 시트 없음·고정 threshold | 1/3 | 9/10 | 1/2 | 11/16 | 80.00% |
| 시트 추가·고정 threshold | 1/3 | 3/10 | 0/2 | 5/16 | 33.33% |

Threshold 전에도 좌우 recall6/7→4/7, 생성소멸1/1→0/1로 떨어졌습니다. 고정 threshold를 적용하면 시트 적용9쌍이 전부 오류 없음으로 바뀌었습니다. 정상 오탐 감소 효과는 확인되지 않았으며, 남은 오탐fp_c24는 시트 미지원입니다. 기존 분리 threshold 설정을 유지합니다.

[새 A 실험 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_A_result_2026-11-28.md). 원시25generation·50likelihood, 독립10조건 재채점과 이미지/adapter 보존 검사를 통과했습니다. B는 추가 label 준비가 남아 있으며 이번 실행에는 포함하지 않았습니다.

**A GPU 해제 완료:** 2026-11-28 00:34:49 KST, Aside에서 runtime 연결 해제·삭제 후 세션 관리의 활성 세션 없음 확인. 5분 배정 확인도 종료했습니다.

[검증 가능한 A 원시 결과 ZIP](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_A_results_2026-11-28.zip)

## A 후속 원인 분석 — 2026-11-28 (새 학습·추론 없음)

같은9쌍에서 raw 좌우 recall6/7→4/7·생성소멸1/1→0/1이 먼저 발생했고, 이후 기존 threshold가 남은 좌우 정답4건까지 보류했습니다. Identity는 전후9/9이며 시트는 얼굴 중심, 오류8건 중 손·팔6·소품1입니다. 입력 형태 변화와 추가 안내문의 효과는 아직 분리하지 않았습니다. 기존 두 이미지 축소·JSON 잘림·GPU 차이만으로 설명할 근거는 없습니다.

현재 train70에서 시트를 이름으로 연결할 수 있는31건은 모두 오류(좌우26·생성소멸5)입니다. 정상24·다른 인물2의 기준 인물 연결이 아직 없어, 이대로 학습하면 시트 유무가 label 단서가 될 위험이 있습니다. 후보 시트12장 중5장은 validation 출처 자산을 제거해야 합니다. 기존 정상 판정은 유지하고 시트 연결만 준비합니다.

권고는 동결 모델·동일 시트에서 안내문만 바꾸는 작은 진단 → 정상 사례 연결/출처 검증 → 같은 초기화·같은 학습량의 두 arm으로 시트 SFT 비교입니다. 이 후속 실험들은 아직 실행하지 않았습니다. A의 결과와 archive는 보존했습니다.

[원인 분석과 재학습 판단 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_cause_analysis_2026-11-28.md)

## 안내문 비교 실측 결과 — 2026-11-28

개발 진단의 raw 개선 기준을 충족했습니다. 작은 반복 validation이므로 자동 채택하지 않습니다.

| 조건 | 정상 FP | 좌우 recall | 생성소멸 recall | 구조 정답 | 종류 F1 |
|---|---:|---:|---:|---:|---:|
| 기존 안내문 · raw | 1/1 | 4/7 | 0/1 | 3/9 | 57.14% |
| 역할 분리 안내문 · raw | 1/1 | 5/7 | 0/1 | 4/9 | 66.67% |
| 기존 안내문 · 고정 threshold | 0/1 | 0/7 | 0/1 | 1/9 | 0.00% |
| 역할 분리 안내문 · 고정 threshold | 0/1 | 0/7 | 0/1 | 1/9 | 0.00% |

동일9쌍이며 미지원7건은 평가하지 않았습니다. 새 학습0. [상세 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_prompt_result_2026-11-28.md)

## 실험이 이어진 순서와 관계

| 순서 | 조건 | 바꾼 내용 | 상세 기록 |
|---|---|---|---|
| 1 | Base | 학습 전 기준 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_experiment_report_2026-11-27.md) |
| 2 | 최초 LoRA · 3 epoch | 일반 SFT loss | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_experiment_report_2026-11-27.md) |
| 3 | 판단 field loss ×5 · 3 epoch | 판단 field 값 token 가중 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_weighted_comparison_2026-11-27.md) |
| 4 | Field ×5 + class-balanced loss | 종류별 loss 기여도 조정 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_class_balanced_comparison_2026-11-27.md) |
| 5 | Field ×5 · 20 epoch | 학습량·cosine schedule 확대 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_longtrain_comparison_2026-11-27.md) |
| 6 | 20 epoch + target 중심 crop | 고정 모델·box 사방25% 여백 crop | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/input_crop_comparison_2026-11-27.md) |
| 7 | 20 epoch + 공통 threshold 1.69 | 원래 입력·오류 유무 likelihood 후처리 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/threshold_comparison_2026-11-27.md) |
| 8 | 20 epoch + 좌우4.44 / 생성소멸1.69 | 예측 종류별 threshold 분리 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/class_threshold_comparison_2026-11-27.md) |
| 9 | 분리 threshold + 좌우 2차 검증 | 남은 좌우12건 재검증 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lr_verifier_comparison_2026-11-27.md) |
| 10 | Character sheet(A) | 동결 epoch20 모델에 시트·역할 설명 추가, coverage9/16 | [개별 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_A_result_2026-11-28.md) |

- 최초 LoRA, field ×5, class-balanced 실험은 각각 같은 초기 base/adapter에서 새로 학습했습니다. 앞 실험의 adapter를 계속 이어 학습한 것이 아닙니다.
- Class-balanced loss는 후속20epoch 실험에 포함하지 않았습니다.20epoch는 field ×5를 유지한 새 학습이며, overfit12 adapter도 사용하지 않았습니다.
- Crop 실험은 epoch20 모델을 고정하고 입력만 바꾼 별도 가지입니다. 개선되지 않아 이후 threshold 실험에서는 원래 입력을 사용했습니다.
- 공통 threshold1.69와 기존 선택값1.6875의 저장 판정이 같음을 확인했습니다. 종류별 threshold는 예측 종류를 기준으로 좌우4.44/생성소멸1.69를 적용했습니다.
- 좌우2차검증은 종류별 threshold 뒤에 남은 좌우12건만 재검증했습니다. 같은 모델의 self-verification이며 별도 검증 모델이나 사람 검수가 아닙니다.

## 같은 validation의 중간 checkpoint 진단

아래는 추가 학습4회가 아니라, 이미 학습한 실행의 중간 adapter를 평가한 결과입니다.

| 조건 | 정상 오탐 ↓ | 좌우 recall ↑ | 생성소멸 recall ↑ | 생성소멸 구조 ↑ | 전체 구조 ↑ | 종류 micro F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 최초 LoRA epoch1 | 3/3 | 6/10 | 0/2 | 0/2 | 5/16 | 50.00% |
| 최초 LoRA epoch2 | 3/3 | 10/10 | 0/2 | 0/2 | 9/16 | 71.43% |
| 20 epoch 실행의 epoch3 | 3/3 | 9/10 | 0/2 | 0/2 | 8/16 | 66.67% |
| 20 epoch 실행의 epoch10 | 3/3 | 9/10 | 0/2 | 0/2 | 7/16 | 66.67% |

최초 LoRA의 선택 checkpoint는 validation token NLL 기준 epoch3이었습니다. Epoch2의 종류 F1이 더 높아도16건을 모두 좌우로 답한 결과여서 좋은 정상 구분의 증거가 아닙니다.20epoch 실행은 cosine schedule horizon이 달라서 그 실행의 epoch3과 기존3epoch-only 모델의 학습 경로가 다릅니다. 중간 수치를 보고 checkpoint를 사후 교체하지 않았습니다. [좌우 편향 진단 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_bias_analysis_2026-11-27.md)에 field별 loss와 추가 control이 있습니다.

## Train70 학습량 확대 진단

| 조건 | 정상 오탐 ↓ | 좌우 recall ↑ | 생성소멸 recall ↑ | 생성소멸 구조 ↑ | 전체 구조 ↑ | 종류 micro F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Field ×5 · 3 epoch | 24/24 | 35/35 | 0/9 | 0/9 | 29/70 | 61.40% |
| 20 epoch 실행의 epoch3 | 24/24 | 35/35 | 0/9 | 0/9 | 32/70 | 62.50% |
| 20 epoch 실행의 epoch10 | 5/24 | 35/35 | 4/9 | 4/9 | 59/70 | 83.87% |
| 20 epoch 실행의 epoch20 | 0/24 | 35/35 | 9/9 | 9/9 | 70/70 | 100.00% |

Train에서는70/70까지 맞혔지만 validation은9/16이었고 정상 오탐3/3이 남았습니다. 학습 데이터에 맞추는 능력과 새로운 pair에 일반화하는 능력의 차이가 확인됐습니다. Train70 점수를 validation/test 성능과 합산하지 않습니다.

## Train12 overfitting test

Train70에서 좌우4·생성소멸4·없음4를 선택했습니다. 없음4는 같은 인물 정상3·다른 인물1입니다.

| 조건 | 정상 오탐 ↓ | 좌우 recall ↑ | 생성소멸 recall ↑ | 생성소멸 구조 ↑ | 전체 구조 ↑ | 종류 micro F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 학습 전 | 3/3 | 1/4 | 1/4 | 0/4 | 1/12 | 25.00% |
| update30 | 3/3 | 3/4 | 2/4 | 1/4 | 3/12 | 52.63% |
| update60 · 종료 | 0/3 | 4/4 | 4/4 | 4/4 | 12/12 | 100.00% |

Update60, 각 example20회 노출에서 구조12/12를 달성했습니다. 이는 학습에 사용한12건의 암기 가능성을 확인한 진단이며 validation16 성능표에 넣을 수 없습니다. Dropout0·weight decay0·별도 schedule 등 진단 조건도 달랐습니다. [Overfitting test 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_overfit12_report_2026-11-27.md)

## 동일 이미지를 두 번 넣는 control

| 모델 | 동일 이미지6쌍의 오탐 |
|---|---:|
| Base | 0/6 |
| 최초 LoRA | 4/6 |
| Field ×5 | 4/6 |
| Field ×5 + class-balanced | 3/6 |

두 입력이 같은 reference 이미지인 별도 control입니다. 서로 다른 컷으로 이루어진 원래 정상 pair3건과 분모를 합치지 않습니다. 같은 그림에도 오류를 주장하는 예측 편향을 확인하는 데 사용했습니다.

## 성능표 외에 진행한 분석·준비

- 좌우 편향 및 field별 loss 분석: [보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_bias_analysis_2026-11-27.md). Teacher-forcing loss 감소와 실제 판단 성능의 차이를 점검했습니다. 이후 가중 loss 실험 결과까지 함께 봐야 하며, 당시 원인 가설을 확정된 인과 설명으로 읽지 않습니다.
- Validation 정상 오탐 원인 및 추가 데이터 제작안: [오탐 분석](/Users/a/Documents/Codex/2026-11-26/lo/outputs/validation_fp_analysis_2026-11-27.md), [제작 기준](/Users/a/Documents/Codex/2026-11-26/lo/outputs/hard_negative_presence_data_brief_2026-11-27.md). 데이터 분석·준비 작업이며 새 학습 실험이 아닙니다. 추가 데이터 제작은 팀원 담당입니다.
- 앞선44교시63쌍 v4 baseline은 평가 대상이 달라 위 validation16표에 합치지 않았습니다. [당시 별도 실험 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/baseline_v4_실험보고서.md)의52쌍 주요 평가와11쌍 가르마 진단을 구분합니다.
- 좌우2차검증 첫 시도는 원래16답 재현 후 verifier1건이 invalid JSON으로 중단됐습니다. 형식 문제를 수정한 두 번째 실행만 성능표에 넣었으며, 실패17generation은 별도로 보존했습니다. [성공·실패 원시 결과 archive](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lr_verifier_results_2026-11-27.zip)

## 누적 결과에서 확인된 점

1. 최초 LoRA와 field 가중은 좌우 recall을 높였지만 정상과 생성소멸의 구분 문제를 해결하지 못했습니다. 특히 field ×5의 좌우10/10은 전체16건을 좌우로 답한 결과입니다.
2. Class-balanced 실험의 생성소멸1/2는 종류만 맞고 목표 부위·소품은 틀렸습니다.20epoch의 생성소멸1/2는 구조도1/2여서 같은 숫자라도 의미가 다릅니다.
3. 학습량을 늘려 train을 모두 맞힌 뒤에도 validation 정상 오탐이 남았습니다. Crop만으로도 개선되지 않았습니다.
4. 지금까지 정상 오탐을 줄이면서 좌우·생성소멸 recall을 유지한 결과는 threshold 후처리에서 나왔습니다. 정상 FP3→2→1건으로 줄었습니다.
5. 마지막 보수적2차검증은 모든 좌우 경고를 제거했습니다. Precision100%·정상FP0만 보고 채택하면 실제 오류를 놓치는 실패를 숨기게 됩니다.

모든 수치는 개발 중 반복적으로 사용한 작은 validation의 관측입니다. 각 실험은 변경 조건이 달라 효과를 단순 합산할 수 없고, 독립 final test 또는 전체 회차 pipeline 성능으로 제시할 수 없습니다.

## 기존 9조건 누적 정리의 검증 범위 — 11/27 시점

- 동일 validation16의13개 score, train70의4개 score, overfit12의3개 score를 원시 답에서 재계산해 저장 score와 일치했습니다. 재채점한 답은524개입니다.
- 별도 동일 이미지 control4종의24개 답에서 오탐 수를 확인했습니다.
- SFT metadata·train/validation 목록 checksum과 validation ID/정답 일치를 확인했습니다. 사용한 source별 SHA256은 `experiment_history_v1/verification.json`에 저장했습니다.
- 기존 원시 결과와 archive는 변경하지 않았습니다. 11/27 당시 누적 정리 자체의 GPU inference·학습은0회였고 직전 GPU는18:50 KST에 해제했습니다. 이후 A의 새25generation·50likelihood 및 GPU 해제는 위 A 결과와 아래 최신 기록으로 구분합니다.


## A/B 준비 시점 기록 (2026-11-27 19:41 KST; 이후 A 완료)

| 실험 | 완료한 작업 | 남은 작업 |
|---|---|---|
| A · character sheet | 11/28 A10040에서 실행·검증 완료, 위 추가 결과 참조 | 미채택; 기존 설정 유지 |
| B · 인물 기준 좌우 학습 | 기존 사람 label 검색,단순좌우36쌍 추출 후보,추가확인36쌍 페이지 준비 | 새좌우label·보조field규칙 확정 후 별도학습 |

11/27 19:41 준비 시점에는 GPU 배정 실패로 새 generation이0이었습니다. 이후 11/28 A100 40GB에서 A를 완료해 위 별도 결과에 반영했습니다. B는 새 side label과 보조 field 규칙이 필요해 아직 학습하지 않았습니다.

[A 준비 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_A_preparation_2026-11-27.md) · [B label 검색](/Users/a/Documents/Codex/2026-11-26/lo/outputs/side_label_search_2026-11-27.md) · [B 좌우 확인 페이지](http://127.0.0.1:8877/)


## 시트 SFT 입력 준비 — 2026-11-28 (새 성능 없음)

정상train12·다른인물1을시트에연결했습니다. Train44/70·validation9/16에시트제공,미연결은2image유지. 원래분할·gold보존,13시트중6장validation출처제외,두arm실제172입력의이미지·정답·field5 mask검사통과. 재학습은아직실행하지않았으며새성능행을추가하지않습니다. [준비 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_sft_preparation_2026-11-28.md)


## 시트 포함 train12 overfitting — 2026-11-28

구조 정답12/12에 도달해 update60에서 종료했습니다. **Train 암기 진단이며 validation16 성능표에 합산하지 않습니다.**

| 평가 시점 | 구조 정답 | 정상 FP | 다른 인물 FP | 좌우 recall | 생성소멸 recall | 종류 F1 |
|---|---:|---:|---:|---:|---:|---:|
| 학습 전 | 0/12 | 3/3 | 1/1 | 4/4 | 0/4 | 40.00% |
| update30 | 6/12 | 2/3 | 0/1 | 3/4 | 3/4 | 66.67% |
| update60 | 12/12 | 0/3 | 0/1 | 4/4 | 4/4 | 100.00% |

[상세 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_overfit12_result_2026-11-28.md). GPU는최신지시에따라유지합니다.


## Train 70 전체 시트 학습 비교

시트 포함 모델은 정상 오탐을 3/3에서 1/3으로 줄였고 구조 정답은 8/16에서 10/16으로 늘었습니다. 좌우 recall은 두 모델 모두 8/10, 생성소멸 recall은 1/2였습니다. 시트 연결 9쌍과 미연결 7쌍에서 각각 정상 1건의 오탐이 해소됐습니다. 학습 완료 후 Aside에서 A100 연결 유지를 확인했습니다.

| 평가 범위 | 모델 | 구조 정답 | 정상 오탐 | 좌우 recall | 생성소멸 recall |
|---|---|---:|---:|---:|---:|
| 전체 | 시트 없음 | 8/16 | 3/3 | 8/10 | 1/2 |
| 전체 | 시트 포함 | 10/16 | 1/3 | 8/10 | 1/2 |

양 조건 모두 같은 초기화에서 20 epoch 학습했고, 동일 validation 16건의 원시 출력을 독립 재채점했습니다. [상세 보고서](/Users/a/capstone-webtoon/docs/work/working/task_22_stage3_sheet_train70_result.md)


## 시트 학습 모델에 기존 종류별 threshold 적용

fp_c24 오탐이 남았습니다. 두 종류의 recall을 모두 유지하는 기준은 충족하지 못했습니다. 시트가 없는 카이만 정상 pair인 fp_c24의 원래 예측은 좌우였으며, 오류 있음과 없음의 log likelihood 차이는 5.3750, 해당 threshold는 4.44였습니다.

| 지표 | 적용 전 | 적용 후 |
|---|---:|---:|
| 구조 정답 | 10/16 | 8/16 |
| 같은 인물 정상 오탐 | 1/3 | 1/3 |
| 좌우 recall | 8/10 | 5/10 |
| 생성소멸 recall | 1/2 | 1/2 |
| 다른 인물 오탐 | 1/1 | 0/1 |

Train 70쌍으로 캐릭터 시트를 포함해 학습한 epoch 20 모델의 validation 원시 답 16개를 기준으로 사용했습니다. 시트 연결 9쌍과 미연결 7쌍에 원래 입력을 그대로 사용했습니다. 기존 오류 경고 12건의 두 후보 likelihood를 A100 40GB에서 새로 계산하고, 모델이 예측한 종류에 따라 좌우 4.44 또는 생성소멸 1.69를 적용했습니다. 표는 개발 validation 결과입니다.

Threshold 적용 후 새로 놓친 종류 정답은 err_ffef96ee3f1b8606_r37, err_d78271741521fb5e_r45, err_2f85f995b82ca562_r62_63입니다.

[실행 보고서](/Users/a/capstone-webtoon/docs/work/working/task_22_stage3_sheet70_threshold.md)


## 시트 학습 모델 · 좌우 threshold 단독 조정 판정 — 2026-11-28 (새 학습·추론 없음)

**좌우 threshold 하나만 조절해서는 좌우 recall 8/10과 생성소멸 recall 1/2를 모두 유지하면서 fp_c24를 제거할 수 없습니다.** fp_c24의 margin 5.374999264가 raw에서 맞힌 좌우 8건의 최소 margin 1.499999672(r62_63)보다 커서 `m_FP < threshold ≤ m_min` 구간이 없습니다. fp_c24를 제거하면 좌우 recall 상한은 4/10입니다. 생성소멸 threshold는 1.69로 고정했습니다.

| 조건 | 좌우 threshold | fp_c24 | 같은 인물 정상 오탐 | 좌우 recall | 생성소멸 recall | 구조 정답 |
|---|---:|---|---:|---:|---:|---:|
| ① raw | 없음 | 오탐 | 1/3 | 8/10 | 1/2 | 10/16 |
| ② 기존 | 4.44 | 오탐 | 1/3 | 5/10 | 1/2 | 8/16 |
| ③ fp_c24 제거 · 좌우 최대 보존 | nextafter(m_FP) = 5.374999264255821 | 제거 | 0/3 | 4/10 | 1/2 | 8/16 |

③에서 반드시 놓치는 좌우 정답은 r62_63(1.50)·r45(2.37)·r37(2.87)·r46(5.374999204)입니다. r46과 fp_c24의 차이는 6×10⁻⁸로 사실상 동점입니다. 순서가 뒤집혀도 상한은 5/10이어서 결론은 같습니다. 저장 출력을 로컬에서 재채점했고, ①②는 기존 result.json과 완전히 일치했습니다. 개발 validation 16쌍의 판단입니다. [상세 보고서](/Users/a/capstone-webtoon/docs/work/working/task_22_stage3_sheet70_lr_threshold_check.md)
