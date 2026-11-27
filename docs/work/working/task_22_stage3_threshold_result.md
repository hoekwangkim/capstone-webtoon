# 고정 모델 threshold 진단 보고서 — 2026-11-27

이 문서는 실행 당시의 실험 기록입니다. 코드와 다르면 코드를 믿고 원시 출력·contract를 확인합니다.

## 한 일

개발 validation에서 정상 FP가 3/3 → 2/3으로 줄고 좌우 recall9/10·생성소멸 recall1/2를 유지하는 threshold 후보를 찾았습니다. 최종 채택은 하지 않았습니다. (소스 확인)

Aside의 기존 Colab A100에서 field5·20 epoch adapter와 원래 validation16 이미지/prompt를 고정했습니다. 원래 답16개를 재생성해 이전 실행과 완전히 같음을 확인한 뒤, 차이 있음/없음의 상대 log likelihood를 추출했습니다. 원래 오류 경고에 threshold를 적용해 낮은 score의 경고만 보류했습니다. 추가 학습·crop·label 수정·test 평가는 하지 않았습니다.

## 주요 비교

| 조건 | Threshold¹ | 정상 FP↓ | 좌우 recall↑ | 생성소멸 recall↑ | Binary error recall↑ | 전체 구조 정답↑ |
|---|---:|---:|---:|---:|---:|---:|
| 기존 모델 | 미적용 | 3/3 (100.0%) | 9/10 (90.0%) | 1/2 (50.0%) | 11/12 | 9/16 |
| 개발 후보 | 1.687499 | 2/3 (66.7%) | 9/10 (90.0%) | 1/2 (50.0%) | 11/12 | 10/16 |
| 정상 FP 1건 최초 구간 | 4.437499 | 1/3 (33.3%) | 9/10 (90.0%) | 0/2 (0.0%) | 10/12 | 10/16 |
| 정상 FP 0건 최초 구간 | 6.562499 | 0/3 (0.0%) | 8/10 (80.0%) | 0/2 (0.0%) | 9/12 | 10/16 |
| 모든 오류 경고 보류 | 10.749998 | 0/3 (0.0%) | 0/10 (0.0%) | 0/2 (0.0%) | 0/12 | 3/16 |

¹ 표시값은 읽기 편하게 반올림했습니다. 실제 재현에는 `thresholds.json`의 원래 float와 `(lower_exclusive, upper_inclusive]` 구간을 사용합니다. 경계값에 따라 판정이 달라질 수 있습니다.

정상 FP 분모3은 같은 인물의 정상 pair입니다. 다른 인물 negative1은 별도로 집계합니다. 좌우·생성소멸 recall은 실제 해당 종류의 오류에서 종류까지 맞힌 비율이며, binary error recall은 종류를 틀려도 오류 유무를 찾으면 포함합니다. 구조 정답은 같은인물·차이·종류·부위·소품이 유효 target과 일치한 수이며 자유 근거 문장은 포함하지 않습니다.

## Threshold 선택과 해석

- 사전 기준을 만족한 후보 구간은 1개입니다. 선택한 개발 후보는 `threshold_01`, 정확한 threshold `1.6874988228094594`이며 구간은 `(1.3749988079082982, 1.9999988377106206]`입니다.
- 보류된 경고: fp_c23.
- 다른 인물 FP는 1/1, 생성소멸 구조 정답은 1/2입니다. Identity 자체는 수정하지 않으므로 다른 인물 구분 능력을 개선했다고 주장하지 않습니다.
- 같은 validation으로 threshold를 선택하고 평가했으므로 개발 결과입니다. 새로 분리된 검증 데이터에서 재확인하기 전에는 운영 threshold나 논문 최종 test 성능으로 확정하지 않습니다.
- 제거된 정상 오탐은 fp_c23 한 건입니다. fp_c03·fp_c24의 좌우 오탐은 남았습니다. 실제 생성소멸 정답 r48_49의 margin은 약2.00이고 다음 정상 오탐 fp_c03은 약2.625여서, 정상 오탐을 더 줄이는 threshold에서는 생성소멸 recall이0/2로 떨어집니다. 따라서 개선 범위는 정상 한 건의 경고 보류까지입니다. (소스 확인)

## 실험 기록

- Run: `sft_v1_a100_threshold_e20_01`; 실행 2026-11-27 05:23:40–05:26:06 KST.
- 모델: `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, bf16, quantization 없음, SDPA, A100-SXM4-80GB.
- Adapter: `sft_v1_a100_lora_w5_e20_01/adapter_epoch20`, rank8/alpha16/dropout0.05, decoder q/k/v/o LoRA. 판단 field5 학습 결과를 고정했으며 이번 실행에서는 모든 parameter를 동결했습니다.
- 원래 입력: 기존 SFT validation16의 이미지32장, 기존 red box·resize·v4 prompt·processor 그대로. 정상3·다른인물1·좌우10·생성소멸2. Train70과 test는 변경하지 않았습니다.
- 원래 generation: greedy + schema-constrained JSON, max_new_tokens1024, seed20261127. 원시 답16/16과 채점 결과가 이전 epoch20과 일치했습니다.
- 실행 횟수: 새 generation16, likelihood forward32, optimizer update0, train/test generation0. 원래 답은 보존하고 threshold별 결과를 별도로 저장했습니다.
- 환경: torch=2.14.1+cu130, transformers=5.22.2, peft=0.22.0, accelerate=1.15.0, pillow=11.3.0, lm-format-enforcer=0.11.3, jsonschema=4.26.0.

### Score 정의

정답을 보지 않고 원래 greedy 출력의 같은인물 값을 조건으로 사용했습니다. 이번16건은 모두 모델이 같은인물=예로 예측했습니다. 두 canonical assistant prefix는 아래와 같습니다. 아직 JSON이 완성되지 않은 의도적인 prefix입니다.

```text
{"같은인물": "예", "차이": "있음"
{"같은인물": "예", "차이": "없음"
```

공통 prefix 이후 `있음"`과 `없음"`은 각각3token입니다. 각 token의 causal position logits에서 full-vocabulary log_softmax를 구하고 합산해 `margin = logP(있음 후보 suffix) − logP(없음 후보 suffix)`로 계산합니다. 자연로그 단위이며 schema 허용 token으로 재정규화하지 않고 length 평균도 쓰지 않습니다. Gold answer·종류·부위·소품·근거는 forward에 넣지 않았습니다. Logit은 현재 token 직전 위치를 사용합니다.

`기존 오류 경고 AND margin >= threshold`일 때 경고를 유지합니다. 나머지 기존 오류 경고는 차이·종류·부위·소품을 없음으로 바꾼 후처리 결과로 기록합니다. 원래 없음은 바꾸지 않으며 score가 높다고 새 오류를 만들지 않습니다. 후처리 근거 문장은 모델의 새 생성이나 사람의 정상 확인이 아닙니다. 이 점수는 calibrated probability나 “정답일 확률”이 아닙니다.

Threshold는 기존 오류 예측15건의 distinct score 경계 사이와 최댓값 이후를 모두 비교했습니다. 동점은 함께 처리하고 미적용 baseline을 포함합니다. 선택 규칙은 정상 FP 감소 + 좌우 종류9/10·생성소멸 종류1/2·구조1/2 유지입니다. 만족 후보 중 정상 FP 최소→다른인물 FP 최소→전체 구조 최대→낮은 threshold 순으로 정하도록 결과 확인 전에 등록했습니다. Binary recall도 별도로 보고하되 선택 제약에 새로 추가하지 않았습니다.

## 검증 결과

- Local·Colab 각각 unit test10개 통과: causal shift, suffix-only 채점, score 합, 동점·경계, 원래 정상/다른인물/invalid 보존, recall 손실 후보 제외.
- 원래 답16/16 및 score 완전 재현. Scoring 시 prompt token·pixel tensor·image grid가 직전 original-input audit16건과 일치. 양 후보의 공통 prompt/image tensor 동등성도 GPU 실행 중 확인.
- 원시 token log probability32세트의 합과 margin을 별도로 재계산하고 모든 threshold의 보류 집합·score·정상 FP·좌우/생성소멸 recall을 독립 재채점했습니다. 모든 후처리 JSON은 schema를 통과했고 새 오류 예측은0입니다.
- Source10개·contract·고정 dataset·adapter 파일 hash를 확인했습니다. Adapter 전체 tensor digest와 base parameter 표본 hash가 전후 일치했습니다. Base 표본 검사는 전체 base weight byte 비교는 아닙니다.
- 기존 tracked 변경6개와 branch/HEAD/index를 보존했습니다. Commit/push는 하지 않았습니다. Prior SFT·모델 결과는 덮어쓰지 않았습니다.

## 남은 문제·확인 필요

- 정상3·생성소멸2의 작은 validation을 개발에 반복 사용했습니다. Precision/recall의 변화가 모집단에서도 유지되는지 확인 필요입니다. 최종 test와 전체 회차 pipeline 성능으로 해석하지 않습니다.
- 사람이 선택한 pair·기존 target box가 주어진 평가입니다. 일부 오류 box는 assistant 지정이며 사람의 box 검수 완료로 주장하지 않습니다.
- 일부 score 간격은 매우 작아 부동소수점 경계에 민감합니다. 선택한 후보의 두 경계 간격은 약0.625이지만 반복 실행·환경 변경에 대한 threshold 안정성은 별도 확인 필요입니다.
- 차이 field score는 오류 종류나 근거의 정확성을 직접 채점하지 않습니다. Greedy identity 오류와 잘못된 좌우/생성소멸 유형은 이 gate만으로 고칠 수 없습니다.
- 모델이 같은인물=예라고 잘못 예측한 다른 인물1건도 이번 score 조건에 포함됐습니다. Identity도 함께 고정한 조건부 score임을 유의합니다.

## 다음 단계 제안

추가 학습 데이터는 팀원이 제작 중입니다. 이번 결과를 함께 전달하고, 데이터가 도착하면 기존 split과 원본 파생 관계를 확인한 뒤 다음 실험 조건을 정합니다. 앞서 준비한48후보는 참고자료로 보존하며 사용자에게 재검수를 요구하지 않습니다. 이 실험 결과에 맞춰 기존 validation label이나 test 구성을 바꾸지 않습니다.

## 전체 threshold 비교

| ID | Threshold¹ | 정상 FP/3 | 다른인물 FP/1 | 좌우/10 | 생성소멸 종류/2 | 생성소멸 구조/2 | Binary recall | 구조/16 | 사전 기준 충족 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 미적용 | 3 | 1 | 9 | 1 | 1 | 11/12 | 9 | 아니오 |
| threshold_01 | 1.687499 | 2 | 1 | 9 | 1 | 1 | 11/12 | 10 | 예 |
| threshold_02 | 2.312499 | 2 | 1 | 9 | 0 | 0 | 10/12 | 9 | 아니오 |
| threshold_03 | 4.437499 | 1 | 1 | 9 | 0 | 0 | 10/12 | 10 | 아니오 |
| threshold_04 | 6.312499 | 1 | 1 | 8 | 0 | 0 | 9/12 | 9 | 아니오 |
| threshold_05 | 6.562499 | 0 | 1 | 8 | 0 | 0 | 9/12 | 10 | 아니오 |
| threshold_06 | 6.749999 | 0 | 1 | 7 | 0 | 0 | 8/12 | 9 | 아니오 |
| threshold_07 | 6.812498 | 0 | 1 | 6 | 0 | 0 | 7/12 | 8 | 아니오 |
| threshold_08 | 6.874998 | 0 | 1 | 5 | 0 | 0 | 6/12 | 7 | 아니오 |
| threshold_09 | 7.062498 | 0 | 0 | 5 | 0 | 0 | 6/12 | 7 | 아니오 |
| threshold_10 | 7.374999 | 0 | 0 | 4 | 0 | 0 | 5/12 | 7 | 아니오 |
| threshold_11 | 7.562499 | 0 | 0 | 3 | 0 | 0 | 4/12 | 6 | 아니오 |
| threshold_12 | 7.999999 | 0 | 0 | 2 | 0 | 0 | 3/12 | 5 | 아니오 |
| threshold_13 | 8.937498 | 0 | 0 | 1 | 0 | 0 | 2/12 | 4 | 아니오 |
| threshold_14 | 10.124998 | 0 | 0 | 0 | 0 | 0 | 1/12 | 3 | 아니오 |
| threshold_15 | 10.749998 | 0 | 0 | 0 | 0 | 0 | 0/12 | 3 | 아니오 |

## Pair별 score 순서

Margin이 작은 순서입니다. Gold 열은 score 추출 후 평가·해석에만 사용했습니다. 원래 없음인 r45는 margin에 상관없이 그대로 둡니다.

| ID | 정답 identity / 종류 | 기존 종류 | Margin | LogP 있음 | LogP 없음 |
|---|---|---|---:|---:|---:|
| r45 | 예 / 좌우 | 없음 | -1.000000 | -25.725369 | -24.725368 |
| fp_c23 | 예 / 없음 | 생성소멸 | 1.374999 | -23.599181 | -24.974180 |
| 49 | 예 / 생성소멸 | 생성소멸 | 1.999999 | -23.262005 | -25.262004 |
| fp_c03 | 예 / 없음 | 좌우 | 2.624999 | -23.451504 | -26.076503 |
| 63 | 예 / 좌우 | 좌우 | 6.249999 | -23.502518 | -29.752517 |
| fp_c24 | 예 / 없음 | 좌우 | 6.374999 | -22.876991 | -29.251990 |
| r46 | 예 / 좌우 | 좌우 | 6.749999 | -23.501529 | -30.251527 |
| 58 | 예 / 좌우 | 좌우 | 6.749999 | -23.125654 | -29.875654 |
| r5 | 예 / 좌우 | 좌우 | 6.874998 | -23.001535 | -29.876533 |
| fp_c20 | 아니오 / 없음 | 좌우 | 6.874998 | -23.126356 | -30.001354 |
| r37 | 예 / 좌우 | 좌우 | 7.249998 | -23.251068 | -30.501067 |
| r6 | 예 / 좌우 | 좌우 | 7.499999 | -22.002234 | -29.502233 |
| r47 | 예 / 좌우 | 좌우 | 7.624999 | -23.375519 | -31.000518 |
| r64 | 예 / 좌우 | 좌우 | 8.374999 | -24.000102 | -32.375100 |
| r59 | 예 / 좌우 | 좌우 | 9.499997 | -23.625025 | -33.125022 |
| r111 | 예 / 생성소멸 | 좌우 | 10.749998 | -23.875018 | -34.625016 |

## 산출물

`thresholds.json`은 모든 threshold 구간·보류 ID·후처리 답·score·선택 결과, `likelihoods.jsonl`은 token ID·log probability·경계 위치, `pair_scores.csv`는 순위표입니다. `original_validation/`에는 원래 답과 score, `input_audit.jsonl`에는 입력 동일성 증거, `inputs/`에는 원래 validation32장과 metadata, `prior_evidence/`에는 재현 대조 자료가 있습니다. 실행 source·processor·사전등록 계획/ADR·contract·검증 결과·로그를 함께 보존했습니다. Adapter 자체는 중복 저장하지 않고 기존 경로와 hash를 contract에 기록합니다.
