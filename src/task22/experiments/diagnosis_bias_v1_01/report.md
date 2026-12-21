# LoRA 좌우 예측 편향 원인 분석 — 2026-11-27

이 문서는 저장된 실험과 추가 진단의 기록입니다. 구현 동작이 다르면 코드를 믿고 원시 결과를 확인합니다.

## 결론

**이미지의 실제 차이를 구분하는 판단보다, 자주 등장한 `같은 인물 → 차이 있음 → 좌우·손팔` 답변 패턴으로 쏠리는 현상이 학습 중 생겼습니다.** 동일 이미지를 두 번 넣어도 LoRA가 4/6건을 좌우 오류라고 답했고, 학습에 쓴 표본에서도 정상·생성소멸을 구분하지 못했습니다. (실행 확인)

가장 유력한 설명은 **정답 분포의 편향과, 판단 field보다 정답 설명 문구의 재현을 크게 보상하는 현재 loss가 함께 작용했다는 것**입니다. 전체 loss 감소의 82.63%가 `근거` 문구에서 나왔고, `종류` field NLL은 오히려 증가했습니다. 다만 loss 비중·sampling·learning rate를 각각 바꾼 재학습 ablation은 아직 하지 않았으므로 원인별 인과 기여도는 확정하지 않습니다. (근거 기반 추론)

## 수행한 진단과 범위

- 원래 실험: `sft_v1_a100_lora_r8_01`, A100 80GB, train70/validation16, LoRA r8, 3epoch.
- 이번 진단: `diagnosis_bias_v1_01`, 2026-11-27 01:52:16–01:59:26 KST. 기존과 같은 model/prompt/images/greedy JSON decoder 사용.
- 추가 generation56건: epoch1/2 validation 각16, epoch3 train probe12, 동일 reference control6의 base/epoch3 각6.
- Train probe는 좌우4·생성소멸4·같은 인물 정상2·다른 인물2입니다. 정답·작품·group·ID로 선택했으며 model 출력에 따라 고르지 않았습니다. Train70 전체의 성능을 추정하는 무작위 표본은 아닙니다.
- Control은 validation에서 원래 label별2건씩 골라 reference 이미지를 두 번 전달했습니다. 두 이미지 경로/pixel hash가 동일합니다. 원래 validation label을 바꾼 것이 아니라 별도 진단 입력을 만든 것입니다.
- Validation16의 field별 NLL을 base/epoch1/2/3에서 분해했습니다. 최초 진단은 autocast를 사용하지 않아 학습 때 평가한 값과 소폭 달랐고, `field_loss_matched_precision/`에서 같은 bf16 autocast로 대조했습니다. 보고서 수치는 이 대조 결과를 사용합니다. 02:00:15 KST 완료.
- 추가 optimizer update0회. 기존 정상30의 사람 검수를 재수행하지 않았고 기존 dataset·split·adapter·선택 checkpoint를 수정하지 않았습니다.

## 1. 단순한 좌우 데이터 비율만으로는 설명되지 않습니다

| Train 정답 | 수 |
|---|---:|
| 좌우 | 35/70 |
| 생성소멸 | 9/70 |
| 오류 없음 | 26/70 |
| 같은 인물 | 68/70 |
| 다른 인물 | 2/70 |
| 동일 구조: 같은 인물·차이 있음·좌우·손팔·소품 없음 | 29/70 |

좌우는 50%이고 오류 없음도 37.14%입니다. 따라서 “거의 전부 좌우로 학습했다”거나 “정상 데이터가 학습에서 빠졌다”는 설명은 맞지 않습니다. 70건 모두 각 epoch에 포함됐고 label/loss mask도 연결돼 있습니다. Learning rate와 accumulation을 반영한 example loss 계수 비중도 좌우49.21%·없음36.95%·생성소멸13.84%였습니다. 이는 실제 gradient 기여도가 아니라 학습 순서·가중치에서 특정 label이 제외됐는지 보는 보조 확인입니다.

반면 JSON의 순서별 다수 답변은 `같은 인물` 68/70 → 그중 `오류 있음` 44/68 → 오류 중 `좌우` 35/44입니다. 이 분포는 같은 인물·좌우 답변을 기본값처럼 배우는 방향과 일치합니다. 이 수치를 model 내부 확률이라고 주장하지 않습니다.

Train70은 원본56pair/32group이며 사신소년2부가41건입니다. Validation16은 원본11pair/7group, 사신소년2부12건·좌우10건입니다. 독립 장면 수와 작품 분포의 다양성이 제한돼 있습니다.

## 2. Loss 감소의 대부분은 설명 문구에서 왔습니다

| 항목 | Base NLL | Epoch3 NLL |
|---|---:|---:|
| 전체 token 평균 | 1.028036 | 0.185210 |
| 같은인물 값 | 2.596741 | 0.346872 |
| 차이 값 | 0.410325 | 0.256054 |
| 종류 값 | **0.111243** | **0.149309** |
| 부위 값 | 0.461388 | 0.233584 |
| 소품 값 | 2.553658 | 0.298818 |
| 근거 문구 | **3.529769** | **0.616425** |
| JSON 형식·EOS | 0.045243 | 0.001244 |

- 학습 전 validation loss 합의 82.08%가 `근거`에 해당했습니다.
- Base→epoch3 전체 loss 감소분의 **82.63%가 근거 문구 감소**였습니다. 종류 field는 개선되지 않았습니다.
- Validation의 supervised1050token 중 같은인물·차이·종류 값은86token(8.19%)입니다. 근거251token, JSON 형식·EOS640token이며 나머지는 부위·소품입니다. Tokenizer offset에서 값과 겹치는 token을 해당 field로 분류했습니다.
- 코드가 `full target`을 입력한 teacher forcing으로 전체 assistant token의 평균 loss를 최적화합니다. 예를 들어 종류 값을 학습할 때 앞의 `같은인물`·`차이`는 정답이 주어집니다. 실제 generation은 자신이 앞에서 낸 답을 이어 쓰므로, 앞 단계에서 잘못 `차이 있음`으로 들어가면 뒤가 좌우로 이어질 수 있습니다. (학습 코드 확인)

따라서 “loss가 크게 줄었으니 오류를 잘 구별하게 됐다”는 해석은 성립하지 않습니다. **현재 loss와 checkpoint 기준이 시각적 오류 판정의 성공을 충분히 반영하지 못한다는 점은 확인됐습니다.** Loss 비중을 바꾸면 편향이 실제 줄어드는지는 후속 단일 변수 실험이 필요합니다.

## 3. 마지막 epoch만의 문제가 아닙니다

| Model | 좌우 예측 | 생성소멸 예측 | 없음 예측 | 종류 micro F1 | 오류 없음4건의 FP |
|---|---:|---:|---:|---:|---:|
| Base | 10/16 | 1/16 | 5/16 | 52.17% | 3/4 |
| Epoch1 | 12/16 | 0/16 | 4/16 | 50.00% | 4/4 |
| Epoch2 | **16/16** | 0/16 | 0/16 | **71.43%** | 4/4 |
| Epoch3 | 15/16 | 0/16 | 1/16 | 66.67% | 4/4 |

Epoch1부터 생성소멸 예측은 사라졌고 정상 오탐이 늘었습니다. Epoch2는 완전히 좌우로 쏠렸습니다. Epoch3에서 한 건을 없음으로 바꿨으나 여전히 편향이 강합니다.

Epoch2의 F1이 가장 높은 이유는 validation에 좌우10/16건이 있어 전부 좌우로 답해도71.43%를 얻기 때문입니다. **F1 단독 checkpoint 선택으로 바꿔도 이 문제를 해결하지 못합니다.** 기존 선택 epoch3은 유지했습니다. 새 epoch 결과를 별도의 test 성능으로 제시하지 않습니다.

Base→epoch3에서 늘어난 종류 TP3건(r5/r37/r57_58)은 모두 base가 `같은인물=아니오`로 오류 검사를 건너뛰었던 사례입니다. LoRA는 validation16건 모두 같은 인물로 답해 이3건을 맞혔지만 실제 다른 인물1건도 오탐했습니다. 상승분에 identity gate를 느슨하게 만든 효과가 섞였습니다.

## 4. Train 표본과 동일 이미지에서도 실패합니다

Train probe12건의 실제 결과:

| 정답 묶음 | 개수 | 올바르게 구분한 수 |
|---|---:|---:|
| 좌우 | 4 | 3 |
| 생성소멸 | 4 | 0 |
| 같은 인물 정상 | 2 | 0 |
| 다른 인물 | 2 | 0 |

11/12건을 좌우로 답했습니다. 이는 적어도 이 표본에서는 **train의 판단 기능부터 충분히 학습하지 못했다는 증거**입니다. Train70 전체를 측정한 결과는 아니며, 단순한 “train은 잘 외우고 validation만 틀린 과적합”으로 설명할 수 없습니다. 설명 문구의 암기와 판단 기능의 미학습은 함께 나타날 수 있습니다.

동일 reference 이미지 두 장을 넣은 control6건:

| Model | 오류 없음 | 좌우 오탐 |
|---|---:|---:|
| Base | 6/6 | 0/6 |
| Epoch3 | 2/6 | **4/6** |

완전히 같은 이미지에서도 새로 좌우 오류를 주장하므로 **학습 후 답변 편향이 실제 이미지 차이보다 우선하는 사례가 생겼음**을 보여줍니다. 다만 2건에는 정상으로 답했으므로 “vision 입력이 완전히 끊겼다”거나 “모든 이미지를 무시한다”고 단정하지 않습니다. 이미지 token이 실제 입력됐다는 검사와도 구별합니다.

## 5. 확인된 것과 남은 가설

| 판단 | 근거·상태 |
|---|---|
| JSON parser가 좌우로 강제했다 | 지지되지 않습니다. Schema는 세 종류를 허용하고 같은 decoder의 base는 생성소멸·없음도 냈습니다. LoRA도 없음은 낼 수 있습니다. |
| 정상 label이 loader에서 빠졌다 | 검사에서 발견되지 않았습니다. 26건의 label·mask·학습 순서가 포함됐습니다. |
| 동일 입력에 서로 다른 target이 중복됐다 | 현재 rendered image pair에서 그런 중복을 찾지 못했습니다. 의미가 비슷한 장면·정답의 불확실성까지 배제한 것은 아닙니다. |
| 이미지 처리 자체가 완전히 고장났다 | 현재 증거로 확정할 수 없습니다. 입력 이미지·image token·hash는 검증됐으며 일부 control은 정상입니다. |
| LoRA가 과도한 좌우 답변 편향을 만들었다 | 동일 이미지 base/LoRA 대조와 checkpoint별 출력으로 확인했습니다. |
| 전체 token loss가 판정보다 근거 재현을 크게 반영했다 | Loss 분해로 확인했습니다. |
| Loss 비중과 정답 분포가 편향의 주된 원인이다 | 가장 유력한 설명입니다. 각각을 바꾼 재학습 ablation으로 인과 기여도 확인이 필요합니다. |
| Learning rate1e-4가 너무 크다 / 더 많은 epoch면 해결된다 | 아직 비교 실험이 없어 확인 필요입니다. |

## 다음 실험의 우선순위

1. **판단 field 중심 loss를 단일 변수로 비교합니다.** 같은 train/split/model/rank/learning rate를 유지하고 근거 문구의 loss 비중을 낮추거나 판단 field를 강화합니다. 임의 가중치를 이미 최적값처럼 확정하지 않습니다.
2. **평가 기준은 normal FP·생성소멸 recall·종류별 지표·동일 이미지 control을 함께 봅니다.** 전체 NLL이나 micro F1 하나로 학습 성공을 판단하지 않습니다.
3. 그 다음 별도 실험에서 train의 class sampling 균형을 비교합니다. loss와 sampling을 동시에 바꾸면 어느 변화가 원인이었는지 알기 어렵습니다.

현재 validation과 control은 개발 진단에 사용됐습니다. 최종 성능 주장은 독립 test에 남깁니다. 추가 데이터가 오면 같은 원본/group 누수 방지 규칙으로 별도 버전을 만들며, 이번 validation을 train으로 옮기지 않습니다. 이 보고서에서는 후속 재학습을 실행하지 않았습니다.

## 검증·재현 파일

- 새 generation56건 모두 JSON/EOS 정상, ID/이미지 hash 대조 및 local 독립 재채점 일치.
- Field token alignment16건 통과. Matched precision의 field loss 합은 원래4개 validation NLL과 최대1.35e-8 차이로 일치했습니다.
- 기존3개 adapter tensor 파일·원래 run.json·training_steps hash가 보존됐습니다. 기존 tracked 변경6개도 보존됐습니다.
- 진단 script: `/Users/a/capstone-webtoon/docs/work/working/task22/diagnose_lora_bias.py`, `diagnose_lora_field_loss.py`.
- 원시 결과: `outputs/lora_bias_diagnosis/gpu_run/`, 정적 감사: `static_audit.json`, 검증: `verification.json`.
- Drive: `capstone_colab/task22_lora_sft_v1/runs/diagnosis_bias_v1_01`.
- Aside의 Colab cell10·11에서 실행했고 두 process 완료를 확인했습니다. 추가 학습·commit·push는 하지 않았습니다.
