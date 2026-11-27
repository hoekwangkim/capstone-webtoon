# Validation 정상 오탐 분석 — 2026-11-27

이 문서는 이날의 실험 결과와 입력을 분석한 기록입니다. 구현 동작이 문서와 다르면 코드를 믿고 실행 artifact를 확인합니다. 기존 human label과 train/validation split은 유지했습니다. 새 학습·inference·기존 정상 30쌍 재검수는 수행하지 않았습니다.

## 결론

**학습한 정상은 맞히지만, 새로운 장면의 정상적인 변화에는 같은 규칙을 적용하지 못하고 있습니다.** Train70의 20epoch 결과는 구조 70/70·정상 FP 0/24인데 validation은 구조 9/16·정상 FP 3/3입니다. 세 정상은 base부터 기존 LoRA, field5, class-balanced, 새 3/10/20epoch까지 모두 오탐했습니다. 따라서 정상 오탐을 이번 장기 학습에서 처음 생긴 문제로 설명할 수 없습니다. (원시 출력 재채점·소스 확인)

입력과 답변을 대조하면 **동작·시점 변화와 실제 continuity error를 구별하는 실패**, **작은 소품보다 손의 좌우를 답하는 실패**, **target 인물과 물체 위치를 정확히 연결하지 못하는 사례**가 드러납니다. 다음 작업은 이런 차이를 구분하는 정상/오류 대조 사례를 train에서 늘리는 것이 타당합니다. 다만 데이터 부족, 시각적 grounding, context 부족 중 어느 것이 몇 % 기여했는지는 현재 결과만으로 확정할 수 없습니다. (이미지 관찰·추론)

## 수치로 확인한 범위

| 평가 | 구조 정답 | 같은 인물 정상 FP | 다른 인물 FP | 생성소멸 종류 recall | 생성소멸 구조 정답 |
|---|---:|---:|---:|---:|---:|
| 기존 field5, train70 | 29/70 | 24/24 | 2/2 | 0/9 | 0/9 |
| 새 20epoch, train70 | 70/70 | 0/24 | 0/2 | 9/9 | 9/9 |
| 기존 field5, validation16 | 9/16 | 3/3 | 1/1 | 0/2 | 0/2 |
| 새 20epoch, validation16 | 9/16 | 3/3 | 1/1 | 1/2 | 1/2 |

구조 정답은 `같은인물·차이·종류·부위·소품`의 허용 target 일치이며 자유 근거의 정확성은 포함하지 않습니다. 기존 field5 train 수치는 완료된 longtrain reference 측정 기록입니다. 이번 감사는 base/4개 비교 LoRA·새 중간 checkpoint의 validation과 최종 train, 총 182개 원시 답을 재채점하고 저장 metrics와 대조했습니다. 새 generation은 0개입니다.

정상 validation 3건은 **2개 group**, 생성소멸은 **2건·2개 group**뿐입니다. 3/3은 이 작은 개발 표본의 관측치이며 전체 웹툰의 FP rate가 100%라는 뜻이 아닙니다. 이 validation은 반복해서 분석한 개발 자료이므로 논문의 독립 final test 성능으로 쓰지 않습니다.

## 정상 오탐 3건의 실제 내용

| ID / 작품 | 기존 정답을 유지한 입력 관찰 | 최종 모델 답 | 실패 해석 / 추가할 데이터 |
|---|---|---|---|
| `fp_c03` / 복학왕 ep088 | 노란 조끼 인물이 달리는 모습과 넘어지거나 미끄러지는 모습입니다. 팔의 앞뒤 위치와 자세가 달라집니다. | 좌우·손/팔. “넘는 사람의 왼손: 앞 → 뒤” | **동작에 따른 위치 변화를 좌우 오류로 취급**했습니다. 달리기·팔 흔들기·넘어짐·회전의 정상 pair를 추가합니다. |
| `fp_c23` / 사신소년 2부 ep064 | 식탁에 앉은 인물과 이후 무기를 쓰는 전투 장면입니다. 검사 이미지에 검은 실제로 보입니다. | 생성소멸·소품·검. “흰색 양복 초인: 없음 → 있음” | **눈에 보이는 물체 상태 변화가 곧 작화 오류라는 판단**입니다. 없는 검을 환각했다고 설명하면 부정확합니다. 정상 장착·발도·집어 들기와 실제 누락을 구분하는 대조가 필요합니다. 두 컷 밖의 구체적 서사 연결은 확인 필요입니다. |
| `fp_c24` / 사신소년 2부 ep064 | 앉은 인물의 몸/손 장면에서 옷 안쪽에 손을 넣는 close-up으로 바뀝니다. | 좌우·손/팔. “그림의 앞쪽 손: 왼손 → 오른손” | **화면 앞쪽 손과 신체 기준 손의 좌우를 혼동하는 답변**입니다. 전신→손 close-up, 다른 시점·다른 동작에서 근거 없이 좌우를 단정하지 않는 정상 pair가 필요합니다. |

`fp_c23`과 `fp_c24`는 같은 group입니다. 둘을 독립 작품·회차의 성공/실패 두 개로 해석하지 않습니다. 위 내용은 assistant의 실패 양상 관찰이며 기존 human 검수를 대체하거나 정답을 변경한 결과가 아닙니다.

정상 3건의 예측 종류 이력은 다음과 같습니다. 종류가 바뀌어도 오류라고 주장한다는 공통점은 남습니다.

| ID | Base | 원본 LoRA | Field5 | Class-balanced | 새 20epoch |
|---|---|---|---|---|---|
| fp_c03 | 좌우 | 좌우 | 좌우 | 좌우 | 좌우 |
| fp_c23 | 좌우 | 좌우 | 좌우 | 좌우 | 생성소멸 |
| fp_c24 | 생성소멸 | 좌우 | 좌우 | 생성소멸 | 좌우 |

## 생성소멸과 identity에서 확인한 추가 문제

**`err_d8ea8aaf9bc0df72_r111` — 나이프 미검출**

정답은 소품 나이프의 `있음 → 없음`입니다. Reference는 손과 식기 close-up이고 query는 넓은 식탁 장면입니다. Query에서 target의 손과 물체가 전체 이미지에 비해 작습니다. 모델은 `좌우·손/팔·소품 없음`, 근거는 “칼을 잡은 손: 왼손 → 오른손”이라고 답했습니다. 물체의 존재 대신 손의 좌우로 설명한 것입니다. Train 생성소멸에는 나이프 target이 없습니다. **작은 손 소품, scale 차이, 배경이 복잡한 장면의 생성소멸과 정상 대조**가 우선입니다. 해상도 때문에 실패했다는 인과 주장은 crop/resolution ablation 전까지 확인 필요입니다.

**`err_d78271741521fb5e_r48_49` — 구조는 정답, 근거 위치는 불일치**

허용 target은 검 또는 검집의 생성소멸이며 최종 답은 검으로 구조 정답입니다. 그러나 근거는 “바닥에 있는 검: 있음 → 없음”입니다. Reference에서 명확하게 보이는 검은 인물의 손에 들려 있습니다. 따라서 이 1/2을 완전한 시각적 설명 성공으로 확대하지 않습니다. Train에는 검/검집 생성소멸이 3건·2개 group 있습니다. 이 coverage가 나이프와의 차이에 영향을 줬을 가능성은 있지만 인과 관계는 확인 필요입니다.

**`fp_c20` — 다른 인물 사례이며 정상 FP 3건과 별도**

Base는 다른 인물로 맞혔지만 LoRA들은 같은 인물의 좌우 오류로 답했습니다. Query의 red box는 작은 배경 인물의 하체 부근만 포함하고 얼굴·상체는 box 밖이며 전경에 큰 다른 인물이 있습니다. Identity와 target 선택에 불리한 입력이라는 점은 보이지만, 이것이 오답의 유일한 원인이라고 단정하지 않습니다. 새 identity negative에는 유사한 옷/무기를 가진 다른 인물을 포함하되, box에 인물 식별과 판정에 필요한 정보가 실제로 들어가는지 확인합니다. 기존 validation box는 변경하지 않았습니다.

## 현재 train이 가르치는 내용과 빈틈

| 항목 | 확인한 내용 | 의미와 한계 |
|---|---|---|
| 같은 인물 정상 | 24건·17개 group | 기존 human-reviewed FP에서 가져온 hard negative가 이미 있습니다. “정상 데이터가 없다”는 설명은 틀립니다. |
| 정상 정답의 근거 | 24건 모두 “좌우·생성소멸 범위에서 확인된 오류가 없습니다.” | 어떤 동작·가림·시점 때문에 정상인지 example별 supervision이 없습니다. 영향을 주는지는 별도 target-text ablation으로 확인해야 합니다. |
| 생성소멸 | 9건·8개 group | Canonical target 기준 생성 3, 소멸 6입니다. 종류별·물체별 다양성이 작습니다. |
| 검/검집 | 3건·2개 group | 등장 빈도가 독립 장면 수보다 큽니다. 검만 늘리면 새 물체로의 전이를 확인하기 어렵습니다. |
| 나이프 | 생성소멸 target 0건 | 식기·펜·열쇠 등 작은 손 소품으로 확장이 필요합니다. 점·앞니·초커가 있으므로 “작은 물체 예제가 전혀 없다”는 주장은 하지 않습니다. |
| 공작님의 아이만 필요합니다 | Train 2건: 좌우 1 + 생성소멸 1, 정상 0 | 작품 특유의 그림체·상황과 오류 label을 분리해 학습하기 어려울 수 있습니다. Romance 정상도 확보할 이유입니다. |

작품별 train 종류 수는 사신소년 2부 `26/4/11`, 복학왕 `6/4/12`, 사신소년 1부 `2/0/3`, 공작님의 아이만 필요합니다 `1/1/0`입니다(좌우/생성소멸/없음, 없음에는 다른 인물 포함).

Train 정상의 일부(`fp_c01`, `fp_c17`, `fp_c21`)를 직접 보면 표정·팔 동작, 얼굴 close-up, 작은 target과 큰 다른 인물이 함께 있는 장면도 이미 있습니다. **해당 범주가 전혀 없는 것이 아니라, 현재 예시를 외운 성능이 새로운 group으로 전달되지 않는 상황**입니다. 이 세 쌍의 관찰로 전체 정상 24건의 세부 유형 분포를 추정하지 않습니다.

## 원인 후보와 지금 말할 수 없는 것

1. **확인:** 학습 표본을 맞히는 능력은 있습니다. Train70 구조 70/70이므로 “파이프라인이 어떤 정답도 학습하지 못한다”는 설명과 맞지 않습니다. 반면 높은 일반화 성능은 확인되지 않았습니다.
2. **확인:** `judge_v4.txt`에는 이미 pose/viewpoint/occlusion/scale 변화, 정상적인 물건 집기·놓기, 다른 동작에서 다른 손 사용을 오류에서 제외하는 규칙이 있습니다. Prompt 규칙 누락을 현재 원인으로 지목할 수 없습니다. 출력 형식도 유효하여 JSON 잘림 문제와 별개입니다.
3. **유력한 개선 가설:** 새로운 장면에서도 적용되는 정상/오류 경계를 학습하도록 matched hard negative와 생성소멸의 물체·작품·시점 다양성을 늘립니다. 다만 class 수만 맞춘 앞선 loss 실험의 실패가 모든 sampling/data balance 방법의 무효를 뜻하지는 않습니다.
4. **확인 필요:** 작은 target/가림/identity 단서와 box 범위가 실제 성능을 얼마나 제한하는지, generic 정상 근거가 얼마나 영향을 주는지, learning rate·regularization·vision 동결의 기여는 분리 실험 전까지 확정할 수 없습니다.

## 다음 제작과 실험의 우선순위

구체적인 납품 기준은 별도 [데이터 제작안](/Users/a/Documents/Codex/2026-11-26/lo/outputs/hard_negative_presence_data_brief_2026-11-27.md)에 정리했습니다. 첫 제작 물량 제안은 **같은 인물 정상 hard negative 24 pair + 생성소멸 24 pair**, 별도 **identity negative 6 pair**입니다. 54는 제작을 시작하기 위한 작업량 제안이며 필요한 통계적 표본 수나 성능 보장 수치가 아닙니다. 현재 확보 완료 수에도 더하지 않습니다.

먼저 기존 schema·prompt·field5·class weight1을 유지한 data 추가 효과를 비교하는 것이 좋습니다. Example별 정상 설명은 지금 metadata에 수집하고, SFT 근거 텍스트를 바꾸는 실험은 별도로 둡니다. Crop/box/input context 확대도 같은 실행에서 섞지 않습니다. 새 데이터 54건이 모두 통과하면 train은 124건이 되지만 아직 manifest를 생성하거나 데이터를 추가하지 않았습니다.

추후 비교에서는 기존 run의 360 optimizer update를 예산 기준으로 고정하는 안을 먼저 검토합니다. Dataset이 커지면 같은 epoch도 update 수가 늘기 때문입니다. Seed·초기 adapter·schedule·loss·decode 조건을 맞추고 실제 example 노출 수를 함께 기록합니다. 이것은 전체 data 보강안의 효과이며 hard negative와 생성소멸 각각의 인과 효과를 분리한 실험은 아닙니다.

판정은 정상 FP뿐 아니라 좌우 recall, 생성소멸 종류/구조 recall, 다른 인물 FP를 함께 봅니다. 정상만 많이 답해서 오류 recall이 떨어지는 모델은 개선으로 채택하지 않습니다. 기존 validation은 그대로 유지하고, 더 넓은 일반화 검증이 필요하면 새로운 source group의 development holdout을 학습 전에 별도로 고정합니다. Final test와 학습 금지 작품은 계속 보존합니다.

## 근거 파일과 검증

- Dataset: `outputs/sft_v1/examples.metadata.jsonl`, `train.jsonl`, `validation.jsonl`, `judge_v4.txt` 및 `images/`입니다.
- 이번 분석 근거: [evidence.json](/Users/a/Documents/Codex/2026-11-26/lo/outputs/validation_fp_analysis/evidence.json), [case_predictions.csv](/Users/a/Documents/Codex/2026-11-26/lo/outputs/validation_fp_analysis/case_predictions.csv)입니다. 각 input path/hash와 7개 모델 상태의 6개 사례 답을 보존했습니다.
- 이전 실험: [Train70 비교 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/lora_longtrain_comparison_2026-11-27.md)와 `outputs/lora_longtrain_v1/`의 reference/epoch별 원시 출력입니다.
- Audit script: `work/negative_analysis/audit.py`입니다. Frozen bundle의 모든 checksums·70/16 split·누수·inference 정답 배제 검사, 182개 기존 답 재채점, 저장 metrics 대조, 기존 tracked 6개 파일 hash 및 branch/HEAD/index 검증을 통과했습니다.
- 시각적 관찰 범위는 validation 6 pair와 train 3 pair입니다. 이미지 원본을 보고서에 재게시하지 않았습니다. 새 학습·새 예측·기존 정답/box/manifest 수정·commit/push는 없습니다.
