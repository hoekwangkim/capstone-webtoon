# task_22 계획서: 범위를 맞춘 baseline과 첫 LoRA 학습

- Issue: #22, 할 일 묶음 #18
- 담당자: @kwang-i-coder
- 작성: 2026-11-26
- 상태: 담당자가 이 대화에서 baseline 범위 변경, precision·recall 병행, 작은 학습 실험, 실험별 보고서 작성을 지시했습니다. 팀원 PR approve는 아직 확인되지 않았습니다. 학습 실행 관문은 Issue #22를 따릅니다.
- 기존 `task_미정_첫학습_plan.md`는 11/18 초안 기록입니다. 새 실험에는 이 계획서를 적용합니다.
- 이 문서는 실험 전 결정과 실행 기록 기준입니다. 구현 동작이 다르면 코드를 믿고, 비교 조건 차이를 보고서에 명시합니다.

## 알아낼 질문

### 2026-11-27 좌우 2차 검증 실험 지시

사용자가 기존 모델·입력 고정, 좌우 예측에만 2차 검증, Aside 실행과 recall 유지 비교 보고를 지시했습니다. Frozen epoch20 field5 adapter/A100 환경과 원래 이미지·1차 v4 prompt·기존 차이 field score·좌우4.44/생성소멸1.69를 유지합니다. 새 runtime에서 원래16답·score 재현을 먼저 확인합니다. 저장 score로 재구성한 분리 설정이 기존 결과와 같으면 남은 좌우 예측12건 모두에 같은2차 prompt/schema를 적용합니다. 정답이나 pair ID를 prompt에 넣지 않으며 원래 예측 부위·소품·근거는 검증할 주장으로만 전달합니다. Crop·이미지 순서·box 변경, 추가 학습, 다른 모델, 새로운 threshold 탐색은 없습니다. 2차는 같은인물 예, 비교대상 확인, 양쪽 가시성 예, 서로 반대인 신체 기준 좌우, 유지필요 예, 정상변화설명 불가능이 모두 확인될 때만 원래 좌우 경고를 유지합니다. 아니오/확인불가는 경고 보류로 기록하되 JSON/EOS 실패는 정상으로 세지 않고 비교를 중단합니다. 좌우 이외의 기존 판정은 그대로 두고 identity·종류를 새로 분류하지 않습니다. Primary 목표는 정상 FP1/3 감소와 좌우 종류 recall9/10·생성소멸 종류/구조1/2 유지입니다. Binary recall11/12, 다른인물 FP1/1, 구조11/16, 근거/보류 사유도 함께 보고합니다. 새 generation은 원래16+2차12=28, likelihood forward0, optimizer update0, train/test generation0입니다. 같은 validation 오답을 본 뒤 만든 개발 진단이며 독립 test가 아닙니다. 결과를 본 후 prompt·기준을 재조정하지 않습니다. 결과 저장·검증 후 GPU는 이전 해제 요청 취지에 따라 종료합니다.

### 2026-11-27 예측 종류별 threshold 적용 지시

**종류별 적용 결과:** 정상 FP2/3→1/3, 좌우 recall9/10·생성소멸 recall1/2·binary recall11/12 유지, 구조10/16→11/16입니다. 기존 공통 exact/1.69의 판정은 동일합니다. 새 generation/forward/update/test0, unit5 및 독립64판정 검증 통과. `../working/task_22_stage3_class_threshold_result.md`에 기록했습니다.

사용자가 기존 모델·입력 고정, 좌우4.44·생성소멸1.69 적용 및 기존 설정 대비 정상 FP·좌우/생성소멸 recall 보고를 지시했습니다. 기존 A100 epoch20 출력과 차이 field likelihood를 재사용하는 CPU 후처리이며 generation/forward/update/test0회입니다. 원래 greedy 예측 종류로 threshold를 고르고 정답 종류로 분기하지 않습니다. Margin >= threshold인 기존 오류 경고를 유지하며 원래 없음·identity·종류를 새로 추론하지 않습니다. 이전 정확한 공통 threshold1.6874988228094594, 공통1.69, 분리4.44/1.69, 미적용을 비교합니다. 값은 사용자 지정으로 고정하고 추가 threshold 탐색은 하지 않습니다. 이미 같은 validation의 score를 본 뒤 정한 조건이므로 독립 검증으로 주장하지 않습니다. 실행·독립 재채점·보고서 및 원시 결과 저장이 끝나면 사용자 추가 지시에 따라 Aside에서 해당 Colab runtime을 종료해 GPU 할당을 해제하고 상태를 확인합니다.

### 2026-11-27 고정 모델 threshold 진단 지시

**실행 결과:** 개발 validation에서 정상 FP가 3/3 → 2/3으로 줄고 좌우 recall9/10·생성소멸 recall1/2를 유지하는 threshold 후보를 찾았습니다. 최종 채택은 하지 않았습니다. 원래16답 재현·32 likelihood forward·update0·test0·unit10 및 독립 검증을 완료했습니다. `../working/task_22_stage3_threshold_result.md`에 기록했습니다.

사용자가 기존 모델·원래 입력 고정, Aside 실행, threshold별 정상 FP와 좌우·생성소멸 recall 비교 및 보고를 지시했습니다. Epoch20 field5 adapter/A100/원래 validation16/prompt/greedy-schema decoder를 유지합니다. 원래 답16개를 재생성해 기존 답·score 완전 일치를 확인한 뒤, 각 pair에서 greedy identity와 canonical JSON prefix를 이용해 차이 있음/없음의 상대 log likelihood를 계산합니다. 정답·종류·부위·근거는 score 입력에 넣지 않습니다. 공통 token prefix 이후 값과 닫는 따옴표 token의 full-vocabulary log probability 합 차이를 사용하며 calibrated probability로 해석하지 않습니다. 원래 오류 경고만 margin < threshold일 때 보류하고 원래 없음·identity·종류는 재예측하지 않습니다. Distinct positive margin 경계 사이 midpoint와 마지막 경계 nextafter를 모두 비교하며 tie는 같이 처리합니다. 정상 FP가 감소하고 기존 좌우 종류9/10·생성소멸 종류1/2·구조1/2를 유지하는 후보 중 정상 FP 최소→다른 인물 FP 최소→전체 구조 최대→낮은 threshold 순으로 개발 후보를 선택합니다. 해당 후보가 없으면 미선택으로 기록합니다. Binary error recall과 다른 인물 FP·identity·구조·invalid도 함께 보고합니다. 이 validation으로 고른 값은 개발 후보이며 최종 채택이나 독립 test 성능으로 쓰지 않습니다. 새 generation16, 예상 likelihood forward32, optimizer update0, train/test generation0입니다. 새 데이터 제작은 팀원 담당이며 기존48후보 재검수는 요구하지 않습니다.

### 2026-11-27 입력 crop 진단 지시

**실행 결과:** 입력 crop 진단 완료. 원래 답16/16 재현, 정상 FP3/3→3/3, 생성소멸 종류1/2→1/2·구조1/2→1/2, 전체 구조9/16→8/16. 동결 epoch20 adapter/A100, 새 generation32·update0·test0. `../working/task_22_stage3_input_crop_result.md`에 보고했습니다.

추가 학습 데이터 제작은 팀원들이 맡는다고 사용자가 정정했습니다. 앞서 준비한48후보는 참고자료로 보존하며 사용자에게 그 검수를 요구하지 않습니다. 사용자는 Aside에서 기존 모델 고정, 원래 입력과 target 중심 crop 비교 및 정상 FP·생성소멸 recall 보고를 지시했습니다. `sft_v1_a100_lora_w5_e20_01/adapter_epoch20`·A100 bf16·고정 v4 prompt·schema/greedy decoder를 유지합니다. Validation16 전체에서 원래 입력16의 기존 원시 답 재현→crop16 순으로 실행하며 optimizer update0·test generation0입니다. Crop은 기존 box에 좌우 box폭25%/상하 box높이25% 여백을 더해 원래 view 경계로 제한합니다. Native view에서 crop한 뒤 기존800,000pixel 상한·4px red box를 유지하며 box·label·processor는 바꾸지 않습니다. 여백 탐색이나 정답에 따른 위치 조정은 하지 않습니다. 정상3·다른인물1 FP, 생성소멸2의 종류/구조 recall, 좌우10 recall, 구조16과 JSON 실패를 함께 기록합니다. 기존 validation 원본·SFT는 보존하며 진단의 입력 변화는 문맥 범위·대상 scale/vision token도 함께 바꿀 수 있습니다. `src/task22/input_crop.py`, `prepare_input_crop.py`, `run_input_crop.py`, ADR `docs/adr/2026-11-27-target-crop-diagnostic.md`에 고정합니다.

### 2026-11-27 학습 데이터 후보 48쌍 검수 준비

사용자가 기존 학습용 웹툰에서 hard negative24·생성소멸24 후보를 찾아 검수 가능하게 정리하도록 지시했고, 실제 오류 부족분은 합성용 원본으로 구분해 포함하도록 답했습니다. Hard negative24·실제 오류 의심3·합성 원본21을 19회차/19group에서 준비했습니다. 기존 정상30·validation7회차·예약test를 제외했고 기존 SFT70/16을 보존했습니다. 합성 원본21은11회차 대안으로 회차당1개 규칙에 따라 선별해야 합니다. 실제 오류3은 기존 row116–118의 원고 좌표 복원이며 모두 human 검수 전입니다. 이미지96개 원고 pixel 일치, UI/JSON 검사17개, Aside 저장·확대·다운로드 검증 통과입니다. 보고서 `../working/task_22_stage3_candidate_review.md`, 기록 `../../../src/task22/candidate_review_v1/`에 남깁니다. 추가 inference·합성 편집·SFT 변경·학습·commit/push는 없으며 다음 단계는 사용자 검수 JSON 반영입니다.

### 2026-11-27 Validation 정상 오탐 분석 지시와 완료 기록

사용자가 정상 오탐 원인을 분석하고 추가할 hard negative·생성소멸 데이터를 정리하도록 지시했습니다. 기존 원시 답182개 재채점 및 저장 metrics 대조, frozen bundle 검증, validation6 pair·train 정상3 pair의 입력 관찰을 완료했습니다. 정상3건은 base부터 비교 모델 모두 FP이며2개 group입니다. 동작·시점·물체 사용 변화와 실제 오류의 경계를 새로운 장면에서 적용하지 못하는 양상, 작은 나이프/target scale·identity box 문제를 기록했습니다. 내부 원인의 인과 기여는 미확정이며 기존 정상 label 재검수·변경은 없습니다.

정상 hard negative24 + 생성소멸24, 별도 identity negative6 pair의 시작 제작안을 제안했습니다. 정상/오류 counterpart·관측 가능한 근거·다른 source group·작품 다양성·예약 test 제외가 핵심입니다. 54는 확보 완료나 통계적 충분성을 뜻하지 않습니다. 새 데이터 수령·SFT 수정·추가 학습은 미실행입니다. 보고서 `../working/task_22_stage3_validation_fp_analysis.md`, 제작안 `../working/task_22_stage3_data_brief.md`, ADR `../../adr/2026-11-27-validation-hard-negative-analysis.md`를 확인합니다.

### 2026-11-27 Train70 학습량 확대 지시

사용자가 train70 전체로 학습량을 늘려 Aside에서 train/validation 구조 정답·정상 오탐·생성소멸 recall 비교 및 보고서 작성을 지시했습니다. 이번 범위의 실행 승인으로 기록합니다. 기존 field5-only에서 epochs3→20 및 연결된 cosine horizon54→360을 변경하고 나머지 data/prompt/초기값/LoRA/dropout/weight decay를 유지합니다. 기존3epoch adapter를 train70/validation16에서 평가한 뒤 fresh adapter로 학습하고 새3·10·20epoch를 평가합니다. 최종 비교는 사전 지정한20epoch이며 validation으로 checkpoint를 바꾸지 않습니다. 정상24/3건과 다른 인물2/1건을 구분하고, 생성소멸9/2건의 종류 recall·구조 정답을 함께 기록합니다. Test generation0, 추가 hyperparameter 탐색·commit/push 없음입니다.

**Train70 학습량 확대 결과:** `sft_v1_a100_lora_w5_e20_01` 완료(03:08:42–04:13:56 KST). 20epoch/360update/1400microbatch, train 구조70/70·정상 FP0/24·생성소멸 종류/구조9/9입니다. Validation 구조9/16·정상 FP3/3·다른 인물 FP1/1, 생성소멸 종류/구조1/2, 종류 일치 F1 74.07%입니다. 기존 field5보다 생성소멸1건은 개선됐지만 정상 오탐이 남아 높은 정확도 목표 달성으로 채택하지 않습니다. 원시344개·mask/weight·순서/LR·3개 adapter 독립 검증 통과, test generation0. `../working/task_22_stage3_longtrain_result.md`에 기록했습니다.

### 2026-11-27 Train12 overfitting test 지시

사용자가 train 좌우4·생성소멸4·없음4로 구조 정답12/12 도달 여부를 Aside에서 확인하고 보고하도록 지시했습니다. 기존 정답과 split을 유지하며 없음4는 정상3+다른 인물1입니다. Fresh Qwen3-VL-8B/LoRA r8, field5 유지, subset class weight1, LoRA dropout0/weight decay0, lr1e-4(첫3update 선형 증가 후 고정), 최대180update, 30update마다 train12 정답 없는 generation을 평가하고 구조12/12이면 중단합니다. Structure는 같은인물·차이·종류·부위·소품의 유효 target 일치이며 자유 근거는 제외합니다. 미달 시 최고 구조 점수→낮은 train NLL→빠른 update 순으로 진단 checkpoint를 보고합니다. Validation/test generation과 추가 hyperparameter 탐색은 하지 않습니다. 학습 후 같은 입력을 평가하는 암기 진단이므로 일반화 성능으로 보고하지 않습니다.

**Overfitting 실행 결과:** `sft_v1_a100_overfit12_01`에서 학습 전1/12 → update30의3/12 → update60의12/12를 확인해 종료했습니다. 좌우·생성소멸·없음 각각4/4, 정상 FP0/3, 다른 인물1건도 올바르게 처리했습니다. 모두 학습한12건의 점수이며 validation/test generation0회입니다. 초커1건의 근거 반복과 해석 한계를 `../working/task_22_stage3_overfit12_result.md`에 기록했습니다. 후속 train70 실험은 실행하지 않았습니다.

### 2026-11-27 class-balanced loss 단일 변수 실험 지시

사용자가 판단 field5 유지, class-balanced loss만 추가, Aside 실행과 기존 LoRA 대비 정상 FP·생성소멸 recall 보고를 명시했습니다. Train 종류35/9/26에서 N/(3*n_class)=좌우2/3·생성소멸70/27·없음35/39를 계산해 token 정규화가 끝난 example loss에 곱하고 accumulation example 수로 평균합니다. Batch1에서 weight가 상쇄되도록 다시 나누지 않습니다. Train70/validation16, sampling/순서, seed, base/adapter 초기값, A100 환경, learning rate/rank/3epoch/54update 및 기존 unweighted validation token NLL 최소 선택을 고정합니다. Base16 원시 답 재현·초기 adapter hash를 검증한 후 실행하며, 기존 LoRA/field5-only/이번 모델의 정상3·다른 인물1 FP·생성소멸2 recall·좌우10 recall·control6를 비교합니다. 추가 tuning과 새 fixed-test 실행은 포함하지 않습니다.

**Class-balanced 실행 결과:** `sft_v1_a100_lora_w5_cb_01` 완료. 생성소멸 종류 recall1/2이지만 구조 정답0/2, 정상 FP3/3·다른 인물 FP1/1 유지, 좌우 recall8/10·F1 64.29%입니다. Control FP는3/6입니다. 개선 모델로 채택하지 않았으며 `../working/task_22_stage3_class_balanced_result.md`에 기록합니다.

### 2026-11-27 판단 field loss 가중 실험 지시

사용자가 데이터 고정, 판단 field loss 비중 증가, 기존 LoRA 비교, Aside 실행 및 정상 오탐·생성소멸 recall 보고를 지시했습니다. `같은인물/차이/종류/부위/소품` 값 token weight5, 나머지 assistant token weight1, prompt/image0을 적용하고 각 example에서 weight 합으로 정규화합니다. Train70/validation16, 원본·split·label·prompt·image·decoder·A100 bf16·seed·LoRA rank·learning rate·3epoch·54update·sampling·checkpoint 선택 기준(기존 unweighted validation token NLL 최소)을 유지합니다. 기존 adapter를 이어 학습하지 않고 같은 base와 같은 adapter 초기값에서 시작합니다. Base validation16 출력의 완전 일치 및 초기 adapter hash를 확인합니다. 선택 checkpoint의 validation16과 기존 동일 reference control6를 평가하고 정상3·다른인물1의 FP를 분리하며 생성소멸 recall0/2 대비 변화를 보고합니다. 결과 확인 후 weight를 바꿔 재탐색하지 않습니다.

**실행 결과:** `sft_v1_a100_lora_w5_01` 완료. 정상 FP3/3·다른 인물 FP1/1·생성소멸 recall0/2·control FP4/6은 그대로이며16/16 좌우 예측입니다. F1 상승만으로 개선 모델로 채택하지 않았습니다. 원시 기록·검증·해석은 `../working/task_22_stage3_weighted_result.md`를 읽습니다.

### 2026-11-27 좌우 편향 원인 분석 지시

사용자가 “좌우로만 예측하는 원인부터 분석”을 지시했습니다. 기존 데이터/출력/학습 코드를 감사하고 저장된 epoch1/2 validation generation 각16건, epoch3 train probe12건(좌우4·생성소멸4·정상2·다른인물2), reference 이미지를 두 번 주는 control6건의 base/epoch3 비교를 진단 추론으로 실행합니다. Validation16건의 field별 teacher-forced NLL도 base와 각 epoch에서 분리합니다. Probe는 model 출력과 무관하게 label/작품/group/ID로 선택합니다. 총 새 generation56건, 추가 optimizer update0회입니다. 기존 학습/검증 split·label·prompt·선택 checkpoint를 바꾸지 않으며 정상 데이터 재검수를 요구하지 않습니다. 진단 결과를 새 공식 성능이나 checkpoint 재선정으로 사용하지 않습니다.

### 2026-11-27 validation base 평가·작은 LoRA 실행 지시

사용자가 “보류한 3건은 빼고, validation에서 base 성능 먼저 측정한 다음 작은 LoRA 학습까지”를 지시했습니다. SFT v1 train 70 / validation 16을 그대로 사용하고, 현재 연결된 A100 80GB에서 bf16·동일 prompt·동일 JSON decoder로 학습 전후를 비교합니다. 보류 row 23/24/43은 제외 상태를 유지합니다. 첫 실험은 decoder attention q/k/v/o projection의 LoRA rank 8, alpha 16, dropout 0.05, learning rate 1e-4, batch 1 × accumulation 4, 3 epoch, seed 20261127로 고정합니다. Vision encoder와 base weight는 동결하며 assistant target token만 loss에 포함합니다. Epoch별 validation token NLL이 가장 낮은 checkpoint를 선택해 generation 평가합니다. Local 사전 검증·base 평가·학습 및 최종 비교를 순서대로 진행하고 실패도 기록합니다. 새로운 고정 test 평가나 test 점수를 이용한 tuning은 포함하지 않습니다.

### 2026-11-26 stage 2 선행 지시

사용자가 “실제 학습 가능한 오류·정상 pair 수부터 확인하고, 누수 없이 train/validation manifest 만드는 것부터” 진행하도록 지시했습니다. 이 범위는 baseline 재측정 완료 전에 수행합니다. 기존 FP 검수 30쌍은 사용자가 재검수가 필요하다고 답했으므로 정상 label로 승격하지 않습니다. GPU 재연결·baseline 실행·LoRA 학습은 이번 데이터 준비 작업에 포함하지 않습니다. 아래 최초 단계 순서와 별개로 적용되는 현재 지시이며, 결과는 `docs/work/working/task_22_stage2.md`에 남깁니다.

**2026-11-27 정정 지시:** 사용자가 위 30쌍의 좌우·생성소멸 전체 범위 검수가 끝났다고 확인하고 기존 결과 반영을 지시했습니다. 재검수하지 않습니다. 같은 인물 정상 27쌍과 다른 인물 negative 3쌍을 구별해 기존 split을 유지한 `data_v2`에 반영했습니다. 현재 결과는 `docs/work/working/task_22_stage2_v2.md`입니다.

**2026-11-27 추가 지시:** 사용자가 “남은 오류 pair의 대상 인물 box랑 target 정리하고, SFT 입력 생성까지”를 지시했습니다. 기존 group·split을 유지해 오류 box·target을 연결하고 image/JSONL을 생성하는 범위입니다. 새 오류 box는 assistant 지정임을 기록하며, 구성할 수 없는 대상은 보류합니다. 정상 재검수·GPU baseline 재개·LoRA 학습 실행은 포함하지 않습니다. 실행 결과는 `docs/work/working/task_22_stage2_sft_v1.md`입니다.

좌우·생성소멸로 판정 범위를 고정했을 때, 추가 학습하지 않은 Qwen3-VL-8B보다 LoRA가 두 오류를 더 잘 찾고 정상 pair의 오탐을 줄이는가?

## 이번에 확정한 것

1. 색속성을 제외한 baseline을 새로 측정합니다. `judge_v4.txt`로 입력·정답·채점 범위를 일치시키며 색속성 답은 범위 밖 응답으로 집계합니다.
2. precision·recall·F1과 TP·FP·FN 및 분자/분모를 함께 기록합니다. 오류 유무와 오류 종류까지 맞힌 점수를 구별합니다. 모든 지표를 높였다고 미리 가정하지 않습니다.
3. 작은 데이터로 학습 동작을 확인하고 첫 학습 실험을 합니다. 매 실험이 끝나거나 중단되면 조건·원시 출력·점수·한계·다음 판단을 보고서로 남깁니다.
4. 소녀의 세계·로판·신의 탑 데이터는 팀원이 제작 중입니다(담당자 답변, 11/26). 작품·그림체별 좌우 50 + 생성소멸 50은 구축 목표이며 확보 완료 수가 아닙니다. 기존 실제 오류와 합성 오류의 합계인지, 이미지 장수인지 pair 수인지 납품 manifest에서 확정합니다. 로판의 정확한 작품명도 확인합니다.

## 범위와 조건

- 첫 단계는 사람이 고른 기준 컷 + 검사 컷의 판정 평가입니다. 전체 회차 pipeline 성능과 혼동하지 않습니다.
- 44교시: 기존 입력 63쌍의 사본을 고정합니다. 주요 평가는 오류 13 + 정상 39 = 52쌍, 가르마 좌우 11쌍은 별도입니다. 기존 target box를 이번 범위 변경과 동시에 고치지 않습니다.
- 히어로킬러: 합성 20 + 정상 20 계획은 제작·검수 완료 후 확정합니다. 미완성 데이터를 임의로 대체하지 않습니다.
- model: `Qwen/Qwen3-VL-8B-Instruct`, 추가 학습 없음. 일정표의 A100 bf16, 양자화 없음, greedy, 그림당 800,000 pixels 상한, 답 160 tokens 조건으로 재측정합니다. 사용 가능한 A100 runtime과 실제 package 버전은 실행 전에 확인합니다.
- 이전 T4 4bit + v3와 새 A100 bf16 + v4는 조건이 둘 이상 다릅니다. 차이를 prompt 개선만의 효과로 주장하지 않습니다. LoRA 전후 비교는 새 baseline과 동일한 환경·입력·prompt로 합니다.
- inference에 정답·group·파일 이름을 prompt로 넣지 않습니다. red box와 사람이 고른 비교 컷은 제공한 힌트로 명시합니다.
- 최초 등장 컷은 기존 팀 결정대로 전체 pipeline 평가 대상에서 제외하고 제외 수를 함께 씁니다.

## 데이터 수령과 분리

- 학습 1건은 `기준 이미지 + 검사 이미지 + 정답 JSON`인 pair입니다. 원본 이미지가 있다는 사실은 정상 label의 pair가 있다는 뜻이 아닙니다.
- 최소 기록: pair ID, 작품, 회차, 원본 source ID, 두 이미지 경로, 실제/합성 구분, 오류 종류·부위, 검수자. 합성에는 편집 도구·지시문·편집 내역을 함께 둡니다.
- 정상 pair를 별도로 확보합니다. 학습용 작품에서 오탐한 hard negative를 사람이 확인하고 포함합니다. test 작품의 오답을 학습에 복사하지 않습니다.
- 합성본과 같은 원본의 파생본, 같은 회차, 재사용된 동일 이미지가 train과 validation을 넘지 않게 묶습니다. 기존 일정표의 validation 10~20%를 출발안으로 두되, label·작품 분포를 확인한 뒤 고정 manifest를 만듭니다. 비율을 맞추려고 같은 회차를 쪼개지 않습니다.
- 44교시·히어로킬러·AI Hub 095 및 손 라벨 시험 회차는 학습·validation에서 제외합니다. validation은 학습 후보 풀 안에서 별도로 만듭니다. test 결과로 다음 설정을 고르지 않습니다.
- 수량이 충분하면 첫 100 pair를 작품·종류·정상 여부별 분포와 함께 확정합니다. 100개 오류 pair에 정상 pair를 추가한 것인지 총 100 pair인지 명시하고, 아직 확정되지 않은 비율을 완료 사실로 쓰지 않습니다.

## 단계

| 단계 | 할 일 | 완료 기준 | 검증 방법 |
| --- | --- | --- | --- |
| 1 | v4 baseline 실행 준비와 재측정 | 고정 prompt·입력 hash·환경·원시 답·평가 보고서 | GPU 실행 전 path/schema 검사, 개발용 pair로 format 확인, test 전 조건 고정 |
| 2 | 제작 데이터 수령·검수·train/validation 분리 | pair manifest·정상 pair·검수 기록·분리 목록 | 동일 원본·회차·test 작품 누수 점검, 인물·오류 근거 검수 |
| 3 | 작은 LoRA 동작 확인과 첫 학습 | 학습 대상 parameter·loss·adapter·validation 결과 | 이미지 첨부와 assistant target 확인, train 과적합과 validation 개선 구분 |
| 4 | 고정 조건 평가와 보고 | 새 baseline 대비 지표·오탐·미탐·종류별 결과 | 동일 입력·prompt·환경, 사람 근거 대조, test를 보고 tuning하지 않음 |
| 5 | 데이터 확대·A/B 가설 실험 | 각 실행별 보고서와 통제 조건 | 판단은 validation으로, A/B와 데이터 수 효과를 섞지 않음 |

각 단계에서 보고하고 다음 실행 범위를 확인합니다. 1단계는 이번 담당자 지시 범위입니다. 단계 2 이후 데이터 제작·팀 검토 상태는 #18·#22와 대조합니다.

## 실험별 보고 규칙

- 실행 폴더를 분리하고 `run.json`(실제 prompt·환경·설정·시각·hash), `answers.jsonl`, `score.json`, `report.md`를 남깁니다. 기존 실행 결과는 덮어쓰지 않습니다.
- 주요 지표는 종류 일치 micro precision·recall·F1, 종류별 지표이며 오류 유무 점수도 함께 둡니다. F1은 단순 정답률이 아닙니다.
- 무작위 비교값은 500회 답 순열 평균(seed 20261126)으로 기록합니다. 독립 random classifier 또는 신뢰구간이라고 부르지 않습니다.
- 누락·중복 key는 채점을 거부합니다. JSON·schema 오류와 실행 오류가 있으면 보고 가능 여부를 별도로 표시합니다. 범위 밖 응답 수도 숨기지 않습니다.
- 가르마 묶음에는 정상 대조군이 없으므로 별도 hit 수/분모만 기록합니다. 실제·합성 평가 점수는 합치지 않습니다.
- 자동 보고서는 사람 검수 완료를 뜻하지 않습니다. 대표 TP·FP·FN의 실제 근거를 확인한 뒤 수동 해석을 추가합니다.

## 결정 기록

- 맥락: 기존 v3는 현재 목표에서 제외한 색속성도 출력하며 이전 결과를 학습 효과의 기준으로 그대로 쓰기 어렵습니다.
- 결정: 좌우·생성소멸 v4 baseline을 새로 만들고 같은 조건의 LoRA와 비교합니다.
- 대안: 기존 v3 점수와 학습 후 v4를 직접 비교하는 안은 prompt·환경 차이와 학습 효과를 분리하지 못해 사용하지 않습니다.
- 결과: baseline 재실행 비용이 들며 새 수치가 나올 때까지 성능 향상을 주장하지 않습니다.

## 남은 확인

- 11/26 A100 실행·개발용 smoke test·63쌍 baseline 채점을 완료했습니다. 본 평가의 JSON 잘림 1건으로 성능 보고 기준은 미통과입니다. 실제 결과와 남은 확인은 `docs/work/working/task_22_stage1.md`에 기록했습니다.
- 팀 데이터는 제작 중이며 label/정상 pair 수, 로판 작품명, 최종 pair 수는 미확정입니다.
- LoRA hyperparameter와 학습 노트북은 실제 이미지 길이·메모리·validation 분포를 확인한 뒤 고정합니다. 기존 가짜 그림 smoke test를 실제 학습 성공으로 간주하지 않습니다.
- 캐릭터 시트 A와 신체 기준 좌우 B는 첫 학습 뒤 별도 조건으로 다룹니다. 기존 다른 세션의 A/B 일정표를 이번 작업에서 덮어쓰지 않습니다.

## 2026-11-26 JSON 재측정 승인

사용자 지시: “JSON 잘리는 문제 해결하고 다시 측정해서 baseline 확정까지”. stage 1 범위에서 decoder와 종료 검사를 수정하고 개발용 입력 통과 후 고정 63쌍 전체를 재실행합니다. 이전 실행·원시 답을 보존하고 새 baseline ID를 부여합니다. 학습·push·PR·merge는 포함하지 않습니다. test 형식 실패를 참고한 수정 이력을 새 보고서와 ADR에 기록합니다.

실행 중 Colab A100 할당 불가가 확인되어 H100 전환 여부를 질문했고, 사용자는 “A100 조건을 유지해 주세요”라고 답했습니다. GPU 조건은 A100으로 유지합니다. 수정·local 검증과 GPU 재측정 완료를 구별해 stage1_json1 보고서에 기록합니다.

## 2026-11-26 H100 전환 승인

이후 사용자가 “H100으로 진행하자. 코드랑 Colab 설정 바꾸고 baseline 재측정해서 확정까지. Aside로”라고 지시해 앞선 A100 유지 결정을 변경했습니다. stage 1 안에서 H100 bf16 전용 실행과 개발용 반복 검사, 63쌍 전체 재측정, 원시 결과 검증을 수행합니다. 기존 결과와 prompt·입력은 보존합니다. 비교 평가 GPU는 H100으로 고정하며, 이번 지시는 LoRA 학습 실행이나 Git commit·push·PR 승인이 아닙니다.


## 2026-11-27 좌우 2차 검증 JSON 기술 수정

등록: 2026-11-27T18:40:14.354617+09:00

첫 시도 `_01`은 원래16답/score 재현 후 첫 verifier가 `{"같은인물":"예","비교대상":"바`에서 EOS를 내며 실패했습니다. 실패17generation과 source/evidence/processor39파일은 `outputs/lr_verifier_failed_attempt_01/`에 보관했습니다. 성능은 집계하지 않았습니다.

설치된 LMFE source에서 `JsonSchemaParser` 생성 때 context의 `alphabet_without_quotes`가 기본 문자로 고정되고, 이후 `TokenEnforcer`가 config alphabet만 바꾸는 경로를 확인했습니다. minLength=1인 한글 free-text의 첫 문자를 token shortcut은 허용하지만 parser 상태는 유지하지 못해 미완성 JSON에 EOS가 허용됩니다. CPU regression에서 같은 prefix의 실패를 재현했습니다.

수정은 verifier parser 생성 전에 tokenizer alphabet을 명시하는 것뿐입니다. Schema, prompt, gate, routing12, threshold4.44/1.69, model/adapter, images, seed, dependencies, first-stage 모두 동일합니다. minLength 제거는 검증 제약을 바꾸므로 선택하지 않았습니다. Unit8 및 실제 Qwen tokenizer의 두 완료 예제 경로를 통과했습니다. Canonical BPE가 일부 한글을 byte로 분할하는 경우를 피해, token 회귀 검사에는 완성형 문자별 encoding 경로를 사용했습니다.

재실행 `_02`는 원래16답부터 다시 재현하고 verifier12건을 평가합니다. 새generation28, 두GPU시도 합계 예정45; 학습/test/likelihood0. 이미 고정한 성공기준을 유지하고 출력 형식 외 성능 tuning은 하지 않습니다. 새 contract SHA256 `3f31d48325632fc77a29cfc9695545f8531247a20caa67f13877b3a3cf9fa2eb`.


## 2026-11-27 좌우 2차 검증 완료 — 미채택

수정 실행 `_02`가 A100에서 완료됐습니다. 원래16답/score 재현, 좌우12건 검증, 독립 재채점·입력/adapter 보존 검사를 통과했습니다. 정상FP1/3→0/3이나 좌우recall9/10→0/10, 생성소멸1/2 유지, 구조11/16→4/16이므로 미채택입니다. 모든12건이 유지필요=아니오·정상변화설명=가능으로 경고를 보류했습니다. 기존 threshold4.44/1.69를 유지하며 결과를 보고 추가 gate tuning은 하지 않았습니다. Unit8·실제 tokenizer 회귀2예제 통과. 첫 JSON 실패17 + 완료28 = 총45generation, 학습/test0. 2026-11-27 18:50:13 KST runtime해제/삭제·활성세션없음 확인. 보고서 `docs/work/working/task_22_stage3_lr_verifier_result.md`.


## 2026-11-27 character sheet(A) 후 인물 기준 좌우 학습(B) 순차 승인

사용자가 두 실험을 순차적으로 진행하고 누적 보고서에 반영하도록 지시했습니다. A는 먼저 기존 epoch20 모델을 동결한 추론 진단이며, B는 정답 JSON에 앞 컷 쪽·검사 컷 쪽을 추가하는 별도 학습입니다. A의 시트 포함 재학습이나 A+B 결합을 같은 실험으로 섞지 않습니다.

A 사전 고정: validation16 중 기존 시트에 연결되는9쌍(좌우7·생성소멸1·정상1)에만 세 번째 시트 이미지와 그 역할 설명을 추가합니다. 기준/검사 이미지 pixels·red box·기존 판단 prompt·schema·adapter·GPU·decoder는 고정합니다. 시트 미지원7쌍은 원래 답을 유지하며 전체16과 동일9쌍 지표를 분리합니다. 남은 정상FP fp_c24의 카이만은 시트가 없어 이번 A로 개선 여부를 검증할 수 없습니다.

현재 Drive 시트15명(복학왕5·사신소년10)의 표 검수란은 비어 있으나 사용자가 “사람 검수를 완료했습니다”라고 확인했습니다. 시트5장(BYR/DA/LKH/LWY/MYR)을 사용하며, validation7회차 또는 예약 test 회차에서 가져온 얼굴·색 자산은 별도 사본에서 흰색으로 제거하고 나머지 pixels와 배치를 유지했습니다. 원본 시트와 SFT는 수정하지 않습니다. 양손·주로 쓰는 손·소품 설명 등의 표 text는 model에 넣지 않습니다. 인물-시트 연결은 기존 사람 annotation 및 정상c03의 assistant 외형 대조로 제공한 힌트이며 자동 검색 성능이 아닙니다.

A 실행: 원래16답/score 재현 → 시트9답 generation → 변경 입력의 차이 field likelihood 최대18forward → threshold없음/고정 좌우4.44·생성소멸1.69 각각 비교. 총generation25, train/test/update0. 기존 score는 바뀌지 않은7쌍에만 재사용합니다. Threshold 재탐색·2차 verifier는 하지 않습니다. 주요 성공 기준은 동일9쌍의 고정 threshold 결과에서 정상FP 증가 없음·좌우/생성소멸 종류 및 생성소멸 구조 감소 없음·정상FP 감소 또는 전체 구조 증가입니다. 형식 실패는 정상 판정으로 세지 않고 중단합니다. 작은 개발 진단이며 final test가 아닙니다.

B 준비: 별도 side label의 유무를 프로젝트와 Drive에서 조사합니다. 기존 lr_decompose에는 normal_side/error_side와 사람 검수 기록이 있으나 row 번호가 현재 정답지와 달라 작품·회차·인물·동작·실제 입력으로 대조해야 합니다. AI oracle label은 사람이 확인한 label로 승격하지 않으며 손 시험셋은 학습에 사용하지 않습니다. 오류가 없다는 기존 검수만으로 정상 pair의 좌우를 채우지 않습니다. 완전한 label이 확보되지 않으면 부족 수와 구체적 확인 대상을 보고하고 허위 label로 학습하지 않습니다.


## A 실행의 H100 대조군 측정 보완

A100 두 차례 요청에서 L4/T4가 대체 할당됐습니다. L4는 runner의 GPU검사 전에 모델을 로드하지 않았고, T4는 새 셀의 nvidia-smi 검사에서 바로 중단했습니다. 이전 사용자의 A100/H100 중 사용 가능한 GPU 선택 지시에 따라 H100을 요청합니다. H100에서 기존16답과 likelihood도 새로 측정하고 시트9건을 같은GPU에서 비교합니다. A100 결과와의 원시답/score 재현 여부는 기록하되, 재현이 다르면 H100 대조군을 분리해 보고합니다. Threshold·모델·입력·sheet mask·성공기준은 유지하며 새 threshold 탐색은 하지 않습니다. Budget은 generation25/likelihood 최대50이며 학습/test0입니다. H100 할당이 확인되지 않으면 새 성능을 주장하지 않습니다.


## 연결된 A10040 사용 — 2026-11-28

실제 A100-SXM4-40GB가 연결됐습니다. 이전 셀의 guard가 A10080 장비명만 허용해 model load 전에 중단됐습니다. 사용자의 GPU 조건은 A100/H100이므로 A10040을 사용합니다. 원래16답과 원래 likelihood도 같은 A10040에서 새로 측정하고 시트9조건과 비교하며, 이전A10080과 원시답/score 재현 여부를 별도로 보고합니다. Model·adapter·dtype·prompt·원래두이미지·시트·threshold·판정기준을 유지합니다. 총generation25/likelihood최대50/학습·test0입니다. 메모리 부족이 발생하면 임의양자화하지 않고 실패기록을 보존합니다.


## 2026-11-28 A 완료 — 미채택·GPU 해제

A100-SXM4-40GB에서 대조군16·시트9의25generation과 양조건 likelihood50을 완료했습니다. 이전 A10080 답·score·threshold 판정을 재현했습니다. 고정 threshold 전체16 결과는 정상FP1/3 유지, 좌우9/10→3/10, 생성소멸1/2→0/2, 구조11/16→5/16입니다. 동일9쌍은 구조7/9→1/9이며 raw 단계부터 recall이 하락했습니다. 시트9/16 coverage와 미지원7 보존을 명시하고 A는 미채택, 기존 epoch20·threshold4.44/1.69를 유지합니다. 추가 학습·test는0입니다. 독립 재채점·입력/adapter·원본 보존 검사 통과, 00:34:49 KST GPU 해제·활성 세션 없음 확인. B는 새 side label 확인과 보조 field 규칙이 남았습니다. 결과는 task_22_stage3_sheet_context_result.md와 누적 보고서에 기록했습니다.


## 2026-11-28 안내문 비교 승인·사전 고정

사용자 지시: 기존 모델·시트 고정, Aside에서 안내문만 비교 후 누적 보고·GPU 해제. 동일9쌍/5group에서 기존 긴 안내문과 인물 확인용 역할 분리 안내문을 비교합니다. 두 조건 모두 같은3이미지, epoch20 adapter, 기존 prompt 본문·schema·greedy 유지. 각9generation/최대18likelihood, 총18/36. A100/H100 중 먼저 연결되는 GPU에서 두 조건을 새로 측정합니다. Raw 정상FP 비증가·좌우/생성소멸recall 비감소 및 구조/종류 개선을 탐색 기준으로 하고 threshold4.44/1.69는 별도 진단합니다. 미지원7쌍은 추론하거나 전체16으로 합산하지 않습니다. 작은 반복 validation 결과로 자동 채택하지 않습니다. Contract SHA 59e3b7ddb22c5229f201420b535f8dd92bd0b90d4a3bd3c9ad045464e6b74a7b


## 2026-11-28 안내문 비교 완료

같은9쌍 raw 정상FP1/1유지, 좌우4/7→5/7, 생성소멸0/1유지, 구조3/9→4/9. 고정threshold후좌우/생성소멸모두0으로변화없음. 독립검증통과. 이전시트없는조건보다낮아현재설정유지. 사용자최신정정에따라완료후GPU연결을유지합니다. 상세 task_22_stage3_sheet_prompt_result.md.


## 2026-11-28 시트 SFT 준비 승인 및 완료

사용자가 정상 시트 연결과 누수 없는 재학습 준비를 지시했습니다. Train 정상12·다른 인물1 연결, 전체train44/70·validation9/16 시트 제공. 기존분할·gold보존,13시트중6장heldout자산제외, control/sheet두arm생성. Unit3·실제processor172입력검사통과. 입력준비완료이며새학습0, 전용runner연결·GPU학습은다음단계입니다. 상세 task_22_stage3_sheet_sft_preparation.md. GPU종료안함.


## 2026-11-28 시트 train12 overfitting 승인·고정

사용자 요청에 따라 준비된12건을 새runner로학습합니다. 기존 train70/val16·시트사본·gold불변. Fresh base revision고정, 새LoRA rank8/alpha16, dropout0/weight_decay0, field5, learning_rate1e-4(3updatewarmup),batch1/acc4. 각30update마다같은12generation, 첫구조12/12종료 또는최대180update. 최대84generation,validation/test0. 원래2image overfit과subset/prompt/image가달라직접우열비교하지않습니다. GPU완료후유지. Manifest SHA de7a591fec1d3f75321617b104074472f6a5793ceb25e7a3086cc2438a7e120c


## 2026-11-28 시트 train12 overfitting 완료

A10040에서base0/12→update30 6/12→update60 12/12 달성. 각sample20회노출, generation36/validation/test0. 독립재채점·mask·update노출·adapter저장tensorhash·원본보존검증통과. 작은train암기진단이며새validation성능으로주장하지않습니다. 사용자지시대로GPU유지. 상세 task_22_stage3_sheet_overfit12_result.md.
