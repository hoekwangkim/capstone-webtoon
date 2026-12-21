# task_28 계획서 — ④ 오류 판정 개선 실험

- Issue: #28 (12/9 교수님 미팅까지 할 일, model)
- 담당자: kwang-i-coder
- 승인: 담당자 지시(2026-12-03 「일단 돌려」)로 팀원 approve 전에 실행합니다. 결과는 approve 전 잠정치입니다.
- 만든 과정: 팀이 낸 6개 실험(아래 원안)을 Claude가 고치고, Codex 반대 검토 5라운드(반대 의견 25개: 반영 21, 일부 반영 1, 사용자 판단 3, 기각 0)를 거쳤습니다. 2026-12-04에 286쌍으로 다시 세운 뒤 3라운드 더 거쳤습니다(6~8라운드, 반대 의견 14개: 반영 8, 일부 반영 3, 사용자 판단 1, 기각 2). 사용자 판단 1개(S9 대조군)는 담당자가 「새로 학습」으로 정해 S9c를 넣었습니다.

## 알아낼 질문

1. 판정 모델(④)이 오류를 못 잡는 이유가 "차이를 못 봄 / 위치를 못 찾음 / 판단을 못 함" 중 무엇인가?
2. 학습하지 않은 Qwen, 프롬프트, 다른 VLM, epoch 축소, Vision encoder LoRA 중 무엇이 근거 recall을 올리고 정상 오탐을 늘리지 않는가?

왜 ④인가: 3폴드에서 맞는 짝을 넣어도 근거까지 맞힌 오류가 18/179(0.101)이고, 「있음」 비율이 오류 쌍 40%·정상 쌍 27%로 거의 못 가립니다. 회차 전체 시험 채점 대상 3줄(81·84·95)에서 ② 3/3, ③ 2/3, ④ 0/2입니다(`src/fold3/README.md`).

### 원안(팀)

| 우선순위 | 실험 | 재학습 |
|---|---|---|
| 1 | 기존 Qwen 실패 원인 분석 | X |
| 2 | 판정 프롬프트 개선 | X |
| 3 | 인물 Bounding Box 기반 Crop | X |
| 4 | LocateAnything 소품 탐지 | X |
| 5 | Vision Encoder까지 LoRA | O |
| 6 | 다른 VLM 비교 | 초기 X |

## 범위

- 한다: 아래 S0~S7, S9c, S9. 12/9 미팅 전 A100 상한 약 15시간.
- **2026-12-05 담당자 결정: S5는 뺍니다**(「S5 빼고 진행」). 남은 순서는 S6·S7 → S9c·S9. 이유는 아래 「unit이 모자라면 하는 순서」.
- **2026-12-06 담당자 결정: S6 후속 정상 쌍 box 실험(S6N)은 준비만 하고 뺍니다**(「빼고 최종 보고서」). Colab이 GPU 사용 한도로 A100 연결을 거부했습니다. 정상 175쌍에 S6A와 같은 방식(S7 crop + 파란 box)으로 box를 그려 오탐을 재는 실험입니다. box 위치 `src/fold3/make_s6_normal_boxes.py`, 패키지 Drive `diagnostics/t28_s6n_v1`(`src/fold3/prepare_task28_s6n.py`, 흉내 실행 통과), 실행 안 함.
- 최종 보고서: `docs/work/report/task_28_report.md` (2026-12-06, 잠정치)
- **2026-12-06 담당자 결정: 최종 모델은 기존 3-fold LoRA 20 epoch(`fold3_base_v1`)로 합니다**(「LoRA로 바꿔」). 286쌍에서 S2보다 「있음」 recall 0.396·precision 0.478·F1 0.433·정상 오탐 0.274로 모두 낫지만 유의하지 않고(p 0.22~1.00), 실제 오류 17쌍은 2쌍만 잡습니다(S2 13). 학습 데이터에 지금은 뺀 105쌍이 들어 있어, GPU가 풀리면 S5(286쌍 20 epoch 재학습)로 확인합니다. 대안(S2 유지, S5 먼저, S7)과 이유는 최종 보고서 「최종 모델 결정」.
- GPU는 A100만 씁니다. A100이 안 잡혀 Colab이 L4·T4를 대신 붙이면 바로 삭제하고 A100을 다시 시도합니다. H100으로 바꾸지 않습니다(2026-12-04 담당자 결정: launch 수정·패키지 재생성이 필요하고, GPU가 바뀌면 기존 A100 답과 맞춰 보는 재현 비교가 흔들릴 수 있음).
- 하지 않는다(12/9 뒤 결정): S8 LocateAnything, 위치 찾기 과제(모델이 먼저 오류 위치를 고르게 해 위치 정확도와 위치를 준 뒤 판정 정확도를 따로 잼, Codex 검토 8라운드 제안), seed 3개 확장, 새 프롬프트로 LoRA 재학습, 회차 넘어 짝 판정(새 쌍 1,691개, 3.5~4시간, Drive `diagnostics/e2e_cross_foldC_v1`까지 준비됨).

## 공통 규칙

- **데이터:** 389쌍(오류 179, 정상 210). 얼굴 보이는 391쌍에서 괴물 93·94를 뺌(`src/fold3/drop_ambiguous.json`). 검증셋 48쌍은 넣지 않음(`docs/tech/ADR_데이터_분할.md` 결정 8). 재학습은 93·94를 뺀 bundle로 하고 control도 같은 bundle로 다시 학습.
- **2026-12-04 변경: 286쌍(오류 111, 실제 오류 17, 정상 175, `fold3_v3`).** 팀원 O/X 검토에서 니똥꼬 판정 X 103쌍을 더 뺌(`src/fold3/review_drop.json`, 담당자 결정). 아래 단계표는 286쌍 기준으로 다시 세웠습니다. 위 줄과 「왜 ④인가」의 389쌍 숫자는 변경 전 기록입니다. 실행 패키지는 Drive `diagnostics/t28_s0s2_v3`(v2는 실행하지 않음). 근거와 기준선 재채점은 `src/fold3/README.md` 「팀원 O/X 검토」.
- **286쌍은 개발셋, 모든 비교는 탐색 결과:** 조건 간 paired 변화(오류 적중·정상 오탐이 늘어난 쌍·줄어든 쌍)를 보고합니다. McNemar p값은 참고로만. 일반화 성능은 주장하지 않습니다.
- **지표:** (가) 오류 부위 지목(`src/fold3/judge_strict.json`의 규칙을 모든 조건에 똑같이 적용) / (나) 변화 내용까지 정확(사람이 양쪽 그림을 보고 조건 이름을 가린 채 무작위 순서로, 최종 후보와 기준선만) / 정상 오탐률(모든 조건).
- **(가)는 조건마다 다시 판정합니다(2026-12-04 Codex 검토 7라운드에서 추가).** 지금 `judge_strict.json`은 `fold3_base_v1` 답을 보고 만든 판정인데 `fold|id`만 key라서, `score_fold3.py`가 새 조건의 답에도 그 true/false를 그대로 씁니다(확인). 그래서:
  - 조건마다 오류 쌍의 「있음」 답을 같은 규칙(그림 없이 정답 근거 글과 답 근거 글만 비교, Claude)으로 다시 판정합니다. 답이 글자까지 같은 쌍만 기존 판정을 재사용합니다.
  - 판정 파일에 그 조건 `answers.jsonl`의 SHA-256과 쌍별 답 hash를 넣습니다. 채점기는 hash가 다르거나 판정이 빠진 「있음」 답이 있으면 실패합니다(`score_fold3.py` v3로 고침. 기존 판정은 `src/fold3/judge_base_v1.json`).
- **prompt 정본:** bundle control 입력에 실제로 들어가는 `judge_v4.txt + ROLE_NOTE`. 모든 run에 최종 prompt hash를 기록하고 비교 전에 같음을 확인.
- **변동:** zero-shot은 greedy·고정 seed라 층화 40쌍 재실행으로 재현만 확인. 재학습은 seed 1개 탐색 결과로 명시.
- **epoch는 고르지 않고 미리 정합니다(2026-12-04 Codex 검토 6라운드에서 바꿈):** S5는 epoch 7·20을 둘 다 저장(`--save-epochs 7,20`)하고 둘 다 held-out에서 채점해 paired 변화표로 보고합니다. S9는 S5 결과를 보기 전에 epoch 7로 정하고 S9 대조군(S9c) epoch 7과 비교합니다. `run.json`의 `selected_epoch_by_val_nll`은 기록만 하고 쓰지 않습니다.
  - 이유 ① validation 16쌍이 사신소년_2부 12·복학왕 3·공작님 1로, fold A·B의 held-out 작품입니다. 이것으로 고르면 fold A·B 모델이 시험 작품을 보고 checkpoint를 고르게 됩니다(확인: `sft_sheet_synth_v2/base/examples.metadata.jsonl`). fold B 모델은 held-out이 아닌 validation이 복학왕 3쌍뿐이라 fold별로 떼어 쓸 수도 없습니다.
  - 이유 ② validation token NLL은 assistant token 전체의 가중치 없는 평균이고(`src/task22/run_lora_weighted.py` `token_nll`), 학습 전 validation loss의 82%가 근거 문구입니다(`src/task22/experiments/diagnosis_bias_v1_01/report.md`). 오류 판정을 잘하는지와 맞지 않습니다.
  - S9를 epoch 7로 정한 이유: 같은 epoch의 control과 짝지어 비교할 수 있고, 20 epoch보다 학습 시간이 약 1/3입니다. epoch 7이 더 낫다는 근거로 고른 것은 아닙니다.
- **멈춤:** 단계마다 단계 보고서를 쓰고, S1 뒤(프롬프트 후보 초안)·S2b 뒤(재현 확인·zero-shot 실패 분석으로 S3 후보 확정)·S5 뒤(epoch 7·20 결과)·S7 뒤·S9 본 학습 전에는 반드시 멈춥니다.

## 단계

2026-12-04에 286쌍(`fold3_v3`) 기준으로 다시 세웠습니다. 시간은 389쌍 때 추정에 쌍 수 비율(286/389 = 0.735)을 곱했고, 모델 로딩처럼 쌍 수와 무관한 부분이 있어 조금 올려 잡았습니다(추론). unit은 A100 1시간 ≈ 5.4 unit으로 셌습니다(확인 필요).

| 단계 | 할 일 | 완료 기준 | 검증 방법 | A100 (389쌍 때) |
| --- | --- | --- | --- | --- |
| S0 | 코드 준비. **286쌍 bundle(`fold3_v3`)은 만들고 검증함. 아래 ①~⑤를 고친 새 패키지 Drive `diagnostics/t28_s0s2_v3`를 2026-12-04에 만들고 GPU 없이 흉내 실행으로 확인함(`src/fold3/README.md` 「task_28 실행 전 코드 수정」). `t28_s0s2_v2`는 실행하지 않음.** 남은 것: GPU smoke(평가기 1 + 학습기 lang·lang_visual·lang_visual+vision LR 0). 고친 것:<br>① S2는 adapter 없는 평가기 smoke(`s0_zs_smoke`)가 통과해야 시작합니다. 지금은 `safe()`가 예외를 삼켜 실패해도 넘어갑니다.<br>② 학습기 smoke 실패는 S2를 막지 않습니다(S2는 학습 코드를 쓰지 않음). 대신 완료 표시에 실패로 남깁니다.<br>③ `LAUNCH_DONE`은 fold별 답 89·96·101(합 286)과 재현 42쌍이 모두 있을 때만 씁니다. 지금은 무조건 씁니다.<br>④ `score_fold3.py`는 A·B·C 중 하나라도 없거나 합이 286이 아니면 실패합니다. 지금은 없는 fold를 조용히 건너뜁니다.<br>⑤ S2 답을 `S2_zeroshot/<F>/t44_v4_nosheet/answers.jsonl`에 둡니다. 지금은 `S2_zeroshot/<F>/answers.jsonl`이라 채점기가 못 읽습니다(확인). 패키지를 만들 때 같은 모양의 작은 fixture를 채점해 A·B·C·286개가 읽히는지 확인합니다 | smoke 통과 | 93·94와 검토 제외 103쌍이 train/eval 어디에도 없음·합계 286(확인), smoke(1 batch 학습→저장→재로딩→1쌍 추론) control·Vision 둘 다 통과 | 0.3h (0.3h) |
| S1 | 실패 원인 분석(기존 답). **완료(2026-12-03, 389쌍).** 286쌍으로 다시 셈: 오류 111 = 차이 없음 67(60%) / 부위 틀림 32 / 부위 맞음 12, 다른 인물 0. 정상 오탐 48/175. 실제 오류 17 = 차이 없음 15 / 부위 틀림 2 / 부위 맞음 0 | 프롬프트 후보 2개는 그대로 씀(실패 모양이 같음: 차이 없음 59%→60%, 「있음」 비율 오류 40%·정상 27%로 같음) | `s1_failure/s1_summary.json` rows에서 `review_drop.json` 103쌍을 빼고 셈, 합계 = 111·48 | 0 |
| S2 | 학습하지 않은 Qwen3-VL-8B zero-shot 기준선 286쌍 + 재현 42쌍(fold별 14) | 286쌍 답, 재현 일치 여부 | prompt hash = 정본 | 0.8h (1.0h) |
| S2b | **GPU 없이 S3 전에 확인(2026-12-04 Codex 검토 8라운드에서 추가).** ① 재현 42쌍을 S2 원 답과 비교: key·입력 hash·판정 5개 필드·답 전체 일치율. ② S2 답에 S1 분석(`s1_failure/analyze_s1.py --scores`, 임의 채점 결과를 받게 고침)을 다시 돌림. ③ zero-shot의 실패 모양이 LoRA와 다르면 S3 후보를 고침 | 재현 일치율, zero-shot 실패 분류, S3 후보 확정 | 분류 합계 = 111·175 | 0 (A100을 잡아 둔 채 기다리면 30분에 약 3 unit) |
| S3 | base model 프롬프트 후보 2개(원안 2번). "차이가 있다" 전제 금지. **후보는 정본(`judge_v4.txt + ROLE_NOTE`) 전체를 복사해 바꿀 문장만 적용한 완성형 파일 2개로 만듭니다.** `run_fold_eval.py --prompt-file`은 질문 전체를 그 파일로 바꾸고, 지금 `s1_failure/README.md` 5절 초안은 바꿀 문장만 적은 조각입니다(확인). 초안 v1 완성형 파일은 `src/fold3/s3_prompts/`에 만듦. **2026-12-05 담당자가 cand1 v2·cand2 v2로 확정**(zero-shot 실패 분석과 Codex 반대 검토 반영, `docs/work/working/task_28_판정개선_stage_S2b.md`). **2026-12-05 실행·채점 끝(잠정치): 두 후보 모두 「차이 없음」이 늘고(70→82·75) 근거 맞음은 S2보다 높지 않음(11→7·9). `docs/work/working/task_28_판정개선_stage_S3.md`** | 후보별 paired 변화표 | S2와 같은 쌍·같은 설정. 패키지를 만들 때 각 후보와 정본의 diff가 의도한 문장뿐이고 `ROLE_NOTE`·출력 규칙이 같은지 검사, diff·hash를 manifest에 기록 | 1.3h (1.7h) |
| S4 | 다른 VLM 1개 zero-shot(원안 6번). **모델은 아직 미정이고 실행 코드도 없습니다**(`run_fold_eval.py`는 Qwen config만 읽음). 먼저 모델 이름·revision·license·processor·JSON 제약 방법을 정하고 별도 runner를 만든 뒤 1쌍 smoke로 VRAM·시간을 잽니다. 12/9 전에 runner가 준비되지 않으면 S4는 뺍니다 | paired 변화표 | 1쌍 smoke 통과, 실측 시간으로 286쌍 시간 다시 계산 | 0.8h 확인 필요 (1.0h) |
| S5 | **2026-12-05 담당자 결정으로 뺌(unit 부족).** 원래: **v3로 control 재학습(필수)**(20 epoch schedule, fold별 학습 197·190·185쌍) . epoch 7·20만 저장(`--save-epochs 7,20`)하고 둘 다 held-out 286쌍에서 채점. 학습 조건 비교의 기준선은 이 control | epoch 7·20 paired 변화표(고르지 않음) | `run.json` checkpoints가 7·20뿐, adapter digest 일치 | 4.2h (5.7h) |
| S6 | 정답 위치 상한: 오류 111쌍 중 40쌍(작품·종류 층화)에 사람이 양쪽 ROI 표시 → crop 판정. **2026-12-05 표본 40쌍과 ROI 표시 페이지를 만듦(`src/fold3/make_s6_roi_page.py` → `src/fold3/s6_roi_sample.json`, 페이지는 원고 그림이 들어가 git 밖). 소품 크기 구간은 표시 전에 고정: ROI 긴 변(S2 그림 px) <32 / 32~96 / ≥96(visual token 32px 기준). 2026-12-05 팀원이 40쌍 표시, 담당자 「둘 다 돌려」로 A(S7 crop + 정답 box)·B(정답 위치 확대) 둘 다 실행. 2026-12-06 A100 실행 완료(잠정치): 근거 맞음 S2 4 → A 12(p 0.021)·B 10(p 0.109), 생성소멸 0 → 8·7, 좌우 4 → 4·3, <32px는 셋 다 0. `docs/work/working/task_28_판정개선_stage_S6.md`** | 오류 recall 상한(정상 오탐·진입 판단에는 안 씀) | 소품 크기 구간은 표시 전에 고정 | 0.2h (0.2h) |
| S7 | 정답을 쓰지 않는 인물 box crop 286쌍 zero-shot(원안 3번). **2026-12-05 GPU 없이 준비함: crop bundle(`src/fold3/build_s7_crop_bundle.py`, 그림마다 S2와 같은 화소 수로 맞춤)·Drive 패키지 `diagnostics/t28_s7_v1`·흉내 실행 통과. crop 크기 방식은 matched로 실행(2026-12-05 담당자 「S5 빼고 진행」에 추천안 그대로 진행, `docs/work/working/task_28_판정개선_stage_S7.md`). 2026-12-05 A100 실행 완료(잠정치): 「있음」 문턱만 내려감, 근거 맞음 11→14(p 0.375), 정상 오탐 59→73** | paired 변화표 | S2와 crop만 다름 | 0.6h (0.8h) |
| S9c | **S9 대조군(2026-12-04 담당자 결정).** S9와 같은 모듈 구성(`--lora-scope lang_visual`)에 vision LoRA의 learning rate만 0, epoch 7에서 멈춤. 이유: Qwen은 visual 모듈을 언어 모듈보다 먼저 만들어(`modeling_qwen3_vl.py` `Qwen3VLModel.__init__`), vision LoRA를 붙이면 언어 LoRA 초기값과 dropout(0.05) 난수 순서가 S5 control과 달라집니다. 학습기에 `--visual-lr`를 넣음(`run_fold_train.py` v3). **2026-12-05~06 A100 실행 완료(잠정치): 「있음」 99→48, recall 0.153, 근거 맞음 11→2, 정상 오탐 59→31. `docs/work/working/task_28_판정개선_stage_S9.md`** | S9와 짝지을 답 286쌍 | S9와 `initial_adapter` digest가 같음, 끝난 뒤 vision LoRA tensor가 초기값 그대로, 언어 쪽 epoch별 learning rate가 S9와 같음 | 1.8h |
| S9 | **2026-12-05 S9c와 함께 패키지 Drive `diagnostics/t28_s9_v1`(`src/fold3/prepare_task28_s9.py`) 만들고 흉내 실행 통과. 본 학습 전 멈춤. 2026-12-05~06 A100 실행 완료(잠정치): S9c 대비 근거 맞음 2→8(p 0.070, 경계 판정 2쌍 빼면 p 0.22), 오탐 31→22(p 0.078), 「있음」 17→20, 실제 오류 17쌍 「있음」 0. recall은 S2(0.36)보다 낮은 0.18. `docs/work/working/task_28_판정개선_stage_S9.md`** Vision encoder LoRA(원안 5번), epoch 7에서 멈춤(미리 정함, `--stop-epoch 7 --save-epochs 7`) | **S9c 대비** paired 변화표(S5는 뺐음) | trainable 이름·개수, vision LoRA gradient ≠ 0, `initial_adapter` digest가 S9c와 같음, 언어 쪽 epoch별 learning rate가 S9c와 같음 | 1.8h (2.5h) |

합계 11.8h(약 64 unit, S9c 1.8h 포함), 389쌍 때 13.2h(약 71 unit, S9c 없음). 여유 3.2h(fold 1개 재실행 약 55분 포함 가능).

**286쌍으로 바뀌어 결과를 읽을 때 달라지는 점**

- **기존 LoRA(`fold3_base_v1`)는 참고값입니다.** 뺀 103쌍이 학습에 들어간 모델이라, 286쌍 재채점(있음 F1 0.433, 근거 엄격 F1 0.118, 정상 오탐 48/175)은 S2와 비교할 때 참고로만 씁니다. "학습이 문제인가"의 결론은 S5 control과 비교해서 냅니다. **S5를 뺐으므로(2026-12-05) 대신 S9c(언어 LoRA epoch 7, vision LoRA 동결)를 S2와 비교해 근사로 냅니다.** S9c는 S5 epoch 7 checkpoint와 schedule(20 epoch cosine을 7에서 멈춤)·데이터가 같고 난수 순서만 다릅니다.
- **실제 오류 17개는 fold별로 나누지 않습니다.** fold C에 2개뿐이라 fold별 수치는 의미가 없습니다. 17개를 합쳐 쌍마다 맞힘·놓침이 어떻게 바뀌었는지 적습니다.
- **우연 기준:** 「있음」 precision은 오류 비율 0.388(111/286)과 비교합니다. 모두 「있음」이라고 답해도 이 값이 나옵니다.
- **S6·S7은 "위치를 못 찾음"과 "작아서 못 봄"을 가르지 못합니다(Codex 검토 8라운드).** crop은 위치 정보와 함께 주변 맥락·resize·대상의 상대 크기·visual token 수를 한꺼번에 바꿉니다(`src/task22/input_crop.py`, `task_22_stage3_input_crop_result.md`도 같은 한계를 적음). 그래서 S6은 「정답 ROI를 잘라 준 입력에서의 상한」, S7은 「인물 crop 입력의 효과」로만 이름 붙이고 해석합니다. 알아낼 질문 1의 「위치를 못 찾음」은 이번 범위에서 답하지 못할 수 있습니다. 가르려면 원본 크기·맥락을 그대로 두고 모델이 먼저 오류 위치를 고르게 하는 위치 찾기 과제가 따로 필요합니다(12/9 뒤 결정).
- **S7 해석:** 인물 box가 작은(<200px) 오류 쌍이 42→24로 줄었습니다. 확대 효과를 볼 쌍이 적어, S7에서 변화가 작아도 "확대가 소용없다"로 단정하지 않습니다.

**unit이 모자라면 하는 순서**

1. S0 smoke + S2 + S3 (약 13 unit): 가장 큰 실패인 「차이 없음」 답을 학습 없이 바로 시험합니다.
2. S6 + S7 (약 4 unit): 위치 문제인지 가립니다.
3. S5 (약 23 unit) → S9 + S9c (약 20 unit): 비쌉니다. S9는 S9c 없이는 해석할 수 없어 둘을 같이 돌리거나 같이 뺍니다.

**2026-12-05 결정: S5를 빼고 S9c·S9를 남김(담당자 「S5 빼고 진행」)**

- 맥락: 실제 사용률이 9.59 unit/h라(위 단계표 unit은 5.4 unit/h 가정) S6·S7·S5·S9c·S9가 약 82 unit인데 S3 뒤 남은 것은 약 76 unit(추정, 확인 필요). 하나를 빼야 함.
- 결정: S5를 뺌. 남은 것 S6·S7(약 8 unit) → S9c·S9(약 35 unit).
- 대안: S9+S9c를 빼고 S5를 남김(위 3번 순서·「위험과 대응」의 자르는 순서). 안 고른 이유: ① S9는 S9c와 비교하므로 S5 없이 해석됨 ② S9c가 schedule·데이터가 같은 언어 LoRA epoch 7이라 「학습이 zero-shot보다 나은가」를 근사로 답함 ③ S3에서 프롬프트로는 근거 맞음/「있음」이 0.11~0.12로 안 움직여, 남은 가설(작은 차이를 못 봄)을 직접 시험하는 것은 S9뿐 ④ 기존 LoRA 286쌍 재채점(차이 없음 67·근거 맞음 12·오탐 48)이 S2(70·11·59)와 비슷해, S5는 깨끗한 데이터로 다시 확인하는 성격이 큼.
- 결과: 알아낼 질문 2의 「epoch 축소」(epoch 7 대 20)는 답하지 못함. 「학습 효과」는 정식 control이 아닌 S9c 기준 근사값.

## 위험과 대응

- **같은 286쌍을 보며 방법을 고르면 성적이 부풀어 보임** → 모두 탐색 결과로 표기, epoch는 고르지 않고 미리 정함(S5는 7·20 둘 다 보고, S9는 7).
- **현재 "근거 맞음"은 방향·개수 틀려도 맞음** → 지표를 (가)·(나)로 나눔.
- **Colab 중단·OOM** → attempt 폴더로 재실행, resume는 구현하지 않고 여유분 사용.
- **Vision LoRA가 의도한 층에 안 붙음**(vision attention은 `qkv`·`proj`) → target을 `visual.blocks.*.attn.{qkv,proj}` + 언어 attention으로 고정하고 trainable 이름 검사.
- **GPU 15시간 초과** → 아래 단계부터 자름(S9+S9c → S7 → S6 …). 2026-12-05에 unit이 모자라 S5를 먼저 뺐습니다(「unit이 모자라면 하는 순서」의 결정).
