# Train12 overfitting test — 2026-11-27

이 문서는 이번 진단의 조건·관측·검증을 기록합니다. 구현과 다르면 코드를 믿고 원시 기록을 확인합니다.

**사전 목표인 구조 정답 12/12를 달성했습니다.** 학습 전 1/12 → 30 update 3/12 → 60 update 12/12이며, 첫 합격 평가에서 종료했습니다. 각 example을 20회 학습했습니다. 마지막 평가에서 좌우·생성소멸·오류 없음이 각각 4/4이고, 같은 인물 정상 3건의 false positive는 0/3, 다른 인물 1건도 오류 없음으로 처리했습니다. 이는 모두 이번에 학습한 12건의 결과입니다. (소스 확인)

**구조 정답과 근거 문장의 품질은 다릅니다.** `err_31ce0bef965b54fc_r114`는 생성소멸·소품·검붉은 초커를 정확히 출력했지만, `근거`에서는 “초커”를 반복했습니다. JSON/EOS는 유효했으나 설명으로 쓸 수 있는 답이 아닙니다. 근거를 제외한 다섯 field를 채점한다는 사전 기준에 따라 구조 정답으로 계산했습니다. 따라서 전체 답변 품질까지 12/12라고 보고하지 않습니다. 나머지 근거도 별도의 사람 검수 점수를 부여하지 않았습니다. (원시 출력 확인)

이번 설정에서 optimizer·gradient·adapter 갱신이 이루어졌고, 좌우 이외의 정답 구조와 정상 판단도 학습해 재현할 수 있었습니다. 따라서 학습 절차 전체가 작동하지 않는다는 설명은 이 결과와 맞지 않습니다. 다만 이미지 이해가 충분한지, 새 pair에서도 맞힐지는 확인되지 않았습니다. 12건을 암기하는 데 이미지 대신 다른 입력 특징을 이용했을 가능성도 이 실험만으로 배제하지 못합니다. (관측 및 추론)

이전 train70 실험의 실패 원인이 단순히 epoch 부족이었다고 확정하지 않습니다. 이번에는 subset 크기·구성뿐 아니라 학습 길이, dropout, weight decay, learning-rate schedule도 달랐습니다. 다음 실험 후보는 기존 train70과 validation16을 유지한 상태에서 학습량을 늘리며 양쪽의 구조 정답과 정상 false positive·생성소멸 recall을 함께 기록하는 것입니다. 시작 전에 조건과 checkpoint 선택 기준을 고정하고, train에서도 못 맞히는 문제와 train에서는 맞히지만 validation에서 실패하는 문제를 구분해야 합니다. 이번에는 이 후속 실험을 실행하지 않았습니다. (추론)

## 사전에 고정한 진단 조건

- Run: `sft_v1_a100_overfit12_01`, Aside의 기존 NVIDIA A100-SXM4-80GB에서 실행했습니다. 시작 2026-11-27 02:52:29 KST, 완료 2026-11-27 03:00:25 KST입니다.
- 원래 train70 중 좌우4·생성소멸4·없음4를 골랐습니다. 없음4는 같은 인물 정상3과 다른 인물1입니다. 데이터의 작품 분류4개/10group이며, 사신소년1·2부는 별도 분류로 셌습니다. 같은 group의 입력도 있어12개 독립 표본으로 해석하지 않습니다.
- Sample 선택은 정답 종류·identity·작품·group·ID에만 의존하며 이전 model 출력을 참조하지 않았습니다. 동일한 이미지 pair+prompt에서 서로 양립하지 않는 구조 target은 train70 내0건이었습니다. 선택 입력12개는 모두 다릅니다.
- 기존 label, acceptable target, 이미지, red box, prompt, split을 유지했습니다. 보류 row23/24/43은 제외 상태입니다. 정상30의 사람 검수 결과를 그대로 사용했습니다.
- Fresh Qwen/Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, LoRA r8/alpha16, decoder attention q/k/v/o만 학습했습니다. Vision/base 동결, bf16/SDPA, 양자화 없음입니다.
- Field5: 같은인물·차이·종류·부위·소품 값 token5, 나머지 assistant1, prompt/image0을 유지했습니다. 종류별 수가4/4/4이므로 subset 기준 `12/(3×4)` class weight는 전부1입니다.
- LoRA dropout0, weight decay0, batch1×accumulation4, lr1e-4입니다. 첫3update의 lr은1/3·2/3·1배로 올린 뒤 고정했습니다. Seed20261127, 매 pass의12건 순서는 seed+pass로 shuffle했습니다.
- 최대180update(60pass), 30update마다 같은 train12를 정답 없이 생성 평가합니다. 최초 구조 정답12/12에서 중단하고, 미달이면 최고 구조 정답→낮은 train token NLL→빠른 update 순으로 보고합니다.
- Reference→query 이미지 순서, 기존 `judge_v4.txt`, greedy schema-constrained JSON, max_new_tokens1024를 유지했습니다. Generation 입력에는 assistant 정답을 전달하지 않았습니다.
- 구조 정답은 `같은인물·차이·종류·부위·소품`이 하나의 acceptable target과 모두 일치하는 것입니다. 자유 문장인 근거는 포함하지 않습니다. 형식이나 일관성이 잘못된 출력은 오답으로 기록하고,12/12 합격에는 JSON/EOS도 모두 유효해야 합니다.

이 구성은 작은 subset의 암기 가능성을 점검하기 위해 학습 길이·regularization·schedule을 조정한 진단입니다. 이전 validation16 실험과 한 변수 성능 비교로 해석하지 않습니다.

## 결과

- 학습 전 구조 정답: **1/12**.
- 보고 checkpoint: **update60, 구조 정답 12/12**.
- 실제 수행: 60 optimizer update, 240 microbatch, 각 example 20회 노출.
- 종료 사유: `structured_12_of_12`. 목표 달성: `True`.
- 선택 checkpoint의 JSON/EOS: `{'ok': 12}`, identity 일치 12/12.

| 평가 시점 | 각 example 노출 | 구조 정답 | 좌우 구조 정답 | 생성소멸 구조 정답 | 없음 구조 정답 | Train token NLL |
|---|---:|---:|---:|---:|---:|---:|
| 학습 전 | 0 | 1/12 | 0/4 | 0/4 | 1/4 | 1.044949 |
| update30 | 10 | 3/12 | 1/4 | 1/4 | 1/4 | 0.206534 |
| update60 | 20 | 12/12 | 4/4 | 4/4 | 4/4 | 0.016934 |

## 고정한12건과 최종 구조 판정

| ID | 작품 | 정답 종류·소품 | 학습 전 | 선택 checkpoint |
|---|---|---|---|---|
| `err_9378aaa606117284_r113` | 공작님의 아이만 필요합니다 | 좌우 / 브로치 | 오답 | 정답 |
| `err_437bc670bc4375b8_r14` | 복학왕 | 좌우 / 없음 | 오답 | 정답 |
| `err_3442f64b7ff9a32e_r25` | 사신소년_1부 | 좌우 / 칼 | 오답 | 정답 |
| `err_118f48be1401fe98_r40` | 사신소년_2부 | 좌우 / 없음 | 오답 | 정답 |
| `err_31ce0bef965b54fc_r114` | 공작님의 아이만 필요합니다 | 생성소멸 / 검붉은 초커 | 오답 | 정답 |
| `err_3adddc4f41574e49_r12` | 복학왕 | 생성소멸 / 회색 에코백 | 오답 | 정답 |
| `err_4972997b2bf5aa4a_r42` | 사신소년_2부 | 생성소멸 / 검 | 오답 | 정답 |
| `err_57740104cd3f58bb_r13` | 복학왕 | 생성소멸 / 없음 | 오답 | 정답 |
| `fp_c19` | 사신소년_2부 | 없음 / 없음 | 정답 | 정답 |
| `fp_c01` | 복학왕 | 없음 / 없음 | 오답 | 정답 |
| `fp_c14` | 사신소년_1부 | 없음 / 없음 | 오답 | 정답 |
| `fp_c17` | 사신소년_2부 | 없음 / 없음 | 오답 | 정답 |

원시 JSON에는 근거 문장도 보존했습니다. 구조 정답이 맞았다고 근거 문장의 방향·대상 설명까지 검증됐다는 뜻은 아닙니다. 실패가 남은 경우 target 문자열을 model 답에 맞게 수정하거나 정답 alias를 추가하지 않았습니다.

## 검증

- Local·Colab unit test8개: train-only 선택,4/4/4 균형, 동일 입력 상충 제외, 원래 target 보존,12/12 종료 기준, causal shift·mask·field weight gradient를 검사했습니다.
- Dataset checksum, manifest 및 code hash가 일치했습니다. 원래 train/validation 경계를 유지했고 validation/test generation은0회입니다.
- 실제12개 입력의 supervised mask와 field5 token weight가 이전 실험의 동일 example과 일치했습니다. GPU 첫 batch의 weight1 loss와 원래 model loss도 일치했습니다.
- 매 update의 sample ID·순서·lr·exposure를 사전 seed와 다시 대조했습니다. 유한 loss/gradient, 첫 backward의 nonzero gradient와 실제 adapter 갱신을 확인했습니다.
- 학습 전 및 모든 평가 시점의 원시 답을 독립 재채점했습니다. Input image hash와 종료/선택 기준이 일치했습니다.
- Base 동결 설정과 표본 hash를 검증했습니다. 전체 base weight hash 검사는 아닙니다.
- 보존한 모든 adapter tensor digest와 JSON 파일을 검사했습니다. Drive 전송 재시도가 있었다면 `verification.json`의 `archive_transfer_retries`에 기록했습니다.

## 해석 범위

이 결과는 **학습에 사용한12건을 다시 평가한 암기 진단**입니다. Validation/test의 precision·recall이나 논문에 보고할 일반화 성능이 아닙니다. 작은 subset을 외우는 데 성공해도 새로운 이미지의 오류를 올바르게 이해한다는 증거가 되지 않습니다. 실패하더라도 이 설정과 update 상한에서의 실패이며 LoRA나 model 자체의 학습 불가능성을 단정하지 않습니다.

일부 오류 box는 assistant 지정입니다. 기존 label과 box를 그대로 사용했고 별도 사람 검수를 새로 완료했다고 주장하지 않습니다. 진단 adapter는 배포 모델로 승격하지 않습니다.

## 저장 위치

- 사용자용 보고서: `outputs/lora_overfit12_report_2026-11-27.md`.
- 프로젝트 보고서: `docs/work/working/task_22_stage3_overfit12_result.md`.
- 원시 출력·manifest·평가 시점별 adapter·processor·code snapshot: `outputs/lora_overfit12_v1/` 및 ZIP.
- 선택 adapter는 run.json의 selected_checkpoint.adapter를 따릅니다.
- 프로젝트의 작은 기록: `docs/work/working/task22/experiments/sft_v1_a100_overfit12_01/`.
- Aside notebook: https://colab.research.google.com/drive/1g40LQ89uGJaCS-Jp7E5U34EApisTjJBZ 의 cell14. Launcher는 기존 준비 파일을 재사용하므로 fresh-runtime 독립 bootstrap 파일은 아닙니다.
- 기존 data·세 LoRA 실험·tracked 변경6개를 보존했습니다. Commit/push 없음. 사용자의 runtime은 삭제하지 않았습니다.
