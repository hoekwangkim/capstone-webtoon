# Claude 인수인계서 · 웹툰 작화 오류 판정 LoRA

2026-11-28 KST 기준. 프로젝트는 `/Users/a/capstone-webtoon`, 작업은 Issue #22입니다. 목표는 웹툰 두 컷 사이의 **좌우 오류와 생성소멸 오류**를 찾아내면서 정상 오탐을 줄이는 것입니다. 최신 완료 작업은 **시트 포함 train 70 모델의 고정 threshold 평가**입니다. 전체 실험 순서와 수치는 [누적 보고서](task_22_stage3_experiment_history.md)에 있습니다.

## 이어받을 지점

같은 초기화·학습량으로 비교했을 때 시트 포함 모델은 대조군이 틀린 정상 3쌍 중 2쌍을 바로잡았습니다. 남은 정상 오탐은 시트가 없는 카이만 pair `fp_c24`입니다. 이 모델에 예전 threshold를 적용하자 해당 오탐은 남고 실제 좌우 오류 3건이 추가로 누락됐습니다. 아래 값은 모두 **같은 개발 validation 16쌍**에서 측정했습니다. (원시 결과 확인)

| 모델·판정 조건 | 구조 정답 | 같은 인물 정상 오탐 | 좌우 recall | 생성소멸 recall |
|---|---:|---:|---:|---:|
| 과거 두 컷 모델 · 원래 prompt · 종류별 threshold | 11/16 | 1/3 | 9/10 | 1/2 |
| 새 대조군 · 공통 안내문 · 시트 없음 · raw | 8/16 | 3/3 | 8/10 | 1/2 |
| 새 시트 학습 모델 · 공통 안내문 · raw | 10/16 | 1/3 | 8/10 | 1/2 |
| 같은 시트 모델 · 좌우 4.44 / 생성소멸 1.69 | 8/16 | 1/3 | 5/10 | 1/2 |

시트 학습 효과를 비교할 때는 두 번째와 세 번째 행을 사용합니다. 두 모델은 Qwen3-VL-8B-Instruct와 초기 LoRA 가중치가 같고, train 70쌍을 같은 순서로 각각 20 epoch, 360 update 학습했습니다. 각 모델이 validation 16쌍 전체에 대해 새로 생성한 답을 재채점했습니다. 세 번째와 네 번째 행은 하나의 checkpoint에서 후처리만 바꾼 비교입니다. 구조 정답은 같은인물·차이·종류·부위·소품 다섯 field의 허용 정답 일치입니다. 정상 오탐의 분모 3건은 같은 인물 정상이며, 다른 인물 1건은 별도로 집계합니다.

최신 실험에서 `fp_c24`의 좌우 오류 margin은 **5.375**로 4.44를 넘었습니다. 다른 인물 오탐은 1/1에서 0/1로 줄었고, 좌우 정답 r37·r45·r62/63이 보류됐습니다. 시트 학습 모델의 후속 비교 기준으로는 raw 답을 보존하세요. 전체 모델의 최종 선정과 독립 시험 성능은 별도의 판단입니다. [두 모델 학습 비교](task_22_stage3_sheet_train70_result.md) · [고정 threshold 결과](task_22_stage3_sheet70_threshold.md)

## 데이터와 검수

- 기본 단위는 기준 컷과 검사 컷의 인물 pair입니다. 두 이미지의 빨간 box가 대상을 지정합니다. 검수된 이미지 pair와 사람 정답 JSON으로 SFT를 학습했습니다. 현재 70/16 수치는 대상 pair 판정 실험에 해당합니다.
- 고정 SFT는 train 70쌍과 validation 16쌍입니다. 보류 annotation 3건을 제외하고 원본에서 파생된 입력을 group으로 묶었습니다. Validation은 7개 group에서 좌우 10, 생성소멸 2, 같은 인물 정상 3, 다른 인물 1입니다. 여러 실험에서 반복 사용했습니다.
- 기존 정상 검수 30쌍은 좌우·생성소멸 범위까지 사람이 확인했다고 사용자가 명시했습니다. 시트 자체도 사람이 검수했습니다. 이후 정상 pair와 시트 인물의 **연결**은 assistant가 기준 컷을 눈으로 대조한 결과이며 manifest에 출처를 구분했습니다.
- 시트 학습 입력은 train 44/70쌍에 세 번째 이미지를 제공합니다. 좌우 26, 생성소멸 5, 같은 인물 정상 12, 다른 인물 1입니다. Validation은 9/16쌍에 시트를 제공합니다. 미연결 사례는 두 컷 입력으로 평가합니다. 사용 시트 13장 중 6장에서 validation 출처 자산을 제거했습니다. [시트 입력 준비 보고서](task_22_stage3_sheet_sft_preparation.md)
- 44교시는 실제 오류 시험용, 히어로킬러는 합성 고정 시험용으로 예약했습니다. 44교시 v4-json1의 기존 실행 기록에는 63/63 JSON/EOS 성공이 남아 있습니다. 원시 답의 독립 검증 및 baseline 확정 보고 완료 여부는 해당 run과 보고서에서 별도 확인해야 합니다. [시험 데이터 분할 결정](../../tech/ADR_데이터_분할.md) · [고정 시험 실행 metadata 확인 기록](task_22_stage3_attempt.md)

## 어떤 실험을 거쳤는가

| 단계 | 끝낸 작업과 얻은 결과 |
|---|---|
| 시트 없는 LoRA | Base → 최초 LoRA → 판단 field loss ×5 → class-balanced loss → 20 epoch 순으로 확인했습니다. 두 컷 train 12 overfitting은 12/12, train 70 장기 학습은 train 70/70·validation raw 9/16이었습니다. |
| 오탐 진단 | Target crop에서 개선되지 않았습니다. 공통 threshold 1.69, 이후 좌우 4.44·생성소멸 1.69에서 정상 오탐이 3→2→1건으로 줄었습니다. 좌우 2차 검증은 좌우 recall 0/10으로 떨어져 미채택했습니다. |
| 동결 모델에 시트 추가 | 같은 9쌍에서 고정 threshold 후 구조 정답이 7/9→1/9였습니다. 시트의 역할 안내문만 바꾸자 raw 좌우 recall이 4/7→5/7로 한 건 회복됐습니다. |
| 시트 포함 SFT | 정상에도 시트를 연결하고 누수를 점검했습니다. 시트 포함 train 12 overfitting은 학습 전 0/12 → 30 update 6/12 → 60 update 12/12였습니다. 이 adapter는 암기 진단용입니다. |
| Train 70 재학습 및 threshold | 위 표의 새 대조군과 시트 포함 모델을 각각 처음부터 학습했습니다. 이후 시트 포함 모델의 경고 12건에 대해 후보 likelihood를 새로 계산해 고정 threshold를 검증했습니다. |

## 파일을 찾는 방법

**소스·계획·보고서는** `/Users/a/capstone-webtoon`에 있습니다. **큰 데이터·adapter·원시 답은** `/Users/a/Documents/Codex/2026-11-26/lo/outputs`에 있습니다. 아래 `outputs/`는 이 두 번째 경로를 뜻합니다. Git clone만으로 복원할 때는 미커밋 소스와 별도 산출물도 필요합니다.

| 목적 | 파일 또는 디렉터리 |
|---|---|
| 프로젝트 규칙·계획 | 레포 루트 `AGENTS.md`, `CLAUDE.md`, [task 22 계획](../plans/task_22_plan.md) |
| 데이터·검수 출처 확인 | `outputs/sft_v1/`, `outputs/sft_sheet_v1/connections.json`, `sheet_provenance.json`, `protocol.json` |
| 학습 모델·재현 조건 | `outputs/sheet_train70_v1/{control,sheet}/adapter_epoch20/` 및 각 arm의 `run.json`, `training_steps.jsonl`, `validation/answers.jsonl` |
| 최신 판정 근거 | `outputs/sheet70_threshold_v1/decisions.json`, `likelihoods.jsonl`, `result.json`, `report.md` |
| 구현 | 레포 `docs/work/working/task22/`의 `sheet_sft_core.py`, `run_sheet_train70.py`, `run_sheet70_threshold.py`, `apply_class_threshold.py` |
| Drive·Colab | Colab mount 기준 `/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1/runs/` 아래 `sft_sheet_train70_v1`, `sheet70_threshold_v1`. [실험 notebook](https://colab.research.google.com/drive/1g6HmXaGZCH355lPY6xeShFJB0MvZYMxA) |
| 오래된 실패·복구 기록 | 레포 루트 `handoff.md` 후반의 시점별 기록. 당시의 “다음 작업”이 최신 완료 결과와 겹치면 최신 결과를 우선합니다. |

## 다음 결정과 운영 조건

1. **바로 가능한 후속 후보**는 저장된 12개 경고의 종류·margin·정답을 표로 대조하는 일입니다. `fp_c24`보다 낮은 점수의 진짜 좌우 오류가 이미 확인됐습니다. 현 score로 두 목표(오탐 감소, recall 유지)를 함께 달성할 수 있는지 GPU 없이 분석할 수 있습니다. 이는 후속 제안입니다.
2. 팀원들이 새 합성 데이터를 제작 중이라고 사용자가 전했습니다. 수량·업로드·라벨 검수는 새 자료 도착 시 확인합니다. B 실험인 **인물 신체 기준 좌우 label 학습**은 별도 과제입니다. 기존 조사에서는 train 31쌍과 validation 5쌍의 두 컷 side 확인, non-LR 14건의 보조 field 처리 규칙이 남았습니다. [B label 조사](task_22_stage3_side_label_search.md)
3. 브라우저는 **Aside**를 사용합니다. 직전 실험 종료 당시 A100 40GB 연결을 확인했습니다. 새 세션에서는 필요할 때 현재 상태를 확인합니다. GPU 작업은 A100/H100 중 먼저 연결되는 장비에서 수행합니다. 미배정 시 10분 뒤 재시도하고, 완료 후 GPU는 유지합니다. 기존 notebook의 셀 5(두 모델 학습)와 셀 6(threshold)는 모두 완료됐습니다.
4. 실제 작업 레포의 브랜치는 `docs/t44-baseline`, 확인한 HEAD는 `dce7447`입니다. 팀 변경과 미커밋 실험 파일이 함께 있습니다. 기존 tracked 수정 6개는 `.gitignore`, `end2end/`의 `make_pair_check.py`·`make_pairs.py`·`pair_check_page.html`·`pairs_summary.json`, `testset/real_44_testset.json`입니다(뒤 두 폴더는 `docs/work/working/` 아래). 인계받을 때 `git status --short`로 상태를 확인하고 기존 변경을 보존합니다. 실험 후에는 상세 보고서와 누적 보고서를 함께 갱신합니다. Commit은 사용자 확인 후, push·PR·merge는 명시적 지시가 있을 때 진행합니다.
