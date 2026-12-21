# Claude 인수인계서 · 웹툰 작화 오류 판정 LoRA (2026-11-29)

2026-11-29 15시 KST 기준 시점 기록입니다. 파일·코드 상태가 이 문서와 다르면 실제 파일과 실행 결과를 믿으세요. 이전 인수인계서는 [2026-11-28판](task_22_claude_handoff_2026-11-28.md)입니다. 이 문서는 그 뒤 일어난 일만 다룹니다.

- 프로젝트: `/Users/a/capstone-webtoon`
- Issue: #22(할 일 묶음 #18)
- 목표: 두 컷 사이의 **좌우·생성소멸 오류**를 찾으면서 정상 오탐을 줄이는 것

## 1. 지금 어디까지 왔나

| 순서 | 한 일 | 상태 |
|---|---|---|
| 1 | 팀원 신규 업로드(3작품 수정 xlsx와 소녀의세계 새 형식) 감사 | 완료 |
| 2 | box 지정과 SFT bundle 생성: train 422 / validation 16 | 완료 |
| 3 | Colab token 검사: 438건, truncation 없음, 기존 86/86 재현 | 완료 |
| 4 | train 422로 control·sheet 두 arm 학습(G4), validation 재채점 | 완료 · **approve 전 잠정치** |
| 5 | 결과 보고서와 누적 보고서 2곳 갱신 | 완료 · **미커밋** |
| 6 | 팀원 회신 대기: 검토 대기 10사례, 동일 인물 불확실 10사례 | 대기 |

### 최신 결과 (validation 16쌍, epoch 20 raw 출력)

| 모델 | train | 구조 정답 | 같은 인물 정상 오탐 | 다른 인물 오탐 | 좌우 recall | 생성소멸 recall |
|---|---|---:|---:|---:|---:|---:|
| 시트 없음 | 70 | 8/16 | 3/3 | 1/1 | 8/10 | 1/2 |
| 시트 없음 | 422 | 9/16 | 1/3 | 1/1 | 6/10 | 1/2 |
| 시트 포함 | 70 | 10/16 | 1/3 | 1/1 | 8/10 | 1/2 |
| 시트 포함 | 422 | 9/16 | 1/3 | 1/1 | **9/10** | **2/2** |

- **지표 정의**
  - recall은 종류만 맞힌 수입니다.
  - 구조 정답은 같은인물·차이·종류·부위·소품 다섯 항목이 모두 맞아야 1점입니다.
- **시트 포함 train422에서 recall과 구조 정답이 갈린 이유:** 종류는 맞혔지만 부위·소품을 틀린 사례가 4건 있습니다(r37, r45, r47, r111). r37은 train70 때도 틀렸고 나머지 셋은 새로 생겼습니다. 그래서 recall은 올랐는데 구조 정답은 내려갔습니다.
- **시트 없음 train422:** 좌우 오류 3건을 생성소멸로 잘못 답했습니다. 새로 넣은 합성 생성소멸 데이터의 영향으로 보입니다(추론).
- **남은 오탐:** 두 모델 모두 fp_c24(같은 인물 정상)를 좌우 오류로 답합니다. fp_c20(다른 인물)은 같은 인물로 판단합니다.
- **비교의 한계:** train70과 비교하면 바뀐 변수가 두 개입니다. train 데이터(70 → 422)와 GPU(A100 → G4)입니다. 데이터 효과만 따로 떼어 말할 수 없습니다.
- 상세: [결과 보고서](task_22_stage3_synth_train_result.md) · [누적 보고서](task_22_stage3_experiment_history.md) · [데이터 감사 run2 절](task_22_stage3_synth_data_audit.md)

## 2. 데이터 현황 (run2, 2026-11-29)

- **기준 xlsx**
  - 3작품: `합성오류_목록_소녀의세계추가.xlsx`
  - 소녀의세계: `합성오류_목록_소녀의세계_수정본.xlsx`(S132~S215)
- **누적 메모 판정 규칙:** 최신 기록이 맨 위에 있습니다. 문맥 재검수가 없으면 '위치 확인' 열로 판정합니다.
  - 승인 완료이고 별도 미수정 근거가 있으면 적합
  - 검토 대기·재승인 대기이면 보류
  - 승인 표기가 없으면 보류
- **학습에 들어간 수량**
  - 3작품: 학습 가능 106사례, box 단계 제외 5 → 101사례
  - 소녀의세계: 학습 가능 80사례, box 단계 제외 5 → 75사례
  - 합성 352쌍(오류 176·정상 176)과 기존 70쌍을 합쳐 train 422입니다. validation 16은 바꾸지 않았습니다.
- **소녀의세계 오류 컷은 정리본을 씁니다.** 정상 컷 위에 수정 영역(+4px)만 오류 이미지에서 복사합니다. 수정 영역 밖의 저진폭 잡음(최대 3~19)이 모델의 지름길이 되는 것을 막기 위해서입니다. 구현은 `task22/audit_girl_v1.py`에 있습니다.
- **못 쓰는 39사례: 팀원 확인 필요**
  - 검토 대기·재승인 대기 10: S023, S025, S036, S044, S051, S054, S076, S085, S109, S127(뒤 셋은 기존 학습 가능에서 내려옴)
  - 판정 보류·재작업 13: S011, S013, S022, S024, S027, S029, S030, S031, S047, S052, S053, S075, S080
  - 승인 표기 없음 2: S062, S066
  - **동일 인물 불확실 10:** S004, S007, S099, S114, S121, S148, S159, S161, S171, S188. 사용자도 판단하기 어렵다고 해서 팀원에게 넘겼습니다. 확인 페이지는 `outputs/drive_watch/run2/identity_check.html`입니다.
  - 데이터 문제 2: S214, S215
  - 원본 패널 2: S184, S202
- 팀원 요청 메시지는 이전 대화에서 사용자에게 전달했습니다. 회신이 오면 RUNBOOK 1~3단계(감사 → box·bundle → token 검사)를 다시 돌립니다.

## 3. 파일 위치

이 절의 `outputs/`는 `/Users/a/Documents/Codex/2026-11-26/lo/outputs`입니다. `T22`는 `/Users/a/capstone-webtoon/docs/work/working/task22`입니다.

| 목적 | 위치 |
|---|---|
| 신규 데이터 처리 절차 | `outputs/drive_watch/RUNBOOK.md`(0~3단계, 「학습 후속 확인」) · 상태 `state.json`(next_k 3) |
| 감사 결과 | `outputs/synth_audit_run2/`(3작품 원감사), `synth_audit_v3/manifest_ready_with_girl.jsonl`(372행), `girl_audit_v1/` |
| SFT bundle | `outputs/sft_synth_v2/`, 시트용 `sft_sheet_synth_v2/`, token 검사 결과 `sft_synth_v2_token_check/summary.json` |
| box 지정 | `T22/synth_box_assignments_v2.json`(186건), `T22/synth_box_assignments_girl_v1.json`(80건) |
| 최신 학습 결과 | `outputs/sheet_synth_train_v2e/{control,sheet}/`(adapter_epoch20, run.json, training_steps.jsonl, validation/answers.jsonl), 로컬 재채점 `scores_local.json` |
| 학습 launcher 생성기 | `outputs/drive_watch/tools/prepare_train_launch.py` |
| 채점 코드 | `T22/lora_experiment_core.py`(`score_predictions`, 패키지와 sha256 b2ff03af… 일치) |
| Drive | `capstone_colab/task22_lora_sft_v1/`: `diagnostics/sheet_synth_train_v2{b..e}/`, `runs/sheet_synth_train_v2e/` |
| Colab | [실험 notebook](https://colab.research.google.com/drive/1g6HmXaGZCH355lPY6xeShFJB0MvZYMxA) |

Colab 노트북 세부 사항입니다.
- 셀 9: `%run …/sheet_synth_train_v2e/notebook_cell.py`
- 셀 10: 진단과 lm-format-enforcer 강제 재설치
- 런타임 유형은 G4로 저장돼 있습니다.

## 4. 운영 조건과 함정

- **GPU는 필요할 때만 연결하고, 끝나면 해제합니다**(사용자 지시).
  - launcher는 끝나면 `runtime.unassign()`을 호출합니다.
  - 11/29 15:07에 노트북 상태가 '다시 연결'인 것을 확인했습니다(해제됨).
  - 시도 순서는 A100 → H100 → G4입니다. 11/29 새벽에는 셋 다 배정되지 않았고, 낮에는 G4가 배정됐습니다.
  - T4·L4가 배정되면 바로 삭제합니다.
- **G4(RTX PRO 6000 Blackwell, 96GB)는 빠릅니다.** arm당 2,120 update에 약 1시간이 걸렸습니다. `run_synth_train.py`와 launcher의 GPU 허용 목록에 'RTX PRO 6000'을 추가했습니다.
- **패키지 버전이 맞지 않으면 학습 전에 실패합니다.** v2b~v2d가 이 문제로 실패했습니다.
  - 원인: 새 런타임에 PyPI lm-format-enforcer 0.11.3이 깔리는데, transformers 5.x와 호환되지 않습니다(`PreTrainedTokenizerBase` ImportError).
  - 해결: GitHub 커밋 817f944 zip을 `--force-reinstall --no-deps`로 설치합니다.
  - 고정 버전: transformers 5.22.2, peft 0.22.0, accelerate 1.15.0, pillow 11.3.0, jsonschema 4.26.0.
  - 로컬 `prepare_train_launch.py`에는 이 설치 과정이 들어 있습니다. 다만 v2e Drive 패키지에는 없어서 이번 런타임에서는 셀 10으로 수동 설치했습니다. 다음 launcher를 새로 만들면 자동으로 들어갑니다.
  - 설치 단계는 try 밖에 있습니다. 그래서 설치가 실패해도 GPU가 해제되지 않으니, 실패하면 직접 해제해야 합니다.
- **브라우저는 Aside를 씁니다.**
  - `aside exec`(agent)는 11/29 OAuth 401로 실패했습니다. 대신 `aside repl`에서 Playwright로 직접 조작했습니다(`attachBrowserTab`, `.cell` 선택, `colab-run-button` 클릭, frames 출력 읽기).
  - Colab 탭 id `9474CB04DEB6E968EE6C8AECCD15F8B4`는 그 세션 기준입니다. 새 세션에서 다시 확인하세요.
  - claude.ai·Google 로그인 탭은 건드리지 않습니다.
  - **Drive 권한 팝업은 사용자가 직접 승인합니다.**
- **오래된 백그라운드 작업에 주의하세요.** 11/29에 v2b용 `aside exec` 작업이 몇 시간째 살아 있었습니다. 이 작업은 GPU에 연결해 학습을 시작하도록 지시된 상태였습니다. 새 세션에서는 `pgrep -fl "aside exec"`로 남은 작업이 있는지 확인하세요.
- **예약 작업은 없습니다**(CronList 확인).
- **그 밖의 함정**
  - Drive에서 상대경로로 파일을 쓰면 `webtoon_data/`에 파일이 생깁니다. 임시 파일은 scratchpad에 쓰세요.
  - 3작품 감사는 Drive 원고 약 7.6GB를 받느라 첫 실행에 약 45분 걸렸습니다.
  - schema ValidationError 메시지가 실제 원인과 다르게 나올 수 있습니다. 이번 실제 원인은 소품명 24자 초과였고, `prop_short_names`로 해결했습니다.
  - 로컬 HTML은 브라우저가 file://을 열지 못합니다. `python3 -m http.server`로 열고 확인 후 종료하세요.
- **승인 상태:** 팀원 PR approve 전에 학습을 시작했습니다(시간 제약, 담당자 결정 2026-11-28). 그래서 결과는 모두 **잠정치**로 표기합니다.

## 5. Git

- **작업 트리:** 브랜치 `docs/t44-baseline`(HEAD `dce7447`)입니다. 팀이 수정한 tracked 파일 6개가 있으니 건드리지 않습니다.
  - `.gitignore`
  - `end2end/`의 `make_pair_check.py`·`make_pairs.py`·`pair_check_page.html`·`pairs_summary.json`
  - `testset/real_44_testset.json`
- **task 22 커밋 위치:** 체크아웃하지 않은 `feat/task22-lora-sft` 브랜치입니다(HEAD `8222579`, push 안 함). 작업 트리를 바꾸지 않고 임시 index로 커밋해 왔습니다.

  ```bash
  export GIT_INDEX_FILE=<scratchpad>/idx && git read-tree feat/task22-lora-sft && git add <파일들> && T=$(git write-tree) && C=$(git commit-tree $T -p feat/task22-lora-sft -m "<메시지>") && git update-ref refs/heads/feat/task22-lora-sft $C
  ```

  커밋 전에는 `git diff --cached`를 같은 GIT_INDEX_FILE로 실행해 이번 변경만 들어갔는지 확인합니다.
- **미커밋 목록**(feat 브랜치 기준, 사용자 진행 신호를 받고 커밋)
  - 코드: `task22/audit_synth_v1.py`(--xlsx, --latest-record), 새 파일 `task22/audit_girl_v1.py`·`task22/make_identity_check.py`, `task22/run_synth_train.py`(RTX PRO 6000 허용)
  - 데이터: 새 파일 `task22/synth_box_assignments_v2.json`·`task22/synth_box_assignments_girl_v1.json`
  - 문서: `task_22_stage3_synth_data_audit.md`(run2 절), 새 파일 `task_22_stage3_synth_train_result.md`, `task_22_stage3_experiment_history.md`(train422 절), 이 인수인계서와 새 프롬프트
  - 커밋 단위는 atomic으로 나눕니다(예: 감사 코드 / box 파일 / 결과 문서).
- **커밋에서 빼는 것:** 다른 세션이 만든 `task22/data/synthetic_intake_2026-11-28/`, `task_22_synthetic_intake_2026-11-28.md`(작성 주체 확인 필요)
- **push·PR·merge·Issue close는 사용자가 지시할 때만** 합니다. PR 시 `/security-review`를 돌립니다. 커밋 메시지는 한국어 + conventional prefix, Co-Authored-By 없이 씁니다.
- 레포 루트 `handoff.md`는 커밋하지 않는 시점 기록입니다. 커밋 직후 갱신합니다.

## 6. 다음 후보 (결정은 사용자)

일정 기준은 [12/2 일정표](../orders/20261202_일정표.md)입니다. 12/2(수) 교수님 미팅, 12/1(화) 주간 문서 마감입니다. 일정표 순위는 1 기준선·base, 2 +B(인물 기준 좌우), 3 +A(시트), 4 +A+B, 5 AI Hub, 6 손 라벨이고, 밀리면 뒤에서부터 뺍니다.

1. **미커밋 변경 커밋:** 사용자 신호가 있을 때 합니다.
2. **팀원 회신 반영:** 승인된 사례만큼 train을 늘리고 같은 조건으로 재학습합니다. 이때 GPU도 G4로 맞추면 데이터 효과만 비교할 수 있습니다.
3. **시험셋 평가:** 44교시(실제 오류)와 히어로킬러(합성)에서 train422 두 모델을 평가합니다. 이 시험셋으로 LoRA 모델을 평가했는지는 **확인 필요**입니다.
4. **GPU 변수 분리:** train70을 G4에서 다시 학습할지 결정이 필요합니다(약 20분 예상, 추론).
5. **B 실험**(인물 신체 기준 좌우 label): 아직 시작하지 않았습니다. [B label 조사](task_22_stage3_side_label_search.md)
