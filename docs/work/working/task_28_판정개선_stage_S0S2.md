# task_28 단계 S0·S2 보고서 (잠정치)

- Issue: #28
- 계획서: `docs/work/plans/task_28_판정개선_plan.md` (S0 GPU smoke, S2 zero-shot 기준선)
- 승인: 팀원 approve 전 잠정치(계획서 「승인」 줄). 판정(근거 hit)은 Claude가 글만 보고 한 것이고 사람 확인이 아닙니다.

## 한 일

- Drive `diagnostics/t28_s0s2_v3` launcher를 Colab A100에서 실행(2026-12-05 00:37~01:30 KST). A100은 15번째 시도에 잡힘(앞 14번은 L4·T4 대체 연결 → 삭제).
- S0 smoke 4개, S2 zero-shot 286쌍, 재현 42쌍(fold별 14).
- S2 채점: `score_fold3.py --judge judge_base_v1.json --judge judge_s2_v1.json --expect-n 286 --out s2_scores.json`. 새 「있음」 답 40개는 `src/fold3/judge_s2_v1.json`에 판정(judge_base_v1과 같은 rule).
- 같은 286쌍의 LoRA 결과(`fold3_scores_v3.json`, fold3_base_v1 r8·20 epoch)와 쌍별 비교.
- S0에서 찾은 버그를 소스에서 고침(아래 「남은 문제」 1).
- 고친 평가기로 S0 평가 smoke 3개만 다시 돌림: Drive `diagnostics/t28_s0_v4`(2026-12-05 02:07~02:11 KST, 같은 A100 세션). 학습은 다시 하지 않고 v3에서 만든 smoke adapter를 그대로 씀.

## 검증 결과

- 완료 기준을 충족했는가: **S2 충족, S0도 v4 재실행으로 충족.** v3는 `LAUNCH_INCOMPLETE`, v4는 `LAUNCH_DONE`(확인).
- 근거 (`runs/t28_s0s2_v3/LAUNCH_STATUS.json`, `runs/t28_s0_v4/LAUNCH_STATUS.json`, 확인):

| 항목 | 결과 |
|---|---|
| S0 zero-shot 평가기 smoke | 통과(1/1 ok) |
| S0 학습기 smoke lang (학습→저장→재로딩→1쌍) | 통과(v3), v4 평가 재실행도 통과 |
| S0 학습기 smoke lang_visual | 학습 통과(grad language 1.13·visual 2.19, peak VRAM 21.3 GiB). 평가는 v3 실패 → **v4 통과** |
| S0 학습기 smoke lang_visual_vlr0 (S9c) | 학습 통과. 평가는 v3 실패(같은 원인) → **v4 통과** |

v4 평가 smoke 세부 (`runs/t28_s0_v4/s0_eval_smoke_<scope>/attempt1/run.json`, 확인):

| scope | config 비교 | adapter digest = 학습 기록 | validation 재현 | 답 | runner sha |
|---|---|---|---|---|---|
| lang | 통과 | 같음 `7cec0bd9…` | 1쌍, 판정 칸·입력 같음 | 1/1 ok | `195a9c6f…` |
| lang_visual (visual LR 1e-4) | 통과 | 같음 `7503a1a9…` | 1쌍, 같음 | 1/1 ok | `195a9c6f…` |
| lang_visual_vlr0 (visual LR 0) | 통과 | 같음 `7503a1a9…` | 1쌍, 같음 | 1/1 ok | `195a9c6f…` |

- runner sha `195a9c6f…`는 레포 `src/fold3/run_fold_eval.py`(고친 판)와 같습니다. 세 run 모두 학습 run.json sha도 기록과 같고, prompt hash는 정본 `59e0ea13…`입니다.
| S2 답 수 | A 89 · B 96 · C 101 = 286, key 집합 = 평가 metadata, invalid 0 |
| S2 재현 42쌍 | 판정 5개 필드 42/42 같음, 답 글자까지 42/42 같음 |
| prompt hash | 세 fold 모두 정본 `59e0ea13…` |

### S2 점수 (286쌍, 오류 111 · 차이 없음 175)

| 단계 | S2 zero-shot tp/111 | P | R | LoRA tp/111 | P | R | 쌍별: S2만 / LoRA만 / 둘 다 | sign test p |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 있음 | 40 | 0.404 | 0.360 | 44 | 0.478 | 0.396 | 23 / 27 / 17 | 0.67 |
| 종류 | 20 | 0.202 | 0.180 | 32 | 0.348 | 0.288 | 15 / 27 / 5 | 0.09 |
| 종류·부위 | 12 | 0.121 | 0.108 | 21 | 0.228 | 0.189 | 10 / 19 / 2 | 0.14 |
| **근거** | **11** | 0.111 | 0.099 | **12** | 0.130 | 0.108 | 9 / 10 / 2 | 1.00 |
| 근거_애매포함 | 16 | 0.162 | 0.144 | 17 | 0.185 | 0.153 | 14 / 15 / 2 | 1.00 |
| 정상 오탐 | 59/175 (34%) | | | 48/175 (27%) | | | 38 / 27 / 21 | 0.22 |

- 「있음」 답 수: S2 99, LoRA 92. (확인)
- 오류 쌍 답 분포: S2 = 있음 40 / 차이 없음 70(63%) / 다른 인물 1. LoRA(계획서 S1 286쌍) = 차이 없음 67(60%) / 다른 인물 0. (확인)

### 실제 오류 17 · 합성 94로 나누면

| | 있음 S2 / LoRA | 근거 S2 / LoRA |
|---|---|---|
| 실제 오류 17 | 13 / 2 | 7 / 0 |
| 합성 오류 94 | 27 / 42 | 4 / 12 |

- S2 근거 hit 11개 = 사신소년 2부 실제 6 + 사신소년 1부 실제 1 + 소녀의 세계 합성 3 + 히어로킬러 합성 1. 실제 오류 7개는 모두 사신소년, 대부분 「검을 잡은 손 좌우」입니다. (확인)

## 해석 (추론)

1. **근거 수준 합계는 zero-shot과 LoRA가 같습니다(11 vs 12, 맞힌 쌍이 2개만 겹침).** 지금 쌍 수로는 둘 사이 차이를 말할 수 없습니다.
2. **맞히는 쌍의 종류가 다릅니다.** LoRA는 합성 오류를 더 맞히고(12 vs 4) 실제 오류는 0/17입니다. zero-shot은 실제 오류 7/17을 맞히지만 한 작품·한 유형(검 쥔 손)에 몰려 있어 일반화된 능력으로 보기 어렵습니다.
3. **「차이 없음」 기본값은 LoRA 학습 때문만은 아닙니다.** zero-shot도 오류 쌍의 63%에 「차이 없음」이라고 답합니다(LoRA 60%). S1 프롬프트 후보 1(「없음」 쪽 사전 문장을 중립으로)의 겨냥은 zero-shot에도 맞습니다.
4. zero-shot은 오탐이 더 많고(34% vs 27%, p=0.22), 「있음」 답의 상당수가 엉뚱한 근거(손 위치·머리 방향·표정 등 막연한 좌우)입니다.

## 실험 기록

- 모델과 버전: Qwen/Qwen3-VL-8B-Instruct rev `0c351dd01ed8`, adapter 없음, bf16, greedy + JSON 제약(lm-format-enforcer 0.11.3 @817f944), max_new_tokens 1024
- 환경: torch 2.14.1+cu130, transformers 5.22.2, peft 0.22.0, accelerate 1.15.0. GPU `NVIDIA A100-SXM4-40GB`
- 실행 횟수: 286쌍 1회 + 재현 42쌍 1회. S2 소요 약 36분(C 12.4분, A 10.6분, B 12.4분)
- 실제로 넣은 프롬프트: 정본 `src/task22/judge_v4.txt` + ROLE_NOTE(bundle control 입력 그대로), prompt_sha256 `59e0ea131136ea196f3155ca4a15e86bb21eb6eeb5d94c48131e4883935fb9b0`
- 출력 위치: Drive `capstone_colab/task22_lora_sft_v1/runs/t28_s0s2_v3/` (`S2_zeroshot/<F>/t44_v4_nosheet/answers.jsonl`, `LAUNCH_STATUS.json`). 답 sha256 A `3c53446e…` · B `50d2eb07…` · C `125868a5…`
- 채점: `src/fold3/s2_scores.json`, 판정 `src/fold3/judge_s2_v1.json`(40개: hit 11, ambiguous 5, 나머지 false)
- v4 평가 smoke: 패키지 `src/fold3/prepare_task28_smoke_v4.py`로 만듦(manifest sha `f437eefb…`, launch sha `8af3468e…`). 같은 모델·환경·GPU, smoke 1쌍(`smoke_ids_C.json`)을 scope마다 1회. 각 약 1분. 출력 `runs/t28_s0_v4/`

## 남은 문제·확인 필요

1. **v3 패키지 버그(고침, A100에서 확인).** `run_fold_eval.py`의 `VARIABLE_KEYS`에 `visual_learning_rate`가 빠져, trainer v3가 lang_visual config에 넣는 이 키 때문에 config 비교(115행 assert)에서 adapter를 거부했습니다. `src/fold3/run_fold_eval.py`에 키를 넣어 고쳤고, v4에서 lang_visual·vlr0 adapter가 config 비교·digest·validation 재현을 모두 통과했습니다(확인). v3 패키지 파일은 그대로 둠. **S6·S9에서는 v3 패키지가 아니라 고친 평가기를 써야 합니다.**
   - **이 smoke가 확인하지 못한 것:** lang_visual과 vlr0 smoke adapter는 파일 sha(`bf1d3e04…`)와 digest가 같습니다. warmup 첫 update의 LR이 0이라 1 step smoke에서는 weight가 안 바뀌기 때문입니다. 그래서 **vision LoRA가 visual LR 0에서 실제로 얼어 있는지(S9c의 핵심)는 이 smoke로 확인되지 않았습니다.** 세 scope의 답이 글자까지 같은 것도 같은 이유입니다(추론). 학습기에는 visual LR 0일 때 vision LoRA digest가 처음과 같은지 보는 assert가 있습니다(`src/fold3/run_fold_train.py` 240·258행). 이 검사가 실제로 의미 있게 도는 것은 첫 update 뒤 weight가 바뀌는 실제 S9c 학습 run에서입니다.
2. 이번 A100은 40GB입니다. LoRA 결과(fold3_base_v1)가 어떤 A100에서 나왔는지는 이 보고서에서 확인하지 않았습니다(확인 필요). zero-shot과 LoRA 비교는 조건 차이가 크므로 GPU 차이가 결론을 바꿀 가능성은 낮다고 봅니다(추론).
3. 판정 40개는 Claude가 글만 보고 한 것입니다. ambiguous 5개(`judge_s2_v1.json`의 note)는 사람이 그림으로 확인하면 hit가 바뀔 수 있습니다.
4. S2b ②·③(S2 답에 S1 분석 다시 돌리기, S3 후보 고치기)은 하지 않았습니다. ①(재현 비교)은 위 표로 끝났습니다.

## 다음 단계 제안

- **진행(S2b ②·③ → S3)**: zero-shot도 「차이 없음」이 63%라 S3 후보 1의 겨냥이 유효합니다. S2b는 GPU가 필요 없습니다.
- S0 평가 경로는 v4로 막힘이 풀렸으므로 S6·S9를 막는 코드 문제는 지금 알려진 것이 없습니다. 다만 vision freeze는 위 「남은 문제」 1처럼 실제 학습 run에서 확인해야 합니다.
- 결정은 담당자가 합니다.
