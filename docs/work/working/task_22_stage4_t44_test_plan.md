# task #22 stage 4 — 44교시 시험셋 LoRA 채점 조건 고정 (2026-11-29)

> **이 문서는 추론·채점 전에 썼습니다(2026-11-29 23시대 KST, GPU 연결 전).** 이 뒤로 조건을 바꾸지 않습니다. 시험셋 점수를 본 뒤 모델·질문·설정·데이터를 고치지 않습니다(일정표 「고정한 조건」, 담당자 결정 2026-11-29).
> 결과는 팀원 PR approve 전 **잠정치**로 적습니다.

## 무엇을 재는가

- **조건:** 사람이 고른 두 컷과 대상 인물 box를 준 「판정만」 조건입니다. 회차 전체에서 오류를 찾는 pipeline 성능이 아닙니다(`지난_실험_함정.md` 5번).
- **대상:** 44교시 생존 수업 63쌍. 히어로킬러는 이 문서 범위가 아닙니다(같은 두 모델·같은 설정으로 따로 채점).
- **실행 횟수:** 모델마다 1번. 점수를 본 뒤 다시 돌리지 않습니다.

## 모델 2개 (담당자 결정 2026-11-29, 고정)

| 이름 | 일정표 이름 | adapter | `adapter_model.safetensors` sha256 | run.json `final_adapter` |
|---|---|---|---|---|
| control | base(시트 없이 학습) | Drive `capstone_colab/task22_lora_sft_v1/runs/sheet_synth_train_a100_v1/control/adapter_epoch20` | `9981d11a…c2a05c` | `ea2ca26f…f8ef98` |
| sheet | +A(시트를 넣어 학습) | 같은 폴더 `sheet/adapter_epoch20` | `5f1652eb…562b61` | `596e04fe…2d2512d` |

- 둘 다 train 422, epoch 20, A100-SXM4-40GB에서 2026-11-29에 학습했습니다(`task_22_stage3_synth_train_a100_result.md`).
- 로컬 사본(`O/sheet_synth_train_a100_v1/`)과 Drive 파일의 sha256이 같습니다 (확인).
- **threshold를 쓰지 않습니다.** 모델이 낸 JSON 답을 그대로 채점합니다. 예전 threshold 4.44/1.69는 다른 모델용입니다.

## 입력 63쌍

- 파일: `docs/work/working/testset/t44_judge_only.jsonl`(sha256 `eb27e3ba…343543`). 학습 전 기준선이 쓴 입력과 같은 파일입니다 (확인: 기준선 `run.json`의 `input_sha256`).
- 묶음: **error 13**(좌우 6, 생성소멸 7) + **nodiff 39** + **parting 11**(가르마 좌우).
- 위치 단위(`지난_실험_함정.md` 4번)
  - `error|<정답지 줄 번호>`: 정답지의 `normal_cut.png`(기준 컷), `error_cut.png`(검사 컷) 그림 전체. box는 그림 안 xyxy pixel(0부터).
  - `nodiff|n##`, `parting|n##`: 회차 `episode.png`를 세로 `y0`~`y1`(pixel, 0부터)로 자른 조각. box는 조각 안 xyxy pixel.
- 변환 결과: `O/t44_lora_eval_v1/bundle/`(그림 126장, `control/t44.inference.jsonl`, `sheet/t44.inference.jsonl`, `t44.metadata.jsonl`, `summary.json`, `checksums.json`). 생성기 `task22/build_t44_eval_bundle.py`.

### 그림과 질문

| 항목 | 학습 전 기준선 | control·sheet (이번) | 같은가 |
|---|---|---|---|
| 그림 자르기·크기 | 그림당 80만 화소 상한, LANCZOS 축소 | 같음 | **같음.** 126장 모두 기준선 실행이 기록한 pixel hash·크기와 일치 (확인) |
| box | 축소 뒤 빨간(255,40,30) 4px 테두리 | 같음 | 같음 |
| 질문 | `judge_v4.txt` | `judge_v4.txt` + 시트 역할 안내 한 문단(`sheet_sft_core.ROLE_NOTE`) | **다름** |
| 그림 수 | 2장 | 2장(아래 시트 규칙) | 같음 |
| 생성 | greedy, 최대 1024 tokens, lm-format-enforcer schema 제약 | 같음 | 같음 |
| attention 구현 | 지정 안 함 | `sdpa`(학습 때와 같음) | 다름 |
| GPU | A100-SXM4-80GB | A100(배정된 기종을 기록) | 기종 용량이 다를 수 있음 |

- **질문이 다른 이유:** 두 모델은 학습 때 control·sheet 모두 질문 끝에 시트 역할 안내 문단이 붙은 입력으로 배웠습니다. 학습 때와 같은 입력을 주기 위해 그 문단을 그대로 붙입니다. 그래서 기준선과 LoRA 모델의 차이에는 "학습"과 "안내 문단" 두 가지가 섞여 있습니다.
- **학습 입력과 다른 점:** 학습 오류 쌍은 그림에서 대상 주변(view)만 잘라 쓴 것이 있습니다(assistant가 위치를 정함). 시험셋에는 새 위치 지정을 넣지 않으려고 자르지 않고 기준선과 같은 그림을 씁니다.

### 로컬 검사 결과 (2026-11-29, 추론 전)

- 63쌍, 묶음 13/39/11, 오류 종류 6/7: 통과
- box가 그림 안에 있는지(126개): 전부 통과
- 원본 파일 37개를 Drive `캡디_웹툰 테스트/webtoon_data/44교시 생존 수업/`에서 읽음
- **학습 데이터 혼입 없음:** train422 bundle(`O/sft_sheet_synth_v2`, 438건)의 작품은 복학왕·사신소년 1·2부·공작님·하렘·신의 탑·소녀의 세계뿐이고, 44교시 경로·원본 파일 hash·원본 pixel hash·그린 그림 hash가 하나도 겹치지 않습니다. 시트 13장의 출처 회차도 복학왕·사신소년뿐입니다 (확인).

## sheet 모델에 시트를 붙이는 규칙

- **63쌍 모두 시트 없이 2장으로 넣습니다. 시트를 붙이는 쌍은 0개입니다.**
- 이유: 44교시 인물의 캐릭터 시트가 없습니다 (확인).
  - Drive `캡디_웹툰 테스트/sheet/`에는 복학왕 5명, 사신소년 10명 시트만 있습니다.
  - 학습 bundle의 시트 13장도 그 두 작품입니다. 실행기는 그 밖의 작품에서 온 시트를 거부합니다(`sheet_sft_core.forbidden_asset`).
  - 44교시 최서정 시트는 #15에서 만들지 못했습니다(`task_15_캐릭터시트만들기_stage2.md` 「못 한 것」). 일정표 66행의 "44교시 최서정 포함 16명"은 실제 파일과 다릅니다.
- 시트가 없는 쌍을 2장으로 넣는 것은 학습 때와 같은 처리입니다(학습 bundle `protocol.json`의 `missing_sheet: two original images in both arms`).
- 이 규칙은 추론 전에 정했고, 인물과 시트를 사람이나 assistant가 연결한 것이 아니라 시트 파일이 없어서 나온 결과입니다. 사람 검수 대상이 아닙니다.
- **결과 해석:** 두 모델의 입력이 63쌍 모두 같습니다. 44교시에서 control과 sheet의 차이는 adapter뿐입니다. 즉 이번 sheet 점수는 "시트를 넣어 학습한 모델을 시트 없이 쓴 결과"이고, "시트를 보여 주면 좋아지는가"는 44교시로는 잴 수 없습니다.

## 지표

채점기는 `docs/work/working/testset/score_judge_only.py`를 고치지 않고 그대로 씁니다. 기준선도 같은 채점기로 다시 채점해 나란히 적습니다(기준선 재채점: 쌍 단위 TP 3, FP 19, 확인).

- **「있음」의 정의:** 같은인물이 「아니오」가 아니고, 차이가 「있음」이고, 종류가 「없음」이 아닌 답.
- **main = error 13 + nodiff 39 (52쌍)**
  - 쌍 단위: 오류 쌍에 「있음」이면 TP, 차이 없음 쌍에 「있음」이면 FP. recall = TP/13, precision = TP/(TP+FP), F1.
  - 종류까지: 오류 쌍에 정답 종류로 「있음」이면 TP. precision 분모는 모든 「있음」. 부위까지 맞은 수도 적습니다.
  - 종류별: 좌우 /6, 생성소멸 /7.
- **parting 11쌍은 따로** 적습니다. 「있음」 수와 좌우로 답한 수(recall만). 학습 데이터에 없는 하위 유형입니다(`지난_실험_함정.md` 13번).
- **무작위 기준선** 두 가지를 함께 적습니다.
  - 쌍 단위 precision의 우연 수준: 13/52 = 0.25(아무 쌍에나 「있음」이라고 답했을 때 그 쌍이 오류 쌍일 비율).
  - 답 순열 비교값: main 52쌍의 답을 쌍과 무관하게 500번 섞었을 때(seed 20261126) 종류 일치 F1의 평균. `task22/evaluate.py`의 계산이고 기준선 보고서와 같은 방식입니다(기준선 0.1495).
- **형식이 깨진 답:** JSON으로 읽히지 않으면 「있음」이 아닌 것으로 세고 그 수를 따로 적습니다. 다시 돌리지 않습니다.
- 숫자마다 쌍 수와 분자/분모를 붙이고, 오류 13줄은 줄별 답을 표로 냅니다. 13건 중 1건은 recall 약 7.7%p입니다.

## 실행 설정

- 모델: `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd0…`, bf16, 양자화 없음.
- adapter: 학습 때와 같은 LoRA 구조(r 8, alpha 16, q·k·v·o)에 저장된 weight를 넣습니다. 병합하지 않습니다. 넣은 뒤 hash가 학습 `run.json`의 `final_adapter`와 같아야 실행합니다.
- 생성: greedy(`do_sample=False`), `max_new_tokens=1024`, lm-format-enforcer(GitHub `817f944`) + `answer_schema.json`, 연속 공백 1, 항목 순서 고정. 학습 run의 validation 생성과 같은 설정입니다.
- 패키지: transformers 5.22.2, peft 0.22.0, accelerate 1.15.0, pillow 11.3.0, jsonschema 4.26.0, interegular 0.3.3.
- GPU: Colab A100만 허용합니다(아니면 실행기가 멈춤). ~~끝나면 성공·실패와 관계없이 런타임을 해제합니다.~~ **2026-11-29 23:5x 변경(담당자 지시, 첫 시도에서 T4가 배정된 직후, 추론 전):** 끝나도 런타임을 해제하지 않고 유지합니다. 채점 조건(모델·입력·생성 설정·지표)과는 관계없는 운영 변경입니다.
- 원고 취급: 그림은 팀 Drive와 Colab 런타임에서만 읽습니다. 외부 API로 보내지 않습니다(`지난_실험_함정.md` 11번).

## 실행기 확인 단계 (44교시 답을 보기 전)

같은 실행기로 **개발 validation 16쌍**을 먼저 생성해, 학습 run이 저장한 답(`runs/sheet_synth_train_a100_v1/{arm}/validation/answers.jsonl`)과 비교합니다. 실행기와 adapter 불러오기가 맞는지 보는 용도입니다(`지난_실험_함정.md` 10번).

- **통과 기준:** 두 모델 모두 16쌍의 판단 다섯 항목(같은인물·차이·종류·부위·소품)이 저장된 답과 전부 같아야 합니다. 근거 문장까지 글자 그대로 같은 수는 따로 기록합니다.
- **통과하지 못하면** 44교시 추론을 시작하지 않고 멈춘 뒤 담당자에게 묻습니다.
- 두 모델의 확인이 모두 끝난 뒤에 44교시 추론을 시작합니다.

## 다시 실행하는 경우

- 실행 오류(런타임 끊김, 설치 실패 등)로 63쌍 답 파일이 완성되지 않은 모델만 같은 조건으로 다시 실행하고, 그 사실을 결과 문서에 적습니다.
- 답 파일이 완성된 모델은 점수와 관계없이 다시 실행하지 않습니다.

## 산출물 위치

- launch 패키지: Drive `capstone_colab/task22_lora_sft_v1/diagnostics/t44_lora_eval_v1/`
- 실행 결과: Drive `capstone_colab/task22_lora_sft_v1/runs/t44_lora_eval_v1/` → 로컬 `O/t44_lora_eval_v1/`
- 코드: `docs/work/working/task22/build_t44_eval_bundle.py`, `run_t44_lora_eval.py`, `prepare_t44_eval_launch.py`, `score_t44_lora.py`
- 결과 문서: `docs/work/working/task_22_stage4_t44_result.md`

`O` = `/Users/a/Documents/Codex/2026-11-26/lo/outputs`
