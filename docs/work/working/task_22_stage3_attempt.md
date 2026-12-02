> 최신 상태: 2026-11-27 Aside 복구 후 base 평가·LoRA 3epoch·validation 재평가를 완료했습니다. 최신 결과는 `lora_experiment_report_2026-11-27.md` 또는 프로젝트의 `task_22_stage3_result.md`를 읽습니다. 아래는 재개 전 시도 기록입니다.

# 첫 LoRA 실험 준비·실행 대기 기록 — 2026-11-27

이 문서는 이번 실행 시도의 기록입니다. 구현 동작이 다르면 코드를 믿고 실제 결과 파일을 다시 확인합니다.

## 현재 결과

**SFT 입력과 실행 코드는 준비됐으나 validation base 평가와 LoRA 학습은 아직 시작되지 않았습니다.** Drive 실행 폴더·실험 log가 생성되지 않았음을 확인했습니다. 새로운 성능 수치는 없습니다.

- 사용자 승인 범위: 보류 annotation 3건(row 23/24/43) 제외, validation base 평가 → train LoRA 학습 → 동일 validation 비교.
- 실제 확보 확인 GPU: NVIDIA A100-SXM4-80GB. 기존 Colab에서 GPU 메모리 0 MiB, Drive mount 완료를 확인했습니다. 이후 UI가 응답하지 않아 현재 runtime의 실시간 상태는 다시 확인해야 합니다.
- 차단 원인: Monaco 편집 과정의 들여쓰기 변형으로 준비 셀에서 IndentationError가 발생했습니다. 학습 process를 시작하기 전입니다. 이후 Aside의 클릭·키보드·연결 요청이 timeout됐으며 새 탭과 native 화면 새로고침으로도 응답 복구를 확인하지 못했습니다. Runtime 재시작·삭제를 실행하지 않았습니다.
- Aside agent 호출도 응답을 얻지 못했으며 해당 agent session은 중지했습니다. Chrome은 사용하지 않았습니다.

## 고정 데이터와 실험 조건

| 구분 | Train | Validation |
|---|---:|---:|
| 오류 | 44 | 12 |
| 같은 인물 정상 | 24 | 3 |
| 다른 인물 | 2 | 1 |
| 합계 | 70 | 16 |

기존 group·split, prompt, red-box 이미지, 정답을 유지합니다. 검수 완료 정상 30쌍을 다시 검수하지 않았습니다. 오류의 새 box는 assistant 지정이며 사람 box 검수 완료를 뜻하지 않습니다.

- Model: Qwen/Qwen3-VL-8B-Instruct, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- A100, bf16, 양자화 없음, SDPA, seed 20261127.
- LoRA: text decoder attention q/k/v/o projection, r=8, alpha=16, dropout=0.05. Vision encoder·base weight 동결.
- 3 epoch, batch 1, accumulation 4, learning rate 1e-4, weight decay 0.01, warmup 3 update, 총 54 optimizer update 예정.
- Assistant target token만 loss에 포함하며 image/prompt token을 mask합니다. Truncation하지 않습니다.
- Epoch별 validation token NLL 최소 checkpoint 선택 후 generation 비교.
- Base·LoRA 모두 같은 validation16, prompt, 이미지, greedy schema-constrained decoder, 1024 output token 한도 사용.
- Precision·recall·F1, TP/FP/FN, structured target 일치, identity 일치를 기록합니다. 복수 유효 target을 채점에 반영합니다.
- 이 validation은 checkpoint 선택에 사용하므로 독립 최종 test 성능으로 논문에 제시하지 않습니다.

## 검증 결과

- 새 unit test 7개 통과: loss masking, image-token prefix 불일치 거부, 마지막 accumulation window 처리, 복수 정답, invalid output, 누락·중복 결과 거부, 실제 Qwen 구조의 LoRA parameter 범위.
- 실제 Qwen processor로 전체 86건의 assistant loss mask를 검사했습니다. Sequence 1308–2430 tokens, supervised 57–81 tokens. 이미지 token이 loss에 포함되지 않음을 확인했습니다.
- Python syntax와 git diff whitespace 검사 통과.
- GPU forward/backward, adapter update, generation 성능은 아직 검증하지 못했습니다.
- Dataset ZIP SHA256: `63f9252ce333c7cde899f17d5fef573a57526446c8234929d79921a2943436d9`.

## 재개 위치

기존 연결 notebook: https://colab.research.google.com/drive/1g40LQ89uGJaCS-Jp7E5U34EApisTjJBZ

Drive bundle: `/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1`.

기존 notebook의 앞 셀을 모두 재실행하지 않습니다. 실패한 준비 셀을 그대로 재실행하지 않습니다. 응답 복구 및 중복 process/결과 유무 확인 후 **새 빈 코드 셀**에 다음 한 줄을 넣습니다.

```python
exec(open("/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1/prepare_experiment.py").read())
```

`LoRA 실행 준비 완료`와 unit test 통과를 확인한 다음, 새 코드 셀에서 실행합니다.

```python
exec(open("/content/drive/MyDrive/capstone_colab/task22_lora_sft_v1/launch_experiment.py").read())
```

두 번째 셀은 base 평가를 끝내고 JSON/EOS 검증을 통과한 경우에만 학습 및 LoRA 평가를 진행합니다. 예상 결과 경로는 `runs/sft_v1_a100_lora_r8_01`입니다. 기존 run이 생겨 있으면 덮어쓰지 않고 상태부터 확인합니다.

실행 후 `run.json`, base/lora의 `answers.jsonl`과 `score.json`, `training_steps.jsonl`, `epoch_metrics.json`, adapter 및 report를 보존하고 독립 재채점합니다. GPU 종료는 실행 완료·결과 보존 확인 후 판단합니다.

## 변경 파일

프로젝트 `/Users/a/capstone-webtoon`에서 작업했습니다. 기존 다른 작업의 변경은 유지했고 commit/push는 하지 않았습니다.

- `docs/work/working/task22/run_lora_experiment.py`
- `docs/work/working/task22/lora_experiment_core.py`
- `docs/work/working/task22/test_lora_experiment.py`
- `docs/adr/2026-11-27-first-lora-validation.md`
- `docs/work/plans/task_22_plan.md`

## 별도로 발견한 기존 baseline 결과

기존 fixed-test run `t44_a100_bf16_v4_json1_01`의 metadata는 complete, A100 80GB, JSON/EOS 63/63 정상, `valid_for_reporting=true`였습니다. 종류 일치 micro TP3/FP19/FN10, precision 3/22, recall 3/13, F1 0.1714286으로 기록돼 있습니다. 이번에 새로 실행한 결과가 아니며 이번 validation 결과도 아닙니다. Raw 전체에 대한 독립 검증과 baseline 확정 보고는 이번 기록에서 완료했다고 주장하지 않습니다.
