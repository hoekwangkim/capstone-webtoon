# 선배 멘토링 할 일

- 출처: 선배 멘토링 (`docs/work/feedback/20261116_선배_멘토링.md`)
- 상태 기준일: 2026-11-16. 상태 칸은 일이 진행될 때마다 고칩니다.

## 1. 데이터 모으고 정답지 만들기 (가장 먼저)

| 할 일 | 상태 |
| --- | --- |
| 오류 데이터 모으기 | 진행 중. 방법과 Drive 규칙은 `docs/tech/데이터_수집.md`(PR #8). 복학왕 23건 들어옴 |
| 정답지 만들기: 입력(캐릭터 시트 + 비교 컷) → 출력(오류코드, 위치) | 형식 미정. 위치 단위(PR #7)와 캐릭터 시트 양식에 대한 팀 의견 대기 |
| 정형화된 prompt와 정답지 양식은 Claude에게 맡기기 | 위 두 가지가 정해지면 바로 시작 |

## 2. 학습하기

| 할 일 | 상태 |
| --- | --- |
| 오류 탐지용 LoRA 1개 먼저, 캐릭터별 LoRA는 나중에 | 시작 전. 빌린 PC에서 LoRA 학습이 돌아가는 것만 확인함(`docs/work/working/task_미정_학습환경_동작확인.md`) |
| 데이터를 100 → 200 → 300 → 400개로 늘려 가며 학습 (늘릴수록 계속 오르면 데이터 부족) | 시작 전. 시험셋 고정 규칙은 ADR 결정 4(PR #7) |
| 원인 분석은 결과가 나쁠 때만 | 지금은 하지 않음 |

## 3. 공부하기

| 주제 | 상태 | 자료 |
| --- | --- | --- |
| LoRA 구조 (약 2시간) | 시작 전 | ① [LoRA 원 논문](https://arxiv.org/pdf/2106.09685) 그림 1, 4장 ② [PEFT LoRA 가이드](https://huggingface.co/docs/peft/main/conceptual_guides/lora) ③ [Raschka 실전 팁](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) ④ [HF Cookbook VLM 학습](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl) |
| ViT | 시작 전 | |
| CLIP | 구조만 확인함: image encoder + text encoder, decoder 없음 | 멘토링 기록 「메모 내용 사실 확인」 |
| Qwen 구조, LoRA를 어디에 넣는지 | 구조만 확인함: vision encoder + merger + language model, LoRA는 보통 language model 쪽 | 멘토링 기록 「메모 내용 사실 확인」 |

- 공부하면서 정할 것: LoRA를 어느 층까지 붙일지. 원 논문은 q, v로 충분하다고 하고, Raschka는 모든 층이 낫다고 합니다. 동작 확인은 q, k, v, o로 했습니다. 정하면 ADR로 남깁니다.
