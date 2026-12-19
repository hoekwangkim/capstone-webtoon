# 웹툰 작화 오류 검수 보조

경희대학교 2026-2 캡스톤디자인 프로젝트입니다. 웹툰 한 회차를 넣으면 같은 인물의 **앞 컷과 지금 컷을 자동으로 짝지어 비교**하고, 달라진 곳(손의 좌우, 사라지거나 생긴 소품)을 AI가 글로 답하게 하는 방법을 만들고 검증했습니다.

> 결과부터 말하면, 사람이 고른 두 컷을 비교하는 판정은 일부 오류를 짚었지만 **회차 전체를 자동으로 돌렸을 때는 실제 오류를 아직 맞히지 못했습니다.** 수치와 한계는 아래 [결과](#결과)와 [한계와 향후 계획](#한계와-향후-계획)에 그대로 적었습니다.

---

## 프로젝트 배경 및 소개

웹툰은 콘티 → 선화 → 채색 → 검수 → 수정을 거쳐 연재됩니다. 그런데도 연재된 회차에 작화 오류가 남는 일이 있습니다. 이 프로젝트가 다룬 오류는 두 가지입니다.

| 오류 | 뜻 | 예 |
| --- | --- | --- |
| 좌우 불일치 | 인물의 좌우가 앞 컷과 뒤바뀜 | 왼손이 있어야 할 자리에 오른손이 그려짐 |
| 요소 생성·소멸 | 있던 것이 사라지거나 없던 것이 생김 | 셔츠의 맨 위 단추가 다음 컷에서 사라짐 |

이런 오류는 한 컷만 보면 알 수 없고 **앞 컷과 대조해야** 보입니다. 한 회차는 100컷이 넘기도 해서(이 프로젝트에서 자동 분할한 「44교시 생존 수업」 9화는 133조각), 비교할 앞 컷은 이미 화면 밖에 있습니다. 그래서 「같은 인물이 나온 앞 컷을 찾아 옆에 놓아 주는 것」과 「두 컷에서 달라진 곳을 짚는 것」을 자동화할 수 있는지 확인했습니다.

- 검수가 콘티·선화·완성 뒤에 이루어진다는 것은 작가 1명 인터뷰에서 들은 내용입니다.
- 검수 시간이 얼마나 줄어드는지는 재지 않았습니다.

## 과제 내용

```mermaid
flowchart LR
    A[회차 그림 한 장] --> B[① 컷 분할]
    B --> C[② 인물 탐지<br/>몸 + 머리]
    C --> D[③ 같은 인물 짝짓기<br/>CCIP 특징 거리]
    D --> E[④ 두 컷 비교 판정<br/>Qwen3-VL-8B + LoRA]
    E --> F[JSON 답<br/>차이 있음·종류·부위·근거]
```

1. **컷 분할:** 세로로 긴 회차 그림을 빈 줄을 기준으로 조각냅니다.
2. **인물 탐지:** 조각마다 인물과 머리를 찾습니다(`dghs-imgutils`의 `detect_person`, 머리 탐지기 추가).
3. **같은 인물 짝짓기:** 인물 그림마다 CCIP 특징을 뽑고, 그 인물이 앞에서 마지막으로 나온 컷과 짝을 짓습니다.
4. **판정:** 두 컷을 vision-language 모델에 넣어 「차이가 있는가, 종류는 무엇인가(좌우·생성소멸), 어느 부위인가, 근거는 무엇인가」를 정해진 JSON 형식으로 답하게 합니다. 공개 모델 `Qwen/Qwen3-VL-8B-Instruct`에 LoRA로 추가 학습했습니다.

AI는 의심되는 곳을 글로 짚고, 오류인지 아닌지는 사람이 판단하는 것을 전제로 했습니다.

## 데모 영상

<!-- 데모 영상(약 1분) 자리 -->

영상은 [`docs/work/working/demo_preview/`](docs/work/working/demo_preview/)의 코드로 만들었습니다. 영상에 나오는 「파란 배낭」 사례는 최종 모델이 아니라 앞서 422쌍으로 학습한 모델이, 사람이 고른 두 컷에서 낸 답입니다. 같은 사례를 회차 전체 자동 실행에서는 맞히지 못했습니다.

## 데이터

- 연재된 웹툰에서 찾은 **실제 오류**와, 정상 컷을 생성형 이미지 편집 도구로 고쳐 만든 **합성 오류**, 고치지 않은 **정상 쌍**으로 구성했습니다.
- 최종 평가에 쓴 것은 9개 작품 169회차의 **286쌍**입니다: 실제 오류 17쌍, 합성 오류 94쌍, 정상 175쌍.
- 작품 단위 3-fold로 나눠, 두 묶음으로 학습하고 남은 한 묶음(학습에 쓰지 않은 작품)으로 시험하기를 세 번 했습니다.
- **웹툰 원본 그림은 이 레포에 없습니다.** 저작권이 있는 그림이라 팀 내부 저장소에만 두고, 레포에는 코드와 좌표·답·채점 결과 같은 글 파일만 올립니다.

자세한 구성은 [`docs/work/working/fold3/데이터_한장표.md`](docs/work/working/fold3/데이터_한장표.md)에 있습니다.

## 결과

### 두 컷 비교 판정 (286쌍)

사람이 고른 두 컷을 넣었을 때의 결과입니다. 「이유까지」는 「차이 있음」이라고 답한 것 중 근거가 실제 오류를 가리킨 수입니다.

| 조건 | precision / recall / F1 | 합성 오류 94쌍 (이유까지) | 실제 오류 17쌍 (이유까지) | 정상 쌍 오탐 |
| --- | --- | --- | --- | --- |
| 학습 전 Qwen3-VL-8B | 0.404 / 0.360 / 0.381 | 27 (4) | 13 (7) | 59 / 175 |
| **최종 모델** (LoRA, `fold3_base_v1`) | **0.478 / 0.396 / 0.433** | 42 (12) | 2 (0) | 48 / 175 |
| 모든 쌍에 「있음」이라고 답할 때 | 0.388 / 1.000 / 0.559 | – | – | 175 / 175 |

- 추가 학습으로 합성 오류는 더 많이 찾고 정상 쌍의 오탐은 줄었습니다.
- **실제 오류는 오히려 덜 찾았습니다**(13쌍 → 2쌍).
- 최종 모델의 F1 0.433은 모든 쌍에 「있음」이라고 답할 때의 0.559보다 낮습니다.

![286쌍 조건별 성능](docs/work/final_report/fig/fig08_conditions.png)

### 회차 전체 자동 실행 (「44교시 생존 수업」 13개 회차)

컷 분할부터 판정까지 사람이 고르는 단계 없이 돌린 결과입니다.

| 항목 | 값 |
| --- | --- |
| 자동 분할 조각 → 자동으로 만든 비교 쌍 | 1,527 → 1,614 |
| 모델이 「차이 있음」이라고 답한 쌍 | 341 |
| 정답지의 실제 오류 13건 중 내용까지 맞힌 답 | **0** |

「차이 있음」 341개 가운데 실제 오류를 맞힌 답이 없으므로, 이 경고는 정답지 기준으로 모두 잘못 울린 것입니다.

아래 그림은 같은 13개 회차를 앞선 모델로 돌린 12월 1일 실행에서, 실제 오류 13건이 어느 단계에서 빠지는지를 센 것입니다. 판정 모델에 닿기 전에 8건이 빠집니다.

![회차 전체 실행에서 오류가 빠지는 단계](docs/work/final_report/fig/fig06_funnel.png)

수치의 출처와 채점 방법은 [`docs/work/report/task_28_report.md`](docs/work/report/task_28_report.md)와 [`docs/work/working/fold3/README.md`](docs/work/working/fold3/README.md)에 있습니다. 결과는 모두 팀원 검토 전 잠정치입니다.

## 한계와 향후 계획

- **실제 오류가 적습니다.** 평가에 쓴 실제 오류는 17쌍뿐이고, 학습 데이터의 대부분이 합성 오류입니다. 모델이 합성 오류의 흔적에 맞춰졌을 가능성이 있습니다.
- **자동 짝짓기가 판정의 입력을 바꿉니다.** 사람이 고른 두 컷에서는 짚은 오류도, 자동으로 고른 앞 컷과 잘라 낸 그림에서는 놓쳤습니다.
- **판정 전에 빠지는 오류가 많습니다.** 위 그림의 실행에서는 실제 오류 13건 중 4건이 검사 컷에서 인물이 탐지되지 않아 빠졌고, 4건은 오류가 난 인물이 잡히지 않거나 앞 컷과 짝지어지지 않아 빠졌습니다.
- **오탐이 많습니다.** 정상 쌍 175개 중 48개에 「차이 있음」이라고 답했습니다.
- 「이유까지 맞음」은 AI가 글끼리 비교해 판정한 값이고, 사람이 모두 확인한 값이 아닙니다.

다음 단계는 ① 실제 오류 사례를 더 모으는 것 ② 인물 탐지와 짝짓기에서 빠지는 컷을 줄이는 것 ③ 달라진 위치를 먼저 찾고 그곳만 판정하게 하는 구조를 시험하는 것입니다.

## 개발 언어와 도구

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white"/> <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/> <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black"/> <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white"/>

- 학습과 추론: Google Colab, A100 40GB, bf16
- LoRA 설정: rank 8, alpha 16, 20 epoch, learning rate 1e-4

## 외부 모델과 라이브러리

| 이름 | 쓰는 곳 |
| --- | --- |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 두 컷 비교 판정의 기반 모델 |
| [dghs-imgutils](https://github.com/deepghs/imgutils) | 인물 탐지(`detect_person`), CCIP 인물 특징 |
| [PEFT](https://github.com/huggingface/peft) | LoRA 추가 학습 |
| [lm-format-enforcer](https://github.com/noamgat/lm-format-enforcer) | 답을 JSON 형식으로 강제 |

## 레포 구조

실험 단위로 폴더를 나눴고, 코드는 실험 기록과 같은 폴더에 있습니다.

| 경로 | 내용 |
| --- | --- |
| `docs/work/working/episode_size/` | 컷 분할 |
| `docs/work/working/ccip_eval/` | 인물 탐지와 CCIP 짝짓기 평가 |
| `docs/work/working/end2end/` | 회차 전체 pipeline(`make_pairs.py`), 판정 프롬프트, 채점 |
| `docs/work/working/task22/` | LoRA 학습과 평가 코드, 합성 데이터 점검 |
| `docs/work/working/fold3/` | 3-fold 학습·채점과 최종 모델 결과 |
| `docs/work/working/testset/` | 실제 오류 정답지 |
| `docs/work/working/demo_preview/` | 데모 페이지와 영상을 만드는 코드 |
| `docs/work/report/` | 과제별 최종 보고서 |
| `docs/work/plans/` · `docs/work/working/task_*.md` | 계획서와 단계 보고서 |
| `docs/adr/` · `docs/tech/` | 기술 결정 기록(왜 이 방법을 골랐는지), 지난 실험의 함정 |
| `docs/manual/` | 팀 작업 방식과 문서 양식 |

## 실행

각 스크립트의 사용법은 파일 맨 위 주석에 있습니다.

```bash
# 회차 한 편에서 같은 인물 짝 만들기
python docs/work/working/end2end/make_pairs.py "<작품>/ep009"

# 3-fold 결과 채점
python docs/work/working/fold3/score_fold3.py <runs 폴더> <fold3 데이터 폴더>
```

- 웹툰 원본 그림과 학습한 LoRA 가중치는 레포에 없어서, 레포만으로 결과를 그대로 다시 만들 수는 없습니다.
- 의존성 목록 파일은 아직 없습니다. 주요 라이브러리는 위 표와 같습니다.
- 합성 오류는 코드가 아니라 이미지 편집 도구로 사람이 만들었습니다([`docs/tech/ADR_합성오류_생성방법.md`](docs/tech/ADR_합성오류_생성방법.md)).

## 작업 방식

Issue → 계획서 PR → 단계 보고 PR → 최종 보고 PR 순서로 일했고, PR은 작업 담당자를 뺀 팀원 1명이 approve한 뒤 merge했습니다. 자세한 규칙은 [`docs/manual/hyper_waterfall.md`](docs/manual/hyper_waterfall.md), AI 도구가 따르는 규칙은 [`AGENTS.md`](AGENTS.md)에 있습니다.
