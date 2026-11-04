# capstone-webtoon

웹툰 작화 오류 검수를 돕는 아이디어를 검증하는 캡스톤 레포입니다. 사용 대상은 스튜디오 PD를 가설로 두고, PD와 작가를 함께 조사한 뒤 정합니다.

> **상태:** 팀이 Hyper-Waterfall 작업 방식의 시범 적용에 합의했습니다. 아직 정하지 않은 항목은 `docs/manual/hyper_waterfall.md`의 "합의할 것"에 있습니다.

## 먼저 읽을 것

| 파일 | 내용 |
| --- | --- |
| `docs/manual/캡디_기획서.md` | 기획서 원본 |
| `docs/manual/문서_작성가이드.md` | 기획서 양식(B형), 문체와 근거 표기, Notion 제출 방법 |
| `docs/manual/hyper_waterfall.md` | 작업 방식: 작업 흐름, 승인 규칙, 품질 관문 |
| `docs/tech/지난_실험_함정.md` | 테스트를 설계하기 전에 읽을 지난 실험의 함정 12개 |
| `AGENTS.md` | AI가 따를 규칙 (`CLAUDE.md`는 이 파일을 불러옵니다) |

**한 줄 요약:** Issue → 계획서 PR → 단계 보고 PR → 최종 보고 PR. 모든 PR은 작업 담당자를 뺀 팀원 2명이 approve한 뒤 merge합니다.

## 폴더

| 경로 | 내용 |
| --- | --- |
| `docs/manual/` | 기획서, 작업 방식, 문서 양식(`templates/`) |
| `docs/tech/` | 기술 작업(모델 학습, 데이터 수집 등)의 방법과 주의사항 |
| `docs/work/orders/YYYYMMDD.md` | 그날 진행 중인 Issue, 현재 단계, 승인 대기 상태 |
| `docs/work/plans/task_{issue}_plan.md` | 계획서 |
| `docs/work/working/task_{issue}_stage{N}.md` | 단계 보고서 |
| `docs/work/report/task_{issue}_report.md` | 최종 보고서 |
| `docs/work/feedback/` | 사람이 직접 쓴 피드백 |

Branch 이름은 `task/{issue}-{slug}` 형식입니다.

## Notion에 두는 것

회의록, 교수님 피드백, 제출 시점의 기획서 사본입니다. 기획서는 이 레포가 원본이고, Notion 사본은 고치지 않습니다.

## 주의

이 레포는 공개로 바꾸지 않습니다. 실험 data에 실제 웹툰 원본 이미지가 들어갑니다.
