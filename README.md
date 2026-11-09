# capstone-webtoon

스튜디오 PD의 웹툰 작화 오류 검수를 돕는 아이디어를 검증하는 캡스톤 레포입니다.

> **상태:** Hyper-Waterfall 작업 방식 시범 적용 전입니다. 규칙은 팀 합의 전 제안이며, 회의에서 바뀔 수 있습니다.

## 먼저 읽을 것

| 파일 | 내용 |
| --- | --- |
| Notion | 기획서 원본 |
| `docs/manual/문서_작성가이드.md` | 기획서 양식(B형), 문체와 근거 표기, Notion 제출 방법 |
| `docs/manual/hyper_waterfall.md` | 작업 방식: 작업 흐름, 승인 규칙, 품질 관문 |
| `docs/tech/지난_실험_함정.md` | 테스트를 설계하기 전에 읽을 지난 실험의 함정 12개 |
| `AGENTS.md` | AI가 따를 규칙 (`CLAUDE.md`는 이 파일을 불러옵니다) |

**한 줄 요약:** Issue → 계획서 PR → 단계 보고 PR → 최종 보고 PR. PR은 작업 담당자를 뺀 팀원 2명이 approve한 뒤 merge합니다. 미팅까지 할 일 상세 문서(`docs/work/orders/`)만 1명입니다.

## 폴더

| 경로 | 내용 |
| --- | --- |
| `docs/manual/` | 작업 방식, 문서 양식(`templates/`) |
| `docs/tech/` | 기술 작업(모델 학습, 데이터 수집 등)의 방법과 주의사항 |
| `docs/work/orders/YYYYMMDD.md` | 미팅까지 할 일의 상세. 파일 이름은 미팅 날짜입니다. 담당자, 마감, 완료 체크는 할 일 Issue에 있습니다. |
| `docs/work/오류사례_목록.md` | 원본 회차와 대조한 작화 오류 사례. 미팅이 바뀌어도 계속 쌓습니다. |
| `docs/work/plans/task_{issue}_plan.md` | 계획서 |
| `docs/work/working/task_{issue}_stage{N}.md` | 단계 보고서 |
| `docs/work/report/task_{issue}_report.md` | 최종 보고서 |
| `docs/work/feedback/` | 사람이 직접 쓴 피드백 |

Branch 이름은 `task/{issue}-{slug}` 형식입니다.

## Notion에 두는 것

회의록, 교수님 피드백, 기획서 원본입니다. 기획서는 Notion에서만 고치고, 레포에는 사본을 두지 않습니다.

## 주의

이 레포는 공개로 바꾸지 않습니다. 실험 data에 실제 웹툰 원본 이미지가 들어갑니다.
