# capstone-webtoon

스튜디오 PD의 웹툰 작화 오류 검수를 돕는 아이디어를 검증하는 캡스톤 레포입니다.

> **상태:** Hyper-Waterfall 작업 방식 시범 적용 전입니다. 아래 규칙은 팀 합의 전 제안이며, 회의에서 바뀔 수 있습니다.

## 작업 흐름

1. **Issue 등록:** 알아낼 질문, 범위, 담당자, 완료 기준을 적습니다.
2. **계획서 PR:** `docs/work/plans/`에 3~6단계 계획을 올립니다. 승인 전에는 실행하지 않습니다.
3. **단계 보고 PR:** 한 단계를 수행한 뒤 `docs/work/working/`에 결과와 검증 내용을 올립니다.
4. **최종 보고 PR:** `docs/work/report/`에 확인한 사실, 한계, 남은 문제를 정리합니다.
5. **종료:** 최종 보고가 승인되면 Issue를 닫습니다.

## 승인 규칙

- 모든 PR은 **작업 담당자를 뺀 팀원 2명이 approve**한 뒤 merge합니다.
- 비공개 레포라 GitHub가 이 규칙을 강제하지 않습니다. 팀 약속으로 지킵니다.
- 다음 단계 진입, 범위 변경, 이전 단계로 돌아가기는 PR로 먼저 승인받습니다.

## 폴더

| 경로 | 내용 |
| --- | --- |
| `docs/work/orders/YYYYMMDD.md` | 그날 진행 중인 Issue, 현재 단계, 승인 대기 상태 |
| `docs/work/plans/task_{issue}_plan.md` | 계획서 |
| `docs/work/working/task_{issue}_stage{N}.md` | 단계 보고서 |
| `docs/work/report/task_{issue}_report.md` | 최종 보고서 |
| `docs/work/feedback/` | 사람이 직접 쓴 피드백 |

Branch 이름은 `task/{issue}-{slug}` 형식입니다.

## 다른 곳에 두는 것

회의록, 교수님 피드백, 교수님 제출 문서는 Notion에 둡니다. 같은 문서를 두 곳에 두지 않고 링크만 겁니다.

## 주의

이 레포는 공개로 바꾸지 않습니다. 실험 data에 실제 웹툰 원본 이미지가 들어갑니다.
