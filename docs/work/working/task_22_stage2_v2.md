# task #22 stage 2 v2: 기존 정상 검수 30쌍 반영

작성일: 2026-11-27. 프로젝트: `/Users/a/capstone-webtoon`.
이 문서는 이번 변경의 실행 기록입니다. 구현 동작과 다르면 코드를 믿고 source snapshot을 확인합니다.

**사용자가 정상 후보 30쌍의 좌우·생성소멸 전체 범위 검수 완료를 확인했으므로, 재검수 없이 기존 결과를 반영했습니다.** 현재 버전은 `docs/work/working/task22/data_v2/`입니다. v1의 “정상 재검수 필요” 상태는 더 이상 현재 상태가 아닙니다. (사용자 확인 및 소스 확인)

## 반영 결과

| 구분 | train | validation | 합계 |
|---|---:|---:|---:|
| 오류 pair | 31 | 8 | 39 |
| 같은 인물·좌우/생성소멸 오류 없음 | 24 | 3 | 27 |
| 다른 인물 negative | 2 | 1 | 3 |
| **전체** | **57** | **12** | **69** |

기존 `human_fp_check.json`은 30쌍 모두 오류 판정을 `no`로 기록했고, identity는 27쌍 `same`, 3쌍 `diff`입니다. `c19`, `c20`, `c26`의 다른 인물 판정은 유지했습니다. 사용자가 부른 “정상 30쌍”은 전체 negative 30쌍으로 반영하되, 서로 다른 인물을 같은 인물이라고 바꾸지 않았습니다.

기존 오류 39쌍의 record, 모든 pair의 ID·group·split·이미지·좌표는 그대로입니다. 이전에 예약한 정상 후보의 train 26 / validation 4를 채택했으며 다시 random split하지 않았습니다. 전체 validation 비율은 12/69, 약 17.4%입니다.

## 검수 근거

사용자의 현재 확인:

> ㅇㅇ 정상 30쌍도 좌우·생성소멸까지 다 확인 끝난 거임. 재검수하지 말고 기존 검수 결과 반영해서 manifest 수정 ㄱㄱ

이 확인을 `fp_full_scope_confirmation_2026-11-27.json`에 기록했습니다. 기존 검수 파일과 sample의 SHA-256 및 c01–c30 ID를 연결했습니다. 이전의 “기억나지 않아 재검수가 필요합니다” 진술은 이번 확인으로 대체합니다. 원본 `human_fp_check.json`을 수정하거나 검수자 이름을 추정하지 않았습니다.

정답 JSON은 사람이 확인한 identity·오류 없음 판정을 schema에 맞춰 변환했습니다. `근거`는 “좌우·생성소멸 범위에서 확인된 오류가 없습니다” 또는 “두 그림의 대상 인물이 서로 다릅니다”라는 고정 문장입니다. 모델이 전에 생성한 답변을 정답으로 복사하지 않았습니다. 실제 장면에 관한 세부 근거를 새로 지어내지도 않았습니다.

## 현재 사용할 파일

- `train.provisional.jsonl` / `validation.provisional.jsonl`: 전체 준비 목록 57 / 12쌍입니다.
- `train.labeled.jsonl` / `validation.labeled.jsonl`: 정답 JSON과 crop·box 좌표가 연결된 negative 26 / 4쌍입니다.
- `confirmed_negative_pairs.jsonl`: 이번에 반영한 negative 30쌍입니다.
- `normal_review_queue.jsonl`: **0쌍**입니다. 이 30쌍에 재검수 화면이나 새 검수 JSON을 요구하지 않습니다.
- `pair_inventory.jsonl`, `split_groups.json`, `source_snapshot.json`, `summary.json`, `checksums.json`: 전체 목록·분리 근거·검수 출처·집계·무결성 기록입니다.

`label_and_box_ready=true`인 30쌍은 label·기존 box 연결이 완료된 상태입니다. `ready_for_training`은 SFT 입력 생성까지 끝났는지를 나타내므로 아직 false이며 `*.ready.jsonl`은 비어 있습니다. 정상 30쌍의 남은 일은 재검수가 아니라 원본 회차를 저장된 y 범위로 crop하고 red box를 표시해 학습 입력으로 묶는 작업입니다. 이번에는 label 반영만 수행했고 SFT loader나 학습 실행은 만들거나 시작하지 않았습니다.

오류 39쌍은 이전 사람 검수 기록을 유지합니다. 대상 인물 box 연결과 최종 JSON 준비가 남아 있으며, 그중 14쌍은 여러 annotation이 있어 target 정리가 필요합니다. 정상 label이 없다는 이유로 진행을 막는 상태는 해소됐습니다.

## 검증 결과

- 기존 9개 + 이번 확인 반영 8개, **unit test 총 17개 통과**입니다. ID 누락·중복, source hash 변경, 범위 불일치, unknown identity, 기존 오류 판정과의 충돌, 잘못된 box, 중복 적용을 거부합니다.
- 실제 참조 이미지 **100개**의 file hash를 다시 확인했고 v1과 일치했습니다. 따라서 기존 decode·crop·pixel hash 검사 근거를 재사용했습니다.
- 정상 30쌍의 최종 JSON은 기존 `answer_schema.json` 검증을 통과했습니다.
- v1/v2 사이의 pair ID·group·split·입력 변경은 **0건**입니다. 오류 39쌍의 record는 그대로입니다.
- 확인한 회차·file hash·pixel hash 기준 train/validation 교집합은 0이며, 기존 test 작품·회차 제외 정책도 유지했습니다. 근접 중복과 AI Hub 전체 이미지 hash까지 검증했다는 뜻은 아닙니다.
- 원본 검수, v1 snapshot, baseline code와 다른 작업의 변경은 보존했습니다. GPU inference·학습·commit·push는 실행하지 않았습니다.

재현용 도구는 `apply_normal_confirmation.py`입니다. `--prior data_v1 --out 새폴더 --confirmation fp_full_scope_confirmation_2026-11-27.json --data 실제_webtoon_data_경로`로 실행하며, 기존 출력 폴더는 덮어쓰지 않습니다. 최신 상태에서 새로 이어갈 때는 v1 builder를 단독 실행한 결과가 아니라 이 v2 snapshot과 확인 기록을 기준으로 합니다.
