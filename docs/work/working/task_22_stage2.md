# task #22 stage 2: 학습 데이터 감사와 준비용 split

작성일: 2026-11-26. 프로젝트: `/Users/a/capstone-webtoon`.
이 문서는 이 시점의 실행 보고서입니다. 구현 동작이 문서와 다르면 코드를 믿고 source snapshot을 다시 확인합니다.

> **2026-11-27 후속 변경:** 사용자가 정상 30쌍의 전체 범위 검수 완료를 확인해 재검수 없이 v2에 반영했습니다. 현재 상태는 `task_22_stage2_v2.md`와 `task22/data_v2/`를 봅니다. 아래의 정상 0쌍·재검수 필요 표시는 v1 당시 기록입니다.

**데이터 감사와 준비용 train/validation 분리를 완료했습니다. 학습용 최종 manifest 확정은 정상 재검수와 target box 지정 전까지 보류합니다.** baseline 재측정과 LoRA 학습은 실행하지 않았습니다. (소스 확인)

## 확인한 수량

| 항목 | 수량 | 해석 |
|---|---:|---|
| 현재 정답지의 실제 데이터 행 | 121 | test·범위 밖·중복·미완성 행 포함 |
| 기존 사람이 검수한 행 | 69 | 오류로 확인된 67행 + 범위 밖으로 수정된 2행 |
| 오류 유형과 이미지 대응이 확인된 고유 pair | **39** | 67행을 두 이미지의 pixel identity로 합친 수 |
| 서로 다른 annotation | 61 | 61개 독립 학습 pair라는 뜻은 아님 |
| 단일 annotation으로 정리되는 pair | 25 | 최종 target JSON 초안만 생성; 인물 box 검수 필요 |
| 여러 annotation이 걸린 pair | 14 | 다른 인물·부위·오류를 분리하거나 target 정책을 검토해야 함 |
| 두 오류 범위 전체가 검수된 정상 pair | **0** | 기존 FP 검수 30쌍을 정상으로 간주하지 않음 |
| 정상 여부 재검수 후보 | 30 | 오류가 발견되거나 판단 불가로 남을 수 있음 |
| 현재 baseline input 형식에 맞춰 즉시 투입 가능한 pair | **0** | 오류 pair의 양쪽 target box·최종 target 검수 미완료 |

“91건이 검수된 학습 pair”라는 전제는 현재 파일로 확인되지 않았습니다. 정답지 행, annotation, 이미지 장수, pair 수를 구별해야 합니다. 오류 원본이 확보됐다는 사실을 정상 label 확보로 해석하지 않습니다.

오류 pair의 유형은 좌우만 29, 생성소멸만 6, 두 유형을 함께 포함한 pair 4입니다. 마지막 4쌍을 한 종류로 임의 지정하지 않았습니다.

## 생성한 분리 목록

| 작품 | 오류 pair | train | validation |
|---|---:|---:|---:|
| 복학왕 | 13 | 11 | 2 |
| 사신소년_1부 | 3 | 2 | 1 |
| 사신소년_2부 | 20 | 16 | 4 |
| 공작님의 아이만 필요합니다 | 3 | 2 | 1 |
| **합계** | **39** | **31** | **8** |

- `docs/work/working/task22/data_v1/train.provisional.jsonl`: 오류 pair 31쌍의 준비용 배정입니다.
- `validation.provisional.jsonl`: 오류 pair 8쌍의 준비용 배정입니다. 8/39 = 약 20.5%이며 회차 group을 깨서 20%에 맞추지 않았습니다.
- `pair_inventory.jsonl`: 오류 39쌍 + 정상 재검수 후보 30쌍 = 69쌍의 근거와 blocker입니다.
- `normal_review_queue.jsonl`: 정상 재검수 후보 30쌍입니다. 기존 group에 연결해 train 26 / validation 4로 자리를 예약했을 뿐 label이나 학습 입력으로 채택하지 않았습니다.
- `train.ready.jsonl`, `validation.ready.jsonl`: 둘 다 비어 있습니다. 모든 준비용 record의 `ready_for_training=false`, `assistant_target=null`입니다.
- `split_groups.json`: 41개 연결 group의 배정 근거입니다. 검수 뒤 승인된 target crop이나 같은 원본의 합성본도 기존 group을 따라야 합니다.
- `deferred_sheet_rows.jsonl`, `excluded.jsonl`: 보류 23행과 제외 31행의 이유입니다. 오류 검수 67행을 합하면 원본 121행과 일치합니다.
- `source_snapshot.json`, `summary.json`, `checksums.json`: 정답지·검수 기록·prompt/schema의 source hash와 결과입니다.

이 파일들을 그대로 SFT loader에 넣지 않습니다. 아직 학습 형식으로 변환된 데이터가 아닙니다. 정상 검수와 target box를 반영한 별도 버전에서 최종 readiness를 판단합니다. 양쪽 split에 같은 작품이 있으므로 이 validation은 새로운 작품 전체에 대한 일반화 평가가 아닙니다.

## 누수 점검

seed `20261126`으로 source group을 분리했습니다. 같은 회차, 기준/검사 이미지가 연결한 서로 다른 회차, 같은 file hash 또는 decoded RGB pixel hash를 하나의 연결 group으로 묶었습니다. 예를 들어 복학왕 ep135의 기준 컷과 ep136의 오류 컷은 분리할 수 없습니다.

검수 대상 69쌍 전체에서 train/validation 간 알려진 회차·file hash·pixel hash 중복은 각각 **0건**입니다. 44교시·히어로킬러·AI Hub 095의 96개 작품과 사신소년_2부 ep129–155는 양쪽 이미지 경로에서 제외했습니다. Drive 안의 test 작품 cut 이미지 37개와의 정확한 pixel 중복도 0건입니다. (소스 및 실행 결과 확인)

AI Hub 원본 전체의 이미지 hash, 다른 이름으로 저장한 작품, 재촬영·리사이즈 같은 근접 중복까지 검증한 것은 아닙니다. 추후 crop·합성본·새 데이터가 추가되면 이 점검을 다시 해야 합니다. 기존 train과 validation을 연결하는 새 사례가 생기면 임의로 배정하지 말고 보류하거나 split 버전을 새로 설계해야 합니다. 성능을 본 뒤 기존 pair의 소속을 바꾸지 않습니다.

## 정답지와 검수 근거에서 발견한 사항

1. 검수 JSON의 98·100·101행은 현재 정답지의 111·113·114행으로 이동했습니다. 회차와 이미지 파일명이 유일하게 대응하는 것을 확인해 연결했습니다. 행 번호만 사용하면 다른 사례를 잘못 연결하게 됩니다.
2. 기존 `human_fp_check.json`의 질문은 “모델이 말한 차이가 실제 작화 오류인가”였습니다. 현재 범위 전체의 정상 판정 근거로 충분하지 않습니다. 사용자가 “기억나지 않아 재검수가 필요합니다”라고 답해 30쌍 모두 재검수로 남겼습니다. 예전 same/different 판정도 이번 정상 label에 자동 반영하지 않습니다.
3. 복학왕 ep235·ep256의 2행은 검수에서 오류 없음으로 수정됐지만 정답지 메모에는 수집 범위 밖이며 학습에서 제외한다고 적혀 있습니다. 정상 pair로 전환하지 않았습니다.
4. 신의탑_3부 2행은 비교 이미지 경로가 없어 완성된 pair가 아닙니다. 사신소년_2부의 현재 44행은 이미지가 있어도 연결된 이번 검수 기록이 없어 보류했습니다.
5. 새 로판 사례 중 보류된 20행은 두 이미지 모두 현재 공유 데이터 폴더에서 찾지 못했습니다. 원격 Drive에서도 [로판 폴더](https://drive.google.com/drive/folders/156jfYFAX0syxyPeQlWkWszv0cCepBrEH)에 ep027·028·029만 보였으며, [webtoon_data](https://drive.google.com/drive/folders/1xf9uPdziFtrxPotSfdeXyaoQSI91W0Ll)에 소녀의 세계 폴더는 없었습니다. 다른 업로드 위치의 존재 여부는 확인 필요입니다.
6. 현재 오류 캡처에는 여러 인물 또는 여러 컷이 포함될 수 있습니다. `judge_v4.txt`는 두 그림의 빨간 테두리 안 인물을 대상으로 판정하므로, 캡처를 그대로 넣고 인물 이름만 정답에 쓰는 방식으로 학습 완료 형식을 가장하지 않았습니다. (소스 확인)

## 검수와 다음 작업

정상 재검수용 `normal_pairs_review.html`에는 기존 모델 답을 표시하지 않습니다. 양쪽 target box의 적절성, 같은 인물 여부, 좌우 오류, 생성소멸 오류를 별도로 묻고 판단 불가를 허용합니다. 이미지는 원래 crop 해상도로 확대할 수 있습니다. 검수자 이름과 응답을 넣고 `normal_full_scope_review.json`을 다운로드하면 됩니다. source hash와 후보 ID를 함께 저장하므로 나중에 원본과 대조할 수 있습니다. 응답이 다 채워졌다는 사실 자체가 정상 label 승인이라는 뜻은 아닙니다.

오류 pair는 단일 annotation 25쌍부터 두 이미지의 target box와 최종 JSON을 검수하는 것이 다음 작업입니다. 나머지 14쌍은 복수 annotation을 하나의 정답으로 임의 축약하지 않습니다. 다른 인물/부위를 대상으로 독립된 input을 만들 수 있는지, 같은 input에 여러 정답이 필요한지 확인한 뒤 처리합니다. 검수할 61개 annotation은 함께 제공한 `positive_target_review.csv`에 정리했습니다.

최종 학습/validation pair를 확정한 후 같은 validation input으로 base 성능을 기록하고 작은 LoRA 실험을 진행할 수 있습니다. 별도로 진행하던 고정 test baseline과 혼동하지 않습니다. 현재 단계에서는 parameter update와 model inference 모두 0회입니다.

## 구현 및 검증

새 파일은 `build_training_manifest.py`, `normal_review_template.html`, `test_training_manifest.py`, `data_v1/` 및 이 보고서와 ADR입니다. 기존 baseline prompt·runner·scorer·결과와 다른 세션의 변경은 보존했습니다. 현재 브랜치 `docs/t44-baseline`을 유지했고 commit·push는 하지 않았습니다.

- unit test 9개 통과: Unicode 경로와 traversal, 검수 행 이동/모호한 매칭, 시험 회차 경계, 재인코딩 이미지 중복, 연결 group, 결정적 split, 기준 이미지의 test 유입, split 간 동일 이미지 유입.
- 별도의 artifact assertion으로 39개 오류 pair의 고유성, 31/8 분리, 전체 69개 후보의 회차/file/pixel 교집합 0, `assistant_target=null`과 학습 readiness 차단을 확인했습니다.
- 단일 annotation 25쌍의 draft JSON은 기존 `answer_schema.json` 검증을 통과했습니다. schema 통과는 사람 검수나 target box 완성을 의미하지 않습니다.
- 검수 화면 JavaScript syntax 검사와 Aside 표시 확인을 통과했습니다. 첫 pair 양쪽 이미지 로딩, 30개 항목, 질문 영역과 0/30 응답 상태를 확인했습니다. 실제 검수 응답은 입력하지 않았고 QA용 tab/server는 종료했습니다.

로컬 실행 환경은 Python 3.14, Pillow 13.0.0, openpyxl 3.1.5입니다. 실행에는 다음과 같이 실제 동기화 경로를 넘기며, 출력 폴더가 비어 있지 않으면 덮어쓰지 않고 실패합니다.

```sh
python docs/work/working/task22/build_training_manifest.py \
  --xlsx '/실제 경로/오류사례_목록_44교시추가2.xlsx' \
  --data '/실제 경로/webtoon_data' \
  --out '/새 snapshot 출력 폴더' \
  --review-html '/새 검수 HTML 경로'
```

결정 배경은 `docs/adr/2026-11-26-training-split-and-review.md`의 4줄 ADR에 남겼습니다. stage 2 전체 완료 조건 중 정상 pair와 최종 target 검수는 아직 충족하지 않았습니다.
