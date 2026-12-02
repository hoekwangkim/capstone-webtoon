# 시트 포함 SFT 준비 결과 — 2026-11-28

코드와 다르면 코드를 믿어라. 기존 정상 판정을 유지한 인물–시트 연결 및 입력 준비 기록입니다. 새 모델 학습·inference·성능 측정은 수행하지 않았습니다.

**Train70과 validation16을 보존한 두 arm의 SFT 입력을 만들고 실제 processor의172개 입력 검사를 통과했습니다. Train의 같은 인물 정상12쌍과 다른 인물1쌍을 새로 시트에 연결했습니다.**

## 범위와 연결 수

| 구분 | 전체 | 시트 연결(3image) | 미연결(2image) |
|---|---:|---:|---:|
| Train 좌우 | 35 | 26 | 9 |
| Train 생성소멸 | 9 | 5 | 4 |
| Train 같은 인물 정상 | 24 | 12 | 12 |
| Train 다른 인물 | 2 | 1 | 1 |
| Train 합계 | 70 | 44 | 26 |
| Validation 합계 | 16 | 9 | 7 |

Validation 연결9건(좌우7·생성소멸1·정상1)은 기존 A와 같습니다. 남은 정상 오탐fp_c24는 카이만 시트가 없어 계속 미지원입니다. 없는 시트나 불확실한 인물을 만들어 연결하지 않았습니다. 미연결 사례도 학습에서 삭제하지 않고 원래 두 컷 입력을 유지합니다.

정상 오류 없음·identity label은 사용자가 이미 확인한 검수 결과를 그대로 사용했습니다. **이번에 추가한 인물–시트 연결은 assistant의 이미지 대조이며 별도 사람 검수 완료로 기록하지 않았습니다.** 이전 사람 annotation에 인물명이 있는 오류 사례의 연결 출처와 구분했습니다.

## 정상 및 다른 인물 연결 목록

| Pair | split | 기준 인물 | 연결 근거 |
|---|---|---|---|
| fp_c02 | train | 봉지은 (BJE) | 단발 갈색 머리·앞머리와 운동 장면 얼굴을 BJE 표정 타일과 대조 |
| fp_c03 | validation | 문영래 (MYR) | 검은 네모 안경·바가지 머리, 기존 A 연결 유지 |
| fp_c04 | train | 문영래 (MYR) | 검은 네모 안경·바가지 머리·후드 외형 대조 |
| fp_c07 | train | 우기명 (WGM) | 검은 바가지형 머리·눈·얼굴 윤곽을 WGM 시트와 대조 |
| fp_c09 | train | 우기명 (WGM) | 군복 컷의 검은 머리·코·눈·얼굴 윤곽을 WGM 시트와 대조 |
| fp_c12 | train | 우기명 (WGM) | 기준 컷의 검은 머리·웃는 얼굴을 WGM 옆얼굴 타일과 대조 |
| fp_c14 | train | 이경호 (LKH) | 후드 안 갈색 머리·붉은 눈을 LKH 얼굴·표정과 대조 |
| fp_c15 | train | 데스애더 (DA) | 93화 기준 인물의 짧은 적갈색 머리·눈썹·얼굴 윤곽 및 검사 컷과 기존 DA 출처 대조 |
| fp_c16 | train | 데스애더 (DA) | 짧은 적갈색 머리·얼굴 피자국·옆얼굴을 DA 타일과 대조 |
| fp_c17 | train | 반시 (BS) | 라벤더색 긴 앞머리·비대칭 옆머리·눈을 BS 시트와 대조 |
| fp_c19 | train | 이신 (LS) | 기준 컷 전경의 긴 갈색 머리·검은 코트·붉은 머리 아이를 안은 구성을 LS 타일과 대조; 검사 컷 시트를 연결하지 않음 |
| fp_c21 | train | 이경호 (LKH) | 갈색 앞머리·눈·얼굴 윤곽을 LKH 시트와 대조 |
| fp_c25 | train | 백예린 (BYR) | 포니테일·크림색 머리끈·옆얼굴을 BYR 시트와 대조 |
| fp_c27 | train | 이경호 (LKH) | 갈색 앞머리·푸른 빛 눈·전투 표정을 LKH 표정 타일과 대조 |

다른 인물fp_c19는 기준 컷 전경의 이신을 연결했습니다. 검사 컷에 등장하는 인물의 시트를 연결한 것이 아닙니다. fp_c22는 전경 카이만이 아니라 아래쪽 모자 쓴 인물, fp_c26은 전경 성인이 아니라 box 속 교복 인물, fp_c28은 이경호가 아니라 아래쪽 무기 인물, fp_c30은 옆 우초롱이 아니라 box 속 금발 인물이므로 주위의 유명 인물 시트를 대신 붙이지 않았습니다. 미연결 이유와 원래 기준 이미지 SHA256은 connections.json에 있습니다.

## 누수 검사와 시트 사본

- 기존 train70/validation16 ID·순서·group·원본 이미지·정답 JSON을 유지했습니다. 원래 SFT는 bundle의 base/에 그대로 복사했고 원본 파일은 수정하지 않았습니다.
- 사용 시트13장 중6장(MYR/DA/BYR/LWY/JGT/CJS)에서 validation 회차의 얼굴·색 자산을 제거했습니다. 제외 대상은 고정 validation7회차와 예약 test 범위(44교시·히어로킬러 전체, 사신소년2부129~155)입니다. 허용되지 않은 다른 작품 출처도 차단합니다.
- Source JSON의 얼굴 종류·회차·순서를 현재 workbook의 그림 탭과13장 모두 대조했습니다. 출처·crop ID·제외 영역·원본 및 사본 hash를 sheet_provenance.json에 기록했습니다.
- 원본 시트는 보존하고 별도 사본만 흰색 mask로 가렸습니다. Mask 밖 pixels를 보존했고 기존 A에 쓰인5장의 사본은 pixel 단위로 동일합니다. 일부 빈칸·caption 잔여 등 기존 mask 레이아웃은 그대로여서 시트 디자인 개선 효과를 이번 준비에 섞지 않았습니다.
- Workbook의 주손·검수 메모·오류 설명 text는 모델 입력에 넣지 않았습니다. 해당 메모에는 validation 회차를 인용하는 내용이 있어 PNG만 연결합니다.
- 시트 reference library는 두 split에서 공유합니다. 시트 자산은 validation/test 회차에서 가져오지 않았습니다. **허용된 인물 reference를 제공한 새로운 회차 pair 평가**이며, 한 번도 본 적 없는 인물이나 시간순 미래 예측 평가가 아닙니다. 문서·모델 사전학습 등 모든 가능한 누수를 제거했다는 의미로 확대하지 않습니다.

## 두 arm과 loss mask

- control/: 기존 두 컷만 제공합니다.
- sheet/: 연결된 사례는 기존 두 컷+시트, 미연결은 두 컷을 제공합니다.
- 두 arm은 동일한 조건부 안내문을 사용합니다. “Picture 3이 제공된 경우…”로 시작해 시트는 identity 참고, 오류 판단은 기존 두 컷 비교로 역할을 구분했습니다. 이전 A 안내문과 문구가 다르므로, 후속 학습은 이 공통 prompt를 사용하는 새 control과 비교해야 합니다.
- Assistant target JSON은 원본과 같습니다. `sheet_sft_core.py`의 별도 loader/encoder가2장·3장 혼합 입력과 source checksums를 검증합니다. 기존2장 전용 loader/학습 코드는 변경하지 않았습니다.
- 실제172개 학습 입력에서 image/prompt token loss가0이고, 정답 token만 supervised 상태이며 판단 field ×5를 유지함을 확인했습니다. 원래 두 이미지 tensor와 정답 token도86쌍 모두 두 arm 간 같습니다. 최대 입력 길이는3069 tokens입니다.
- 미연결26건을 무시하지 않습니다. 새 모델을 학습한 뒤에는 validation16 전체를 새 모델로 다시 추론해야 하며, 미지원7건의 이전 답을 복사하면 안 됩니다.

## 남은 위험과 다음 실행

Train의 시트 제공률은 오류31/44(70.5%), 없음13/26(50%)입니다. 이전처럼 시트 있는 사례가 전부 오류인 상황은 해소했지만, 시트 유무와 label의 상관이 완전히 사라진 것은 아닙니다. 시트 제공/미제공 집단을 따로 평가하고, 향후 노출 방식 조정은 별도 실험으로 기록해야 합니다.

Train 안에서 시트가 있는 좌우4·생성소멸4·없음4를 pilot12로 선정했습니다. 없음4는 같은 인물 정상3·다른 인물1입니다. Model output이 아닌 기존 label·ID·group으로 선정했으며 group 다양성을 우선했습니다. 암기 가능성 진단용이고 독립 validation은 아닙니다. ID는 protocol.json에 있습니다.

후속 실행은 이12건의 새3image 학습 경로를 작은 overfitting test로 점검한 뒤, 같은 base 초기화·같은 update 수의 control/sheet 두 arm으로 비교하는 순서입니다. **현재 준비된 것은 bundle·입력 loader/encoder·field5 검증이며, Colab 전용 새 학습 runner의 optimizer/GPU 실행은 아직 수행하거나 검증하지 않았습니다.** 기존 runner를 그대로 실행하면2image 전용 bundle을 읽으므로 새 loader를 사용하는 runner 연결이 다음 작업입니다. B의 side label 추가는 포함하지 않았습니다.

## 검증과 보존

- 경계 unit3 통과: validation/예약 출처 차단, 두 arm 공통 prompt·사람 target 보존, 잘못된 메시지 구조 거부.
- 실제 processor172입력 통과: train70+validation16 ×2arm, 원래 두 이미지/정답 token86쌍 동일, assistant-only 및 field5 mask172개 검사.
- 잘못된 image 수 거부와 기존2image 경로의3image 거부를 확인했습니다.
- 원래 SFT checksums, 원본 시트13장, 기존 tracked 수정6개와 index 보존 확인. 새 학습·모델 forward·test 실행0.
- 사용자 최신 지시에 따라 GPU 종료 조작은 하지 않았습니다. 마지막 UI 확인은 안내문 실험 완료 후 A100 연결 유지 상태입니다.

[Bundle summary](/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_sheet_v1/summary.json) · [연결 manifest](/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_sheet_v1/connections.json) · [시트 출처 기록](/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_sheet_v1/sheet_provenance.json) · [CPU 검증](/Users/a/Documents/Codex/2026-11-26/lo/outputs/sheet_sft_preflight_2026-11-28.json) · [SFT 입력 ZIP](/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_sheet_v1.zip)
