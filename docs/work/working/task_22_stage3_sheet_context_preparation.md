> 후속 상태: 2026-11-28 A10040에서 A 완료·미채택, GPU 해제 확인. [최종 A 보고서](/Users/a/Documents/Codex/2026-11-26/lo/outputs/character_sheet_A_result_2026-11-28.md)를 우선 확인합니다. 아래는 준비 당시 기록입니다.

# Character sheet(A) 비교 준비·GPU 할당 결과 — 2026-11-27

코드와 다르면 코드를 믿어라. **성능 실험은 아직 미실행이며 새 precision/recall 수치는 없습니다.**

## 완료한 준비

- 기존 epoch20 field5 adapter와 원래 두 컷을 고정하고 character sheet를 세 번째 이미지로 추가하는 비교 코드를 만들었습니다.
- 현재 Drive 표에는15명(복학왕5·사신소년10)의 시트가 있습니다. 표의 검수란은 비어 있지만 사용자가 “사람 검수를 완료했습니다”라고 확인했습니다. 이를 출처로 기록했으며 기존 시트 자체를 다시 검수하라고 요구하지 않았습니다.
- Validation16 중9쌍(좌우7·생성소멸1·같은 인물 정상1)에 시트5장(MYR/BYR/DA/LWY/LKH)을 연결했습니다. 오류 pair의 인물명은 기존 사람 annotation, 정상fp_c03은 기준 컷의 외형 대조로 연결했습니다. 자동 인물-시트 검색 성능이 아닙니다.
- 시트 미지원7쌍은 별도로 표시합니다. 남은 정상 오탐fp_c24의 인물 카이만은 시트가 없어 이 한 건의 감소를 이번 조건으로 검증할 수 없습니다.
- 실험용 사본에서는 validation7회차 및 예약 test 회차에서 가져온 얼굴/색 자산을 흰색으로 제거했습니다. 나머지 pixels와 배치를 유지하고, 원본 시트·정답·SFT·red box는 변경하지 않았습니다. 표의 손·소품·오류 관련 설명을 model에 넣지 않습니다.
- 비교는 threshold 없음/고정 좌우4.44·생성소멸1.69를 함께 보고, 동일9쌍과 전체16쌍을 구분합니다. 시트 미지원7쌍은 그 GPU의 원래 예측을 유지합니다. Threshold 재탐색과 실패한2차 verifier는 적용하지 않습니다.
- Local unit4와 실제L4 준비 과정의 unit4 통과를 확인했습니다. Module compile·dependency closure와 source/입력 hash를 검증했습니다. 이 검사는 모델 추론 성공을 뜻하지 않습니다.

## 실제 GPU 할당 시도

| 요청 | 실제 확인 | 처리 | 모델 generation |
|---|---|---|---:|
| A100 첫 시도 | NVIDIA L4 23,034 MiB | Runner가 모델 로딩 전 GPU 조건 불일치로 중단 | 0 |
| A100 재시도 | Tesla T4 | 셀 첫 GPU 검사에서 중단 | 0 |
| H100 시도 | Tesla T4 15,360 MiB | GPU 확인 셀만 실행 | 0 |

19:41 KST에 runtime 연결 해제·삭제 후 **활성 세션 없음**을 확인했습니다. GPU 할당 실패를 모델의 낮은 성능이나 실험 완료로 기록하지 않습니다.

## 재개 경로

- 프로젝트 `/Users/a/capstone-webtoon`, 작업 scratch `/Users/a/Documents/Codex/2026-11-26/lo/work/sheet_ab/`.
- A100: `colab_cell_retry.txt`를 **새 빈 셀에 한 번만** 넣습니다. Run `sft_v1_a100_sheet_context_e20_02`, 원래16답 완전 재현 후 시트9답, 변경 입력 likelihood 최대18회입니다.
- H100: `colab_cell_h100.txt`를 **새 빈 셀에 한 번만** 넣습니다. Run `sft_v1_h100_sheet_context_e20_01`, 원래16답과 likelihood도 같은 H100에서 새로 측정하고 시트9답과 비교합니다. A100과 출력이 다르면 H100 대조군을 별도로 보고합니다. Likelihood 최대50회입니다.
- 두 경로 모두 generation25(16+9), 학습/test0입니다. 모델·입력·prompt 역할 설명·threshold·시트가 고정돼 있습니다. GPU 가드에 맞지 않으면 실행하지 않습니다.
- Drive 준비 폴더는 `capstone_colab/task22_lora_sft_v1/diagnostics/sheet_context_v1` 및 `sheet_context_h100_v1`입니다. 새 run.json이 있는지 먼저 확인해 중복 실행을 막습니다.
- Notebook `baseline_v4_json1.ipynb`의 cell3은 편집 중 코드가 중복된 실패 기록입니다. 재실행하지 않습니다. Cell4는 A100 재시도 가드, cell5는 GPU 종류 확인용입니다. **모두 실행을 누르지 않습니다.** 기존 셀에 fill/setValue를 하면 append될 수 있으므로 반드시 새 빈 셀에 입력하고 화면으로 확인합니다.

## B 진행 상태

기존 좌우 자료를 찾았고, 사람 검수 설명에서 train28·validation8쌍의 단순 좌우를 구조적으로 추출했습니다. 그러나 정상 pair의 side label과 양손 배치 등36쌍(train31·validation5)의 추가 확인이 필요합니다. 생성소멸/다른 인물14건의 보조 field 처리 규칙도 고정해야 합니다. 별도 검색 보고서와 확인 페이지를 준비했으며 아직 B 학습을 하지 않았습니다.

- B 검색 보고서: `outputs/side_label_search_2026-11-27.md`
- B 확인 페이지: `outputs/side_label_review_v1/index.html`, local `http://127.0.0.1:8877/`
- 실제 사용자 검수는0/36입니다. QA 저장·다운로드는 별도 저장소와 QA_ONLY 파일로 분리했습니다.

원래 순서는 A의 실제 비교 결과를 먼저 보고한 뒤 B 학습입니다. 새GPU 결과나 미확인 label을 임의로 채워 완료 처리하지 않았습니다.
