# 예측 종류별 threshold 적용 보고서 — 2026-11-27

이 문서는 실행 당시의 기록입니다. 코드와 다르면 코드를 믿고 원시 출력과 policy를 확인합니다.

- Issue: #22; 계획서: `docs/work/plans/task_22_plan.md`

## 한 일

사용자 지정값 **좌우4.44·생성소멸1.69**를 기존 모델 출력에 적용했습니다. 정상 FP는 공통 threshold의2/3에서1/3으로 줄었고 좌우 recall9/10·생성소멸 recall1/2는 유지됐습니다. 전체 구조 정답은10/16→11/16입니다. (소스 확인)

기존 A100 실행에서 저장한 원래 답16개와 차이 field 상대 log likelihood를 그대로 재사용했습니다. 이번 실행은 CPU 후처리·재채점이며 새 GPU inference나 재학습이 아닙니다. 결과는 `class_specific/answers.jsonl`에 별도로 저장했고 기존 원시 답·score는 보존했습니다.

## 비교 결과

| 조건 | 좌우 threshold | 생성소멸 threshold | 정상 FP↓ | 좌우 recall↑ | 생성소멸 recall↑ | 구조 정답↑ |
|---|---:|---:|---:|---:|---:|---:|
| 후처리 미적용 | 없음 | 없음 | 3/3 (100.0%) | 9/10 (90%) | 1/2 (50%) | 9/16 |
| 이전 공통 설정 | 1.6874988228094594 | 1.6874988228094594 | 2/3 (66.7%) | 9/10 (90%) | 1/2 (50%) | 10/16 |
| 공통1.69 | 1.69 | 1.69 | 2/3 (66.7%) | 9/10 (90%) | 1/2 (50%) | 10/16 |
| 이번 분리 설정 | 4.44 | 1.69 | 1/3 (33.3%) | 9/10 (90%) | 1/2 (50%) | 11/16 |

이전의 정확한 공통값1.6874988228094594와 반올림값1.69는16개 판정이 모두 같았습니다. 이번 적용값은 사용자가 지정한 **정확한4.44/1.69**이며 이전 제안의 midpoint 값으로 대체하지 않았습니다.

정상 FP의 분모3은 같은 인물 정상 pair입니다. 좌우·생성소멸 recall은 해당 종류까지 맞힌 비율입니다. 구조 정답은 같은인물·차이·종류·부위·소품의 유효 정답 일치이며 자유 근거 문장은 포함하지 않습니다.

| 보조 지표 | 이전 공통 설정 | 분리 설정 |
|---|---:|---:|
| Binary error recall | 11/12 | 11/12 |
| 생성소멸 구조 정답 | 1/2 | 1/2 |
| 좌우 구조 정답 | 8/10 | 8/10 |
| 다른 인물 FP | 1/1 | 1/1 |
| Identity 정답 | 15/16 | 15/16 |
| 종류 일치 precision | 71.43% | 76.92% |
| 종류 일치 recall | 83.33% | 83.33% |
| 종류 일치 F1 | 76.92% | 80.00% |

## 바뀐 사례와 남은 오류

- **fp_c03:** 원래 좌우 예측, margin2.6249991357335034. 공통1.69에서는 경고를 유지했지만 좌우4.44에서 보류돼 정상 오탐이 해소됐습니다.
- **fp_c23:** 원래 생성소멸 예측, margin1.3749988079082982. 생성소멸1.69 미만이어서 이전처럼 경고를 보류합니다.
- **fp_c24:** 원래 좌우 예측, margin6.374998642133022. 좌우4.44 이상이므로 정상 오탐이 남습니다.
- **r48_49:** 실제 생성소멸 정답, margin1.9999988377106206. 생성소멸1.69 이상으로 유지됩니다.
- **r62_63:** 실제 좌우 정답, margin6.249998638407732. 좌우4.44 이상으로 유지됩니다.
- **r111:** 실제 생성소멸이지만 모델은 좌우로 예측했습니다. 정답이 아니라 원래 예측을 따라 좌우 threshold로 처리하며 기존 오분류는 그대로입니다. 다른 인물 fp_c20의 오탐과 기존 없음 r45도 달라지지 않았습니다.

이전 공통 설정 대비 구조 판정이 달라진 것은 fp_c03 한 건입니다. 두 설정 모두 오류 근거를 새로 생성하지 않았습니다. 후처리의 경고 보류 문장은 모델이 다시 확인한 정상 판정이나 사람의 검수 결과가 아닙니다.

## 적용 방식과 실험 기록

- 현재 개발 policy: `class_threshold_policy.json`, routing=`original_greedy_predicted_kind_not_gold`, 좌우4.44·생성소멸1.69.
- 기존 오류 경고에서 `margin >= 해당 예측 종류의 threshold`이면 유지하고 미만이면 경고를 보류합니다. 보류 시 차이·종류·부위·소품을 없음으로 바꾸고 원래 identity를 유지합니다. 원래 없음·invalid는 새 오류로 바꾸지 않습니다.
- Score는 이전과 같은 **차이 있음/없음 후보 suffix의 log likelihood 합 차이**입니다. 종류별 probability를 새로 구한 것이 아닙니다. Full-vocabulary log_softmax, 각 후보3token, 공통 prefix 제외, calibrated probability 아님.
- 원래 모델: Qwen/Qwen3-VL-8B-Instruct, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, field5/20epoch adapter, rank8/alpha16/dropout0.05, bf16/SDPA.
- 원래 inference: A100-SXM4-80GB, 고정 v4 prompt·원래 이미지32장·red box·processor·greedy-schema decoder. Source run `sft_v1_a100_threshold_e20_01`에서 원래 답16/16을 재현한 기록을 재사용합니다.
- 고정 adapter digest: `86ea0bd6784cd33694ee661aaa85885c9ae2229962c74fc7f88a9389ffdf772b`.
- 이번 실행: 2026-11-27T05:58:09.827986+09:00, CPU postprocessing4조건×16건. 새 generation0·likelihood forward0·optimizer update0·train/test generation0.
- 적용 위치: 별도 `class_specific/answers.jsonl` 및 재사용 가능한 `code/apply_class_threshold.py`. 기존 GPU notebook과 원시 모델 답을 덮어쓰지 않았습니다. 운영 service에 배포한 작업이 아닙니다.

## 검증 결과

- Unit test5개 통과: 동일 score의 예측 종류별 분기, 정확한 경계의 유지/직전 float 보류, 기존 정상·다른 인물·invalid 보존, 원본 불변·provenance, 중복 ID·누락/비정상 score 거부.
- 독립 verifier에서 원시 token log probability 합과 margin을 재계산했습니다. 4조건64개 판정을 직접 구성해 threshold routing·보류 집합·schema·정상 FP·종류별 confusion counts·구조 정답을 비교했습니다.
- 이전 정확한 공통 threshold 결과를 기존 artifact와 완전히 대조했습니다. 공통1.69와 판정이 동일하고, 분리 설정의 새 보류 대상은 fp_c03 한 건임을 확인했습니다.
- 이전 artifact76개와 기존 tracked 변경6개의 hash, branch/HEAD/index를 보존했습니다. 현재 source7개 snapshot과 hash를 보존했습니다. Commit/push는 하지 않았습니다.

## 남은 문제·확인 필요

정상3·생성소멸2의 작은 validation을 반복 사용했고, 이번 threshold 역시 이미 본 score를 근거로 선택됐습니다. **새로운 독립 성능 검증이 아니라 기존 validation에서 후처리 설정을 적용한 결과**입니다. 별도 데이터에서 효과와 threshold 안정성을 확인하기 전에는 최종 test 성능이나 일반화 개선으로 확정하지 않습니다.

정상 오탐1/3과 다른 인물 오탐1/1이 남으며 생성소멸은 여전히1/2입니다. 이 결과만으로 높은 정확도 목표를 달성했다고 보지 않습니다. 사람이 선택한 pair·기존 target box가 주어진 평가이며 일부 오류 box는 assistant 지정입니다. 전체 회차 end-to-end 성능과 구분합니다.

## 다음 단계 제안

분리4.44/1.69를 후속 비교의 개발 후보로 보존합니다. 남은 좌우 오탐에 대한 2차 검증이나 팀의 추가 데이터로 학습하는 실험은 이번에 실행하지 않았습니다. 추가 데이터 제작은 팀원 담당이며 기존48후보 재검수는 요구하지 않습니다.

## GPU 할당 해제

사용자의 추가 지시에 따라 보고서·결과 저장과 검증을 마친 뒤 Aside에서 해당 Colab의 runtime 연결 해제 및 삭제를 실행했습니다. 세션 관리에서 해당 runtime이 더 이상 실행 중이 아님을 확인했습니다. 2026-11-27 06:07 KST 기준입니다. 저장한 결과는 로컬 산출물에 보존했습니다.

## 재현과 산출물

원래 archive를 `PRIOR`로 지정해 다음 명령을 실행합니다. 새 출력 경로가 필요하며 기존 결과를 덮어쓰지 않습니다.

```sh
python apply_class_threshold.py --prior PRIOR --output NEW_OUTPUT
```

`comparison.json`, 네 조건의 `answers.jsonl/score.json/metrics.json`, `class_specific/decisions.jsonl`, `paired_results.json`, `verification.json`, source/policy 및 원래 답·likelihood·metadata·입력 audit의 증거 사본을 함께 저장했습니다. 이미지·adapter는 중복 저장하지 않았고 원래 검증 archive와 contract/hash를 참조합니다.
