# 2026-11-27 고정 모델 threshold 진단

- 맥락: 입력 crop으로 정상 FP3/3이 줄지 않았고 추가 데이터는 팀원이 제작 중입니다. 사용자가 기존 모델·원래 입력을 유지하는 threshold 실험을 지시했습니다.
- 결정: 차이 있음/없음의 token log likelihood 합 차이로 기존 오류 경고만 보류하며 모든 attainable threshold 판정을 비교합니다. 정상 FP 감소와 좌우·생성소멸 기존 recall 유지를 동시에 요구합니다.
- 대안: Model이 말하는 자신감 수치는 calibration 근거가 없어 쓰지 않습니다. 재학습·crop·type 재분류는 변수를 추가하므로 이번 실험에 포함하지 않습니다.
- 결과: 개발 validation에서 정상 FP가 3/3 → 2/3으로 줄고 좌우 recall9/10·생성소멸 recall1/2를 유지하는 threshold 후보를 찾았습니다. 최종 채택은 하지 않았습니다. 같은 validation에서 측정한 진단이며 독립 test 성능이 아닙니다.
