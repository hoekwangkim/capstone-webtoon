# 2026-11-27 Train70 학습량 확대

- 맥락: Train12 overfitting 진단은 구조12/12에 도달했지만 기존 train70의 field5 모델은 validation에서 정상 FP3/3·생성소멸 구조0/2였습니다. 사용자가 train70 전체의 학습량을 늘리고 train/validation 지표를 비교하도록 지시했습니다.
- 결정: 기존 field5-only의 data·prompt·seed·fresh 초기값·r8·dropout.05·weight decay.01·lr1e-4·batch1/accumulation4를 유지하고3→20epoch(54→360update)로 늘립니다. Cosine schedule의 horizon도360으로 늘어납니다. 기존3epoch adapter의 train70/validation16을 먼저 평가하고 새3·10·20epoch에서 양쪽 전체를 생성 평가합니다. 최종 보고 checkpoint는 validation에 따라 고르지 않고 사전 지정한20epoch입니다.
- 대안: Class-balanced loss는 앞선 실행에서 정상 FP를 줄이지 못했고, train12 진단의 dropout0/weight decay0까지 적용하면 변경 원인이 추가되므로 사용하지 않습니다. 평가 후 가장 잘 나온 epoch로 최종 결과를 바꾸는 안도 사용하지 않습니다.
- 결과: 20epoch에서 train 구조70/70·정상 FP0/24·생성소멸 구조9/9를 달성했습니다. Validation은 구조9/16·정상 FP3/3로 기준과 같고 생성소멸 구조만0/2→1/2로 개선됐습니다. Train/validation 격차가 커 높은 정확도 목표 달성 모델로 채택하지 않습니다. 학습 예산과 연결된 schedule 길이의 실험이며 순수 반복 횟수만의 인과 효과로 단정하지 않습니다. Test generation0, 원시344개·3개 adapter 독립 검증 통과. 상세 결과는 `../work/working/task_22_stage3_longtrain_result.md`에 보존했습니다.
