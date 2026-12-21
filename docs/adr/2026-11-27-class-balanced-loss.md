# 2026-11-27 종류별 class-balanced loss 비교

- 맥락: 판단 field weight5에서도 validation16건 모두 좌우 예측, 정상 FP3/3·다른 인물 FP1/1·생성소멸 recall0/2였습니다. 사용자가 field5를 유지하고 class-balanced loss만 추가하도록 지시했습니다.
- 결정: Train70의 종류 수35/9/26만으로 weight=N/(3*n_class)를 계산해 field5 example loss에 곱합니다. Dataset·순서·seed·초기 adapter·3epoch·54update·기존 unweighted validation NLL 선택 기준을 유지하고 새 base 초기 상태에서 시작합니다.
- 대안: Oversampling은 example 노출 횟수와 순서까지 달라지므로 이번에는 사용하지 않습니다. Learning rate·학습 길이·checkpoint 기준 변경과 field5 제거도 동시에 적용하지 않습니다.
- 결과: 생성소멸 종류 recall0/2→1/2이나 해당1건도 부위·소품이 틀려 구조 정답0/2입니다. 정상 FP3/3·다른 인물 FP1/1 유지, field5-only 대비 좌우 recall10/10→8/10·F1 71.43%→64.29%, control FP4/6→3/6입니다. 개선 모델로 채택하지 않고 추가 weight 탐색도 하지 않았습니다. 상세는 `../work/working/task_22_stage3_class_balanced_result.md`에 남깁니다.
