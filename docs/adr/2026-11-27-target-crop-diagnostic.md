# 2026-11-27 고정 모델의 target crop 진단

- 맥락: Train70을 모두 맞혀도 validation 정상 FP3/3과 생성소멸 미검출이 남고 작은 소품·box 가시성 문제가 관찰됐습니다. 추가 데이터는 팀원이 제작하며 사용자가 입력 진단을 지시했습니다.
- 결정: 최신 epoch20 adapter와 A100 환경을 동결하고 validation16 전체에서 원래 입력 재현 후 기존 box의 각 방향25% 여백 crop을 비교합니다. 원본 view에서 crop하고 기존 resize 상한·테두리·processor·prompt·decoder를 유지합니다.
- 대안: Box 경계에 딱 맞추는 crop은 주변 동작 맥락을 더 잃으므로 여백을 둡니다. 오류에 맞춰 box를 고치거나 해상도 상한도 함께 높이면 효과가 섞이므로 이번 비교에서는 제외합니다. 이미 축소된 입력을 다시 crop하는 대신 원고 view에서 기존 렌더링 절차를 적용합니다.
- 결과: 원래 입력32장의 pixel 재현과 crop 경계6개 검사를 통과했습니다. Crop은 문맥과 대상 scale/vision token을 함께 바꿀 수 있어 순수 해상도 효과로 해석하지 않습니다. 결과 확인 후 규칙을 재조정하지 않으며 test·학습 데이터는 변경하지 않습니다.

실행 관측: 입력 crop 진단 완료. 원래 답16/16 재현, 정상 FP3/3→3/3, 생성소멸 종류1/2→1/2·구조1/2→1/2, 전체 구조9/16→8/16. 동결 epoch20 adapter/A100, 새 generation32·update0·test0. `../working/task_22_stage3_input_crop_result.md`에 보고했습니다.
