# 2026-11-27 Train12 overfitting 진단

- 맥락: Field5 및 class-balanced 실험에서도 정상 FP3/3·생성소멸 구조 정답0/2가 남았습니다. 사용자가 train의 좌우4·생성소멸4·없음4를 반복 학습해 구조 정답12/12 도달 여부를 확인하도록 지시했습니다.
- 결정: Model 출력과 무관하게 기존 train에서 12개 입력을 고정하고 fresh base/LoRA r8로 시작합니다. Field5 유지, 균등 subset의 class weight1, LoRA dropout0/weight decay0, lr1e-4(첫3update 1/3·2/3·1 이후 고정), 최대180update/30update마다 정답 없는 생성 평가, 최초 구조12/12에서 중단합니다.
- 대안: 전체70건에서 가중치를 추가 탐색하는 대신 작은 subset의 학습 가능성을 먼저 확인합니다. 일반화 성능 비교를 위해 기존3epoch 조건을 유지하는 안은 반복 노출이 부족한지 구분하기 어려워 이번 암기 진단에는 사용하지 않습니다.
- 결과: 2026-11-27 A100 실행에서 구조 정답이 학습 전1/12 → update30의3/12 → update60의12/12로 올라 최초 합격에서 종료했습니다. 각 example20회 노출, validation/test generation0회입니다. 초커1건의 근거 반복이 남았으므로 전체 답변 품질이나 일반화 성공으로 해석하지 않습니다. 진단 adapter를 배포 모델로 승격하지 않습니다. 원시 기록과 해석은 `../work/working/task_22_stage3_overfit12_result.md`에 보존했습니다.
