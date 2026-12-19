# 2026-11-27 판단 field 가중 loss 비교

- 맥락: 기존 LoRA는 정상 오탐4/4·생성소멸 recall0/2였고, validation loss 감소의82.63%가 근거 문구 재현에서 발생했습니다. 사용자가 데이터는 그대로 두고 판단 field loss만 높여 재학습·비교하도록 지시했습니다.
- 결정: 같은인물·차이·종류·부위·소품 값 token의 weight를5, 나머지 assistant token을1로 두고 example마다 sum(weights)로 정규화합니다. 같은 base와 adapter 초기값에서3epoch를 다시 학습하며, dataset/seed/sampling/learning rate/기존 unweighted validation NLL checkpoint 기준을 고정합니다.
- 대안: 근거를 제거하거나 sampling·checkpoint 기준까지 함께 바꾸는 안은 여러 요인이 섞이므로 이번 비교에서는 사용하지 않습니다. Weight5는 효과를 확인할 첫 설정이며 최적값으로 확정한 것이 아닙니다.
- 결과: 같은 validation16에서 F1 66.67%→71.43%였으나 전부 좌우로 예측했습니다. 정상 FP3/3·다른 인물 FP1/1·생성소멸 recall0/2·동일 이미지 control FP4/6은 모두 그대로여서 개선 모델로 채택하지 않습니다. 가중치를 추가 탐색하지 않았으며 원시 결과와 검증은 `../work/working/task_22_stage3_weighted_result.md`에 기록합니다.
