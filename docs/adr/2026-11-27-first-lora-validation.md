# 2026-11-27 첫 LoRA validation 비교

- 맥락: SFT v1의 train 70/validation 16과 A100 80GB runtime이 준비됐고, 사용자가 base 평가 후 작은 LoRA 학습을 지시했습니다.
- 결정: 양자화 없이 bf16 base를 고정하고 text decoder attention q/k/v/o의 rank 8 LoRA만 3 epoch 학습합니다. 실제 processor의 prompt prefix를 검증한 뒤 assistant token만 loss에 넣고 validation token NLL로 checkpoint를 고릅니다.
- 대안: TRL의 template 자동 수정에 의존하는 구성 대신 작은 PyTorch loop를 사용했습니다. 기존 prompt/template·generation 조건을 유지하고 image 확장 뒤 loss mask를 직접 검증하려는 목적입니다. 전체 linear layer·vision encoder까지 학습하는 안은 이번 작은 실험에서 제외했습니다.
- 결과: base/LoRA는 같은 validation 16건·GPU·dtype·decoder로 비교합니다. Validation 선택 편향과 assistant 지정 box의 한계를 보고하며, 이 결과를 독립 test 성능으로 제시하지 않습니다.
