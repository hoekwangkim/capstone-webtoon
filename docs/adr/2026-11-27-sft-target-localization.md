# 2026-11-27 SFT target 연결

- 맥락: 오류 원본 39 pair에 여러 컷·인물·annotation이 섞여 있고, 현재 prompt는 red box의 한 인물과 단일 JSON을 요구합니다.
- 결정: 기존 split을 유지하며 대상 장면·box별 입력을 만들고, 동일 장면의 복수 정답은 canonical target 하나와 acceptable_targets로 보존합니다. AI가 지정한 box는 사람 검수 label과 출처를 구별합니다.
- 대안: composite 전체를 단일 target으로 학습하거나 같은 입력에 서로 다른 target을 반복 연결하는 안은 대상 모호성과 상충 supervision 때문에 사용하지 않았습니다. 식별이 어려운 3행을 임의로 채우는 대신 보류했습니다.
- 결과: 오류 56건과 기존 negative 30건의 SFT 입력을 생성했습니다. 사람 box 검수·GPU 학습은 별도이며, 향후 validation의 부위·소품 채점에는 복수 유효 정답을 반영해야 합니다.
