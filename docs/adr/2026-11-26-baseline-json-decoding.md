# baseline JSON 출력 제약과 종료 검사 방식

- 맥락: v4 1차 실행에서 63개 중 1개의 근거가 반복되어 160-token 한도에서 JSON이 잘렸습니다. 사용자가 형식 수정과 재측정을 승인했습니다.
- 결정: 같은 prompt·입력·model을 유지하고 schema-constrained decoding, 근거 80자·소품 24자 제한, 1024-token 예산, EOS·schema 사후 검증을 v4-json1 비교 조건으로 고정합니다. library는 transformers 5 대응 upstream commit으로 고정합니다.
- 대안: token 한도만 늘리기는 반복 출력을 제한하지 못하고, 잘린 JSON의 사후 수선은 원시 답을 바꾸므로 선택하지 않았습니다. PyPI 0.11.3은 transformers 5에서 이동한 import를 사용해 해당 수정이 있는 upstream commit을 골랐습니다.
- 결과: 후속 LoRA에도 동일한 decoder를 적용해야 합니다. 기존 실패 결과를 보존하며, test의 형식 오류를 보고 수정했으므로 이 benchmark는 오염 이력을 가진 개발 비교 기준입니다. 독립 최종 test와 구별합니다. 실제 통과 여부와 성능은 재측정 보고서에 남깁니다.
