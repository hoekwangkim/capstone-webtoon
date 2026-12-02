# v4-json1 실행 전 검증 기록

- 시각: 2026-11-26T20:27:25.638955+09:00
- local unit test: 20/20 통과. 한국어 JSON, enum, cross-field 일관성, 길이 제한, 잘린 JSON, EOS 누락·token 한도 도달을 검사했습니다.
- 입력: 63쌍, 원본 파일 37개 모두 존재합니다. 기존 입력·prompt는 그대로 유지합니다.
- 개발용 GPU smoke / 63쌍 GPU 재측정: 아직 실행되지 않았습니다.
- Colab 연결: Aside와 Chrome에서 A100 할당을 시도했고, UI에서 “백엔드를 할당하지 못했습니다. GPU이(가) 있는 백엔드를 사용할 수 없습니다.”가 표시됐습니다. computing unit 554.27, 활성 세션 0개를 확인했습니다.
- 사용자 답변: A100 조건 유지. H100으로 변경하지 않습니다. A100 고용량 RAM 구성으로도 할당 대기가 이어졌습니다.
- 실제 tokenizer/decoder 연결 검사: 고정 model revision + transformers 5.22.2에서 한국어·80자 경계·escape 3건 통과했습니다. model weight를 불러오거나 generation을 실행한 검사는 아닙니다.
- 설치 함정: 동일한 package version이 있으면 지정한 upstream archive가 설치되지 않을 수 있어 force-reinstall 및 direct_url revision 검사로 방지했습니다.
- 이전 baseline의 무효 출력 1건과 원시 결과는 보존했습니다. 수정 코드의 실제 모델 적용 성공과 새 성능은 아직 확인 필요입니다.

기술 근거: [LM Format Enforcer upstream](https://github.com/noamgat/lm-format-enforcer/tree/817f944fcc8851917c40300a47f62d1defc3ffc3), [Transformers integration](https://github.com/noamgat/lm-format-enforcer/blob/817f944fcc8851917c40300a47f62d1defc3ffc3/lmformatenforcer/integrations/transformers.py).

- 최종 연결 시 Colab이 A100을 사용할 수 없다며 L4를 자동 할당했습니다. 모델 평가 없이 해당 notebook runtime만 종료했으며 설정은 A100으로 복원했습니다. 별도의 알 수 없는 GPU 세션은 종료하지 않았습니다.
