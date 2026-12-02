# baseline v4-json1 수정·검증 보고서

현재 상태: JSON 출력 제어 코드와 local 검증은 완료했습니다. A100 GPU 할당이 되지 않아 실제 model의 개발용 smoke와 63쌍 재측정은 아직 실행하지 못했습니다. **baseline 미확정**입니다. (소스·실행 확인)

## 변경 사항

- 기존 v4 prompt·63개 pair·이미지 전처리·Qwen3-VL-8B-Instruct checkpoint를 유지했습니다.
- JSON schema-constrained decoding을 적용했습니다. 근거 최대 80자, 소품 최대 24자, 출력 최대 1024 tokens입니다.
- 같은인물·차이·종류의 일관성, 필수 field, enum을 제한합니다. 정답 label은 decoder에 전달하지 않습니다.
- EOS 종료와 전체 schema를 검증합니다. 잘린 JSON을 사후 복원하거나 정상 답으로 간주하지 않습니다.
- model과 processor의 revision을 모두 고정합니다. decoder도 upstream commit을 고정하고, 설치 출처가 일치하지 않으면 실행을 거부합니다.
- 실행마다 원시 답·hash·환경·종료 상태·실패 기록을 저장하며, 기존 실패 실행은 보존합니다.

## 검증

| 검사 | 결과 |
|---|---|
| 평가·출력 protocol unit test | 20/20 통과 |
| 실제 Qwen tokenizer + decoder | 한국어·80자 경계·escape 3/3 통과 |
| 원본 파일 확인 | 63쌍에 쓰는 원본 파일 37개 확인 |
| prompt와 입력 | 기존 실행과 동일 |
| 실제 GPU generation | 미실행 |
| 63쌍 재측정·성능 확정 | 미완료 |

설치 과정에서 기존 0.11.3 package가 남아 Transformers 5 import가 실패한 사례를 확인했습니다. 고정 upstream commit을 force-reinstall한 뒤 실제 tokenizer 검사가 통과했으며, Colab 설치 셀에도 같은 조치를 반영했습니다. 실제 model weight를 로드해 generation을 검사한 것은 아닙니다.

## 실행 환경과 다음 순서

- model: `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
- GPU: **A100 유지** — 사용자가 H100 변경을 원치 않는다고 답했습니다.
- bf16, quantization 없음, greedy, seed 20261126, 이미지 최대 800000 pixels
- Transformers 5.22.2, accelerate 1.15.0, pillow 11.3.0, jsonschema 4.26.0
- decoder commit: `817f944fcc8851917c40300a47f62d1defc3ffc3`
- [실행 notebook](https://colab.research.google.com/drive/1g40LQ89uGJaCS-Jp7E5U34EApisTjJBZ)

Colab에서 “백엔드를 할당하지 못했습니다. GPU이(가) 있는 백엔드를 사용할 수 없습니다.”를 확인했습니다. 사용 가능한 computing unit 554.27, 활성 세션 0개도 확인했으므로 당시 모델 실행은 시작되지 않았습니다. A100 고용량 RAM 구성에서도 연결 대기가 이어졌고, 마지막에는 “선택한 GPU 유형을 사용할 수 없습니다. 현재 L4에 연결되어 있습니다.”라는 안내와 함께 L4가 자동 할당됐습니다. 모델 평가는 실행하지 않고 이번 notebook의 L4 runtime을 연결 해제·삭제했으며, notebook 설정은 A100으로 복원했습니다. 세션 관리에서 이번 baseline notebook이 목록에서 사라진 것을 확인했습니다. 별도로 표시된 “알 수 없는 노트” GPU 세션은 소유를 확인할 수 없어 종료하지 않았습니다.

A100 연결 후 notebook의 순서는 dependency 설치 → Drive mount 및 unit test → 개발용 3쌍×2회 → 형식·반복 일치 통과 시 고정 63쌍 전체 재측정 → ZIP 다운로드입니다. 다운로드 뒤 63개 unique key, schema, EOS, 입력·이미지 hash, 독립 재채점을 확인해야 baseline을 확정할 수 있습니다.

## 해석 제한

- 이번 수정은 기존 test에서 발견된 형식 실패를 참고했습니다. 재측정 결과는 오염 이력이 있는 고정 benchmark의 개발 비교 기준이며, 독립 최종 test 성능이 아닙니다.
- 후속 LoRA는 동일한 prompt·입력·decoder·A100 환경에서 비교해야 합니다.
- JSON 형식이 맞는다는 것은 오류 판정이 정확하다는 뜻이 아닙니다. 새 precision·recall·F1은 아직 없습니다.
- LoRA 학습·commit·push·PR은 수행하지 않았습니다.

기술 근거: [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer/tree/817f944fcc8851917c40300a47f62d1defc3ffc3), [Transformers integration](https://github.com/noamgat/lm-format-enforcer/blob/817f944fcc8851917c40300a47f62d1defc3ffc3/lmformatenforcer/integrations/transformers.py). (외부 소스 확인)

## A100 연결 재확인 — 2026-11-26T20:42:31.132371+09:00

사용자의 재확인 요청에 따라 A100 고용량 RAM 연결을 시도했습니다. 실제 runtime은 `T4 고용량 RAM(Python 3)`으로 표시됐습니다. 모델 generation과 재측정은 실행하지 않고 해당 runtime을 연결 해제·삭제했습니다. 연결 종료 후 GPU 설정은 A100으로 표시됐습니다. 새 점수는 없으며 baseline은 미확정입니다. (UI 확인)

정리 후 세션 관리에서 **활성 세션 없음**을 확인했습니다.
