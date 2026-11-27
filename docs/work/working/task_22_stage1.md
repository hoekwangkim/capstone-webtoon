# v4 baseline 1차 실험 보고서

- 작성일: 2026-11-26
- Issue: [#22](https://github.com/hoekwangkim/capstone-webtoon/issues/22)
- 상태: **63쌍 inference·채점·원시 답 검증 완료. JSON 형식 오류 1건으로 최종 성능 보고 기준은 미통과입니다. LoRA 학습은 하지 않았습니다.**
- 이 문서는 이번 실험의 관찰 기록입니다. 구현 동작이 다르면 코드를 믿고 실행 조건을 다시 확인합니다.

## 결과

좌우·생성소멸로 범위를 맞췄지만 높은 precision·recall 목표를 달성하지 못했습니다. 주요 평가의 오류 13건 중 3건을 종류까지 맞혔고 10건을 놓쳤습니다. 정상 39건 중 20건은 정상 판정, 18건은 오탐, 1건은 JSON이 잘려 판정 불가였습니다. (실행 결과 확인)

아래는 **형식 오류를 정상 판정이나 TP로 처리하지 않은 참고 집계**입니다. scorer의 `valid_for_reporting`은 `false`입니다. 논문의 최종 성능이나 승인된 LoRA 비교 기준으로 바로 사용하지 않습니다.

| 평가 | Precision | Recall | F1 |
| --- | --- | --- | --- |
| 오류 유무 | 14.29% (3/21) | 23.08% (3/13) | 17.65% |
| 오류 종류 일치 micro | 14.29% (3/21) | 23.08% (3/13) | 17.65% |
| 좌우 | 5.56% (1/18) | 16.67% (1/6) | 8.33% |
| 생성소멸 | 66.67% (2/3) | 28.57% (2/7) | 40.00% |

- 주요 묶음: 오류 13건(좌우 6, 생성소멸 7) + 정상 39건 = 52쌍입니다.
- 종류 일치: TP 3 / FP 18 / FN 10입니다. 좌우는 TP 1 / FP 17 / FN 5, 생성소멸은 TP 2 / FP 1 / FN 5입니다.
- 오류 유무 집계의 TN은 20입니다. TP + FP + FN + TN = 51이며, 나머지 정상 1건은 invalid입니다. 그 1건을 맞힌 것으로 계산하지 않았습니다.
- 주요 묶음에서 종류·부위까지 맞힌 수는 2건입니다.
- 가르마 별도 묶음은 11쌍 중 6쌍에서 좌우 label을 출력했습니다. 정상 대조군이 없으므로 이 묶음의 precision을 주장하지 않습니다.
- 전체 출력은 정상 schema 62개, invalid JSON 1개입니다. 종류별 분모가 작으므로 일반화 성능을 확정하지 않습니다.
- 답 순열 500회(seed 20261126)의 종류 일치 F1 평균은 0.1474입니다. 신뢰구간이나 유의성 검정 결과가 아닙니다.

## 형식 오류 원인

`nodiff|n38`의 출력이 `max_new_tokens=160`에 도달했고, 근거 문자열과 JSON의 닫는 기호 없이 끝났습니다. 출력의 종류에는 좌우를 적었지만 근거에서는 눈의 색 변화와 해당 범주가 아니라는 설명을 반복했습니다. 출력 형식 실패와 근거의 모순이 함께 관찰됩니다. 이미지 자체의 정답을 이번에 다시 검수했다는 뜻은 아닙니다.

잘린 JSON을 추측으로 복구하거나 정답에 맞춰 label을 수정하지 않았습니다. 출력 길이를 늘리면 해결된다고 아직 단정할 수 없습니다. 개발용 사례에서 종료·JSON 형식·invalid 처리 정책을 검증하고 조건을 고정해야 합니다. 조건을 바꾸면 별도 baseline으로 재측정해야 합니다.

## 실제 실행 조건

| 항목 | 조건 |
| --- | --- |
| model | Qwen/Qwen3-VL-8B-Instruct, 추가 학습 없음 |
| checkpoint | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| GPU | NVIDIA A100-SXM4-40GB |
| dtype / quantization | bf16 / 없음 |
| generation | greedy, seed 20261126, 최대 160 tokens |
| 이미지 처리 | 기존 pair·red box 유지, 이미지당 resize 상한 800,000 pixels |
| package | torch 2.14.1+cu130, CUDA 13.0, transformers 5.22.2, accelerate 1.15.0, pillow 11.3.0 |
| baseline 실행 | 1회, 63쌍 |
| 시각 | 2026-11-26 19:16:03–19:22:36 KST, 약 6분 33초 |

`model.config._commit_hash`는 이 환경에서 `None`이었습니다. smoke test 직후 cache의 `refs/main`과 단일 snapshot을 확인해 `provenance.json`에 보존했습니다. 본 평가는 `HF_HUB_OFFLINE=1`로 해당 cache만 사용했습니다. 기본 `run.json`의 누락된 값을 몰래 바꿔 넣지 않았습니다.

- input SHA-256: `eb27e3ba297234d3d6ac7675e0f54f47ad99f3ffdc455a5fa307d07a99343543`
- prompt SHA-256: `bb74a87943f0ed41603c33fb8adc583b0d79bd8a5b6f1b4ec1aa329812062803`
- 최종 원시 답 SHA-256: `514a523b28ec65d361fd2f02a8b9875fbfde099d9d15343931735eefdaf199bb`

실제 prompt 전문은 `run.json`과 `judge_v4.txt`, 개별 답·이미지 hash·token 수·소요 시간은 `answers.jsonl`에 있습니다. test 정답과 파일 이름은 model prompt에 넣지 않았습니다.

## Smoke test와 검증

복학왕 3화의 개발용 pair 3개를 두 번씩 입력했습니다. 6/6개가 schema를 통과했고 반복 3/3쌍의 답이 일치했습니다. 정답 label 없는 형식·반복 검사이며 모델 성능 평가나 LoRA 학습이 아닙니다. 본 평가에서 JSON 오류가 발생했으므로 작은 smoke test만으로 출력 안정성을 보장할 수 없다는 한계도 확인했습니다.

- 준비 단계의 unit test 12개가 통과했습니다. 채점·중복·누락·잘못된 종류·Unicode 경로 등을 검사했습니다.
- 변경한 notebook template과 generator의 syntax를 검사했고, 실제 baseline cell과 template이 일치함을 확인했습니다.
- 63쌍의 원본 파일 37개 경로, 고정 입력·prompt·runner·scorer hash를 실제 실행 사본과 대조했습니다.
- Colab에서 원시 답 63개와 고유 key 63개를 확인했습니다. 로컬 Drive 동기화본은 일시적으로 61개만 보여 직접 다운로드로 63개를 확보했습니다. 기존 61개는 직접 다운로드한 사본의 앞 61개와 정확히 일치했습니다.
- 직접 다운로드한 63개를 재채점한 결과가 Colab의 `score.json` 전체와 정확히 일치했습니다.
- Drive flush·unmount 완료를 확인했습니다. GPU 종료 여부는 아래 정리 기록을 따릅니다.

실행 기록은 별도 worktree의 `docs/work/working/task22/results/`에 보존했습니다. 결과 사본에 이미지 원본은 포함하지 않았습니다. [Colab notebook](https://colab.research.google.com/drive/1Dq54SRj5NCaq4YWXnM7FXlW1qHSD3HvS)에도 실행 기록을 남겼습니다.

## 해석과 다음 작업

1. 현재 좌우 오탐이 큽니다. 범위만 좁혀서는 목표 성능에 도달하지 못했습니다. test 오답을 학습 데이터로 옮기거나 test 점수로 prompt·checkpoint를 선택하지 않습니다.
2. 이 결과는 사람이 고른 두 컷의 판정 성능입니다. segmentation·인물 검출·비교 컷 선택을 포함한 전체 회차 pipeline 성능과 구별합니다.
3. 기존 T4 4bit v3와 새 A100 bf16 v4는 환경과 prompt가 모두 달라 차이를 prompt만의 효과로 해석하지 않습니다.
4. 다음 실행 전 개발용 데이터에서 출력 종료와 invalid 처리 기준을 확정해야 합니다. 이번 실행은 실패 사례를 포함해 보존하고, 조건을 바꾸면 별도 baseline으로 재측정합니다. **형식 오류 없는 baseline이라는 완료 기준은 아직 충족하지 못했습니다.**
5. 팀 데이터는 마지막 사용자 답변 기준 제작 중입니다. 소녀의 세계·로판·신의 탑의 각 100개(좌우 50 + 생성소멸 50)는 제작 목표입니다. 실제 pair 수·정상 pair 수·원본 회차 묶음·검수 상태를 확인한 뒤 train/validation을 분리합니다.
6. 그 뒤 작은 LoRA 학습 → validation 평가 → 고정 조건 비교를 진행하고 실행마다 보고서를 남깁니다. 이번 작업의 LoRA parameter update는 0회입니다.

## 정리 기록

- commit·push·PR 생성은 하지 않았습니다.
- GPU runtime 종료: **완료**입니다. 최초 종료 시도에서는 브라우저 timeout으로 확인하지 못했으나, 2026-11-26 후속 확인에서 이번 baseline의 A100 runtime을 연결 해제·삭제했습니다. 이어서 세션 관리 화면의 **“활성 세션 없음”**을 직접 확인했습니다. 원시 답·점수·코드 사본은 종료 전에 로컬에 보존했습니다.

## 외부 원문

- [Hugging Face cache 구조](https://huggingface.co/docs/huggingface_hub/guides/manage-cache): checkpoint 식별자의 별도 보존 방법 확인에 사용했습니다.
