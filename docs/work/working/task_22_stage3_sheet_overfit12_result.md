# 시트 포함 train12 overfitting test — 2026-11-28

코드와 다르면 코드를 믿어라. 실제 실행 artifact의 기록입니다.

**구조 정답12/12에 도달해 update60에서 종료했습니다.** 학습에 사용한12건을 다시 맞히는 암기 가능성 진단이며 validation/test 성능이 아닙니다. 시트가 일반화 성능을 높였다는 증거도 아닙니다.

| 평가 시점 | 구조 정답 | 정상 FP | 다른 인물 FP | 좌우 recall | 생성소멸 recall | 종류 F1 |
|---|---:|---:|---:|---:|---:|---:|
| 학습 전 | 0/12 | 3/3 | 1/1 | 4/4 | 0/4 | 40.00% |
| update30 | 6/12 | 2/3 | 0/1 | 3/4 | 3/4 | 66.67% |
| update60 | 12/12 | 0/3 | 0/1 | 4/4 | 4/4 | 100.00% |

## 조건과 실행

- Run `sft_sheet_v1_overfit12_01`, GPU **NVIDIA A100-SXM4-40GB**. 2026-11-28 01:31:45 KST ~ 2026-11-28 01:41:03 KST.
- 준비된protocol의 고정12건: 좌우4·생성소멸4·같은 인물 정상3·다른 인물1. 모두 원래train에 속하고 3image(기준·검사·시트)를 제공합니다. Validation/test는 학습·선택·generation에 사용하지 않았습니다.
- Base `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`에서 새LoRA로 시작했습니다. 기존epoch20 adapter를 이어 학습한 것이 아닙니다.
- Rank8/alpha16, dropout0, weight_decay0, 판단field×5, batch1/accumulation4, lr1e-4·3updatewarmup 후고정, bf16·SDPA·seed20261127. Balanced12의 class 가중치는모두1이며 class-balanced loss를 추가하지 않았습니다.
- 새 `load_sheet_bundle(...,'sheet')`와 `encode_sheet_training()`을 runner에 연결했습니다. 기존2image runner/SFT/label/시트 원본은 보존했습니다. Source18개·입력manifest와bundlehash를고정했습니다.
- 총update60, sample처리240회, example마다20회노출. 새generation36회(base12+checkpoint평가), validation/test0.
- 평가30update간격, 첫유효구조12/12에서종료·최대180update. Threshold/crop/2차검증은 사용하지 않았습니다. 구조정답은 같은인물·차이·종류·부위·소품5field의 허용정답 일치이며 자유근거 문장 정확성은 제외합니다.

## 검증

원격unit13,고정subset의split/시트/중복/상충검사,입력12건의실제processor assistant-only·field5 mask재검증,모든평가원시답의독립재채점,update별4sample노출과총량확인,base parameter표본hash불변·adapterhash변화,원본bundle및기존tracked6/index보존검사를통과했습니다. Base전체weight hash를검사했다는뜻은아닙니다. JSON/EOS검사실패가있으면유효정답으로세지않습니다.

## 해석과 다음 단계

새3이미지 입력과 loss mask로 작은정답집합을학습할수있음은확인했습니다. 다음은 train70의시트없는대조군과시트포함학습을같은초기화·학습량으로비교하는단계입니다. 기존2image overfit12와표본·prompt가다르므로update수나점수로시트의우열을판단하지않습니다. 12/12여도정상오탐일반화문제해결이나운영채택을뜻하지않습니다. 이번에는추가실험을자동진행하지않았습니다.

정상label은기존사람검수결과이며새인물–시트연결은assistant외형대조기록과구분했습니다. 시트사본은validation/test출처자산을제외한준비bundle그대로입니다. 공유reference를이용한진단이며unseen-character평가가아닙니다.

## GPU와 보관

{"status": "kept_connected", "gpu": "NVIDIA A100-SXM4-40GB", "verified_at": "2026-11-28T01:42:14.326616+09:00", "evidence": "Aside: 연결된 GPU runtime / A100(Python 3); 학습 셀 종료", "reason": "사용자 완료 후 GPU 유지 지시"}

최신사용자지시에따라GPU를해제하지않습니다. 학습runner완료와Colab runtime할당유지는구분합니다. 원시답·학습log·manifest·processor·checkpoint adapter는 `outputs/sheet_overfit12_v1/`와 Drive run에보존합니다.
