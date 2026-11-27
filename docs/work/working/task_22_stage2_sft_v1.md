# task #22 stage 2 — target 연결과 SFT 입력 생성 결과

2026-11-27 KST의 실행 기록입니다. 구현과 다르면 코드를 믿고 실제 artifact를 확인합니다.

사용자 지시: “남은 오류 pair의 대상 인물 box랑 target 정리하고, SFT 입력 생성까지”. 기존 정상 30쌍은 재검수하지 않았습니다. GPU baseline과 LoRA 학습은 실행하지 않았습니다.

## 결과

원본 manifest 69 pair 중 67 pair에서 **SFT example 86건**을 생성했습니다. 오류 이미지 하나에 여러 인물·annotation이 있어 원본 pair 수와 example 수가 다릅니다. 새로운 독립 데이터 86쌍이 생긴 것으로 해석하지 않습니다. (소스 확인)

| 구분 | Train | Validation | 전체 |
|---|---:|---:|---:|
| 오류 example | 44 | 12 | 56 |
| 같은 인물 정상 | 24 | 3 | 27 |
| 다른 인물 negative | 2 | 1 | 3 |
| 총 example | **70** | **16** | **86** |
| 연결된 원본 pair | 56 | 11 | 67 |
| 원본 group | 32 | 7 | 39 |

오류 example의 canonical target은 좌우 45건, 생성소멸 11건입니다. Validation은 좌우 10건·생성소멸 2건·negative 4건으로 작습니다. 이후 점수는 반드시 분자·분모를 함께 보고하며, 이 입력의 평가를 전체 회차 pipeline 성능으로 부르지 않습니다.

원본 오류 pair 39쌍 중 37쌍을 사용했습니다. 사람 검수 annotation 67행 중 64행은 SFT에 연결하고 3행은 보류했습니다. 의미가 중복되는 annotation은 대표 장면 하나로 합쳤습니다. 같은 대상·장면에서 검과 검집이 동시에 사라지는 row 48/49와 53/54는 동일 입력을 두 번 만들지 않고 canonical target 하나와 `acceptable_targets` 두 개로 보존했습니다. 향후 validation의 부위·소품 채점은 이 대체 정답을 반영해야 합니다. 해당 채점 실행은 이번 범위에 포함하지 않았습니다.

## box와 label의 근거

- 오류 label: `data_v2`에 연결된 기존 human annotation의 종류·부위·소품·근거를 그대로 JSON으로 변환했습니다. Base model 생성 답변을 정답으로 사용하지 않았습니다.
- 오류 box: assistant가 원본 이미지를 보고 지정했습니다. 여러 컷을 이어 붙인 이미지에서는 해당 장면을 선택한 후 target box를 지정했습니다. `positive_target_assignments_v1.json`에 원본 ID, image hash, sheet row, 0..1000 좌표와 출처를 기록했습니다.
- **새 오류 box를 사람이 검수한 것은 아닙니다.** `box_provenance=assistant_visual_localization`, `human_box_reviewed=false`로 구분했습니다. 얼굴 대신 손만 있는 입력의 인물 연결은 기존 사람 annotation에 근거합니다. 작은 대상과 가려진 대상 등 입력 품질의 한계가 남습니다.
- 정상 30쌍: 기존 crop·box와 사용자의 전체 범위 확인을 그대로 사용했습니다. c19/c20/c26은 다른 인물 negative이며, 같은 인물 정상 27쌍과 구별합니다.
- `ready_for_training=true`는 image·target이 연결된 SFT 입력 생성 완료를 뜻합니다. 사람의 새 box 검수나 학습·성능 검증 완료를 뜻하지 않습니다.

## 보류한 annotation

| Sheet row | 대상 | 이유 | 해결에 필요한 것 |
|---|---|---|---|
| 23 | 복학왕 ep263 사물함 문 | 기준 이미지에 인물이 없어서 현재 person-pair prompt와 맞지 않습니다. | 인물 pair의 입력을 추가 확보하거나 object 판정 범위를 별도 결정합니다. |
| 24 | 사신소년 1부 ep045 천진오 | 기존 인물 시트에도 identity 불확실성이 있고, 겹친 팔의 소유자를 확정하지 못했습니다. | 대상 인물을 지정한 두 box가 필요합니다. 오류 label 재검수를 요구하는 것은 아닙니다. |
| 43 | 사신소년 2부 ep050 이신 | 축소 삽입 이미지의 손이 작고, 원본 episode의 검수 y 범위 및 주변을 확인해도 머리가 가려져 있습니다. | 비교 가능한 더 선명한 컷·target 연결이 필요합니다. |

보류 항목은 원본 manifest에서 삭제하지 않았으며 `held_targets.jsonl`에 보존했습니다. row 43의 같은 원본 pair에 속한 row 42는 정상적으로 SFT에 포함했습니다. 이 3행을 임의의 label·box로 채우지 않았습니다.

## 입력 조건

- 기존 `judge_v4.txt`, `answer_schema.json`은 byte 단위로 유지했습니다.
- User message는 reference image → query image → 동일 prompt 순서입니다. 정답·인물명·sheet row·group 정보는 user message에 넣지 않았습니다.
- Source view crop → RGB → 최대 800,000 pixels로 LANCZOS resize → 4px red box 순서입니다. `run_baseline.py`의 실제 rendering 순서를 따랐습니다. 이전 v2의 정상 metadata에 적힌 width 6은 이번 입력에서 적용하지 않았습니다.
- Train/validation은 원본 pair의 group과 split을 그대로 물려받습니다. 같은 원본에서 나눈 example을 새로 무작위 분할하지 않았습니다.
- `train.jsonl`, `validation.jsonl`은 `messages`와 상대 image 경로를 포함합니다. `sft_dataset.py`의 `load_records()`가 실제 PIL image로 변환하며 ID·metadata를 model 입력에서 제거합니다.
- `*.inference.jsonl`은 assistant 정답을 제외한 평가용 입력입니다. 정답 metadata는 별도 파일로 둡니다.
- 형식 근거: [TRL vision dataset format](https://huggingface.co/docs/trl/dataset_formats), [SFTTrainer](https://huggingface.co/docs/trl/sft_trainer). 실제 package 동작은 아래 local processor 검사로 확인했습니다.

## 실행과 검증

1. 관련 unit test **26개 통과**: 기존 manifest 9개, 정상 확인 8개, SFT 9개입니다. annotation 누락·중복, source hash 변경, box 범위, split 변경, 렌더링 이미지 누수, baseline rendering 일치, inference 정답 분리를 검사했습니다.
2. Source image **100개 SHA-256 재검사**, 기존 `data_v2` checksum 확인, target JSON 86개 schema 검사를 통과했습니다.
3. 원본 회차·source file·pixel hash·group의 split 간 교차와 새 렌더링 이미지의 동일 pixel 교차는 **0건**입니다. 고정 test 작품·회차 제외 규칙도 유지했습니다.
4. 생성된 오류 입력 56건의 두 이미지와 red box를 contact sheet에서 대조했습니다. 이 작업은 assistant의 시각 확인이며 사람 검수로 기록하지 않습니다.
5. 실제 Qwen processor에서 **86건 / 172개 이미지**를 CPU 처리했습니다. 두 image grid, image token 수, assistant target 보존, inference 입력 분리를 모두 확인했습니다. Sequence length는 **1,308–2,430 tokens**, truncation은 사용하지 않았습니다.
6. Model weights·GPU generation·parameter update는 실행하지 않았습니다. Forward/backward나 loss masking·GPU 메모리 검증은 다음 학습 구현의 범위입니다. 이번 processor 통과를 학습 성공으로 해석하지 않습니다.

Processor: `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`; transformers 5.22.2, torch 2.15.0, torchvision 0.29.2, Pillow 13.0.0. Local 검사 환경이며, GPU baseline의 환경과 같다고 주장하지 않습니다. 검사를 위해 작업용 venv에 torchvision을 추가했습니다.

## 파일과 재현

Repository: `/Users/a/capstone-webtoon`

- 도구: `docs/work/working/task22/build_sft_inputs.py`, `sft_dataset.py`, `verify_sft_inputs.py`, `test_sft_inputs.py`
- 대상 좌표: `docs/work/working/task22/positive_target_assignments_v1.json`
- Image 없는 metadata snapshot: `docs/work/working/task22/sft_v1/`
- 실제 image bundle: `/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_v1/`
- 사용자 확인용 화면: `/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_box_target_preview.html`
- ZIP: `/Users/a/Documents/Codex/2026-11-26/lo/outputs/sft_v1.zip`

아래 명령은 task22 폴더에서 실행하며 `DATA_ROOT`에는 사용자의 실제 `webtoon_data` 경로를 지정합니다. `--out`과 `--metadata`는 존재하지 않는 새 경로여야 합니다. 원본 PNG는 repository에 복사하지 않았습니다.

```sh
python build_sft_inputs.py --prior data_v2 --assignments positive_target_assignments_v1.json --data "$DATA_ROOT" --out /새/경로/sft_bundle --metadata /새/경로/sft_metadata
python verify_sft_inputs.py --bundle /새/경로/sft_bundle --result /새/경로/processor_check.json
```

새로운 base/LoRA 비교는 여기서 고정한 validation 입력으로 시작할 수 있습니다. 고정 test baseline은 여전히 별도 중단 상태입니다. Commit·push·PR은 하지 않았습니다.
