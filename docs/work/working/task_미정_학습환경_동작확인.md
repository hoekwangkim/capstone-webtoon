# fine-tuning 환경: 사전 동작 확인 기록

- Issue: # (미정)
- 날짜: 2026-11-13 (결과 3·4와 커널 함정은 2026-11-19에 덧붙임)
- 성격: **동작 확인**입니다. 16GB GPU에서 LoRA 학습이 되는지와 메모리 사용량만 쟀습니다. 성능은 재지 않았습니다.
- 쓴 그림: 스크립트가 그린 가짜 도형 그림(살구색 원과 색 사각형)뿐입니다. 웹툰 컷과 AI Hub data는 이 PC에 올리지 않았습니다.

## 장비

- 빌린 PC (팀 외부인 소유): RTX 5070 Ti 16GB, RAM 30GB, Ubuntu 26.04.1, NVIDIA 드라이버 595.91.07
- 접속: Tailscale로 공유받아 SSH로 접속합니다. 소유자의 기존 계정을 같이 씁니다.
- 작업 폴더: `~/capstone` 하나만 씁니다. Python 환경(`.venv`, Python 3.12)과 model 캐시(`hf/`)도 그 안에 있습니다.
- 도구: PyTorch 2.11.0+cu128, transformers, peft, bitsandbytes (uv로 설치)

## 학교 GPU 서버를 쓰지 않은 이유

- 로그인은 됐으나 작업 제출이 거부됐습니다: `Invalid account or account/partition combination specified`
- `batch_ugrad`는 `AllowAccounts=root,ugrad`인데 계정이 `ugrad_advisor_x` 소속입니다. 관리자가 소속을 바꿔 줘야 합니다.
- 풀리면 쓸 수 있는 한도: GPU 1개, 작업당 24시간, 동시 2개

## 결과 1: 추론 (Qwen2.5-VL-7B, 4bit)

| 그림 2장의 크기 | tokens | 최대 메모리 |
| --- | --- | --- |
| 448×532 | 655 | 6.20GB |
| 784×924 | 1,895 | 6.46GB |
| 1024×1204 | 3,229 | 6.73GB |

model을 올린 직후 5.91GB, 추론 1회 약 1초입니다.

## 결과 2: LoRA 학습 메모리

설정: 4bit(nf4, double quant), LoRA r=16, alpha=32, 대상 `q_proj, k_proj, v_proj, o_proj`, batch 1, bf16 autocast, gradient checkpointing, AdamW lr 1e-4. 크기마다 4회 학습했습니다.

| 그림 2장의 크기 | Qwen2.5-VL-7B tokens | Qwen2.5-VL-7B 최대 메모리 | Qwen2.5-VL-7B 1회 | Qwen3-VL-8B tokens | Qwen3-VL-8B 최대 메모리 | Qwen3-VL-8B 1회 |
| --- | --- | --- | --- | --- | --- | --- |
| 448×532 | 660 | 7.63GB | 0.8초 | 517 | 7.70GB | 0.6초 |
| 560×672 | 1,010 | 8.49GB | 1.0초 | 797 | 8.31GB | 0.7초 |
| 644×756 | 1,292 | 9.17GB | 1.4초 | 999 | 8.75GB | 0.8초 |
| 700×840 | 1,552 | 9.80GB | 1.6초 | 1,183 | 9.15GB | 0.9초 |
| 784×924 | 1,898 | 10.65GB | 2.0초 | 1,433 | 9.69GB | 1.1초 |
| 896×1064 | 2,482 | 12.07GB | 2.6초 | 1,889 | 10.67GB | 1.5초 |

- 두 model 모두 가장 큰 크기까지 메모리가 넘치지 않았습니다.
- Qwen3-VL-8B는 같은 그림에서 tokens가 약 24% 적고, 큰 그림에서 메모리를 덜 쓰고 더 빠릅니다.
- loss는 두 model 모두 줄었습니다. 가짜 그림의 쉬운 과제라서 성능을 뜻하지 않습니다.

## 결과 3: 16GB에서 학습되는 길이 (2026-11-19, Qwen3-VL-8B)

결과 2의 직선을 늘린 추정(약 4,300 tokens)이 맞는지 보려고 더 큰 그림을 넣었습니다. 설정, 가짜 그림, 질문은 결과 2와 같고, 크기마다 4회 학습입니다. 스크립트는 빌린 PC의 `~/capstone/train_test4.py`, `train_test5.py`이고 출력은 같은 폴더의 `train_test4.log`, `train_test5.log`입니다. `train_test3.py`에서 그림 크기 목록과 출력 한 칸(reserved 메모리)만 바꿨습니다. 각 1회 실행했습니다.

| 그림 2장의 크기 | tokens | 최대 메모리 (allocated) | reserved | 1회 |
| --- | --- | --- | --- | --- |
| 1120×1344 | 2,979 | 13.06GB | 15.06GB | 2.5초 |
| 1184×1440 | 약 3,369 (계산) | 메모리 부족 (부족이 난 순간 13.9GB) | - | - |
| 1280×1600 | 약 4,039 (계산) | 메모리 부족 (부족이 난 순간 15.36GB) | - | - |

- 기본 설정으로는 2,979 tokens는 되고 약 3,369는 안 됩니다(확인). reserved가 allocated보다 약 2GB 더 커서 16GB를 다 쓰지 못합니다. 원인은 PyTorch 메모리 할당기가 잡아 두기만 하는 여유분으로 봅니다(추론). 아래 결과 4에서 이 여유분을 줄이니 한계가 늘었습니다.
- 메모리 부족이 난 크기의 tokens는 출력되지 않아 계산했습니다. Qwen3-VL은 32×32px가 1 token이고, 2,979 = 그림 1,470 × 2 + 글 39입니다. 결과 4에서 같은 크기를 넣어 3,369와 4,039가 맞는 것을 확인했습니다.

## 결과 4: `expandable_segments`를 켜면 약 4,200 tokens까지 됩니다 (2026-11-19)

결과 3과 같은 설정에 환경 변수 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 하나만 더했습니다. 스크립트는 `~/capstone/train_test6.py`, `train_test7.py`이고(그림 크기 목록과 LoRA 위치 출력 한 줄만 다름), 출력은 `train_test6.log`, `train_test7.log`입니다. 각 1회 실행, 크기마다 4회 학습입니다.

| 그림 2장의 크기 | tokens | 최대 메모리 (allocated) | reserved | 1회 |
| --- | --- | --- | --- | --- |
| 1120×1344 | 2,979 | 13.04GB | 14.71GB | 2.4초 |
| 1184×1440 | 3,369 | 13.89GB | 15.76GB | 2.7초 |
| 1248×1504 | 3,705 | 14.62GB | 15.58GB | 3.0초 |
| 1280×1600 | 4,039 | 15.34GB | 15.77GB | 3.3초 |
| 1312×1632 | 4,221 | 15.73GB | 16.14GB | 3.6초 |
| 1344×1664 | 약 4,407 (계산) | 메모리 부족 | - | - |

- **`expandable_segments`를 켜면 16GB에서 약 4,200 tokens까지 학습됩니다.** 4,221은 되고 약 4,407은 안 됩니다(확인). 켜지 않으면 약 3,000 tokens입니다(결과 3). 처음 직선으로 추정한 3,900~4,300과 맞습니다.
- 4,221에서 reserved가 16.14GB라 여유가 거의 없습니다. 가짜 그림과 짧은 답으로 잰 값이므로, 실제 웹툰 그림과 긴 답으로 학습할 때는 한계가 더 낮을 수 있습니다(확인 필요). 크기를 정할 때는 4,200보다 낮게 잡아야 합니다.
- 학습 스크립트를 돌릴 때 이 환경 변수를 빼면 약 3,000 tokens에서 메모리 부족이 납니다.
- **LoRA는 language model에만 붙었습니다.** 학습 대상 288개(36층 × 4곳 × 2) 중 이름에 `visual`이 든 것은 0개입니다(확인). 결과 2에서 확인하지 못했던 항목입니다.
- 시도하지 않은 것: 더 가벼운 학습 설정, 다른 할당기 설정.

## 함정: 커널이 자동으로 올라가면 GPU driver가 꺼집니다 (2026-11-19)

- 빌린 PC를 다시 켜니 `nvidia-smi`가 driver와 통신하지 못했습니다. 커널은 `7.0.0-43`으로 올라갔는데 NVIDIA 모듈은 `7.0.0-34`용만 깔려 있었습니다. 모듈을 따라 올려 주는 메타 패키지(`linux-modules-nvidia-595-open-generic-hwe-26.04`)도 34에 멈춰 있었습니다(확인).
- 소유자가 `sudo apt install linux-modules-nvidia-595-open-7.0.0-43-generic linux-modules-nvidia-595-open-generic-hwe-26.04` 뒤 재부팅해서 고쳤습니다. 우리는 이 PC에서 sudo를 쓰지 않으므로 소유자에게 부탁합니다.
- 확인: `uname -r`와 `dpkg -l | grep linux-modules-nvidia`의 커널 번호가 같은지 봅니다.

## 함정: `prepare_model_for_kbit_training`을 쓰면 메모리가 크게 늡니다

- 처음에는 peft의 `prepare_model_for_kbit_training`을 썼습니다. Qwen2.5-VL-7B가 448×532에서 11.25GB를 썼고, 784×924에서 메모리 부족이 났습니다.
- 이 함수를 빼고 직접 `requires_grad_(False)`, `gradient_checkpointing_enable()`, `enable_input_require_grads()`를 부르자 448×532가 7.63GB로 줄었습니다.
- 이 함수가 일부 가중치를 32bit로 바꾸는 것이 원인으로 보입니다(추론).

## 확인하지 못한 것

- ~~Qwen3-VL-8B에서 LoRA가 그림 인식 부분에도 붙었는지.~~ 2026-11-19에 확인했습니다. language model에만 붙었습니다(결과 4).
- 실제 웹툰 그림과 긴 답으로 학습할 때의 메모리. 답이 길어지면 조금 늘 수 있습니다.
- 학습한 LoRA를 합쳐 맥북용(MLX)으로 변환하는 과정. `mlx_vlm.convert` 명령이 있는 것까지만 확인했습니다.
- 32bit로 바꾸는 단계를 뺀 설정으로 긴 학습을 했을 때 수치가 안정적인지.

## 스크립트

빌린 PC의 `~/capstone`에 있습니다: `infer_test.py`, `train_test.py`(처음 설정), `train_test2.py`(가벼운 설정, Qwen2.5-VL-7B), `train_test3.py`(같은 설정, Qwen3-VL-8B), `train_test4.py`~`train_test7.py`(결과 3·4, `train_test3.py`에서 그림 크기 목록과 출력만 바꿈). 레포로 가져오지 않았습니다.
