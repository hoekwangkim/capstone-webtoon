# 합성 오류 생성 방법 후보 동작 확인 (지우기, 오려 붙이기, 지시형 편집 model)

- 날짜: 2026-11-15
- 성격: 동작 확인입니다. 학습 data를 만든 것이 아니며, 결과물은 학습에 쓰지 않습니다.
- 앞선 기록: `task_미정_부위mask_동작확인.md` (부위 mask + 색 바꾸기)
- 관련 결정: `docs/tech/ADR_합성오류_생성방법.md`

## 대상

- AI Hub 095 dev 회차 1개의 인물 crop 15장 (`~/Downloads/aihub_smoke/out/crops_person`). 그림체는 1종입니다.
- 모든 처리는 Mac(M3 Pro, RAM 36GB) 안에서 했습니다. 외부 서비스에 올리지 않았습니다.
- 그림 전송 기록: 사용자의 "니가 end-to-end으로 실험해줄래" 지시에 따라, 결과 판정을 위해 Claude가 아래 그림을 열어 봤습니다. 후보 번호 sheet 3장(15 crop 전체), 격자 그림 5장, 지우기 확대 7장, LaMa 두 종류 비교 1장, 붙이기 확대 4장, 편집 model 결과(3절에 적음).

## 1. mask + inpainting 제거

### 실행한 것

- 도구: IOPaint 1.6.0, model `anime-lama` (`anime-manga-big-lama.pt`, IOPaint가 `github.com/Sanster/models` release에서 받음). CPU 실행.
- 원 조사에서 적은 `dreMaz/AnimeMangaInpainting`(MIT, gated 아님)은 `.ckpt`만 있어 불러올 코드가 따로 필요합니다. 그래서 같은 이름의 IOPaint 내장판을 썼습니다. 두 파일이 같은 가중치인지는 확인하지 못했습니다(확인 필요).
- 명령: `iopaint run --model=anime-lama --device=cpu --image=<img> --mask=<mask> --output=<out>`
- 속도: 5장 7초(model을 받은 뒤). 처음 실행은 내려받기 때문에 7분 넘게 걸렸습니다.
- 일반 LaMa(`--model=lama`)도 같은 5건(1차 mask)에 돌렸습니다. 눈으로 보면 두 model의 결과가 거의 같습니다. 넥타이에서 일반 LaMa 쪽 가장자리가 조금 더 거칩니다. 단추는 둘 다 깨끗하고, 리본은 둘 다 실패입니다 (`out/inpaint/cmp_lama.jpg`). 5건으로는 anime판이 더 낫다고 말할 수 없습니다.

### mask를 만든 방법

- anime-seg의 accessory mask는 쓰지 못했습니다. 후보 조건(넓이 0.2~6%, 인물과 닿음)으로 걸러도 33개 덩어리 대부분이 흰 셔츠 조각, 머리 윤곽, 속옷 깃이었고, 실제 소품은 리본 1건뿐이었습니다 (`acc_candidates.py`, 눈으로 확인).
- 그래서 **사람이(Claude가 격자 그림에서 읽어) 좌표 상자를 적고**, 상자 안에서 색 조건(빨강, 어두운 선)으로 pixel을 골랐습니다 (`remove_paste_prep.py`). 이 좌표는 15장에만 맞습니다.

### 결과 (원본 크기 확대로 본 판정)

| 대상 | crop | 결과 |
|---|---|---|
| 조끼 단추 2개 | SR034237 | 깨끗하게 지워짐. 흔적이 보이지 않음 |
| 빨간 넥타이 | SR034246 | 지워지고 흰 셔츠로 채워짐. 옅은 회색 선이 한 줄 남음 |
| 안경 (1차 mask) | SR034238, SR034247 | **실패.** mask가 테를 거의 덮지 못해 그대로 남음 |
| 안경 (2차 mask, 넓힘 15px) | SR034247 | 지워짐. 안경 없는 얼굴로 자연스럽게 보임 |
| 안경 (2차 mask) | SR034238 | 다리와 윗테는 지워지고 아랫테가 눈 윤곽처럼 남음 |
| 리본 | SR034237 | **실패.** 뭉개진 얼룩과 검은 선 조각이 남음 |

- mask 밖 pixel은 5건 모두 변화가 0이었습니다 (Lab 색 차이 3 초과 비율 0.0). 출력 크기도 입력과 같습니다 (확인).
- 1차 안경 실패 원인: 눈·눈썹 class를 5px 넓혀 뺐더니 테까지 빠졌고, 넓힘 9px로는 선이 다시 이어져 그려졌습니다. 2차에서는 눈 class를 9px 줄여 눈동자만 빼고 15px 넓혔습니다.

### 판단

- 민무늬 면 위의 작은 것(단추, 넥타이)은 잘 지워집니다. 선이 얽힌 것(리본)과 얼굴 위(안경)는 mask 품질에 좌우됩니다 (추론: 5건 기준).
- 지울 대상을 자동으로 찾는 수단이 없습니다. 지금은 건마다 사람이 위치를 적어야 합니다.

## 2. 다른 컷에서 오려 붙이기

### 실행한 것

- `remove_paste_prep.py`의 PASTE 목록. 주는 그림에서 1절과 같은 색 조건 mask로 소품을 오려, 배율을 바꾸고 가장자리 0.8px blur로 받는 그림에 붙였습니다. 위치·배율은 사람이 적었습니다. 회전과 원근 보정은 없습니다.

### 결과

| 붙인 것 | 받는 crop | 결과 |
|---|---|---|
| 안경 → 소년 얼굴 (1.3배) | SR034245 | **실패.** 테 조각 몇 개와 머리카락 조각만 붙음 |
| 안경 → 소년 얼굴 (0.6배) | SR034246 | **실패.** 같은 현상 |
| 리본 → 노란 스웨터 목 | SR034238 | 붙었지만 리본 안쪽에 원래 조끼의 회색이 함께 따라옴. 턱과 겹침. 붙인 티가 남 |
| 넥타이 → 노란 스웨터 목 | SR034247 | 가장자리는 깨끗함. 그러나 깃 위에 떠 있고 매듭이 없어 그림으로는 어색함 |

- 안경 실패 원인: 오리는 mask가 눈을 빼도록 되어 있어 테가 끊겼고, 상자 가장자리의 머리카락이 함께 잡혔습니다. 소품만 깨끗하게 오린 mask가 없으면 이 방법은 시작할 수 없습니다.

### 판단

- 4건 중 쓸 만한 것이 없습니다. 소품을 깨끗하게 오리는 것, 받는 그림의 자세·크기에 맞추는 것 둘 다 수작업이 필요합니다 (추론: 4건 기준).

## 3. 직접 돌리는 지시형 편집 model

설치와 실행은 서브에이전트가 했고(그림은 열어 보지 않게 함), 결과 그림은 Claude가 봤습니다. 열어 본 그림: crop 3장의 sheet 3장(원본 + 출력 4개), 확대 1장.

### 실행한 것

- model: `black-forest-labs/FLUX.2-klein-4B`, revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`, Apache 2.0, gated 아님 (Hugging Face API 확인). 양자화 없음.
- 실행기: mflux 0.24.0 (`Flux2KleinEdit`, MLX 0.32.4), Python 3.12
- 명령: `cd ~/Downloads/aihub_smoke/edit_env && HF_HOME=$PWD/hf_cache .venv/bin/python run_edit.py`
- 설정: seed 42, steps 4, guidance 1.0, reference image 1장. 실행 횟수는 crop 3장 × 지시 4개 = 12회, 각 1번입니다.
- 넣은 지시(그대로):
  - a. `Change the color of the character's clothes to red. Keep everything else exactly the same.`
  - b. `Change the character's hair color to blonde. Keep everything else exactly the same.`
  - c. `Add round glasses to the character's face. Keep everything else exactly the same.`
  - d. `Do not change anything. Reproduce the image exactly.` (대조군)
- crop: SR034236_person0, SR034246_person0, SR034247_person0
- 제외한 후보: FLUX.1 Kontext dev는 gated이고 non-commercial입니다. Qwen-Image-Edit-2511은 gated가 아니고 Apache 2.0이지만 약 57.7GB라 돌려 보지 않았습니다.

### 수치

- 속도: 장당 87~137초. model 내려받기 15GB, 첫 load는 내려받기 포함 약 21분.
- 메모리: process 최대 29.3GB. 실행 뒤 swap이 13.3GB 차 있었습니다. 메모리 압박으로 느려졌을 수 있습니다(추론).
- 출력 크기: 입력과 다릅니다. model이 16의 배수만 받아 가운데를 잘라 냅니다 (예: 822x846 → 816x832).
- 지시하지 않은 영역의 변화: 대조군 d에서 Lab 색 차이 10 초과 pixel 비율 (입력을 같은 방식으로 잘라 맞춘 뒤)

| crop | d (대조군) | c (안경) | b (머리) | a (옷) |
|---|---|---|---|---|
| SR034236 | 11.7% | 15.0% | 27.7% | 26.8% |
| SR034246 | 0.02% | 0.8% | 6.9% | 36.9% |
| SR034247 | 0.5% | 2.1% | 8.7% | 41.1% |

- SR034236만 대조군이 11.7%로 높습니다. 원인은 확인하지 못했습니다.

### 눈으로 본 판정

- **지시한 편집은 12회 모두 이루어졌습니다.** 옷은 빨강으로, 머리는 금발로 바뀌었고 안경이 그려졌습니다. 가장자리에 띠나 얼룩이 없습니다.
- **지시보다 넓게 바뀐 것**
  - 옷(a): SR034246은 조끼와 함께 바지까지 빨강이 됐습니다. SR034236은 파란 셔츠와 안쪽 보라색 옷이 함께 빨강이 됐습니다. SR034247은 스웨터만 바뀌고 흰 깃은 남았습니다.
  - 안경(c): SR034246 확대에서 안경 안쪽 눈이 다시 그려졌습니다(눈동자 색과 하이라이트가 달라짐). SR034247은 원래 쓰고 있던 안경이 둥근 안경으로 바뀌었습니다.
- **그림 질감이 달라집니다.** 빨강으로 바뀐 옷은 원본의 거친 붓 질감이 사라지고 매끈한 단색 면에 진한 그림자가 붙었습니다. 원본과 채색 방식이 달라 보입니다.
- 대조군(d)은 확대해도 원본과 거의 같습니다. 선이 조금 부드러워진 정도입니다(SR034246 기준, 1장만 확대).

### 판단

- 다섯 후보 중 모양을 바꾸거나 소품을 넣는 것이 실제로 된 유일한 방법입니다. mask나 좌표를 사람이 줄 필요도 없습니다.
- 대신 지시한 부위만 바뀌지 않고, 바뀐 부위의 질감이 원본과 달라집니다. 모델이 오류가 아니라 이 질감 차이를 배울 수 있습니다(추론, `docs/tech/지난_실험_함정.md` 12번).
- seed 1개, steps 4, crop 3장, 그림체 1종의 결과입니다.

### 추가: 지시를 "조끼만"으로 좁힘 (2026-11-15)

- 명령: `cd ~/Downloads/aihub_smoke/edit_env && HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1 .venv/bin/python run_edit_vest.py`
- 설정은 위와 같습니다(seed 42, steps 4, guidance 1.0). 대상은 회색 조끼를 입은 SR034246, SR034237이고 지시마다 1회씩, 모두 4회 실행했습니다.
- 지시(실제로 넣은 문장)
  - e. `Change only the gray vest to red. Do not change the pants, the shirt, the tie, or anything else.`
  - f. `Make the gray vest red.`
- Lab ΔE > 10인 pixel 비율 (입력을 center-crop해 맞춤)

| crop | a (옷 전체, 이전) | e | f | 걸린 시간 e / f |
|---|---|---|---|---|
| SR034246 | 36.9% | 18.0% | 18.1% | 58초 / 101초 |
| SR034237 | 실행 안 함 | 17.1% | 17.1% | 133초 / 121초 |

- 눈으로 본 판정 (sheet 2장, SR034246 e의 ΔE 그림 1장)
  - 두 crop 모두 조끼만 빨강이 됐습니다. SR034246의 바지, SR034237의 치마는 회색 그대로입니다 (확인).
  - SR034246 e의 ΔE 그림에서 크게 바뀐 곳은 조끼 모양과 일치합니다. 넥타이와 배경은 약하게만 바뀌었습니다 (확인).
  - e와 f의 차이는 거의 없습니다. "나머지는 바꾸지 마라"를 길게 쓰지 않고 대상을 "the gray vest"로 지정한 것만으로 범위가 줄었습니다 (추론: 2장 기준).
  - 남은 문제: 조끼의 거친 붓 질감이 매끈한 단색으로 바뀌었습니다. SR034246에서는 조끼에 걸쳐 있던 푸른 그림자도 사라졌습니다. 출력 크기가 달라지는 것도 그대로입니다.
- 한계: crop 2장, seed 1개, 색 바꾸기 한 종류입니다. 머리, 소품 지시도 좁히면 같은지는 해 보지 않았습니다.
- 그림 전송 기록: 사용자의 "조끼만 바꾸라고 지시 좁혀서 다시 ㄱㄱ" 지시에 따라 Claude가 위 3장을 열어 봤습니다.

### 추가: 머리·소품 지시를 좁힘, 소품 지우기 (2026-11-16)

- 명령: `cd ~/Downloads/aihub_smoke/edit_env && HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1 .venv/bin/python run_edit_narrow.py`
- 설정은 위와 같습니다(seed 42, steps 4, guidance 1.0). 지시마다 1회씩, 모두 8회 실행했습니다. 회당 85~129초.
- 지시(실제로 넣은 문장)
  - g. `Change only the hair color to blonde. Do not change the face, the eyebrows, the eyes, the clothes, or the background.`
  - h. `Add thin round glasses on the face. Do not redraw the eyes, the face, the hair, or anything else.`
  - i. `Remove only the red necktie. Do not change anything else.`
  - j. `Remove only the glasses. Do not change the eyes, the face, or anything else.`
  - k. `Remove only the red ribbon at the collar. Do not change anything else.`
- Lab ΔE > 10인 pixel 비율 (입력을 center-crop해 맞춤)

| crop | 지시 | 이전 (넓은 지시) | 이번 |
|---|---|---|---|
| SR034236 | g 머리 | 27.7% (b) | 27.8% |
| SR034246 | g 머리 | 6.9% (b) | 6.9% |
| SR034247 | g 머리 | 8.7% (b) | 8.5% |
| SR034236 | h 안경 추가 | 15.0% (c) | 14.0% |
| SR034246 | h 안경 추가 | 0.8% (c) | 0.6% |
| SR034246 | i 넥타이 지우기 | 없음 | 0.5% |
| SR034247 | j 안경 지우기 | 없음 | 1.0% |
| SR034237 | k 리본 지우기 | 없음 | 3.4% |

- 눈으로 본 판정 (sheet 6장. SR034246·SR034247의 g는 열어 보지 않았습니다)
  - 머리(g): 수치가 이전과 같습니다. SR034236은 넓은 지시에서도 머리만 바뀌어 있었고, 27%는 머리가 그림에서 차지하는 넓이입니다 (확인: ΔE 그림에서 밝은 곳이 머리 모양과 일치). 좁혀서 줄일 범위가 없었습니다.
  - 안경 추가(h): SR034246은 테가 가늘어졌고 바뀐 곳이 안경 자리뿐입니다. SR034236은 가는 금속테가 사진 같은 질감으로 그려져 그림체와 맞지 않습니다 (확인).
  - 넥타이 지우기(i): 넥타이가 사라지고 흰 셔츠로 채워졌습니다. 바뀐 곳이 넥타이 자리뿐입니다 (확인).
  - 안경 지우기(j): 안경은 사라졌지만 눈을 새로 그렸습니다. 눈이 커지고 눈썹 모양이 달라져 표정이 바뀌었습니다 (확인). "Do not change the eyes"는 지켜지지 않았습니다.
  - 리본 지우기(k): 리본이 사라지고 셔츠 깃으로 채워졌습니다 (확인). LaMa는 이 리본을 지우지 못했습니다(1절).
  - SR034236과 SR034237은 ΔE 그림에서 윤곽선 전체가 밝게 나옵니다. 지시와 무관하게 선이 조금씩 다시 그려진다는 뜻이며, SR034236 대조군(d)이 11.7% 바뀐 것도 이 때문으로 보입니다 (추론).
- 판단
  - 지시를 좁히는 효과는 "옷"처럼 대상이 여러 개인 말을 "조끼"로 특정할 때 납니다. 머리, 안경처럼 대상이 원래 하나인 지시는 좁혀도 같습니다.
  - 눈 가까이의 소품(안경)은 넣든 지우든 눈이 다시 그려질 수 있습니다. 눈을 가리지 않는 소품(넥타이, 리본) 지우기는 주변이 유지됐습니다.
- 한계: seed 1개, 지시마다 crop 1~3장, 그림체 1종입니다.
- 그림 전송 기록: 사용자의 "머리랑 소품 지시도 좁혀서 다시 ㄱㄱ" 지시에 따라 Claude가 위 sheet 6장을 열어 봤습니다.

## 4. 수작업

- 실행하지 않았습니다. 사람이 그림 도구로 고치는 방법이라 Claude가 대신 시험할 수 없습니다.

## 남긴 파일

- 레포: `src/mask_smoke/acc_candidates.py`, `src/mask_smoke/remove_paste_prep.py`
- Mac 로컬(레포 밖, commit 대상 아님): `~/Downloads/aihub_smoke/inpaint_env/.venv`, `out/acc_cand/`, `out/grid/`, `out/inpaint/`(img, mask, out_anime-lama, out_lama, img2, mask2, out2, paste, zoom*.jpg), `edit_env/`(.venv, hf_cache 15GB, run_edit.py, run.log), `out/edit_model/`(출력 12장, 비교 그림, stats.json), `edit_env/run_edit_vest.py`와 `run_vest.log`, `out/edit_model_vest/`(출력 4장, 비교 그림, stats.json), `edit_env/run_edit_narrow.py`와 `run_narrow.log`, `out/edit_model_narrow/`(출력 8장, sheet 8장, stats.json)

## 한눈에

| 방법 | 된 것 | 안 된 것 | 사람 손 |
|---|---|---|---|
| mask + inpainting 제거 | 단추, 넥타이, 안경 1장 | 리본, 안경 1장 일부 | 대상 위치를 건마다 적어야 함 |
| 오려 붙이기 | 없음 | 4건 모두 | 오리기, 위치, 크기 전부 |
| 지시형 편집 model (FLUX.2 klein 4B) | 옷 색, 머리 색, 안경 추가 12회 모두 | 지시한 부위만 바꾸기, 원본 질감 유지 | 지시 문장만 |
| 수작업 | 시험하지 않음 | | |
