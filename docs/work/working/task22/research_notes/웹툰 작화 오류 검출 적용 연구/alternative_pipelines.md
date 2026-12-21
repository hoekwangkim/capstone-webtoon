# Alternative system designs and inference-time techniques (단일 end-to-end fine-tuned VLM 호출 이외의 설계)

조사일 2026-11-30. 표기 규칙: **(열람)** = 해당 페이지를 직접 열어 수치를 확인함, **(snippet)** = 검색 결과 요약만 보고 원문 표는 열지 않음(수치 재확인 필요), **(추론)** = 조사자의 해석. 프로젝트 수치(13쌍 중 9, 39쌍 중 7 등)는 의뢰문에서 받은 값입니다. "구현 비용"은 A100 1대·기존 공개 모델 기준 조사자의 추정이며 실측이 아닙니다.

---

## 1. Decomposed "describe-then-compare" pipeline vs direct two-image judgement

### Takeaway
"각 이미지를 구조화해 서술한 뒤 비교"하는 방식이 직접 두 장 판정보다 낫다는 **직접 대조 수치는 찾지 못했습니다.** 근거가 있는 것은 (a) scene-graph를 먼저 생성시키는 CCoT가 단일 이미지 compositional benchmark에서 수 점 오른다는 것, (b) VLM의 left/right 판단 자체가 구조적으로 약하고 reasoning을 붙여도 안정적으로 오르지 않는다는 것입니다. 즉 분해는 "소품 있음/없음"에는 옮겨 올 만하지만, left-right에는 서술 단계가 같은 약점을 그대로 물려받을 가능성이 큽니다.

### Cited Findings
- **CCoT (Mitra et al., CVPR 2024).** zero-shot 2단계 prompting: LMM이 scene graph를 먼저 생성하고 그 graph를 context에 넣어 답함. 학습 불필요. SEED-Bench image split에서 LLaVA-1.5-13B가 69.9 → 72.1(가중 평균). Winoground에서 시험한 4개 LMM 모두 baseline 대비 상승, GPT-4V-CCoT가 SG annotation으로 fine-tune한 기존 SOTA(SGVL)를 넘었다고 보고. 저자들은 SG data로 fine-tune하면 catastrophic forgetting 위험이 있다고 적음. (snippet; 검색 요약에서 supplementary 표의 행 라벨 불일치 가능성이 지적되어 원문 표 재확인 필요) — [arXiv 2311.17076](https://arxiv.org/abs/2311.17076)
  - 구현 비용: 2~4시간(prompt 2개, 추가 학습 없음). 전이성: 중간 — 단일 이미지 benchmark이고 base model 대상이라, LoRA로 JSON 출력에 특화된 모델에는 base model을 따로 띄워야 함.
- **VisProg (Gupta & Kembhavi, CVPR 2023).** LLM이 module 호출 program을 생성. 두 이미지 추론 과제 NLVR2에서 image pair 학습 없이 zero-shot 62.4%. (snippet) — [arXiv 2211.11559](https://arxiv.org/abs/2211.11559)
- **VisProg류의 한계.** 후속 논문은 visual programming의 GQA·NLVR2 정확도가 잘 학습된 task-specific 모델보다 유의하게 낮다고 정리함. 같은 조사에서 본 fine-tuned multi-image VLM들의 NLVR2는 78.8~90.3%(Idefics2 81.94, InternVL2 85.56, Mantis 90.26 등). (전자 snippet, 후자 열람) — [arXiv 2309.09809](https://arxiv.org/html/2309.09809v3); [arXiv 2503.13792](https://arxiv.org/html/2503.13792v1)
- **Visual Sketchpad (Hu et al., NeurIPS 2024).** GPT-4o가 Grounding-DINO·SAM·DepthAnything·crop/zoom 도구로 중간 시각 산출물을 만들며 추론. BLINK 평균 +9.0%p(GPT-4o), +6.6%p(GPT-4 Turbo). 과제별: Spatial Relation 72.0 → 81.1, Visual Correspondence 73.3 → 80.8, Semantic Correspondence 48.6 → 58.3, MMVP 85.3 → 86.3. **open-source VLM에는 vision task로 시험하지 않음**(LLaVA-NeXT는 GPT-4o가 만든 산출물을 받는 "oracle" 설정으로 수학 과제만). (열람) — [arXiv 2406.09403](https://arxiv.org/html/2406.09403v2)
- **Set-of-Mark prompting은 과제에 따라 해로움.** 같은 논문 Table 3: GPT-4o + SoM은 BLINK Spatial Relation 72.0 → 83.2로 오르지만 V\*Bench 66.0 → 49.0, MMVP 85.3 → 70.7, Relative Depth 71.8 → 62.9로 떨어짐. 원본 이미지를 함께 주는 "SoM + orig."는 대부분 회복(Spatial Relation 82.5, MMVP 84.0). (열람) — [arXiv 2406.09403](https://arxiv.org/html/2406.09403v2)
  - 구현 비용: SAM/Grounding DINO로 mark를 그리는 데 반나절~1일. 전이성: 낮음~중간 — 효과가 GPT-4o에서만 확인됐고, 미세 속성(MMVP류)은 오히려 손해.
- **VLM의 left/right 약점(1): What's "Up" (Kamath et al., EMNLP 2023).** 18개 VL 모델 모두 기본 공간 관계에서 부진. fine-tuned BLIP이 56%, 사람 99%. (snippet) — [ACL Anthology](https://aclanthology.org/2023.emnlp-main.568)
- **VLM의 left/right 약점(2): LRR-Bench (Kong et al., 2025).** 약 20개 VLM(Qwen2/2.5 3B·7B·72B 포함) 평가. 이미지 평면상의 **절대 위치**(top-left 등 5지선다)는 Qwen2.5-7B가 score 92(사람 95)로 사람 수준이지만, 위치 조합·상대 이동·카메라 회전 과제는 대부분 chance 근처. reasoning을 붙여도 단순 Position은 거의 변화 없음, Position Combination은 Qwen2.5-72B 17 → 47로 상승, Camera Rotation은 InternVL2.5-72B가 57 → 0으로 붕괴. 3D 특화 fine-tune 모델(SpaceQwen25 등)은 base보다 대체로 낮음. (열람; 논문 본문과 표의 수치가 일부 불일치) — [arXiv 2507.20174](https://arxiv.org/html/2507.20174v1)
- **두 이미지 미세 비교 자체가 미해결 과제.** MuirBench: GPT-4o 68.0%, Gemini Pro 49.3%. MMIU: GPT-4o 55.7%. (snippet) — [MuirBench](https://arxiv.org/abs/2406.09411); [MMIU](https://ar5iv.labs.arxiv.org/html/2408.02718)
- **관련 benchmark(수치 미열람).** VLM-SubtleBench(2026)는 attribute·viewpoint 등 10종의 미세 차이를 다루고, 2511.22903은 change captioning에서 "paired image 직접 입력" 전략의 한계를 논하는 절이 있음. (snippet) — [arXiv 2603.07888](https://arxiv.org/html/2603.07888); [arXiv 2511.22903](https://arxiv.org/pdf/2511.22903)

### Inferences
- (추론) LRR-Bench 결과는 이 프로젝트의 두 실패와 맞아떨어집니다. Qwen 계열은 **이미지 평면 기준 위치**(화면 왼쪽/오른쪽)는 잘 맞히지만 시점 변환이 끼면 무너집니다. "각 panel이 어느 쪽을 보여 주는가" 보조 필드가 false positive를 7 → 16으로 늘린 것, 같은 모델 2차 검증이 전부 기각한 것은 모델에게 **캐릭터 기준 좌우**(viewer-left ≠ character-left, 뒷모습에서 반전)를 요구했기 때문일 수 있습니다.
- (추론) 따라서 describe-then-compare를 시도한다면 서술 단계는 (i) "화면 기준으로 흉터/소품이 얼굴 중심선의 왼쪽인가 오른쪽인가", (ii) "캐릭터가 정면/뒷면/좌측면/우측면 중 무엇인가"만 묻고, **character-side 변환은 코드로** 하는 설계가 문헌상 가장 방어 가능합니다. 다만 이 조합의 효과를 잰 논문은 찾지 못했으므로 1~2일 prototype의 결과는 예측 불가입니다.
- (추론) appearance/disappearance 유형은 "panel별 착용·소지 목록 추출 → 집합 차이"로 분해하기 쉽습니다. 다만 가림·crop으로 안 보이는 것과 없는 것을 구분하는 `visible` 필드가 없으면 false positive가 늘 것입니다.
- (추론) 분해가 yes-bias를 줄인다는 근거는 없습니다. 오히려 단계가 늘면 서술 오류가 누적됩니다(VisProg가 fine-tuned 모델보다 낮은 것과 같은 방향).

### Gaps
- describe-then-compare vs direct pair 판정을 같은 모델·같은 데이터로 대조한 수치를 찾지 못했습니다. 2511.22903과 VLM-SubtleBench 표가 후보지만 열지 못했습니다.
- ViperGPT의 NLVR2 수치, IdealGPT 등 question-decomposition 계열 수치는 확인하지 못했습니다.
- fashion attribute extraction / person re-ID attribute 모델을 이 용도로 쓴 근거는 조사하지 못했습니다.
- 분해가 yes-bias에 미치는 영향을 직접 잰 연구는 찾지 못했습니다.

---

## 2. Grounding / region-first approaches (open-vocabulary detector, anime-specific detector·tagger)

### Takeaway
그림체 이미지에서 open-vocabulary detector의 zero-shot 성능을 잰 공개 수치는 찾지 못했습니다. 실사 수치(Grounding DINO COCO zero-shot 52.5 AP)는 그대로 옮겨 올 수 없고, 예술 작품 domain에서는 fine-tune해야 크게 오른다는 보고만 있습니다. 이 프로젝트가 이미 "target 영역 crop → 이득 없음"을 확인했으므로 region-first의 기대 이득은 낮게 봐야 합니다.

### Cited Findings
- **Grounding DINO (Liu et al., 2023/ECCV 2024).** COCO zero-shot 52.5 AP, ODinW zero-shot 평균 26.1 AP. 모두 실사 이미지. (snippet) — [arXiv 2303.05499](https://arxiv.org/abs/2303.05499)
- **만화 domain.** Comics Datasets Framework(2024)는 Manga109(약 9k 이미지) 등을 묶어 detection을 benchmark하고 open-set detector에 "comics panels" 같은 prompt를 쓰지만, 검색 범위에서 Grounding DINO의 zero-shot AP는 확인되지 않음. (snippet) — [arXiv 2407.03540](https://arxiv.org/pdf/2407.03540)
- **artwork domain gap.** 문화유산 이미지 grounding 연구(2024)는 GroundingDINO를 artwork detection data로 학습시켰을 때 성능이 유의하게 올랐다고 보고(= zero-shot으로는 부족). (snippet) — [arXiv 2410.12369](https://arxiv.org/pdf/2410.12369)
- **fine-grained 속성은 open-vocabulary detector의 약점.** "The devil is in the fine-grained details"(2023)는 OVD가 색·재질 등 세부 속성 구분에 약하다고 평가(제목·요약 수준 확인). (snippet) — [arXiv 2311.17518](https://arxiv.org/pdf/2311.17518)
- **Chen & Zwicker (WACV 2022)의 부속 산출물.** 일러스트 캐릭터 segmentation data 약 18.5k foreground(AniSeg 945장의 약 20배), 837k 이미지·1,062 class의 Danbooru tagger. 단일 캐릭터 전제. (열람) — [ar5iv 2108.01819](https://ar5iv.labs.arxiv.org/html/2108.01819)
- **Visual Sketchpad의 도구 구성**(Grounding-DINO + SAM + crop/zoom)이 region-first 설계의 대표 사례이며, 효과는 GPT-4o에서만 확인됨. (열람) — [arXiv 2406.09403](https://arxiv.org/html/2406.09403v2)

### Inferences
- (추론) 흉터·귀걸이·작은 소품은 open-vocabulary detector가 실사에서도 어려워하는 크기·범주이고, 그림체 gap까지 겹칩니다. 1~2일 안에 detector로 "흉터 위치"를 안정적으로 잡을 가능성은 낮습니다.
- (추론) region-first가 쓸모 있는 지점은 판정이 아니라 **전처리 gate**입니다: 얼굴/상반신 box로 두 panel을 같은 배율로 정규화하거나, 대상 부위가 한쪽 panel에서 아예 안 보이는 쌍을 판정 전에 걸러 false positive를 줄이는 용도입니다. crop 실험이 이득이 없었던 것은 "판정 성능"에 대한 결과이지 "판정 불가 쌍 제거"에 대한 결과는 아닙니다.

### Gaps
- Grounding DINO / OWLv2 / Florence-2 / SAM 2의 anime·webtoon zero-shot 정량 수치를 찾지 못했습니다. 직접 30~50장으로 재 봐야 합니다(2~3시간).
- WD14 tagger(SmilingWolf), DeepDanbooru, anime face detector 계열은 (기존 지식)으로 존재를 알고 있으나 이번 조사에서 model card를 열어 확인하지 않았습니다 — **unverified**. tagger는 `scar`, `eyepatch`, `single_earring` 같은 "있음/없음" tag는 내지만 좌우 구분 tag의 신뢰도는 확인하지 못했습니다.
- deepghs `imgutils`에 face/head/person detector가 포함된다는 것도 (기존 지식)이며 이번에 확인한 것은 CCIP metric뿐입니다 — detector 부분은 **unverified**.

---

## 3. Pose-based left/right resolution

### Takeaway
일러스트 전용 pose estimator는 실재하고 실사 모델보다 훨씬 낫지만(OKS@50 0.90 vs OpenPose 0.49), **단일 캐릭터·전신**을 전제로 하고 손목 정확도가 약 70%에 그칩니다. 웹툰 panel은 상반신 crop·다인 구도가 많아 마감 안에 좌우 판정의 주 경로로 쓰기에는 위험합니다. 향후 과제로 분리하는 편이 맞습니다.

### Cited Findings
- **Chen & Zwicker, "Transfer Learning for Pose Estimation of Illustrated Characters" (WACV 2022).** 갱신한 ADD test set(487장)에서: 제안 모델(feature concatenation) OKS@50 0.8982 / OKS@75 0.7930 / PCKh@50 0.7866 / PDJ@20 0.8403. 대조: 일러스트에 fine-tune한 Mask R-CNN OKS@50 0.8026, **실사 학습 그대로인 R-CNN 0.7584, OpenPose 0.4922**. (열람) — [ar5iv 2108.01819](https://ar5iv.labs.arxiv.org/html/2108.01819)
- **keypoint별 PDJ@20(같은 논문 Table 2).** nose 0.9897, eyes 0.9928, ears 0.9795, shoulders 0.9343, elbows 0.7916, **wrists 0.6961**, hips 0.7854, knees 0.7577, ankles 0.7105. 기존 Khungurn et al. 대비 10~20%p 높음(wrists 0.503 → 0.6961). (열람) — [ar5iv 2108.01819](https://ar5iv.labs.arxiv.org/html/2108.01819)
- **입력 제약과 뒷모습.** 17 COCO keypoint + 보조 8개. data 4,000장(train 3,200)이며 뒷모습 비율을 5.45% → 21.25%(850장)로 늘림. 다인·비전신 이미지는 data에서 제외했고 multi-character는 future work로 명시. left/right 혼동이나 가림에 대한 정량 분석은 없음. (열람) — [ar5iv 2108.01819](https://ar5iv.labs.arxiv.org/html/2108.01819)
- **공개 구현.** 공식 repo `ShuhongChen/bizarre-pose-estimator`는 "single full-body character"만 다룬다고 README에 명시. 가중치는 Google Drive/HF Space로 배포. 재배포본 설명에 따르면 upstream code는 AGPL-3.0. (snippet) — [GitHub](https://github.com/ShuhongChen/bizarre-pose-estimator); [HF 재배포](https://huggingface.co/mrpm/ComfyUI-AnimePose-weights)
- **실사 pose 모델의 그림체 전이.** SDPose(2025)는 DWPose 류가 anime 등 out-of-domain으로 갈 때 일반화가 제한적이라고 적고, 자신들의 실패 사례로 귀·얼굴 landmark·인체 비율이 다른 캐릭터를 듦. HumanArt에서 Sapiens·ViTPose++-H를 넘었다고 주장(AP 표는 미열람). (snippet) — [arXiv 2509.24980](https://arxiv.org/html/2509.24980v1)

### Inferences
- (추론) pose 기반 좌우 판정이 성립하려면 "소품 위치 → 가장 가까운 wrist keypoint → left/right label"이 맞아야 하는데, 전신 일러스트에서도 wrist PDJ@20이 약 0.70입니다. 두 panel 모두 맞을 확률은 단순 곱으로 약 0.5 수준이라, left-right 6쌍 중 2쌍이라는 현 성능을 확실히 넘는다고 말하기 어렵습니다(독립 가정의 거친 추정).
- (추론) 얼굴 흉터·귀걸이의 좌우는 손목보다 유리합니다. nose/eyes/ears PDJ가 0.98~0.99이므로 "흉터 box의 x좌표가 nose 기준 어느 쪽인가 + 좌/우 eye label 순서로 정면·뒷면 판별"은 기하적으로 가능합니다. 다만 전신 전제 모델을 얼굴 crop에 넣었을 때의 성능은 알 수 없습니다.
- (추론) 구현 비용: 환경 구성(2021년 code, AGPL)과 webtoon panel 적합성 확인만으로 1일 이상. 학습은 불필요하지만 마감 내 우선순위는 낮습니다 → future work.

### Gaps
- ViTPose/DWPose/OpenPose-anime 변형의 일러스트 AP, 특히 HumanArt 수치를 원문에서 확인하지 못했습니다.
- 뒷모습에서의 left/right keypoint 반전 오류율을 따로 보고한 자료를 찾지 못했습니다.
- 상반신·bust-up crop에 대한 anime pose 성능 자료를 찾지 못했습니다.

---

## 4. Verification and false-positive suppression

### Takeaway
측정된 근거가 가장 분명한 것은 **이미지 순서 민감도**입니다. multi-image VLM은 순서를 섞으면 예측의 20~40%가 뒤바뀌므로, (A,B)와 (B,A)를 둘 다 돌려 합의한 것만 error로 두는 방식은 학습 없이 몇 시간에 시험할 수 있습니다. contrastive decoding(VCD)의 이득은 yes/no 균형 이동에 불과하다는 반론이 있어, 이미 쓰고 있는 logit threshold보다 낫다고 볼 근거가 없습니다.

### Cited Findings
- **Position bias in multi-image VLMs (Tian et al., arXiv 2025).** 이미지 순서를 섞었을 때 best/worst 평가 간 prediction inconsistency가 open-source LVLM 대부분에서 30% 근처, GPT-4o도 약 25%. Table 1 기준 21.29(VILA, MIRB) ~ 41.55(Idefics2, BLINK). (열람) — [arXiv 2503.13792](https://arxiv.org/html/2503.13792v1)
- **같은 논문의 완화책 SoFA.** training-free. 이미지 간 causal attention mask를 bidirectional과 선형 보간(σ는 과제별 32-shot validation으로 선택). inconsistency 41.55 → 12.36(Idefics2, BLINK), 전체 5.16~17.46으로 감소. 정확도는 예: InternVL2 NLVR2 85.56 → 88.19, BLINK 38.95 → 43.26; 평균 약 +2~3%p. 일부는 하락(Mantis NLVR2 90.26 → 89.98). Qwen 계열은 시험하지 않음. (열람) — [arXiv 2503.13792](https://arxiv.org/html/2503.13792v1)
  - 구현 비용: 순서 교환 ensemble은 추론 2배, 2~3시간. SoFA 자체는 attention mask 수정이 필요해 1일 이상이고 Qwen3-VL 적용 사례 없음.
- **VCD (Leng et al., CVPR 2024).** 원본과 왜곡 이미지의 출력 분포를 대조. POPE에서 최대 +7.4 F1(LLaVA-1.5, InstructBLIP, Qwen-VL). (snippet) — [arXiv 2311.16922](https://arxiv.org/abs/2311.16922)
- **VCD에 대한 반론(2025).** POPE에서의 contrastive decoding 이득은 실질적 hallucination 감소가 아니며, prompt 힌트나 출력층 조정으로 "Yes" 쪽으로 밀기만 해도 비슷한 이득이 재현된다고 주장. (snippet) — [arXiv 2504.10020](https://arxiv.org/pdf/2504.10020v1)
- **LVLM debiasing(2024).** 이미지가 무의미하거나 무관해도 모델이 확신에 찬 답을 낸다는 것을 보이고, 이를 이용한 post-hoc debias로 POPE-MSCOCO 평균 F1 76 → 약 84. (snippet) — [arXiv 2403.05262](https://arxiv.org/html/2403.05262v2)
- **Selective prediction: Reliable VQA (Whitehead et al., ECCV 2022).** softmax score만으로 기권시키면 정확도 71% 모델도 risk 1%에서 질문의 8% 미만만 답할 수 있음. 학습된 multimodal selection function을 쓰면 coverage 6.8% → 16.3%(2.4배). 후속 연구는 C@1% 15.79 → 32.92%. (snippet) — [arXiv 2204.13631](https://arxiv.org/abs/2204.13631); [arXiv 2306.08751](https://arxiv.org/pdf/2306.08751)

### Inferences
- (추론) **순서 교환 합의**가 이 프로젝트에 가장 직접 옮겨집니다. appearance/disappearance는 (A,B)↔(B,A)에서 "나타남↔사라짐"만 뒤집히고, left-right swap은 대칭이라 그대로여야 합니다. 두 방향이 모두 error라고 할 때만 flag하면 false positive는 줄고 recall도 줄 수 있습니다(AND). recall을 올리려면 OR, 또는 두 방향의 "error present" log-likelihood 평균에 기존 threshold를 적용합니다. LoRA가 한쪽 순서로만 학습됐다면 반대 순서는 분포 밖일 수 있으므로 validation에서 먼저 확인해야 합니다.
- (추론) **좌우 반전 test-time augmentation**: 두 panel을 **함께** 수평 반전하면 left-right swap 여부와 소품 유무 label은 변하지 않습니다(말풍선 글자가 뒤집히는 부작용은 있음). 원본·반전 2회(순서 교환과 조합하면 4회)의 합의/평균은 학습 없이 2~3시간에 가능합니다. 문헌 근거는 "VLM 예측이 입력 배치에 민감하다"는 위 결과의 연장이며, 이 조합 자체를 잰 논문은 찾지 못했습니다.
- (추론) Reliable VQA의 교훈은 raw confidence로 abstain시키면 coverage가 급감하고, **별도 selector**(여기서는 두 방향 logit, 유형별 확률, same-person 점수를 feature로 한 logistic regression 정도)가 훨씬 낫다는 것입니다. 다만 validation error 쌍이 십여 개 수준이면 selector 학습은 과적합 위험이 큽니다.
- (추론) 같은 모델의 2차 self-verification이 전부 기각한 결과는, 1차와 같은 약점(캐릭터 기준 좌우)을 다시 묻는 구조였기 때문으로 보이며 "verifier는 다른 모델이거나 다른 질문 형식이어야 한다"는 방향을 지지합니다. 직접 근거 문헌은 찾지 못했습니다.
- (추론) VCD는 반론을 고려하면 logit threshold와 본질적으로 같은 축(yes/no 균형)을 움직일 가능성이 높아, 이미 threshold를 쓰는 이 프로젝트에서는 우선순위가 낮습니다.

### Gaps
- self-consistency / majority voting(prompt 변형, sampling)이 VLM binary 판정에서 내는 이득의 정량 근거를 이번 조사에서 확인하지 못했습니다.
- LoRA checkpoint·seed ensemble의 VLM 판정 과제 이득 수치를 찾지 못했습니다(일반 deep ensemble 문헌은 범위 밖).
- 별도 verifier model(2-stage cascade)이 pairwise 판정에서 false positive를 얼마나 줄이는지에 대한 직접 근거를 찾지 못했습니다.
- SoFA가 Qwen3-VL에 적용 가능한지(attention 구현 차이)는 확인 필요입니다.

---

## 5. Stronger general VLM (zero-shot / few-shot ICL) as baseline, judge, or labeller; distillation

### Takeaway
closed 모델은 demonstration을 많이 줄수록 계속 오르지만 **open-weights VLM은 demonstration의 이득을 못 본다**는 결과가 있어, 8B 모델에 few-shot pair를 넣는 방향은 근거가 약합니다. 대형 closed VLM을 zero/few-shot 기준선이나 2차 판정자로 쓰는 것은 구현이 가장 싸지만, 두 이미지 미세 비교에서는 최상위 모델도 55~68% 수준이라는 점을 감안해야 합니다.

### Cited Findings
- **Many-Shot ICL in Multimodal Foundation Models (Jiang et al., 2024).** 최대 약 2,000개 multimodal demonstration까지 GPT-4o·Gemini 1.5 Pro는 few-shot(<100) 대비 크게 향상, Gemini 1.5 Pro는 여러 dataset에서 log-linear로 계속 상승. **Llama 3.2-Vision, InternLM-XComposer2.5 등 open-weights 모델은 demonstration의 이득을 얻지 못함.** (snippet; v1은 10개, v2는 14개 dataset으로 판본에 따라 다름) — [arXiv 2405.09798](https://arxiv.org/abs/2405.09798)
- **최상위 모델의 multi-image 한계.** MuirBench GPT-4o 68.0%, Gemini Pro 49.3%; MMIU GPT-4o 55.7%. (snippet) — [MuirBench](https://arxiv.org/abs/2406.09411); [MMIU](https://ar5iv.labs.arxiv.org/html/2408.02718)
- **순서 민감도는 closed 모델에도 존재.** GPT-4o의 순서 shuffle inconsistency 약 25%. (열람) — [arXiv 2503.13792](https://arxiv.org/html/2503.13792v1)
- **left/right는 모델 크기로 해결되지 않음.** LRR-Bench는 모델 크기를 키워도 일관된 향상이 없다고 보고(Qwen2.5-7B가 72B보다 Position 점수가 높은 경우 포함). (열람) — [arXiv 2507.20174](https://arxiv.org/html/2507.20174v1)

### Inferences
- (추론) 1~2일 안에 가치가 있는 사용법은 "closed VLM zero-shot을 같은 52쌍 시험셋에 돌려 **기준선**으로 보고"하는 것입니다(구현 2~4시간, 학습 없음). fine-tuned 8B가 이보다 나은지/못한지가 보고서의 핵심 비교가 됩니다.
- (추론) closed VLM을 **2차 판정자**로 쓰는 cascade(8B가 flag한 쌍만 재판정)는 false positive 억제용으로 가장 싸지만, 위 수치상 left-right 정확도 개선은 기대하기 어렵습니다.
- (추론) 주의: 시험 data에 실제 웹툰 원본 이미지가 들어 있고 레포는 비공개 유지가 규칙입니다. 외부 API로 이미지를 보내는 것은 팀·저작권 판단이 필요한 결정이므로 실행 전에 사람이 정해야 합니다.
- (추론) 대형 모델 → 8B distillation(pseudo-label로 재학습)은 label 품질이 위 수준이면 noise가 크고, 재학습·재평가에 1일 이상이 들어 마감 내에는 부적합합니다 → future work.

### Gaps
- Qwen3-VL-8B(또는 Qwen2.5-VL)의 multi-image few-shot ICL 성능 자료를 찾지 못했습니다.
- VLM-to-VLM distillation이 pairwise consistency 판정에서 내는 이득 수치를 찾지 못했습니다.
- 현 세대 closed VLM의 anime/webtoon 속성 비교 정확도 공개 수치를 찾지 못했습니다.

---

## 6. Metric-learning alternatives (embedding, feature-difference localization)

### Takeaway
anime 캐릭터 동일성 판정용 공개 모델 CCIP는 바로 쓸 수 있고 F1 0.92~0.94가 보고돼 있어 **"같은 사람인가" gate**로 몇 시간 안에 붙일 수 있습니다. 그러나 속성 변화(좌우·소품)를 embedding 거리로 잡는다는 근거는 찾지 못했고, pair change detection 모델(CYWS)은 실사·정합 가능한 장면이 대상이라 구도가 다른 panel 쌍에 그대로 쓰기 어렵습니다.

### Cited Findings
- **CCIP (deepghs, Contrastive Anime Character Image Pre-Training).** 두 단일 캐릭터 이미지의 캐릭터 유사도를 추정. model card 성능표("두 이미지의 캐릭터가 같음"이 positive): `ccip-caformer_b36-24` F1 0.9409 / precision 0.9383 / recall 0.9436 (threshold 0.2132); 기본 모델 `ccip-caformer-24-randaug-pruned` F1 0.9172 / precision 0.9335 / recall 0.9015 (threshold 0.1785). license는 metadata상 openrail. 사용: `pip install dghs-imgutils` 후 `imgutils.metrics.ccip_batch_differences([...])`(값이 낮을수록 유사), `ccip_same` 제공. 기본 입력 384px. **무엇에 불변인지(의상·자세)는 card에 서술이 없음.** 논문이 아닌 community model이며 평가 data는 자체 `deepghs/character_similarity`. (열람) — [HF model card](https://huggingface.co/deepghs/ccip); [imgutils API 문서](https://deepghs.github.io/imgutils/main/api_doc/metrics/ccip.html)
  - 구현 비용: 1~2시간, 학습 없음. 전이성: "same person?" 필드에는 직접적, 속성 오류 검출에는 간접적.
- **"The Change You Want to See" (Sachdeva & Zisserman, WACV 2023).** 시점·조명이 다른 두 이미지에서 object 수준 변화를 bounding box로 예측하는 co-attention 구조. segmentation benchmark로 대규모 합성 학습 data를 만들고 4개 평가 dataset 제시, 학습에 없던 변환으로의 일반화 보고. (snippet; 정량 표 미열람) — [arXiv 2209.14341](https://arxiv.org/abs/2209.14341)
- **후속 "(Now in 3D)" (2023).** 카메라 위치·시점이 다른 쌍을 대상으로, frozen self-supervised feature 위에서 "register and difference" 방식 사용. (snippet) — [arXiv 2308.10417](https://arxiv.org/abs/2308.10417)
- **"Same or Not?" (FGVQA, 2025).** 두 이미지가 같은 object인지 묻는 과제로 VLM의 perception을 강화하는 연구(관련 과제, 수치 미열람). (snippet) — [arXiv 2512.23592](https://arxiv.org/pdf/2512.23592)

### Inferences
- (추론) CCIP 점수를 fine-tuned 모델의 "same person?" 출력과 독립된 2차 신호로 써서, 다른 캐릭터 쌍에서 나온 error flag를 제거하는 gate가 가능합니다. 현재 false positive 7건 중 "사실은 다른 인물"인 건이 몇 건인지 먼저 세어 보면 기대 이득의 상한이 나옵니다.
- (추론) 캐릭터 식별 embedding은 대개 같은 캐릭터면 의상·소품이 달라도 가깝게 학습되므로, **속성 변화에는 둔감해야 정상**입니다. embedding 거리로 좌우 swap을 잡는 것은 원리상 어렵습니다(수평 반전에 가까운 변화). 이를 뒤집는 근거는 찾지 못했습니다.
- (추론) CYWS류는 배경·구도가 통째로 다른 webtoon panel 쌍에서는 "모든 것이 변화"로 나올 가능성이 높습니다. 동일 캐릭터 crop을 정합(register)한 뒤 차이를 보는 방식은 semantic correspondence가 필요해 1~2일 범위를 넘습니다 → future work.

### Gaps
- DINOv2 / DIFT feature의 anime 캐릭터 간 semantic correspondence 정확도(예: 좌우 대칭 부위 혼동률)를 찾지 못했습니다. DINO 계열 feature가 좌우 대칭 부위를 혼동한다는 것은 (기존 지식)이며 이번에 출처를 확인하지 못했습니다 — **unverified**.
- CCIP가 의상·소품 변화에 얼마나 민감한지의 정량 자료가 없습니다.
- 캐릭터 crop에 대한 Siamese 속성 변화 검출 연구(anime 한정)를 찾지 못했습니다.

---

## 7. Human-in-the-loop design: operating point와 평가 방법

### Takeaway
검수 보조 도구의 operating point에 대한 근거는 주로 의료 CAD reader study에서 나옵니다. 방향은 일관됩니다: false positive mark는 판독 **시간**을 확실히 늘리지만 판독 정확도를 꼭 떨어뜨리지는 않으며, 도구를 붙인 뒤 실제 이득은 기대보다 작은 경우가 많습니다. 이번 조사에서는 원문을 열지 못해 개별 수치의 출처 대응이 불확실하므로 아래 항목은 "단서"로만 써야 합니다.

### Cited Findings
아래 CAD 항목은 모두 **검색 요약(snippet)에서만 확인**했고, 요약이 어떤 문장이 어느 논문에서 왔는지 밝히지 않아 **claim–URL 대응은 unverified**입니다. 후보 출처: [PMC4286296](https://pmc.ncbi.nlm.nih.gov/articles/PMC4286296), [PMC4108682](https://pmc.ncbi.nlm.nih.gov/articles/PMC4108682), [PMC6996587](https://pmc.ncbi.nlm.nih.gov/articles/PMC6996587), [PMC2742201](https://pmc.ncbi.nlm.nih.gov/articles/PMC2742201), [J Digit Imaging 10.1007/s10278-018-0168-6](https://link.springer.com/article/10.1007/s10278-018-0168-6), [Radiology 10.1148/radiol.2471070816](https://pubs.rsna.org/doi/epdf/10.1148/radiol.2471070816).
- mammography: 이미지당 false-positive mark 0.5개 수준에서도 판독 시간이 늘어남. 임상에서 mass prompting의 operating point는 흔히 이미지당 false positive 0.5개 근처로 설정된다는 서술. (snippet, 대응 unverified)
- CAD 도입 후 sensitivity는 올랐지만 callback/recall rate와 false-positive recall이 늘었다는 연구들이 있음. mark 수가 많은 것이 임상에서 sensitivity 향상이 제한적인 주된 이유로 꼽힘. (snippet, 대응 unverified)
- CT colonography: CAD false-positive mark 수가 늘어도 reader의 정답 분류와 진단 확신은 떨어지지 않았고, 판독 시간만 늘었음. reader가 mark가 많을 때 선택적으로 무시한다는 가설도 지지되지 않음. (snippet, 대응 unverified)
- prompt마다 confidence rating을 붙이면(낮은 confidence는 reader가 어차피 기각할 것) 신뢰를 높일 수 있다는 제안. (snippet, 대응 unverified)

그 밖의 출처:
- **Selective prediction 평가 틀.** Reliable VQA는 coverage와 risk, 그리고 오답에 기권보다 큰 비용을 주는 Effective Reliability metric을 제안. (snippet) — [arXiv 2204.13631](https://arxiv.org/abs/2204.13631)
- **SOC alert triage(2026).** alert fatigue가 판단 품질에 영향을 준다는 선행 실증 연구를 인용하며 human-in-the-loop protocol을 제시(결과 미열람). (snippet) — [arXiv 2601.04486](https://arxiv.org/pdf/2601.04486)
- **실무자 의견(통제 연구 아님).** code review에서 기각된 false positive가 쌓이면 이후 지적(참인 것 포함)에 대한 주의가 낮아진다는 주장, bot comment의 resolved/dismissed 비율 추적 제안. — [dev.to](https://dev.to/pyor/alert-fatigue-comes-for-code-review-16kj)
- **regulated setting의 automation bias.** AI 점검이 17개 요건 중 3개를 놓치고도 표시하지 않은 사례를 들며, 실제 업무 조건의 human oversight가 믿을 만하지 않다는 column(2차 출처). — [PharmTech](https://www.pharmtech.com/view/drapeaus-ai-deep-dive-qualify-the-reviewer-before-the-ai-goes-live)

### Inferences
- (추론) CAD 문헌의 방향대로라면 검수 보조 도구는 **recall 우선 + confidence 순 정렬 + 후보마다 근거(유형·부위·두 panel 표시)**가 표준 설계이고, false positive의 비용은 "오판"보다 "검토 시간"으로 재는 것이 맞습니다. 이 프로젝트의 주 목적이 "오류를 찾는 성능"이므로 hard threshold로 precision을 맞추기보다, 이미 가진 "error present" likelihood를 **ranking score**로 내보내는 편이 문헌과 맞습니다.
- (추론) 평가 지표 제안: (i) precision@k / recall@k(k = 검수자가 한 회차에서 볼 후보 수), (ii) 오류 1건을 찾는 데 검토한 쌍 수(= 1/precision), (iii) risk–coverage 곡선. 현재 수치로 환산하면 flag 16건(9 TP + 7 FP) 중 9건이 실제 오류로 precision 약 0.56, recall 9/13 ≈ 0.69입니다.
- (추론) 표본 크기 주의: error 13쌍·정상 39쌍에서는 1~2쌍 차이가 7~15%p로 보이므로, 위 기법들의 효과를 이 시험셋 하나로 판정하면 우연과 구분되지 않습니다. left-right는 6쌍뿐이라 2/6 → 3/6 변화는 근거가 되지 못합니다.

### Gaps
- 만화·애니메이션 제작 QA(작화 검수) 도구의 사용자 연구나 "review time saved" 측정 사례를 찾지 못했습니다.
- CAD reader study의 개별 수치는 원문을 열어 claim별 출처를 확정해야 합니다.
- industrial anomaly detection 분야의 triage operating point 문헌은 조사하지 못했습니다.

---

## 부록: 마감(1~2일) 기준 우선순위 정리 — 전부 (추론), 비용은 추정

| 순위 | 기법 | 학습 | 추정 비용 | 근거 강도 | 겨냥 |
|---|---|---|---|---|---|
| 1 | (A,B)/(B,A) 순서 교환 + 두 panel 동시 수평 반전의 합의·logit 평균 | 불필요 | 2~4시간 | 순서 민감도는 강함(21~42% inconsistency), 합의 이득 자체는 미측정 | false positive |
| 2 | "error present" likelihood를 ranking score로 내고 precision@k / recall@k로 보고 | 불필요 | 1~2시간 | CAD·selective prediction 문헌의 방향 | 평가 틀 |
| 3 | CCIP same-character gate | 불필요 | 1~2시간 | model card F1 0.92~0.94(자체 평가) | 다른 인물 쌍 false positive |
| 4 | 화면 기준 위치 + facing 방향만 서술시키고 character-side는 코드로 변환(base model 2-pass) | 불필요 | 0.5~1일 | 간접(LRR-Bench: 절대 위치는 사람 수준, 시점 변환은 chance) | left-right recall |
| 5 | closed VLM zero-shot 기준선 / flag된 쌍 재판정 | 불필요 | 2~4시간 | 약함(multi-image 55~68%), 이미지 외부 전송은 사람 결정 필요 | 기준선, false positive |

Future work(마감 밖): illustrated pose estimator로 좌우 기하 판정(전신·단일 캐릭터 제약, wrist PDJ 0.70), SoFA식 attention 수정, 대형 모델 distillation, 캐릭터 crop 정합 후 feature difference, 학습된 selector(abstention).
