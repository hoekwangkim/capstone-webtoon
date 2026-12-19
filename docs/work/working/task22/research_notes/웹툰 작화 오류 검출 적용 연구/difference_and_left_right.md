# 두 이미지 차이 찾기 · 좌우(mirror) 구분 · 작화 continuity 오류 검출 — 조사 노트

조사일 2026-11-30. 표기 규칙: **(열람)** = 해당 페이지를 직접 열어 수치를 확인함. **(검색 요약, unverified)** = 검색 결과 요약에서만 확인했고 원문 표는 열지 못함 → 보고서에 수치를 쓰기 전에 원문 재확인 필요. "이 프로젝트로의 전이"는 조사자의 판단(추론)입니다.

---

## 1. Multi-image difference task: VLM의 약점과 개선 recipe

### Takeaway
공개 multi-image benchmark에서 open-source VLM의 difference spotting은 2024년 기준 chance 근처(약 22~34%, chance 23%)였고 사람은 93%였습니다. 효과가 보고된 recipe는 "한 가지 object만 다른 contrastive pair + 차이 영역(bounding box) 단위 caption"으로 fine-tune하는 것이며, 데이터 양보다 pair 품질 filtering이 더 크게 작용했습니다.

### Cited Findings
- **MuirBench (2024, arXiv 2406.09411; 2,600 문항·11,264 이미지·12 task) (열람)**: Difference Spotting 정확도 — Human 92.94%, GPT-4o 60.29%, GPT-4-Turbo 60.59%, Gemini Pro 45.29%, Mantis-8B-Idefics2 28.82%, Idefics-9B 34.41%, VILA1.5-13B 24.71%, random 23.18%. Attribute Similarity — Human 87.76%, GPT-4o 56.12%, Mantis-8B-Idefics2 48.47%, random 20.00%. 전이: 직접적. "두 장을 비교해 차이를 찾는" 능력 자체가 8B급 open model에서는 기본적으로 약하다는 근거. — [MuirBench](https://arxiv.org/html/2406.09411v2)
- **MuirBench error 분석 (열람)**: GPT-4o 오답 100건 중 "이미지 detail을 못 잡음" 26%, counting/reasoning 20%, logical reasoning 18%, "다른 장면에서 같은 object를 식별 못 함" 14%. 전이: 이 프로젝트의 실패 원인 후보(세부 누락, 같은 대상 대응 실패)와 일치. — [MuirBench](https://arxiv.org/html/2406.09411v2)
- **MuirBench unanswerable 문항 (열람)**: answerable 대비 unanswerable 정확도 하락폭 GPT-4o 26.8%p, Gemini Pro 21.5%p. 모델이 기권하지 않고 선택지를 hallucinate함. 전이: "오류 없음" 쌍에서 false positive(7/39)가 나오는 현상과 같은 계열 — 차이가 없다는 답을 잘 못 함. — [MuirBench](https://arxiv.org/html/2406.09411v2)
- **MuirBench (열람)**: 이미지를 이어붙여 single-image 모델에 넣은 경우(LLaVA-v1.5-7B 20.00%, LLaVA-NeXT-34B 22.06%)보다 multi-image로 학습된 모델이 parameter가 적어도 전반적으로 높았음. 단, 같은 모델에서 concat vs 분리 입력을 직접 비교한 실험은 없음. — [MuirBench](https://arxiv.org/html/2406.09411v2)
- **Img-Diff (2024, CVPR 2025, arXiv 2408.04594) (열람)**: caption에서 object 하나만 바꾼 뒤 SDXL + Prompt-to-Prompt로 "거의 같고 object 하나만 다른" pair 생성 → FastSAM·CLIP·BLIP으로 차이 영역 추출 → 두 이미지에 빨간 box를 그리고 그 영역의 difference caption 생성. 최종 12,688건(118K pair에서 filtering). — [Img-Diff](https://arxiv.org/html/2408.04594v3)
- **Img-Diff 결과 (열람)**: fine-tune 전→후. MMVP: LLaVA-1.5-7B 24.0→27.3, MGM-7B 약 40→50.7. Spot-the-Diff CIDEr-D: LLaVA-1.5-7B 38.3→43.2, MGM-7B 46.3→53.5, InternVL2-8B 26.5→32.2. Image-Edit-Request CIDEr-D: InternVL2-8B 51.5→56.0. 전이: 중간. 합성 pair로도 실제 difference benchmark가 오르지만, pixel이 거의 정렬된 pair라 이 프로젝트(다른 pose·각도)와는 조건이 다름. — [Img-Diff](https://arxiv.org/html/2408.04594v3)
- **Img-Diff ablation (열람)**: filtering threshold 조합에 따라 평균 향상폭이 +2.24%~+3.06%로 달라짐. 데이터 13K → 13K+35K로 늘려도 +3.06%→+3.40% (MMVP 27.3→31.3)로 비선형. object removal("어느 이미지에 특정 object가 있는가") 데이터를 추가하면 추가 향상이 있다고 서술하나 열람 범위에 수치 없음. 전이: 직접적. "출현/소실" class는 removal형 합성 pair와 같은 구조. — [Img-Diff](https://arxiv.org/html/2408.04594v3)
- **MMIU (2024, arXiv 2408.02718; 52 task·11K 문항) (검색 요약, unverified)**: 최고 성능 GPT-4o, open-source 최고 InternVL2. 모델들이 spatial understanding 계열 task에서 가장 고전했다고 보고. — [MMIU](https://ar5iv.labs.arxiv.org/html/2408.02718)
- **OmniDiff (2025, arXiv 2503.11093) (검색 요약, unverified)**: 324 scene·12 change type의 fine-grained difference benchmark. 기존 Image-Editing-Request의 difference 설명은 평균 8 단어에 불과하다고 지적하고 평균 60 단어 annotation을 제공. — [OmniDiff](https://arxiv.org/html/2503.11093v2)

### Inferences
- (추론) 학습 target에 "어느 부위·어느 prop이 어떻게 다른지"를 영역 단위로 서술하게 하는 것(현재 JSON의 body part·prop 필드 + 짧은 근거 문장)은 Img-Diff의 region-level difference caption과 같은 방향입니다. 가능하면 차이 부위를 crop하거나 box로 표시한 입력을 학습·추론에 함께 주는 것이 가장 싼 변형입니다.
- (추론) 합성 pair 수를 늘리는 것보다 "실제로 차이가 보이는 pair만 남기는 filtering"이 더 효율적이라는 것이 Img-Diff ablation의 함의입니다. 합성 오류가 눈에 잘 안 보이는 pair는 빼는 편이 낫습니다.
- (추론) false positive 7/39는 MuirBench의 unanswerable 약점과 같은 현상이므로 "차이 없음" hard negative(같은 캐릭터, 다른 pose, 차이 없음)를 학습에 충분히 넣는 것이 대응책입니다.

### Gaps
- OneDiff, DiffTell, Birds-to-Words, CLEVR-Change, MIMIC-IT, BLINK, MIRB, NLVR2는 이번 조사에서 원문을 열지 못했습니다. 검색에서 OneDiff·DiffTell은 결과가 나오지 않았습니다.
- "각 이미지를 따로 describe한 뒤 비교" prompting이 end-to-end 비교보다 낫다는 정량 근거는 찾지 못했습니다(CHARIS가 유사 구조이나 비교 실험 없음, 5절 참고).
- pixel 정렬이 안 된(다른 pose·각도) pair에서의 difference detection을 다룬 benchmark는 찾지 못했습니다.

---

## 2. Left/right · mirror 민감도: 근거와 개입 방법

### Takeaway
VLM이 left/right에 약하다는 것은 반복 확인된 사실이고(대표 benchmark에서 모델 56% vs 사람 99%), Qwen3-VL 계열에서는 left-right 판단이 ViT의 가로 position code에 거의 전적으로 의존한다는 2026년 11월 결과가 있습니다. 반면 좌우 판별을 목표로 한 LoRA fine-tuning은 약 50%를 77~97%까지 올린 사례가 있어, "학습으로 고칠 수 있지만 데이터가 좌우 판별을 직접 요구해야 한다"가 결론입니다.

### Cited Findings
- **What'sUp (Kamath, Hessel, Chang, EMNLP 2023, arXiv 2310.19785) (검색 요약, unverified; 56%/99% 수치는 HandVQA 원문이 인용한 것을 열람으로 교차 확인)**: object identity는 같고 spatial relation만 다른 사진으로 18개 VL model 평가. VQAv2 fine-tuned BLIP 56% vs 사람 99%. LAION-2B 같은 pretraining corpus에 spatial relation을 배울 신뢰할 만한 데이터가 거의 없다고 분석. preposition 포함 instance up-weighting이나 해당 corpus fine-tuning으로는 충분하지 않았다고 보고. — [What'sUp (ACL Anthology)](https://aclanthology.org/2023.emnlp-main.568); 인용 확인: [HandVQA](https://arxiv.org/html/2603.26362v1)
- **Position-Code Counterfactuals in Qwen2.5-VL, Qwen3-VL, InternVL3 (Cui et al., 2026-11, arXiv 2611.14060) (열람, abstract 수준)**: pixel은 그대로 두고 ViT의 width position id만 mirror하면, CV-Bench left-right 문항의 84.3~93.2%에서 "이미지를 좌우 반전했을 때의 답"과 일치(Qwen2.5-VL-7B, Qwen3-VL-4B, InternVL3-2B). ViT code를 그대로 두고 LLM 쪽 token 위치·순서를 mirror하면 left-right 답이 거의 안 바뀜. 저자들은 2지선다 형식 때문에 일치율이 일부 부풀려진다고 명시. fine-tuning·resolution 실험은 없음. 전이: 높음(같은 model family). 단 Qwen3-VL-8B 자체는 실험 대상이 아님. — [arXiv 2611.14060](https://arxiv.org/abs/2611.14060)
- **HandVQA (2026, arXiv 2603.26362) (열람)**: 3D hand dataset 기반 1.6M 문항. 관절 간 left/right(X축) relative position — base model 정확도: Qwen2.5-VL-7B 48.98% / 49.17% / 50.98% (InterHand2.6M / FreiHAND / FPHA), LLaVA-Mistral-7B 49.72~50.27%, Janus-Pro-7B 43.02~50.41% (2지선다 chance 수준). **LoRA fine-tuning 후**: Qwen2.5-VL-7B 94.90% / 76.67% / 93.45%, LLaVA 92.60~97.14%, Janus-Pro 79.87~92.58%. 전이: 중상. "LoRA로 좌우 판별을 가르칠 수 있다"의 직접 근거. 단 학습 표본 수·adapter 대상 module은 열람 범위에서 확인 못 함(대규모일 가능성 높음). — [HandVQA](https://arxiv.org/html/2603.26362v1)
- **HandVQA (열람)**: LoRA 후에도 joint angle 정확도는 대부분 70% 미만. 저자들은 frozen vision encoder가 한계일 수 있다고 보고 더 강한 backbone 또는 full-model fine-tuning을 제안. vision vs LLM tuning을 비교한 ablation은 없음. — [HandVQA](https://arxiv.org/html/2603.26362v1)
- **MirrorCLIP (NeurIPS 2024) (검색 요약, unverified)**: CLIP은 이미지의 visual factor에 대해 horizontal flip invariance를 보이고, 이미지 안의 text에 대해서는 flip 시 cosine similarity가 크게 떨어진다고 보고. — [MirrorCLIP (NeurIPS 2024 PDF)](https://papers.neurips.cc/paper_files/paper/2024/file/2bda52aca6d214904eceffbce50f2e8c-Paper-Conference.pdf)
- **VALSE 계열 평가 (Hoehing et al. 2023, arXiv 2311.11477) (검색 요약, unverified)**: CLIP, BLIP, XVLM, Flava, NegCLIP, COCO fine-tuned CLIP 모두 "사람/object가 왼쪽 vs 오른쪽" 구분이 49~52%로 chance 수준. — [arXiv 2311.11477](https://arxiv.org/pdf/2311.11477.pdf)
- **Left–Right Symmetry Breaking in CLIP-style VLMs (ICML 2026, arXiv 2601.12809) (검색 요약, unverified)**: 합성 scene으로 학습한 toy CLIP에서 left-right 구분은 positional embedding과 token embedding의 상호작용에서 생기며, 이를 ablate하면 구분 능력이 떨어진다고 보고. — [arXiv 2601.12809](https://arxiv.org/html/2601.12809)
- **Visual Chirality (Lin, Sun, Davis, Snavely, CVPR 2020 oral) (검색 요약, unverified; 정확한 flip 판별 정확도 미확인)**: "이 사진이 좌우 반전되었는가"를 self-supervised로 학습하면 network가 잘 맞힘. 단서는 text(강하게 chiral), 시계, shirt collar, 얼굴 특징, 그리고 image processing pipeline에서 오는 low-level 흔적. horizontal flip은 중립적인 augmentation이 아니라는 결론. — [Visual Chirality (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/Lin_Visual_Chirality_CVPR_2020_paper.html)
- **ARO / NegCLIP (Yuksekgonul et al., ICLR 2023, arXiv 2210.01936) (검색 요약, unverified)**: VLM이 relation·attribute·word order에 둔감한 "bag-of-words"처럼 동작. hard negative(어순을 바꾼 caption + nearest-neighbor 이미지)로 CLIP을 fine-tune하면 VG-Relation 63→81%, VG-Attribution 62→71%, COCO Order 46→86%. 후속 연구는 SugarCREPE에서 향상폭이 크게 줄어, 학습 때 본 negative의 artifact에 overfit했을 가능성을 지적. — [ARO](https://arxiv.org/abs/2210.01936v2); 후속 지적: [arXiv 2403.20312](https://arxiv.org/pdf/2403.20312)

### Inferences
- (추론) Qwen 계열은 **이미지 기준 left/right**를 ViT position code로 읽습니다. 따라서 "이미지에서 어느 쪽에 있는가"는 원리상 가능하고, 실패 지점은 그 정보를 **캐릭터의 facing 방향과 합성해 body 기준 left/right로 바꾸는 단계**일 가능성이 큽니다(3절 근거와 합치).
- (추론) 학습 pipeline에 random horizontal flip augmentation이 들어 있으면 left-right swap label이 망가집니다. 한 장만 flip하면 label이 바뀌고, 두 장을 함께 flip하면 label은 유지되지만 body side 이름은 뒤바뀝니다. flip을 쓸 때는 label을 함께 변환해야 합니다.
- (추론) 합성 left-right swap을 "한 panel 전체를 좌우 반전"으로 만들면, 모델이 body side가 아니라 반전 흔적(뒤집힌 글자·말풍선·효과음, 가르마, 옷 여밈 방향)을 shortcut으로 배울 수 있습니다(Visual Chirality의 단서 목록, NegCLIP의 artifact overfit 사례). 글자가 없는 crop을 쓰거나, 해당 부위만 국소 편집하는 방식이 안전합니다. unseen series에서 2/6으로 떨어진 원인 후보 중 하나입니다.
- (추론) HandVQA는 LoRA로 좌우 판별이 50%→77~97%가 됨을 보였지만, 대규모 합성 데이터 전제입니다. 56쌍 규모에서는 같은 폭을 기대하기 어렵고, 좌우 판별만 묻는 보조 과제(예: 한 장을 주고 "이 흉터는 캐릭터의 어느 팔에 있는가")를 합성으로 대량 추가하는 것이 가장 가까운 저비용 대안입니다.

### Gaps
- vision encoder unfreeze, 해상도 상향, 부위 crop이 left/right 정확도에 미치는 효과를 직접 비교한 ablation은 찾지 못했습니다(HandVQA는 가설만 제시).
- Winoground, VSR 원문은 열지 못했습니다.
- MirrorCLIP·Visual Chirality의 정확한 수치는 PDF 추출 실패로 확인하지 못했습니다.
- arXiv 2611.14060은 abstract만 확인했고 Qwen3-VL-8B는 실험 대상에 없습니다.

---

## 3. 캐릭터 자신의 left/right(body-centric frame)는 문서화된 실패 유형인가, pose estimator가 더 믿을 만한가

### Takeaway
"이미지 속 다른 주체의 시점에서 left/right"는 2025~2026년 여러 benchmark가 독립적으로 보고한 실패 유형이며, 주요 VLM이 chance 근처이거나 그 아래입니다. 가장 큰 개선은 end-to-end VLM이 아니라 "vision foundation model로 방향을 먼저 추정한 뒤 VLM에 넘기는" pipeline(+30%p)과 대상 과제 fine-tuning(+42%p)에서 나왔고, illustration용 keypoint estimator는 left/right가 붙은 COCO 17 keypoint를 OKS@50 약 0.90으로 냅니다.

### Cited Findings
- **ViewSpatial-Bench (2025, arXiv 2505.21500; 5,712 QA·1,338 scene) (열람)**: camera 시점 vs 이미지 속 사람 시점의 relative direction. Person-perspective Relative Direction 정확도 — Qwen2.5-VL-7B 35.04%, Qwen2.5-VL-3B 28.62%, InternVL3-14B 37.05%, GPT-4o 40.86%, Gemini 2.0 Flash 32.78%; random baseline 31.12%. 같은 모델의 camera-perspective: Qwen2.5-VL-7B 46.64%, InternVL3-14B 54.65% (random 25.16%). 전이: 직접적. "사람 기준 좌우"는 Qwen 계열에서 zero-shot으로 chance 수준. — [ViewSpatial-Bench](https://arxiv.org/html/2505.21500v2)
- **ViewSpatial-Bench fine-tuning (열람)**: Qwen2.5-VL-3B를 해당 과제 데이터로 fine-tune한 Multi-View Spatial Model은 Person Relative Direction 28.62→71.14% (+42.52%p), Camera Relative Direction 43.43→83.59%, 전체 35.85→82.09%. 전이: 중상. 과제 특화 fine-tuning이 통한다는 근거이나 학습 데이터 규모가 큼(열람 범위에서 규모 미확인). — [ViewSpatial-Bench](https://arxiv.org/html/2505.21500v2)
- **Perspective-Aware Reasoning via Mental Imagery Simulation / APC (Lee et al., 2025, arXiv 2504.17207) (열람)**: "당신이 저 대상이라면 X는 왼쪽인가 오른쪽인가" 형식의 left/right (chance 50%). COMFORT++ / 3DSRBench 정확도 — Qwen2.5-VL 43.33 / 34.96, LLaVA-OneVision 55.33 / 32.09, GPT-4o 41.00 / 2.01, Cambrian-1 52.00 / 40.97. 제안 방법 APC(object detection·segmentation·orientation estimation으로 scene abstraction을 만든 뒤 시점 변환)는 88.67~89.67 / 71.92~72.78. 전이: 높음. "방향(orientation)을 별도 모델로 먼저 뽑아 주면" 같은 Qwen2.5-VL backbone으로 chance 이하 → 약 89%. — [APC](https://arxiv.org/html/2504.17207)
- **APC 각도 분석 (열람)**: baseline VLM은 기준 시점이 camera와 같을 때(θ≈0°) 거의 완벽하고 시점이 벌어질수록 떨어짐. 전이: 직접적. 캐릭터가 camera를 등지고 있으면 body left = image left라 쉽고, 정면을 볼수록(θ≈180°) 틀린다는 예측이 가능. — [APC](https://arxiv.org/html/2504.17207)
- **FlipSet (2026, arXiv 2602.15892) (검색 요약, unverified)**: Level-2 visual perspective taking(다른 agent 시점에서 180° 회전) 과제에서 모델의 91.3%가 chance(25%) 미만, 오류의 75.88%가 egocentric(자기 시점 답을 그대로 냄). — [FlipSet](https://www.arxiv.org/pdf/2602.15892)
- **SPHERE (2024, arXiv 2412.12693) (검색 요약, unverified)**: SOTA 모델이 egocentric·allocentric 시점 이해 모두에서 큰 결함을 보인다고 보고. — [SPHERE](https://arxiv.org/html/2412.12693v4)
- **Transfer Learning for Pose Estimation of Illustrated Characters (Chen & Zwicker, 2021 arXiv 2108.01819, WACV 2022) (열람)**: anime/manga illustration 전용 pose estimator. 17 COCO keypoint(left/right 구분 포함) + 보조 8개. 4,000장(3,200 train). OKS@50 0.8982, OKS@75 0.7930, PDJ@20 0.8403. baseline: task-pretrained Mask R-CNN 0.7584, OpenPose 0.4922. 가장 약한 keypoint는 wrist 0.7341, elbow 0.8655 (OKS@50). 한 이미지에 한 인물을 가정. left-right confusion과 occlusion 분석은 없음. 전이: 높음(바로 쓸 수 있는 공개 모델). 단 팔·손목이 가장 약한 부위라는 점이 이 프로젝트의 관심 부위와 겹침. — [arXiv 2108.01819](https://ar5iv.labs.arxiv.org/html/2108.01819); 코드: [bizarre-pose-estimator](https://github.com/ShuhongChen/bizarre-pose-estimator) (repo는 열람하지 않음, unverified)
- **Human-Art (CVPR 2023, arXiv 2303.02760) (검색 요약, unverified; AP 수치 미확인)**: cartoon 등 20개 scenario 5만 장. MSCOCO로만 학습한 HRNet·ViTPose 등이 이 데이터에서 성능이 낮다고 보고. — [Human-Art](https://arxiv.org/abs/2303.02760)

### Inferences
- (추론) 가장 싼 변경은 **출력 표현을 body frame에서 image frame + facing으로 분해**하는 것입니다. 예: panel마다 (a) 캐릭터가 정면/후면/좌측면/우측면 중 어디를 보는가, (b) 해당 표식이 이미지에서 왼쪽·오른쪽 어느 쪽 팔에 있는가를 먼저 쓰게 하고, 그 다음 body side를 결정하게 하는 순서입니다. APC가 orientation을 명시적으로 넣어 +30%p 이상을 얻은 것과 같은 구조이고, 2611.14060이 보여 준 "Qwen은 image-frame 좌우는 읽는다"와도 맞습니다. 단 이 분해를 VLM 혼자 text로 수행했을 때의 효과는 직접 근거가 없습니다(확인 필요).
- (추론) 더 확실한 경로는 illustration pose estimator로 left/right wrist·elbow·shoulder keypoint를 뽑아 (i) prompt에 text로 넣거나 (ii) 이미지에 "L"/"R" 표시를 그려 넣는 것입니다. pose estimator는 한 인물 crop을 가정하므로 panel에서 캐릭터 crop을 먼저 해야 하고, 뒷모습·심한 foreshortening·SD 체형에서의 좌우 신뢰도는 보고된 바 없어 자체 표본 검증이 필요합니다.
- (추론) 실패는 정면 구도(body left ≠ image left)에 몰릴 가능성이 높습니다. 현재 6건의 left-right 오류를 facing 조합별로 나눠 보면 원인 확인이 됩니다(표본이 작아 경향 확인 수준).

### Gaps
- "사람의 왼팔/오른팔 중 어디에 물건·표식이 있는가"를 직접 묻는 VLM benchmark는 찾지 못했습니다. 위 근거는 모두 인접 과제(다른 주체 시점의 object 방향, 손 관절 좌우)입니다.
- illustration pose estimator의 left/right swap 오류율은 어떤 문헌에서도 확인하지 못했습니다.
- text만으로 "facing을 먼저 서술하게 하는" chain-of-thought의 효과를 측정한 연구는 찾지 못했습니다.
- DWPose 등 범용 pose model의 anime 성능은 확인하지 못했습니다.

---

## 4. 그려진 매체(comic·manga·webtoon·animation·film)의 continuity/consistency 오류 검출

### Takeaway
사람이 그린 webtoon·manga의 작화 continuity 오류(좌우 뒤바뀜, 소품 출현/소실)를 검출하는 공개 논문·dataset·상용 도구는 이번 조사에서 찾지 못했습니다. 인접 연구는 (a) manga 캐릭터 re-identification, (b) manga 서사 이해 benchmark, (c) AI 생성 이미지·영상의 identity/consistency 평가, (d) 영화 continuity 오류의 고전적 shot 비교 연구뿐입니다.

### Cited Findings
- **Re:Verse (2025, arXiv 2508.08508) (검색 요약, unverified)**: Re:Zero 11개 chapter·308 panel로 VLM의 manga 서사 이해 평가. VLM이 긴 sequence에서의 character consistency, 비선형 서사, 인과 추론에 약하다고 보고. 작화 오류 검출 과제는 아님. — [Re:Verse](https://arxiv.org/abs/2508.08508v2)
- **Comic 해석에서의 VLM hallucination 연구 (2026, arXiv 2603.01950) (검색 요약, unverified)**: comic·manga에서의 hallucination을 object·relation·attribute로 분류. 단순 semantic similarity metric이 comic 평가에 부적합하다고 지적. — [arXiv 2603.01950](https://arxiv.org/pdf/2603.01950v1)
- **The Manga Whisperer / Magi (Sachdeva & Zisserman, CVPR 2024, arXiv 2401.10224) (검색 요약, unverified)**: panel·text·character 검출과 character identity clustering을 한 모델로 수행. character clustering AMI 약 0.65, MAP@R 약 0.84. character crop만 쓰는 것보다 page 전체 context를 쓰는 편이 clustering이 좋았다고 보고. 전이: 중간. "same person?" 판정의 선행 연구이며, 같은 인물 판정도 manga에서 완전히 풀린 문제가 아님을 보여 줌. — [Magi](https://arxiv.org/html/2401.10224v3); 수치 출처: [VizWiz workshop abstract](https://vizwiz.cs.colorado.edu/VizWiz_workshop/abstracts/Sachdeva_2024_vizwiz_CVPR.pdf)
- **Magiv2 (2024, arXiv 2408.00298) (검색 요약, unverified)**: comics 분야 과제 목록 — panel detection, text/speech balloon detection, depth estimation, character detection, character re-identification, speaker identification, captioning, transcript generation. continuity/작화 오류 검출은 목록에 없음. — [Magiv2](https://arxiv.org/html/2408.00298v1)
- **SPOTLIGHT (2025, arXiv 2511.18102) (검색 요약, unverified)**: AI 생성 영상의 오류를 VLM으로 localize하는 benchmark. 600 영상·1,604 error instance·6 category. 사람이 모든 모델보다 약 2배 좋음. — [SPOTLIGHT](https://arxiv.org/html/2511.18102v1)
- **영화 continuity 오류 (2009) (검색 요약, unverified)**: "Automatic retrieval of visual continuity errors in movies" — VLM 이전의 shot pair 비교 방식. 영화 continuity 오류 전용 VLM benchmark는 검색되지 않음. — [typeset.io PDF](https://typeset.io/pdf/automatic-retrieval-of-visual-continuity-errors-in-movies-2vlrclzvqy.pdf)
- **Animation 제작 현장 (검색 요약, unverified, 2차 보도)**: OLM Digital이 AI 채색 도구를 사용 중이며(일부 사례에서 작업 시간 약 30% 감소), rough 캐릭터 그림을 설정 자료의 표정·design에 가깝게 하고 수정할 부분을 제안하는 도구를 "검토 중"이라고 보도됨. 배포된 QC 도구는 아님. — [Anime Corner](https://animecorner.me/olm-digital-anime-studio-ai-artificial-intelligence/)
- **한국 webtoon 업계 (검색 요약, unverified, 언론 보도)**: Naver Webtoon의 공개된 AI 도구는 자동 채색(AI Painter), 캐릭터 추출 editor, 불법 복제 감시(Toon Radar) 등이며, Kakao Entertainment는 AI brand Helix를 운영. 작화 검수·오류 검출 기능은 검색 결과에서 확인되지 않음. — [Byline Network 2025-01](https://byline.network/2025/01/14-422)
- **Vendor 주장 (검증 불가, product page)**: Jenova.ai가 webtoon용 "continuity check"를 광고하나 성능 수치·방법 공개 없음. — [Jenova.ai](https://www.jenova.ai/en/resources/character-consistency-checker-ai)

### Inferences
- (추론) 사람이 그린 webtoon의 panel 간 작화 continuity 오류 검출은 공개 선행 연구가 사실상 없는 과제로 보입니다. 보고서에서는 "선행 dataset·baseline 부재"를 과제의 어려움과 기여 근거로 쓸 수 있습니다. 단 "없다"가 아니라 "이번 검색 범위(영어·한국어, 약 40회 조회)에서 찾지 못했다"로 써야 합니다.
- (추론) Magi가 page context로 identity clustering이 나아졌다고 보고한 점은, "same person?" 판정에 crop만이 아니라 주변 panel 정보가 도움이 될 수 있음을 시사합니다.

### Gaps
- 일본어 자료(作画ミス 検出, 動画チェック 自動 등)는 검색하지 못했습니다. animation in-between 검사·sakuga 오류 자동 검출 연구가 일본어권에 있을 수 있습니다.
- Manga109 기반 attribute consistency 연구, comics understanding survey(2024~2025) 원문은 확인하지 못했습니다.
- Naver Webtoon·Kakao의 사내 검수 도구는 공개 자료로 확인되지 않았습니다(존재 여부 자체가 확인 필요).

---

## 5. Character reference sheet / reference-conditioned verification

### Takeaway
reference 이미지를 주고 VLM에 일치 여부를 묻는 경우, "전체가 같은가"를 한 번에 묻는 것보다 attribute·feature 단위로 쪼개 하나씩 비교하게 하는 방식이 사람 판단과의 상관이 높았습니다(cartoon 인물에서 0.503 vs CLIP 0.200, DINOv2 0.340). 다만 reference sheet를 추가했을 때 pairwise 오류 검출이 좋아지는지를 직접 측정한 연구는 찾지 못했습니다.

### Cited Findings
- **CHARIS — Beyond the Pixels: VLM-based Evaluation of Identity Preservation in Reference-Guided Synthesis (Adobe, 2025-11, arXiv 2511.08087) (열람)**: reference(I₁)와 생성 이미지(I₂)의 identity 보존을 VLM prompt chain으로 평가. 단계: (1) subject type·style 분류 → (2) type·style별 attribute 목록을 external knowledge base에서 가져옴 → (3) 보이는 feature 추출 → (4) reference의 각 feature가 target과 같아지려면 어떤 transformation이 필요한지 서술 → (5) domain rule로 가중(얼굴 feature > 옷)해 exact / near-exact / partial / mismatch로 분류. — [CHARIS](https://arxiv.org/html/2511.08087v1)
- **CHARIS 결과 (열람)**: 사람 평가와의 Pearson 상관 — 생성 model별 0.381~0.484 (사람 간 일치 0.602~0.820). 예: UNO에서 CHARIS 0.419 vs CLIP 0.189, DINOv2 0.246. **human cartoon subject**: CHARIS 0.503 vs CLIP 0.200, DINOv2 0.340 (사람 간 0.829). vector style animated object에서는 DINOv2가 −0.071, CHARIS 0.372. embedding metric은 stylized content에서 흔한 proportion 변화·design 재해석을 놓친다고 지적. 전이: 중상. cartoon 인물에서 feature 단위 분해가 embedding 유사도보다 낫다는 근거. 단 사람 수준과는 차이가 큼. — [CHARIS](https://arxiv.org/html/2511.08087v1)
- **CHARIS 한계 (열람)**: holistic VLM scoring(DreamBench++)과의 비교는 정성적(figure)일 뿐 정량 비교 없음. 두 이미지를 VLM에 어떻게 넣는지(분리/concat)는 본문 text에 서술 없음. — [CHARIS](https://arxiv.org/html/2511.08087v1)
- **MuirBench (열람)**: multi-image 입력으로 학습된 모델이 이미지를 이어붙여 넣은 single-image 모델보다 전반적으로 높음. Attribute Similarity에서 Mantis-8B-Idefics2 48.47% vs LLaVA-v1.5-7B(concat) 22.96%. 전이: 중간. reference sheet를 panel과 한 장으로 이어붙이기보다 별도 이미지로 넣는 편을 지지하는 간접 근거(동일 모델 직접 비교는 아님). — [MuirBench](https://arxiv.org/html/2406.09411v2)

### Inferences
- (추론) reference sheet를 쓴다면 "sheet에서 좌우가 정해진 고정 attribute 목록"(예: 흉터=왼팔, 팔찌=오른손목)을 text로 뽑아 prompt에 함께 넣고, 각 panel을 그 목록과 항목별로 대조하게 하는 형식이 CHARIS 구조와 가장 가깝습니다. 이렇게 하면 left-right 판정이 "두 panel 비교"가 아니라 "panel 하나 vs 알려진 정답"이 되어 한 번만 body side를 맞히면 됩니다.
- (추론) 이미지를 3장(reference + panel 2장) 넣으면 Qwen3-VL의 이미지당 visual token 예산이 줄어 세부 해상도가 떨어질 수 있습니다. sheet 전체 대신 해당 부위 crop을 넣는 편이 안전합니다(직접 근거 없음, 확인 필요).

### Gaps
- reference 이미지 추가 유무에 따른 pairwise inconsistency 검출 정확도 변화를 측정한 연구는 찾지 못했습니다.
- reference를 이미지로 줄 때와 text attribute 목록으로 줄 때의 비교 연구도 찾지 못했습니다.
- visual prompting(Set-of-Mark, 이미지 위 box·label 표시)이 좌우·차이 판정에 주는 효과는 이번 조사에서 다루지 못했습니다.
