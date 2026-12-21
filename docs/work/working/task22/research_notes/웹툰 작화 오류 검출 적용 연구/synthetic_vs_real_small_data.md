# Small-data VLM LoRA fine-tuning: synthetic vs real data, false-positive control

조사일 2026-11-30. 검증 수준 표기:
- **[본문 확인]** 논문 본문(PDF/HTML)을 열어 수치를 직접 확인함
- **[초록 확인]** arXiv 초록 페이지만 확인함
- **[검색 요약, unverified]** 검색 결과 요약에서만 본 내용. 원문 표·수치는 열어 보지 못함. 보고서에 수치를 인용하기 전에 원문 확인 필요

프로젝트 수치(422쌍 = real error 약 56 + real no-error 약 30 + synthetic 352, FP 7/39 등)는 의뢰문에 적힌 값을 그대로 썼고, 레포에서 다시 확인하지 않았습니다.

## 1. Synthetic-to-real gap for fine-grained visual tasks: when does synthetic data help or fail, and why?

### Takeaway
Synthetic data는 real data가 거의 없을 때 가장 크게 돕고, real 샘플이 늘수록 효과가 줄어든다는 것이 반복해서 보고됩니다. 실패 원인으로는 (1) 스타일·질감의 domain gap, (2) 편집 흔적처럼 "synthetic임을 알려 주는" 단서로의 과적합 두 가지가 지목됩니다.

### Cited Findings
- **[본문 확인] He et al., "Is synthetic data from generative models ready for image recognition?" (ICLR 2023).** CLIP 기반 few-shot classification(8개 dataset)에서 GLIDE로 만든 synthetic image를 추가. 저자 결론: synthetic data는 few-shot 성능을 올리지만 "real shot 수가 늘수록 효과가 점차 줄어든다". 이유로 "real data는 domain gap이 없어 샘플 하나의 효율이 높고, synthetic data는 domain gap 때문에 효율이 낮으며, 두 데이터의 효과가 겹친다"를 듭니다. EuroSAT 16-shot Table 6: frozen BN 조건에서 Real만 85.63, Syn만 55.37 (BN 미동결 시 75.31 / 44.73). 즉 synthetic 단독은 16-shot real보다 30%p 낮습니다. — [arXiv 2210.07574](https://arxiv.org/pdf/2210.07574)
  - 전이성: 높음. "real 70쌍 → synthetic 352쌍 추가해도 16건 중 1건만 변화"라는 프로젝트 관찰과 같은 방향입니다. 단 task가 classification이고 모델이 CLIP입니다.
- **[본문 확인] Cascante-Bonilla et al., "Going Beyond Nouns With Vision & Language Models Using Synthetic Data" (SyViC, ICCV 2023).** 3D 렌더링 synthetic image-text 약 100만 쌍으로 CLIP을 fine-tune. LoRA rank 16을 image/text encoder 양쪽에 적용, lr 5e-7, 6 epochs, A100 1대. 결과(Table 1): ARO 57.17 → 67.09 (+9.9), VL-Checklist 평균 65.54 → 69.88 (+4.34), 21-task zero-shot 56.07 → 55.27 (-0.8). Ablation(Table 7): vanilla fine-tuning은 ARO 62.83 / zero-shot 53.84, LoRA 추가 시 ARO 64.34, 여기에 AdaIN stylization(실사 이미지 통계에 맞춤, α=0.5) 추가 시 ARO 67.09 / zero-shot 55.27. image encoder를 freeze하면 ARO 60.29로 하락. 저자는 gap의 원인을 "textures, visual styles, colors" 차이로 설명합니다. — [ar5iv 2303.17590](https://ar5iv.labs.arxiv.org/html/2303.17590)
  - 전이성: 중간. synthetic이 "돕는" 사례지만 규모가 100만 쌍이고 real 학습 데이터와 비교한 것이 아닙니다. 쓸 만한 부분은 (a) style 정합이 ARO +2.8을 준다는 것, (b) image encoder를 얼리면 성능이 떨어진다는 것입니다.
- **[검색 요약, unverified] Li et al., "CutPaste" (CVPR 2021).** 저자 스스로 CutPaste 샘플이 "real defect와 쉽게 구분되어 조악한 근사일 수 있다"고 인정하고, shortcut을 막기 위해 patch의 color·scale을 무작위화합니다. — [ar5iv 2104.04015](https://ar5iv.labs.arxiv.org/html/2104.04015)
- **[검색 요약, unverified] Schlüter et al., "Natural Synthetic Anomalies (NSA)" (2021/ECCV 2022).** "CutPaste anomaly는 명백한 discontinuity가 있어 모델이 synthetic manipulation에 과적합할 우려가 있다"고 비판하고 Poisson blending으로 경계를 매끄럽게 만듭니다. DRAEM에서 reconstructive sub-network를 뺀 변형은 93.9 AUROC로 NSA보다 낮았다고 보고합니다. DRAEM 저자는 반대로 "synthetic anomaly의 realism은 중요하지 않다"고 주장했다고 NSA 논문이 전합니다. — [arXiv 2109.15222](https://arxiv.org/pdf/2109.15222)
  - 전이성: 중간. realism이 중요한지에 대해 문헌이 갈립니다(DRAEM vs NSA). 다만 anomaly detection은 "정상만으로 학습"하는 설정이라 real error가 일부 있는 이 프로젝트와 구조가 다릅니다.
- **[검색 요약, unverified]** 2025년 anomaly synthesis 논문들은 DRAEM이 "illumination mismatch와 눈에 보이는 boundary seam"을, CutPaste가 "blending 없는 부자연스러운 경계"를 남긴다고 기술합니다. — [arXiv 2511.16920](https://arxiv.org/pdf/2511.16920), [arXiv 2512.23227](https://arxiv.org/pdf/2512.23227)
- **[초록 확인] "Hallucination at a Glance: Controlled Visual Edits and Fine-Grained Multimodal Learning" (2025).** 최소 편집 이미지 쌍 5만여 개(Micro Edit Dataset, 11개 편집 범주: attribute, count, position, object presence 등)로 MLLM을 SFT + feature-level consistency loss로 학습. 초록은 difference detection 정확도가 GPT-4o 등 baseline보다 올랐고 hallucination이 줄었다고 주장합니다(초록에 수치 없음). — [arXiv 2506.07227](https://arxiv.org/abs/2506.07227)
  - 전이성: task 구조는 이 프로젝트와 가장 가깝습니다(두 이미지의 미세 차이 검출). 다만 규모가 5만 쌍이고 수치를 확인하지 못했습니다.

### Inferences
- (추론) 프로젝트에서 synthetic 352쌍이 거의 효과가 없었던 것은 문헌과 모순되지 않습니다. real 70쌍이 이미 있는 상태에서는 synthetic의 한계 효용이 작고, 편집·flip으로 만든 오류가 실제 작가의 오류와 다른 분포일 가능성이 큽니다.
- (추론) real left-right 쌍 29개 중 14개를 빼자 hit이 9 → 5로 떨어진 것은 He et al.의 "real 샘플 하나의 효율이 높다"는 설명과 일치합니다. 다만 프로젝트 validation이 16건이라 4건 차이는 통계적으로 약합니다.

### Gaps
- 웹툰·만화·일러스트 domain에서 synthetic 편집 오류로 VLM을 fine-tune한 연구는 찾지 못했습니다.
- "수백 쌍 규모"에서 synthetic 대 real을 직접 비교한 VLM(생성형, LoRA) 연구는 찾지 못했습니다. 위 근거는 모두 CLIP classification, anomaly detection, 대규모 synthetic에서 온 것입니다.
- Micro Edit Dataset 논문의 정량 결과는 본문을 열지 못해 확인하지 못했습니다.

## 2. Do a few real examples outweigh many synthetic ones? Recommended mixing strategies

### Takeaway
소수의 real이 다수의 synthetic보다 샘플당 효율이 높다는 근거는 있습니다. 섞는 방법은 문헌이 갈립니다. few-shot에서는 한 batch에 섞는 mix training이 2단계보다 약간 좋았고(He et al.), bias 문제에서는 2단계(synthetic 선학습 → real fine-tune)가 권장됩니다(FFR).

### Cited Findings
- **[본문 확인] He et al. (ICLR 2023), Table 7, EuroSAT.** phase-wise(syn→real) / phase-wise(real→syn) / mix training 정확도: 1-shot 63.01 / 63.32 / 64.36, 4-shot 78.88 / 79.21 / 79.88, 16-shot 87.10 / 87.44 / 88.47. 모든 shot에서 mix가 가장 높지만 차이는 약 1%p입니다. 저자 설명: "synthetic은 적은 real에서 오는 불안정을 줄이고, real은 synthetic의 noise와 domain gap을 잡아 준다". — [arXiv 2210.07574](https://arxiv.org/pdf/2210.07574)
- **[본문 확인] 같은 논문, Table 5 (EuroSAT 16-shot).** synthetic 생성 방식 비교: 기본(B) 87.1, real feature로 synthetic을 걸러 내는 Real Filtering 87.33, real image를 생성의 시작점으로 쓰는 Real Guidance 88.47. real을 길잡이로 써서 synthetic을 만들면 domain gap이 줄어든다는 결론입니다. — [arXiv 2210.07574](https://arxiv.org/pdf/2210.07574)
  - 전이성: 높음. "real no-error 쌍을 원본으로 삼아 편집해 synthetic error를 만드는" 방식이 Real Guidance에 해당합니다. real feature와 멀리 떨어진 synthetic을 버리는 Real Filtering도 비용이 낮습니다.
- **[검색 요약, unverified] Qraitem et al., "From Fake to Real (FFR)" (ECCV 2024).** balanced synthetic으로 pretrain한 뒤 real로 fine-tune하는 2단계를 제안. 근거: real과 synthetic을 동시에 학습하면 모델이 "real vs synthetic의 차이" 자체를 배워 버린다는 것입니다. worst-group accuracy가 기존 방법보다 최대 20% 올랐다고 보고합니다(비교 대상은 기존 bias 완화 방법이며 mix baseline과의 직접 비교 수치는 확인하지 못함). — [arXiv 2308.04553](https://arxiv.org/pdf/2308.04553)
  - 전이성: 높음. 프로젝트 데이터는 "synthetic = 전부 error, real no-error = 전부 real"에 가깝게 source와 label이 얽혀 있어, FFR이 경고한 조건과 같습니다. He et al.과 결론이 다르므로 둘 다 싸게 시험해 볼 가치가 있습니다.
- **[검색 요약, unverified]** object detection 연구에서 synthetic 위에 소량의 real만 더해도 성능이 뚜렷이 오르고, real로 fine-tune하는 방식이 가장 좋았다고 보고합니다. — [arXiv 1907.07061](https://arxiv.org/pdf/1907.07061)
- **[검색 요약, unverified]** 2025 benchmark: fine-tuning 전략(synthetic → real)이 단순 mix보다 "대체로, 그러나 항상은 아니게" 좋았다고 보고합니다. — [arXiv 2506.24093](https://arxiv.org/pdf/2506.24093)
- **[검색 요약, unverified]** StableDiffusion synthetic 선학습 연구: real의 1/8만 써도 synthetic pretrain이 있으면 성능 하락이 7%p, 없으면 20%p라고 보고합니다. — [arXiv 2405.03243](https://www.arxiv.org/pdf/2405.03243)

### Inferences
- (추론) 마감이 며칠 남은 상황에서 가장 싼 선택지 순서: (1) real 쌍 oversampling 또는 synthetic downsampling으로 batch 내 real 비중을 높인 mix, (2) 현재 adapter에서 real만으로 몇 epoch 추가 fine-tune하는 2단계. 두 방식 모두 새 데이터 없이 학습 한 번으로 시험할 수 있습니다.
- (추론) per-source loss weight는 He et al. 부록에 1:1 weighting 언급이 있다는 검색 요약만 있고 최적 비율 근거는 없으므로, oversampling으로 대체하는 편이 구현이 단순합니다.

### Gaps
- real oversampling 비율이나 per-source loss weight의 최적값을 보고한 VLM 연구는 찾지 못했습니다.
- curriculum(쉬운 synthetic → 어려운 real)을 이 규모에서 검증한 연구는 찾지 못했습니다.
- FFR의 mix 대비 직접 비교 표는 열어 보지 못했습니다.

## 3. Do models learn editing artifacts instead of the semantic difference? Detection and prevention

### Takeaway
그렇다는 근거가 여러 분야에 있습니다. hard negative로 fine-tune한 모델이 negative 생성 규칙의 흔적을 배워 benchmark 점수만 오른 사례(NegCLIP → SugarCrepe)가 가장 잘 문서화돼 있습니다. 진단은 "한쪽 입력만 주는 blind model"과 "흔적을 제거한 평가셋에서의 재측정"으로 합니다.

### Cited Findings
- **[검색 요약, unverified] Hsieh et al., "SugarCrepe: Fixing Hackable Benchmarks for Vision-Language Compositionality" (NeurIPS 2023 D&B).** 이미지를 보지 않는 blind model이 ARO/CREPE에서 최신 VLM보다 높은 점수를 받음. 원인은 규칙 기반 hard negative가 비문·비상식 문장이라 텍스트만으로 구분된다는 것. NegCLIP은 ARO+CREPE의 REPLACE에서 94%(사람 95%)에 도달하지만, 흔적을 제거한 SugarCrepe에서는 어떤 개선도 10%를 넘지 않음. 저자 해석: NegCLIP은 compositionality가 아니라 "hard negative를 쉽게 구분하게 해 주는 artifact"를 배웠다. — [arXiv 2306.14610](https://arxiv.org/pdf/2306.14610)
  - 전이성: 높음(방법론). 프로젝트의 대응 진단: (a) 두 번째 패널 한 장만 넣었을 때도 "error present"를 맞히는지, (b) synthetic으로 학습한 모델이 synthetic validation에서만 높고 real validation에서 낮은지.
- **[검색 요약, unverified] "A Good CREPE needs more than just Sugar" (2025).** text-only LLM이 여러 benchmark에서 CLIP과 같은 성능을 내며, hard negative가 token 길이나 caption likelihood의 체계적 차이로 구분된다고 보고합니다. — [arXiv 2506.08227](https://arxiv.org/html/2506.08227v1)
- **[검색 요약, unverified] Shiohara & Yamasaki, "Detecting Deepfakes with Self-Blended Images" (CVPR 2022).** 특정 조작 방법의 artifact에 과적합하지 않도록 "구분하기 어려운" synthetic fake를 만들어 학습. cross-dataset AUC가 baseline 대비 DFDC +4.90, DFDCP +11.78%p. — [arXiv 2204.08376](https://arxiv.org/pdf/2204.08376)
  - 전이성: 중간. 원리는 "synthetic positive를 더 미묘하고 다양하게 만들수록 일반화된다"입니다.
- **[초록 확인] Yermakov et al., "The Alpha Blending Hypothesis: Compositing Shortcut in Deepfake Detection" (arXiv 2026, 철회됨).** 최신 deepfake detector가 실제로는 "alpha blending 흔적 탐지기"로 동작한다는 가설. v2에서 저자가 철회(학습 real image가 test set과 겹침). 근거로 쓰지 말고 가설 수준으로만 참고해야 합니다. — [arXiv 2605.10334](https://arxiv.org/abs/2605.10334)
- **[검색 요약, unverified] MirrorCLIP (NeurIPS 2024).** CLIP image feature는 horizontal flip에 대체로 불변이지만, 이미지에 글자가 있으면 flip 시 feature가 눈에 띄게 변합니다. — [NeurIPS 2024 paper](https://papers.neurips.cc/paper_files/paper/2024/file/2bda52aca6d214904eceffbce50f2e8c-Paper-Conference.pdf)
  - 전이성: 높음. 패널 전체를 flip해 만든 synthetic left-right 오류는 말풍선·효과음 글자가 뒤집히므로, 모델이 "뒤집힌 글자"를 단서로 삼을 수 있습니다.
- **[검색 요약, unverified] "Where Do Vision-Language Models Get Left and Right? Position-Code Counterfactuals in Qwen2.5-VL, Qwen3-VL and InternVL3" (arXiv, 2025~2026).** 픽셀은 그대로 두고 ViT의 width position id만 mirror해도 대부분의 left-right 질문에서 실제 horizontal flip과 같은 답이 나옵니다. left-right 판단이 position code에 의존한다는 뜻입니다. — [arXiv 2611.14060](https://arxiv.org/pdf/2611.14060)
  - 전이성: 높음(같은 모델 계열). vision tower의 position 관련 부분을 건드리지 않는 LoRA 설정에서 left-right 구분 능력이 base 모델 수준에 묶일 수 있음을 시사합니다(추론).
- **[검색 요약, unverified] Kamath et al., "What's 'up' with vision-language models?" (2023).** CLIP, BLIP 등이 left/right 구분에서 거의 chance 수준이었다고 보고합니다. — [arXiv 2311.11477](https://arxiv.org/abs/2311.11477v1)

### Inferences
- (추론) 프로젝트용 저비용 shortcut 진단 세 가지: (1) blind test — 패널 한 장만 또는 같은 패널 두 장을 넣고 "error present" 비율 측정, (2) source 교차 평가 — synthetic-only 학습 모델을 real validation과 synthetic validation에서 각각 측정, (3) artifact-matched negative — no-error 쌍에도 같은 편집 pipeline(재압축, crop, resize, 의미 없는 부위의 편집)을 통과시켜 "편집 흔적 = error" 상관을 끊기.
- (추론) flip 기반 synthetic은 전체 패널 flip 대신 소품 영역만 옮기거나, flip 후 글자 영역을 원래대로 복원해야 mirrored text shortcut을 줄일 수 있습니다.
- (추론) CutPaste의 color·scale 무작위화, NSA의 seamless blending은 "흔적을 다양화하거나 없애는" 두 가지 방향이며, 둘 다 프로젝트 편집 pipeline에 적용할 수 있습니다.

### Gaps
- 생성형 VLM이 두 이미지 비교 task에서 JPEG seam이나 inpainting 흔적을 shortcut으로 쓴다는 것을 직접 보인 연구는 찾지 못했습니다. 위 근거는 CLIP compositionality와 deepfake detection에서의 유추입니다.
- 위 position-code 논문은 검색 요약만 봤고, 실험 조건과 수치는 확인하지 못했습니다.

## 4. LoRA best practices for ~100–500 multimodal examples

### Takeaway
수백 개 규모의 VLM LoRA를 체계적으로 sweep한 연구는 찾지 못했습니다. 개별 사례는 "낮은 rank(8~16), 1~3 epoch 또는 validation loss 기준 early stopping, lr 1e-4~2e-4 부근"으로 모이고, vision tower를 푸는지에 대해서는 결과가 갈립니다. 프로젝트의 20 epochs는 이 사례들보다 훨씬 깁니다.

### Cited Findings
- **[본문 확인] SyViC (ICCV 2023).** LoRA(rank 16)가 vanilla fine-tuning 대비 forgetting을 줄이고(zero-shot 하락 0.7% 수준으로 기술), image encoder를 freeze하면 ARO 67.09 → 60.29로 떨어집니다. 시각적 구분이 필요한 task에서는 vision 쪽 adapter가 기여한다는 근거입니다. — [ar5iv 2303.17590](https://ar5iv.labs.arxiv.org/html/2303.17590)
- **[검색 요약, unverified] TurtleAI (ACL Findings 2026), Qwen2-VL.** rank 64/128/256을 sweep해 128을 선택, vision tower unfreeze가 도움이 됐다고 함. Qwen2-VL-7B는 첫 epoch 이후 validation loss가 올라 1 epoch에서 멈췄고 72B는 2 epoch까지 개선. 초록에서 직접 확인한 것은 "synthetic data로 fine-tune해 real-world task에서 약 20% 개선"뿐입니다. — [arXiv 2606.03626](https://arxiv.org/abs/2606.03626)
- **[검색 요약, unverified] 실무자 글 (Lompo, 2025), Qwen2.5-VL-7B, 소규모 dataset.** vision tower는 대부분 freeze하고 마지막 4개 vision block의 attention projection만 학습합니다. TurtleAI의 "unfreeze가 낫다"와 상충합니다. — [aser97.github.io](https://aser97.github.io/Blog/vlm-custom)
- **[검색 요약, unverified] WADE (2026), Qwen3-VL.** rank 16 수준, 3 epochs, validation loss가 가장 낮은 checkpoint 선택. — [arXiv 2608.22950](https://arxiv.org/pdf/2608.22950)
- **[검색 요약, unverified] few-shot industrial vision (2026), Qwen2.5-VL-3B.** lr 2e-5 사용. — [arXiv 2607.10666](https://arxiv.org/pdf/2607.10666)
- **[검색 요약, unverified] "LoRA Dropout as a Sparsity Regularizer for Overfitting Control" (2024).** rank가 높을수록 자유도가 늘어 downstream 과적합 위험이 커진다고 주장합니다. — [arXiv 2404.09610](https://arxiv.org/pdf/2404.09610)
- **[검색 요약, unverified] ALLoRA (2024).** Qwen2-0.5B 실험에서 dropout이 크면 과적합은 막지만 짧은 학습에서는 정확도를 깎고, dropout이 없으면 초기 정확도는 높으나 후반 epoch에 과적합합니다. — [arXiv 2410.09692](https://arxiv.org/pdf/2410.09692)
- **[검색 요약, unverified] Aplaud (2026), 소규모 개인화 LLM.** 제한된 데이터에서 약 5 epoch을 넘기면 정확도가 떨어져 early stopping을 권장합니다. — [arXiv 2609.04738](https://arxiv.org/pdf/2609.04738)
- **[본문 확인] He et al. (ICLR 2023).** few-shot + synthetic 설정에서 normalization 통계를 얼리는 것이 훨씬 낫습니다(EuroSAT 16-shot real: 75.31 → 85.63). LoRA에는 BN이 없으므로 직접 적용되지는 않습니다. — [arXiv 2210.07574](https://arxiv.org/pdf/2210.07574)

### Inferences
- (추론) r=8, alpha=16은 사례 범위 안입니다. 문헌과 가장 다른 것은 20 epochs입니다. 422쌍 × 20 epochs라면, epoch별 checkpoint를 저장해 real validation의 FP와 hit을 같이 보고 고르는 것이 추가 비용이 가장 적은 조치입니다. 다만 validation 16건으로 checkpoint를 고르면 그 자체가 과적합이므로, 고른 뒤 unseen-series test는 한 번만 봐야 합니다.
- (추론) vision tower에 LoRA를 거는 문제는 사례가 갈리므로(TurtleAI·SyViC는 도움, 실무자 글은 대부분 freeze), 시간 여유가 있을 때만 한 번 비교할 항목입니다. left-right가 position code에 의존한다는 3장의 근거는 vision 쪽을 푸는 실험의 동기가 됩니다.

### Gaps
- Qwen3-VL 공식 fine-tuning guide에서 소규모 데이터용 권장 hyperparameter를 찾지 못했습니다(확인 필요).
- 100~500개 multimodal 예제에서 rank·epoch·dropout·lr을 통제 비교한 연구는 찾지 못했습니다. 위 수치는 모두 각 논문의 단일 설정입니다.
- TurtleAI의 rank sweep·epoch·vision tower 내용은 검색 요약에서만 봤고 초록에는 없었습니다.

## 5. Methods to reduce false positives / yes-bias in fine-tuned VLM binary judgement

### Takeaway
가장 직접적이고 수치가 확인된 처방은 학습 데이터의 positive:negative 비율을 1:1에 가깝게 맞추는 것입니다. 학습 없이 할 수 있는 처방은 "error present" token의 확률을 읽어 threshold를 조정하는 post-hoc calibration입니다.

### Cited Findings
- **[본문 확인] Liu et al., "Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning" (LRV-Instruction, ICLR 2024).** "현재 LMM은 정답이 No여야 할 때도 Yes로 답하는 경향이 있고, 대부분 positive instruction만 있는 불균형 데이터로 fine-tune됐다"고 진단. Table 7(우)의 instruction tuning 구성비 ablation (Acc_pos / Acc_neg): All Pos 0.97 / 0.05, Pos:Neg=2:1 0.95 / 0.50, 1:1 0.92 / 0.85, 1:2 0.87 / 0.86, All Neg 0.10 / 0.98. 저자 결론: negative가 늘수록 Acc_neg가 오르고 1:1에서 양쪽이 가장 좋다. mPLUG-Owl은 LoRA, MiniGPT4는 linear projection만 학습. — [arXiv 2306.14565](https://www.arxiv.org/pdf/2306.14565)
  - 전이성: 매우 높음. 프로젝트 학습셋은 error 약 408쌍(real 56 + synthetic 352) 대 no-error 약 30쌍으로 약 13:1입니다(synthetic 352쌍이 모두 error 쌍이라고 가정, 확인 필요). 이 표에서 2:1만 돼도 Acc_neg가 0.50입니다. 1:1에서 1:2로 가면 Acc_pos가 0.92 → 0.87로 떨어지므로 negative를 과하게 넣으면 recall을 잃습니다.
- **[검색 요약, unverified] SugarCrepe / NegCLIP 사례.** hard negative는 "그럴듯해야" 효과가 있습니다. 쉬운 negative로는 shortcut만 배웁니다(3장 참고). — [arXiv 2306.14610](https://arxiv.org/pdf/2306.14610)
- **[초록 확인] Micro Edit Dataset (2025).** 최소 편집 쌍(counterfactual pair)과 균형 잡힌 평가셋으로 difference detection을 학습·평가하면 hallucination이 줄었다고 주장합니다(수치 미확인). — [arXiv 2506.07227](https://arxiv.org/abs/2506.07227)
- **[검색 요약, unverified] yes-ratio 연구.** VLM의 "Yes" 비율 불균형이 여러 dataset에서 관찰되며, 일부는 시각 입력 없이도 나타나는 language decoder의 prior에서 온다고 보고합니다. 이미지 없이 얻은 분포로 출력 확률을 보정하는 post-hoc debias가 classification에는 잘 맞는다고 기술합니다. — [arXiv 2403.05262](https://arxiv.org/pdf/2403.05262v2)
- **[검색 요약, unverified] medical VQA calibration 연구.** Platt scaling 같은 단순 post-hoc 방법이 prompt engineering보다 일관되게 calibration을 개선했다고 보고합니다. — [arXiv 2604.02543](https://arxiv.org/pdf/2604.02543)
- **[검색 요약, unverified] 소형 로컬 VLM preprint (2026).** 답 token logit에서 yes 확률을 읽고 용도별 threshold 이상일 때만 yes로 답하며, 선택지 순서를 바꿔 두 번 묻고 평균해 position bias를 상쇄합니다. peer review 전 단일 출처입니다. — [preprints.org 202610.0848](https://www.preprints.org/manuscript/202610.0848)
- **[검색 요약, unverified] "The Mirage of Performance Gains" (2025).** 답을 한쪽으로 미는 조작만으로 POPE 점수가 오를 수 있어, yes-bias 처방은 yes 비율과 양쪽 class 정확도를 같이 보고 평가해야 한다고 지적합니다. — [arXiv 2504.10020](https://arxiv.org/pdf/2504.10020)
- **[검색 요약, unverified] "Calibrated Large Language Models for Binary Question Answering" (2024).** yes/no token은 tokenizer에 따라 앞 공백 유무 등 변형이 있어, 실제로 모델이 내는 token 변형을 확인하고 확률을 합쳐야 합니다. — [arXiv 2407.01122](https://arxiv.org/pdf/2407.01122)

### Inferences
- (추론) 처방 우선순위(비용 낮은 순): (1) 학습 없이 — JSON의 error 여부 field가 생성되는 위치에서 true/false token 확률을 읽어 threshold를 올림. validation에서 threshold를 정하고 test는 한 번만 평가. (2) 재학습 1회 — synthetic error를 downsample하고 no-error 쌍을 늘려 1:1~2:1로 맞춤. no-error 쌍은 같은 캐릭터의 다른 컷 쌍에서 라벨 비용 없이 늘릴 수 있는지가 관건입니다(real no-error는 사람이 "오류 없음"을 확인해야 하므로 완전히 무료는 아님). (3) hard no-error — 포즈·각도·crop이 크게 달라 헷갈리지만 오류는 없는 쌍, 그리고 편집 pipeline을 통과했지만 의미 변화는 없는 쌍.
- (추론) auxiliary output field를 추가했을 때 FP가 늘었다는 프로젝트 관찰을 설명하는 문헌은 찾지 못했습니다. 한 가지 가능한 해석은 error 쌍에서만 채워지는 field가 늘수록 positive 쪽 supervision token이 더 많아져 불균형이 심해진다는 것인데, 근거 없는 가설입니다.
- (추론) test가 no-error 39쌍이므로 FP 7/39와 예컨대 4/39의 차이는 통계적으로 구분하기 어렵습니다. 처방 효과를 주장하려면 yes 비율, FP, hit을 함께 보고하고 seed를 바꿔 반복해야 합니다.

### Gaps
- LoRA로 fine-tune한 생성형 VLM의 constrained JSON 출력에서 threshold 조정이 FP를 얼마나 줄이는지 직접 시험한 연구는 찾지 못했습니다.
- LRV-Instruction의 POPE 전후 수치와 yes ratio는 표를 완전히 읽지 못해 적지 않았습니다.
- focal loss나 class-weighted loss를 생성형 VLM의 판단 token에 적용한 문서화된 사례는 찾지 못했습니다.
- hard negative mining을 수백 쌍 규모의 VLM fine-tuning에서 정량 평가한 연구는 찾지 못했습니다.
