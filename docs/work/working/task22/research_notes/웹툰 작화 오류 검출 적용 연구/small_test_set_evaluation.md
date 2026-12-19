# Small test set evaluation: fine-tuning variance와 작은 paired binary test set의 보고 방법

조사일 2026-11-30. 표기 규칙: 각 finding 끝의 링크가 출처입니다. "(직접 계산)"은 논문 수치가 아니라 이 프로젝트 숫자(n=13 error, n=39 no-error, n=16, n=48, n=52)로 scipy에서 직접 계산한 값입니다(Wilson/Clopper-Pearson/exact binomial/simulation). "unverified"는 연 페이지에서 확인하지 못한 내용입니다. 초록만 확인한 논문은 "(abstract만 확인)"으로 적었습니다.

## 1. Fine-tuning에서 seed / data-order / hardware nondeterminism variance는 얼마나 큰가

### Takeaway
작은 데이터로 pretrained model을 fine-tuning하면 seed만 바꿔도 dev 점수 std가 1~7pp(불안정한 설정에서는 그 이상)이고, seed 쌍 사이에 개별 예측이 5~30% 뒤바뀝니다. Tooling(GPU) noise만으로도 seed noise와 비슷한 크기의 예측 churn이 생기므로, 이 프로젝트에서 본 "GPU만 바꿔도 16개 중 1~2개 변화"는 문헌 범위 안이고, 1~5 case 차이는 단일 run으로는 구분할 수 없는 크기입니다.

### Cited Findings
- Dodge et al. (2020), "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping". BERT를 GLUE 4개 task에서 seed만 바꿔 총 2,100회 fine-tuning(MRPC/RTE/CoLA는 weight-init 25 × data-order 25 = 625회, SST는 15×15=225회). Train 크기 MRPC 3.7k, RTE 2.5k, CoLA 8.6k, SST 67k. — [arXiv:2002.06305](https://arxiv.org/abs/2002.06305), [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2002.06305)
- 같은 논문 Table 3의 expected standard deviation(total): MRPC 0.061, RTE 0.069, CoLA 0.101, SST 0.0028. Weight init과 data order의 기여는 비슷한 크기(예: RTE 0.066 vs 0.067). 작은 dataset일수록 variance가 크고, MRPC/RTE에서는 일부 run이 majority baseline 근처로 발산해 bimodal 분포가 됨. — [ar5iv 2002.06305](https://ar5iv.labs.arxiv.org/html/2002.06305)
- 같은 논문: seed만 바꿔 얻은 best run이 기존 보고치보다 RTE·CoLA에서 약 7%p 높았음(RTE 70.4 → 77.3). 즉 "best seed 보고"는 방법 개선과 구분되지 않음. Best/worst seed의 차이는 ANOVA로 4개 dataset 모두 p<0.05. — [ar5iv 2002.06305](https://ar5iv.labs.arxiv.org/html/2002.06305)
- Mosbach et al. (2020 arXiv, ICLR 2021), "On the Stability of Fine-tuning BERT". 25 seeds, dev set 기준 std/mean/max: 기본 설정(3 epochs)에서 RTE 4.5/50.9/67.5, MRPC 3.9/84.0/91.2, CoLA 25.6/45.6/64.6. 제안 baseline(Adam bias correction, lr 2e-5, **20 epochs**, 10% linear warmup)에서는 RTE 2.7/67.3/71.1, MRPC 0.8/90.3/91.7, CoLA 1.8/62.1/65.3. — [arXiv:2006.04884](https://arxiv.org/abs/2006.04884), [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2006.04884)
- 같은 논문: 불안정의 주원인은 optimization difficulty(vanishing gradients)이고, 안정화 뒤에 남는 variance는 generalization 차이 — training loss가 거의 같은 run들도 dev 성능이 눈에 띄게 다름. — [ar5iv 2006.04884](https://ar5iv.labs.arxiv.org/html/2006.04884)
- Zhang et al. (2020 arXiv; v3 2021), "Revisiting Few-sample BERT Fine-tuning" (abstract만 확인). few-sample 불안정의 요인 3가지: bias correction 없는 non-standard optimizer, downstream에 덜 유용한 network 일부, 미리 정한 적은 training iteration 수. 이를 고치면 당시 제안된 few-sample 안정화 기법들의 이득이 크게 줄어듦. — [arXiv:2006.05987](https://arxiv.org/abs/2006.05987)
- Bouthillier et al. (2021), "Accounting for Variance in Machine Learning Benchmarks". Variance source 중 data sampling(bootstrap)이 가장 큼. Weight init은 대체로 bootstrap variance의 50% 미만이고 SGD data order와 비슷한 수준. Hyperparameter optimization이 만드는 variance도 weight init만큼 큼. — [arXiv:2103.03098](https://arxiv.org/abs/2103.03098), [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2103.03098)
- 같은 논문: data sampling variance는 test set 크기에 대한 binomial 모델로 잘 설명됨("limited statistical power in the test set"). 이 variance는 발표되는 개별 개선폭과 같은 order of magnitude. — [ar5iv 2103.03098](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Picard (2021), "torch.manual_seed(3407) is all you need". CIFAR-10 ResNet9, 10,000 seeds: 90.02 ± 0.23%, min 89.01, max 90.83(약 1.8pp 차). 500 seeds 긴 학습: 90.70 ± 0.20, min 90.14, max 91.41. ImageNet pretrained model fine-tuning 50 seeds: std 0.08~0.11pp, min–max 폭 약 0.4~0.5pp. 결론: variance는 크지 않아도 평균보다 훨씬 좋거나 나쁜 outlier seed를 찾기 쉬움. 평균·std·min·max 보고를 권고. — [arXiv:2109.08203](https://arxiv.org/abs/2109.08203), [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2109.08203)
- Zhuang et al. (2021), "Randomness in Neural Network Training: Characterizing the Impact of Tooling". Top-1 accuracy std는 작음(최대 0.91%: small CNN/CIFAR-10, 최소 0.05%: ResNet-50/ImageNet). 그러나 예측 단위 churn은 큼: ResNet-50/ImageNet에서 implementation(tooling) noise만으로 14.68%, algorithmic noise(seed 등)로 14.89% — 두 noise가 같은 크기. 두 noise는 additive하지 않아 하나를 없애도 전체 불안정이 의미 있게 줄지 않음. — [ar5iv 2106.11872](https://ar5iv.labs.arxiv.org/html/2106.11872)
- 같은 논문: subgroup에서는 variance가 훨씬 큼 — per-class accuracy std가 top-1 std의 약 4배(CIFAR-10), 23배(CIFAR-100). CelebA의 소수 group에서 최대 3.31배, FNR std 4.60배. GPU 종류에 따라 divergence 크기가 다름(V100 > P100, RTX5000). Deterministic training의 GPU time overhead는 architecture에 따라 101%~746%. — [ar5iv 2106.11872](https://ar5iv.labs.arxiv.org/html/2106.11872)
- Zhou, Savova, Wang (2025), "Assessing the Macro and Micro Effects of Random Seeds on Fine-Tuning Large Language Models". RoBERTa-large, GLUE/SuperGLUE 13 tasks, 5 seeds. Seed 쌍 사이 예측 일치율(CON): 큰 task는 96~98%(QNLI 96.84, SST2 98.10)이지만 작은 task는 RTE(SuperGLUE) 71.84%, MultiRC 76.16%, WiC 79.09%, COPA 67.6%. Macro 지표(논문이 VAR이라 부르지만 식은 std)도 RTE-S 18.22, COPA 12.83, MultiRC 12.21. MRPC는 macro는 안정(0.93)인데 "일치하면서 정답" 비율은 52.33% — macro 안정이 micro 안정을 보장하지 않음. — [arXiv:2503.07329](https://arxiv.org/html/2503.07329v1)
- Lee & Kim (2026, AACL-IJCNLP short), "Auditing PEFT Claims: A Stability Probe Unifying Three LoRA-Variant Fragility Patterns". **LoRA 계열에 특화된 multi-seed audit**. DoRA/PiSSA/AdaLoRA/rsLoRA의 LoRA 대비 개선 주장 16 cell(110M~7B)을 paired seeds(cell당 8~20), bootstrap CI, sign-flip test, Holm–Bonferroni, 사전 고정한 adjudication rule로 재평가: 15 confirmatory cell 중 2개만 supported, 4개는 방향이 뒤집힘. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- 같은 논문: LoRA 자체도 설정에 따라 seed별 collapse가 발생(예: r=32에서 LoRA 9 seeds 중 4개가 majority baseline; DoRA r=64, lr=1e-3에서 34 seeds 중 13개 실패, Wilson 95% CI [24%, 55%]). Gemma-7B에서 fp16 vs bf16 dtype 차이가 LoRA에는 작지만 0은 아니고 PiSSA에는 치명적. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- Reimers & Gurevych (2017, EMNLP), "Reporting Score Distributions Makes a Difference" (abstract만 확인). Seed만으로 통계적으로 유의한(p < 10^-4) 차이가 나고, 최신 NER 시스템에서 seed에 따라 F1이 1pp 달라짐. 단일 점수 대신 여러 실행의 score distribution 비교를 권고. 50,000개 LSTM network 평가. — [arXiv:1707.09861](https://arxiv.org/abs/1707.09861)

### Inferences
- (추론) 이 프로젝트 조건(수백 쌍, LoRA 20 epochs)은 문헌에서 variance가 가장 큰 영역(small data)입니다. Mosbach의 "20 epochs로 길게 학습" 조건과 비슷하므로 발산형 불안정은 덜할 가능성이 있지만, 안정화된 설정에서도 RTE std 2.7pp가 남았습니다. Train 2.5k에서 2.7pp이므로 수백 쌍에서는 그 이상을 기본 가정으로 두는 것이 안전합니다.
- (추론) Zhou et al.의 작은 task 일치율 68~79%를 n=52에 적용하면 seed만 바꿔도 11~17개 예측이 뒤바뀔 수 있고, 96%를 적용해도 약 2개입니다. Zhuang et al.의 tooling churn(약 15%)을 n=16에 적용하면 약 2.4개로, 관측한 "GPU 변경 시 1~2/16"과 같은 크기입니다. 따라서 configuration 간 1~5 case 차이는 seed/hardware noise만으로 설명 가능한 범위입니다.
- (추론) Zhuang et al.의 subgroup 결과(소수 group std 3~4배)는 13개뿐인 error class의 recall이 전체 accuracy보다 run 간에 훨씬 크게 흔들릴 것임을 시사합니다.
- (추론) Hardware를 비교 arm마다 다르게 쓰면 tooling noise가 configuration 효과와 섞입니다. 최종 비교에 쓰는 run은 같은 GPU 종류·dtype(bf16)·library version으로 고정하고, 보고서에 명시해야 합니다.

### Gaps
- Qwen3-VL 또는 VLM LoRA fine-tuning의 seed variance를 직접 잰 연구는 찾지 못했습니다. LoRA 관련 근거는 Lee & Kim (2026)의 text LLM/encoder 결과가 가장 가깝습니다.
- arXiv:2503.07329의 저자를 Lee & Kim (2026)은 "Bui et al., 2025"로 인용하지만, 직접 연 arXiv v1 페이지의 저자는 Hao Zhou, Guergana Savova, Lijing Wang입니다. 인용 시 arXiv 기록을 다시 확인해야 합니다.
- Dodge et al.의 dataset별 best/worst/mean 값은 본문 그림에만 있어 수치로 확인하지 못했습니다.
- Greedy decoding + constrained JSON에서 inference 단계 nondeterminism(같은 checkpoint를 같은 GPU에서 반복 평가했을 때의 변화)을 잰 문헌은 찾지 못했습니다. 프로젝트에서 같은 checkpoint를 2회 평가해 직접 확인하는 것이 가장 쌉니다.

## 2. Seed 수는 몇 개가 권장되고, compute가 부족할 때 최소 방어 가능한 수는? 어떻게 보고하나

### Takeaway
문헌 권고는 10개 이상(LoRA 비교: ≥10 paired seeds, Bouthillier: 29회)이고, 1~3 seed의 sub-point 차이는 "unsupported"로 취급하라는 것이 최근 기준입니다. 이 프로젝트 예산으로는 그 기준을 못 맞추므로, 핵심 비교 한 쌍에만 seed를 몰아 3개씩(최소) 돌리고, 모든 run을 표로 나열하며 mean, min–max를 보고하고, "seed variance는 n개로 거칠게만 추정했다"고 명시하는 것이 방어 가능한 최소선입니다.

### Cited Findings
- Lee & Kim (2026): PEFT 비교의 minimal reporting standard로 "≥ 10 paired seeds + bootstrap CI + 최소 2개 hyperparameter regime"를 제안하고, reviewer는 "1개 또는 3개 seed에서 나온 sub-point gain을 unsupported로 취급"하라고 권고. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- 같은 논문 Appendix A(seed 수 power analysis, 500 bootstrap simulation): full-sample 판정과 일치할 확률이 N=3일 때 41~84%, N=5일 때 43~90%, N=10일 때 61~100%. 효과 +1~2%면 약 10 paired seeds로 >90%, <1%면 15+ 필요. 한 cell(∆=+1.1%)은 N=7에서 46%뿐. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- 같은 논문: "Paired seeds" — 비교하는 두 arm에 같은 seed를 쓰고 seed별 차이로 검정(sign-flip permutation test, paired bootstrap CI). — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- Bouthillier et al. (2021): 평균만 보지 말고 "한 번의 run에서 A가 B를 이길 확률" P(A>B)를 기준으로 삼을 것, threshold γ=0.75. 이 기준에서 false positive 5%, false negative 5%를 맞추는 최소 학습 횟수는 29회. 가능한 한 많은 variation source(init, data sampling, data order, augmentation, hyperopt)를 동시에 randomize할 것. — [ar5iv 2103.03098](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Picard (2021): seed(가능하면 split도)를 바꾸는 randomness study를 하고 average, standard deviation, minimum, maximum을 보고할 것. — [ar5iv 2109.08203](https://ar5iv.labs.arxiv.org/html/2109.08203)
- Dodge et al. (2020): 단일/최고 run 대신 expected validation performance(budget 함수)를 보고. 수백 trial 뒤에도 이 곡선이 수렴하지 않음. Compute 절약책: 많은 trial을 시작해 20~30% 지점에서 평가하고 상위 절반 정도만 끝까지 학습(예: MRPC, 20 full-run budget → 41개 시작, 30% 지점에서 11개만 계속). 초반 validation 순위가 최종 순위와 강하게 상관(MRPC/RTE/CoLA에서 약 0.5 epoch 시점). — [ar5iv 2002.06305](https://ar5iv.labs.arxiv.org/html/2002.06305)
- Dodge et al. (2019), "Show Your Work: Improved Reporting of Experimental Results" (abstract만 확인). Test 점수만으로는 어느 모델이 나은지 결론 내리기 부족하며, computation budget에 따른 expected validation performance를 보고하라고 제안. Compute를 더/덜 썼다면 결론이 달라졌을 기존 비교가 여럿 있음. — [arXiv:1909.03004](https://arxiv.org/abs/1909.03004)
- Agarwal et al. (2021, NeurIPS Outstanding Paper), "Deep Reinforcement Learning at the Edge of the Statistical Precipice" (abstract만 확인). 소수 run의 point estimate만 비교하면 결론이 달라지므로 aggregate performance의 interval estimate를 보고하라고 권고. Run이 적을 때는 interquartile mean 같은 robust aggregate와 performance profile을 제안. — [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)
- Zhou et al. (2025): 여러 seed 평균과 함께 seed 간 prediction consistency(micro 지표)를 같이 보고할 것. — [arXiv:2503.07329](https://arxiv.org/html/2503.07329v1)

### Inferences
- (직접 계산) Seed 수가 적을 때 seed std 추정의 불확실성(정규 가정, 95%): run 2개면 mean의 CI 반폭 = 8.98 × s이고 참 σ는 [0.45s, 31.9s] 범위입니다. 3개면 2.48 × s, [0.52s, 6.28s]. 5개면 1.24 × s, [0.60s, 2.87s]. 10개면 0.72 × s, [0.69s, 1.83s]. 즉 **지금 돌리는 "추가 1회"(총 2 run)는 variance가 "0이 아님"을 보여줄 수는 있어도 크기는 거의 추정하지 못합니다.** 3 run부터 겨우 한 자릿수 배율 안으로 들어옵니다.
- (추론) 예산 배분: 남은 run을 여러 configuration에 1개씩 뿌리지 말고, 보고서의 핵심 주장 1개(예: baseline vs 최종 configuration)에 paired seed로 집중합니다. 예: 추가 4 run이면 두 arm 각각 seed 2개 추가 → arm당 3 seeds. 같은 data-order seed를 두 arm에 써서 paired로 만듭니다.
- (추론) mean ± sd는 n=2~3에서 오해를 부릅니다. 권장 표기: 모든 run을 행으로 나열(seed, GPU, TP/FN/FP/TN count) + mean + min–max. sd를 쓴다면 "n=3, sample sd"를 병기합니다.
- (추론) Bouthillier의 P(A>B)는 n이 작아도 서술적으로 쓸 수 있습니다. 예: "3×3 seed 쌍 9개 중 A가 B보다 recall이 높은 쌍이 k개". 단, γ=0.75 판정은 29회 기준이므로 서술 통계로만 제시합니다.
- (추론) Zhou et al.의 micro 지표를 따라 "seed 2개 사이에 52쌍 중 몇 쌍의 예측이 다른가(churn)"를 보고하면 추가 비용 없이 noise floor를 직접 보여줄 수 있습니다. Configuration 간 차이가 이 churn보다 작으면 "noise 범위 내"라고 쓸 근거가 됩니다.
- (추론) Dodge의 early-stopping 전략(20~30% 지점에서 하위 절반 중단)은 2시간짜리 run을 약 30분으로 줄여 seed 수를 늘리는 방법이 될 수 있으나, 16쌍 validation으로 초반 순위를 매기면 그 자체가 noise이므로 권장하지 않습니다.

### Gaps
- "compute가 부족할 때 최소 몇 seed면 된다"는 합의된 숫자는 찾지 못했습니다. 3~5 seed가 관행이라는 서술은 확인한 페이지에서 직접 확인하지 못했습니다(unverified). 확인한 것은 "≥10 권고, 1~3은 unsupported 취급"(Lee & Kim 2026)과 "29회"(Bouthillier 2021)입니다.
- Agarwal et al.의 stratified bootstrap CI 세부는 abstract에 없어 확인하지 못했습니다(unverified).

## 3. 아주 작은 paired binary test set에 맞는 통계 절차와 power

### Takeaway
n=13/39에서는 Wald(정규근사) 대신 Wilson 또는 Clopper-Pearson interval을 쓰고, 두 configuration 비교는 exact McNemar(discordant pair만 사용)로 합니다. Recall 0.45 vs 0.70을 80% power로 구분하려면 error pair가 약 40~65개 필요하고 n=13에서는 power가 약 10%이므로, recall 비교는 "검정력이 없어 결론을 내릴 수 없다"가 정직한 서술입니다.

### Cited Findings
- Dror et al. (2018, ACL), "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing". McNemar's test는 paired binary classification용 검정(sign test의 특수한 경우)으로 소개됨. Test statistic 분포를 모를 때는 sampling-based test(bootstrap, permutation/approximate randomization)가 power가 높지만, **bootstrap은 test set이 작으면 덜 효과적**(test set 분포가 모집단과 크게 다르지 않다고 가정하기 때문)이며, 논문은 "작은 test set에 bootstrap test 사용"을 부적절한 사용 3가지 중 하나로 분류. — [ACL Anthology P18-1128](https://aclanthology.org/P18-1128/), [PDF](https://aclanthology.org/P18-1128.pdf)
- 같은 논문 survey: ACL 2017 실험 long paper 180편 중 63편만 statistical significance를 보고했고, 그중 21편은 검정 이름을 밝히지 않음. 여러 dataset을 쓴 110편 중 multiplicity를 보정한 것은 3편. — [PDF](https://aclanthology.org/P18-1128.pdf)
- Card et al. (2020, EMNLP), "With Little Power Comes Great Responsibility". Power = 참 효과를 검출할 확률, 통상 80% 미만이면 underpowered. Paired accuracy 비교의 McNemar 통계량 χ² = (p10 − p01)² / (p10 + p01)은 discordant count만 사용. Power 계산에는 accuracy 차이(Δacc)와 agreement rate(Pa) 두 값이 필요. — [arXiv:2010.06595](https://arxiv.org/abs/2010.06595), [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2010.06595)
- 같은 논문 예시: n=500, Δacc=0.02, Pa=0.9 → power ≈ 0.25, Type-M factor 1.9(유의하게 나온 결과는 참 효과를 평균 1.9배 과장). n=2000이면 power 거의 80%, Type-M 1.1. Type-S = 관측 차이의 부호가 참 차이와 반대일 확률. Underpowered 연구의 유의한 결과는 효과를 과장하거나 뒤집을 가능성이 큼. — [ar5iv 2010.06595](https://ar5iv.labs.arxiv.org/html/2010.06595)
- 같은 논문 Table 2: GLUE의 80% power 기준 minimum detectable effect — WNLI(test 147) +5.26pp, MRPC(1,725) +1.62pp, SST-2(1,821) +1.02pp. 과거 비교의 46%만 적정 power였을 것으로 추정. 권고: 평가 전 power analysis, MDE에 맞춘 test set 크기, checkpoint/prediction 공개, 분석 계획 pre-registration. — [ar5iv 2010.06595](https://ar5iv.labs.arxiv.org/html/2010.06595)
- Miller (2024, Anthropic), "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations". Binary score의 standard error: SE = sqrt(s̄(1−s̄)/n), 95% CI = s̄ ± 1.96·SE. 단 CLT는 "a large number of questions"를 전제. — [arXiv:2411.00640](https://arxiv.org/abs/2411.00640), [HTML 본문](https://arxiv.org/html/2411.00640)
- 같은 논문, clustered standard errors: 문항이 묶음(같은 지문 등)으로 상관되면 SE_clustered = (SE_CLT² + (1/n²) Σ_c Σ_i Σ_{j≠i} (s_ic − s̄)(s_jc − s̄))^(1/2)를 써야 하고, 실제 eval에서 naive SE의 최대 약 3배(DROP: 1.34 vs 0.44). — [HTML 본문](https://arxiv.org/html/2411.00640)
- 같은 논문, paired difference: SE_paired = sqrt(SE_A² + SE_B² − 2·SE_A·SE_B·Corr(s_A, s_B)). 두 모델이 같은 문항에서 같이 맞고 틀릴수록 paired 분석이 variance를 줄임. Unpaired는 SE = sqrt(SE_A² + SE_B²). — [HTML 본문](https://arxiv.org/html/2411.00640)
- 같은 논문, sample size: n = (z_{α/2} + z_β)² (ω² + σ_A²/K_A + σ_B²/K_B) / δ², MDE δ = (z_{α/2} + z_β) sqrt((ω² + σ_A²/K_A + σ_B²/K_B)/n). 예: σ²=0, ω²=1/9, δ=0.03, α=0.05, power 0.8 → n ≈ 969. 새 eval은 최소 약 1,000문항 권장. — [HTML 본문](https://arxiv.org/html/2411.00640)
- Bouthillier et al. (2021): test set sampling noise는 binomial 모델과 잘 맞고, error가 i.i.d.가 아니라 상관되면 분포가 더 넓어짐. — [ar5iv 2103.03098](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Lee & Kim (2026): 실패율 보고에 Wilson interval을 사용한 실제 예 — 13/34 → 38%, Wilson 95% CI [24%, 55%]. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)

### Inferences
모두 (직접 계산)이며 공식은 표준 정의입니다.

**(a) 단일 proportion의 95% interval.** Wilson: 중심 (p̂ + z²/2n)/(1 + z²/n), 반폭 z·sqrt(p̂(1−p̂)/n + z²/4n²)/(1 + z²/n), z=1.96. Clopper-Pearson: Beta quantile 기반 exact interval.

| 값 | p̂ | Wilson 95% | Clopper-Pearson 95% |
|---|---|---|---|
| recall 9/13 | 0.692 | [0.424, 0.873] | [0.386, 0.909] |
| recall 6/13 | 0.462 | [0.232, 0.709] | [0.192, 0.749] |
| recall 10/13 | 0.769 | [0.497, 0.918] | [0.462, 0.950] |
| FPR 16/39 | 0.410 | [0.271, 0.566] | [0.256, 0.579] |
| FPR 7/39 | 0.179 | [0.090, 0.327] | [0.075, 0.335] |
| accuracy 12/16 | 0.750 | [0.505, 0.898] | [0.476, 0.927] |
| accuracy 36/48 | 0.750 | [0.612, 0.851] | [0.604, 0.864] |
| accuracy 40/52 | 0.769 | [0.639, 0.863] | [0.632, 0.875] |

- Recall 9/13과 6/13의 interval은 거의 전부 겹칩니다. n=13에서 한 case는 7.7pp, 95% interval 폭은 약 45~50pp입니다. n=16은 한 case 6.25pp(최대 반폭 ±24.5pp), n=39는 2.6pp(±15.7pp), n=48은 2.1pp(±14.1pp), n=52는 1.9pp(±13.6pp)입니다.
- 0건일 때 상한(rule of three, 3/n): n=13이면 0/13이어도 참 비율 상한 약 0.21~0.23, n=39면 약 0.07~0.09입니다.
- Wald interval(p̂ ± 1.96·SE)은 n=13에서 쓰지 않습니다. 13/13이면 SE=0이 되어 폭이 0인 interval이 나옵니다.

**(b) Exact McNemar.** b, c = 두 configuration이 서로 다르게 맞힌 pair 수. p = 2·P(X ≤ min(b,c)), X ~ Binomial(b+c, 0.5).

| discordant (b, c) | two-sided exact p |
|---|---|
| 5, 0 | 0.0625 |
| 6, 0 | 0.031 |
| 7, 1 | 0.070 |
| 8, 1 | 0.039 |
| 9, 2 | 0.065 |
| 10, 1 | 0.012 |
| 11, 2 | 0.022 |

- **유의(p<0.05)가 되려면 최소 6개 pair가 전부 한 방향으로 뒤집혀야 합니다.** n=13 error pair에서 recall이 6 case 이상 순증(예: 3/13 → 9/13)해야 하므로 "1~5 case 차이"는 구조적으로 유의해질 수 없습니다. n=16 validation도 마찬가지입니다.
- 프로젝트의 FP 16/39 vs 7/39, p=0.012는 discordant (10, 1)과 일치합니다(순차 9). (추론: 실제 b, c는 프로젝트 기록으로 확인 필요.) 이 검정 자체는 타당합니다. 다만 4절의 multiplicity·test set 재사용 문제가 남고, Card et al.의 Type-M 논리상 underpowered 설정에서 유의하게 나온 효과 크기(23pp 감소)는 과대추정일 가능성이 큽니다.

**(c) Power: recall 0.45 vs 0.70 (α=0.05 two-sided, power 0.80).**
- Paired(McNemar) 근사식: n = (z_{α/2}·sqrt(p_d) + z_β·sqrt(p_d − δ²))² / δ², p_d = discordant 비율, δ=0.25. p_d=0.25(뒤집힘이 전부 한 방향) → n ≈ 29. p_d=0.35 → n ≈ 42. p_d=0.45 → n ≈ 54. p_d=0.55 → n ≈ 67.
- Exact McNemar simulation(20,000회): n=13에서 power 0.08~0.11. 두 모델 오류가 독립이면 n=39에서 0.51, n=65에서 0.77, n=80에서 0.87. 양의 상관(p01=0.30, p10=0.05)이면 n=39에서 0.72, n=52에서 0.87.
- Unpaired(서로 다른 pair)면 group당 약 61개.
- 결론: **error pair 약 40~65개(상관이 높으면 약 40, 독립이면 약 65)** 가 필요합니다. 현재 13개는 그 1/3~1/5입니다. 고정 기준값 0.45와의 one-sample 비교(exact, one-sided)만 해도 n=13의 power는 0.42이고 n=30에서 0.84입니다.
- No-error 쪽(n=39)은 FPR 0.41 vs 0.18 정도의 큰 차이만 검출 가능합니다.

**(d) Bayesian beta-binomial(서술용).** Uniform prior Beta(1,1), posterior Beta(k+1, n−k+1), unpaired 가정. FPR 16/39 vs 7/39 → P(FPR_A > FPR_B) = 0.987. Recall 9/13 vs 6/13 → P = 0.874, 10/13 vs 6/13 → 0.940, 9/13 vs 7/13 → 0.781. "A가 나을 확률 약 87%"는 "차이 없음"보다 정보가 많지만, pairing을 무시했고 seed variance를 포함하지 않으므로 보조 지표로만 씁니다.

**(e) 프로젝트 권고.**
- Recall(n=13)과 FPR(n=39)을 accuracy 하나로 합치지 말고 따로, count 그대로(9/13) + Wilson interval로 보고합니다. Class 비율이 1:3이라 accuracy는 no-error 쪽이 지배합니다.
- Configuration 비교는 2×2 discordant table(b, c)과 exact McNemar p를 같이 제시합니다.
- Miller의 clustered SE 논리: pair가 같은 series/episode에서 나오면 독립이 아니므로 실제 불확실성은 위 interval보다 넓습니다. 52쌍이 몇 개 series/episode에서 왔는지 보고서에 적고, interval이 "pair 독립 가정 하의 하한"임을 명시합니다.
- Bootstrap CI는 n=13에서 쓰지 않습니다(Dror et al.). 쓰더라도 Wilson/exact를 주 지표로 둡니다.
- 위 검정들은 모두 "이 checkpoint 하나"의 test set sampling 불확실성만 다룹니다. Training seed variance는 별도 축이므로 2절의 run 나열과 함께 제시해야 합니다.

### Gaps
- Brown, Cai, DasGupta (2001) "Interval Estimation for a Binomial Proportion"(Statistical Science)이 Wald interval의 coverage 문제를 보이고 작은 n(≤40)에 Wilson/Jeffreys를 권고한다는 내용은 페이지([Project Euclid](https://projecteuclid.org/journals/statistical-science/volume-16/issue-2/Interval-Estimation-for-a-Binomial-Proportion/10.1214/ss/1009213286.full))가 빈 내용으로 열려 확인하지 못했습니다 — unverified. 보고서에 인용하려면 원문 확인이 필요합니다.
- Paired McNemar sample-size 근사식의 원 출처(Connor 1987로 알려짐)는 열어 확인하지 않았습니다 — unverified. 그래서 exact simulation 값을 함께 제시했습니다.
- Miller 논문의 paired+clustered SE 식은 fetch 결과에서 계수 표기(1/n vs 1/n²)가 단일 모델 식과 달라 보였습니다. 사용 전 원문 확인이 필요합니다.
- Permutation test의 small-n 거동에 대한 별도 문헌은 조사하지 못했습니다. Paired binary에서는 sign-flip permutation이 exact McNemar와 사실상 같은 검정이라는 점은 Dror et al.의 "McNemar는 sign test의 특수한 경우" 서술에서의 추론입니다.

## 4. 새 label 없이 evaluation noise를 줄이는 값싼 방법

### Takeaway
문헌이 직접 지지하는 것은 (1) hard decision 대신 next-token probability 같은 continuous score를 쓰는 것, (2) paired 분석, (3) 여러 seed/split에 대한 평균입니다. 이 프로젝트는 greedy decoding이라 inference resampling은 효과가 없고, noise의 주축은 training seed와 n=13이므로 "seed 평균 + continuous score(P(error)) + 이미 있는 run들의 재채점"이 추가 학습 없이 할 수 있는 최선입니다.

### Cited Findings
- Miller (2024): score variance 분해 Var(μ̂) = (Var(x) + E[σ_i²])/n — 문항 간 variance와 문항 내(sampling) variance. 답을 K번 resampling하면 문항 내 항이 σ_i²/K로 줄지만 문항 간 항은 그대로. 예시에서 최대 감소는 2/3. — [arXiv:2411.00640 HTML](https://arxiv.org/html/2411.00640)
- 같은 논문: 답이 single token이면 정답 token의 probability p_i를 score로 써서 Var(μ̂) = Var(p)/n — 문항 내 variance를 완전히 제거. Variance를 줄이려고 sampling temperature를 낮추는 것은 권하지 않음(bias 유발 가능). — [HTML 본문](https://arxiv.org/html/2411.00640)
- 같은 논문 예시: σ_A²=σ_B²=1/6, ω²=1/9, n=198에서 K를 1→10으로 올리면 MDE가 13.2% → 7.5%. — [HTML 본문](https://arxiv.org/html/2411.00640)
- Bouthillier et al. (2021): 고정 held-out test set보다 resampling(out-of-bootstrap, 여러 data split)을 선호. Variation source를 더 많이 randomize한 저비용 estimator가 ideal estimator에 근접하면서 compute는 51배 절감. — [arXiv:2103.03098](https://arxiv.org/abs/2103.03098), [ar5iv 본문](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Gorman & Bedrick (2019, ACL Outstanding Paper), "We Need to Talk about Standard Splits" (abstract 페이지 확인). POS tagger 9개의 순위가 standard split에서는 재현되지만 random split으로 반복하면 일부 순위가 안정적으로 재현되지 않음. 평가에 randomly generated split 사용을 권고. — [ACL Anthology P19-1267](https://aclanthology.org/P19-1267/)
- Lakshminarayanan et al. (2016 arXiv, NIPS 2017), "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles" (abstract만 확인). 독립 학습한 network의 ensemble이 잘 calibrate된 uncertainty를 주고 out-of-distribution 입력에서 더 높은 uncertainty를 표현. — [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
- Zhou et al. (2025): seed 민감도 대응책으로 seed 간 ensembling을 언급하고, seed들이 일관되게 맞히는 data point를 식별해 활용할 것을 제안. — [arXiv:2503.07329](https://arxiv.org/html/2503.07329v1)
- Dodge et al. (2020): 학습 중 validation을 더 자주(epoch당 약 10회) 평가하면 expected performance가 오르고 variance가 줄어듦. — [ar5iv 2002.06305](https://ar5iv.labs.arxiv.org/html/2002.06305)

### Inferences
- (추론) Greedy decoding에서는 같은 checkpoint의 σ_i²(문항 내 sampling variance)가 사실상 0이라 Miller의 K-resampling은 이득이 없습니다. 대신 "error 있음" token의 probability(logit)를 저장해 continuous score로 쓰면 (i) threshold를 고정하지 않는 AUROC/AUPRC를 계산할 수 있고, (ii) 0.5 근처의 borderline pair가 run 간 뒤집힘의 원인인지 확인할 수 있습니다. Constrained JSON 출력이면 판정 field의 첫 token 위치에서 두 선택지의 logit을 읽으면 됩니다. 이미 학습된 checkpoint로 재추론만 하면 되므로 추가 학습이 필요 없습니다.
- (추론) 단, AUROC도 n에 묶입니다. 13 positive × 39 negative = 507개 순서쌍뿐이라 AUROC의 interval도 넓습니다. Hard-decision count를 대체하는 게 아니라 보조 지표로 제시합니다. AUROC의 small-n interval 문헌은 조사하지 않았습니다.
- (추론) Seed ensemble(여러 seed의 P(error) 평균 또는 다수결)은 seed variance를 줄인 "방법"으로 보고할 수 있지만, 이 경우 평가 대상이 "단일 모델"이 아니라 "ensemble"로 바뀌므로 표에서 구분해야 합니다. 3 seed가 있으면 추가 학습 없이 계산 가능합니다.
- (추론) Checkpoint 평균(마지막 몇 epoch의 예측 평균)은 한 run 안의 변동만 줄이고 seed 간 variance는 줄이지 못합니다. 다만 "epoch 18/19/20에서 판정이 몇 개 바뀌는가"는 추가 학습 없이 noise floor를 보여주는 또 하나의 값싼 진단입니다(checkpoint가 저장돼 있을 때).
- (추론) Leave-one-series-out cross-validation은 series로 묶인 data에 가장 원칙적인 방법이고 Bouthillier/Gorman & Bedrick의 "여러 split" 권고와 맞지만, fold마다 2시간 학습이 필요해 남은 예산으로는 불가능합니다. 보고서의 limitation/future work로 적는 것이 현실적입니다.
- (추론) 16 + 48 validation을 합쳐 보고하면(겹치지 않는다면) n이 늘어 interval이 좁아집니다. 단, 16쌍은 configuration 선택에 이미 썼으므로 선택에 쓰지 않은 부분과 분리해 표기해야 합니다.

### Gaps
- Test-time augmentation, prompt paraphrase 평균, self-consistency voting이 VLM binary 판정의 evaluation variance를 줄인다는 1차 문헌은 이번 조사에서 열어 확인하지 못했습니다. 근거 없이 보고서에 "noise를 줄인다"고 쓰지 않는 것이 안전합니다. Prompt를 바꾸면 fine-tuning 때의 prompt 분포와 달라져 bias가 생길 수 있다는 점도 문헌으로 확인하지 못했습니다(추론).
- LoRA fine-tuned VLM에서 logit 기반 score의 calibration을 다룬 문헌은 찾지 못했습니다.

## 5. 작은 validation set으로 configuration을 고르는 위험과 여러 번 본 held-out test set 처리

### Takeaway
이론은 holdout을 adaptive하게 재사용하면 통계적 보장이 깨진다고 경고하고, 경험 연구는 큰 test set에서는 실제 overfitting이 작았다고 보고합니다. 그러나 그 경험 연구는 수천~수만 개 test set 기준이고, n=16/52에서는 한 case가 2~6pp라 몇 번의 선택만으로도 noise에 맞출 수 있습니다. 따라서 "test set을 몇 번 봤고 그 결과로 무엇을 바꿨는지"를 공개하고, 남은 비교는 실행 전에 decision rule을 적어 두는 것이 방어선입니다.

### Cited Findings
- Dwork et al. (2014 arXiv; v3 2016), "Preserving Statistical Validity in Adaptive Data Analysis" (abstract만 확인). 통계적 추론 이론은 분석(가설·알고리즘)이 data 수집 전에 정해졌다고 가정하지만, 실제로는 data를 재사용하며 이전 결과에 따라 다음 분석을 정함. 이 adaptive 상황에서 validity를 보존하는 기법을 제안. — [arXiv:1411.2664](https://arxiv.org/abs/1411.2664)
- Blum & Hardt (2015), "The Ladder: A Reliable Leaderboard for Machine Learning Competitions" (abstract만 확인). 참가자가 leaderboard에 반복 제출하면 holdout data에 overfit하기 시작할 수 있음. 정밀도 제한·제출 횟수 제한 같은 기존 대책은 "poorly understood heuristics". Fully adaptive 모델에서 보장이 있는 Ladder algorithm 제안. — [arXiv:1502.04585](https://arxiv.org/abs/1502.04585)
- Recht et al. (2019), "Do ImageNet Classifiers Generalize to ImageNet?" (abstract만 확인). 새로 만든 test set에서 accuracy가 CIFAR-10 3~15%, ImageNet 11~14% 하락. 저자들은 이 하락이 adaptivity(test set 재사용) 때문이 아니라 약간 더 어려운 이미지로의 generalization 실패 때문이라고 봄. 원 test set에서의 모델 간 순위/이득은 새 test set으로 이어짐. — [arXiv:1902.10811](https://arxiv.org/abs/1902.10811)
- Roelofs et al. (2019, NeurIPS), "A Meta-Analysis of Overfitting in Machine Learning" (abstract 확인). 100개 이상 Kaggle competition에서 public leaderboard(반복 조회)와 private test(1회 사용) 순위를 비교: holdout 반복 재사용으로 인한 substantial overfitting의 증거는 거의 없음. — [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html)
- 위 둘은 Dwork/Blum & Hardt의 이론적 우려와 결론의 방향이 다릅니다: 이론은 최악의 경우를 경고하고, 경험 연구는 큰 holdout에서 실제 피해가 작았다고 보고합니다. — [arXiv:1411.2664](https://arxiv.org/abs/1411.2664); 대비되는 결과 [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html)
- Gelman & Loken (2013 working paper; 2014 American Scientist), "The Garden of Forking Paths". 분석을 하나만 했고 의식적인 p-hacking이 없어도, 분석의 세부 선택이 data를 본 뒤에 정해지면 multiple comparisons 문제가 생긴다는 주장. (검색 요약으로만 확인, 원문 미확인) — [Wikipedia: Forking paths problem](https://en.wikipedia.org/wiki/Forking_paths_problem), [FORRT 서지](https://forrt.org/curated_resources/439_the-garden-of-forking-paths-why-multiple)
- Dror et al. (2018): 여러 비교를 하면 개별 비교의 오류 확률이 작아도 잘못된 주장이 나올 확률이 매우 높아질 수 있음. ACL 2017에서 multiplicity 보정은 110편 중 3편. — [PDF](https://aclanthology.org/P18-1128.pdf)
- Lee & Kim (2026): 실제 적용 예 — adjudication rule을 사전에 고정(pre-committed)하고 confirmatory family에 Holm–Bonferroni 적용. Raw p=0.011인 cell이 Holm 보정 뒤 유의하지 않게 됨. Exploratory cell은 confirmatory 집계에서 제외해 따로 표기. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- Bouthillier et al. (2021): hyperparameter 선택이 만드는 variance는 weight init variance만큼 큼 — 선택 과정 자체가 noise source. — [ar5iv 2103.03098](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Picard (2021): 발표된 이득의 상당수가 trial-and-error 과정의 암묵적 seed selection으로 과장됐을 수 있음. — [ar5iv 2109.08203](https://ar5iv.labs.arxiv.org/html/2109.08203)
- Card et al. (2020): 분석 계획의 pre-registration을 권고. — [ar5iv 2010.06595](https://ar5iv.labs.arxiv.org/html/2010.06595)

### Inferences
- (추론) Roelofs/Recht의 "재사용 overfitting은 작다"는 결과를 n=52에 그대로 가져오면 안 됩니다. n=16 validation에서 한 case는 6.25pp이고 seed/GPU noise가 1~2 case이므로, k개 configuration 중 best를 고르면 "noise의 최댓값"을 고르는 셈입니다. (직접 계산 아님, 정성적 추론) Dodge의 "best seed가 평균보다 7pp 높음"과 같은 구조입니다.
- (추론) 프로젝트의 유의한 결과(FP 16/39 vs 7/39, p=0.012)는 여러 비교 중 하나입니다. 지금까지 test set에서 수행한 비교가 m개라면 Bonferroni 기준은 0.05/m입니다: m=4까지는 0.0125로 통과하지만 m≥5면 통과하지 못합니다. 보고서에는 수행한 비교의 총 개수를 적고, 보정 전/후 판정을 둘 다 제시하는 것이 방어 가능합니다. 이 비교가 실행 전에 정한 주 가설이었는지, 결과를 보고 고른 것인지도 밝혀야 합니다.
- (추론) 이미 여러 번 본 test set의 처리:
  1. Test set 조회 이력을 표로 공개합니다(언제, 어떤 configuration, 그 결과로 무엇을 바꿨는지).
  2. 조회 결과가 configuration 선택에 영향을 줬다면 그 test 수치는 "held-out 추정치"가 아니라 "개발에 사용된 수치"로 낮춰 표기합니다.
  3. 지금부터의 run은 실행 전에 decision rule을 문서에 고정합니다. 예: "최종 configuration은 val48의 [지표]로 선택, test52는 최종 1개 configuration의 seed 3개에 대해서만 1회 평가, 주 비교는 FPR의 exact McNemar, recall은 서술 통계만". Repo에 commit해 timestamp를 남기면 pre-registration의 최소 형태가 됩니다.
  4. Configuration 선택은 val48(선택에 덜 쓰인 쪽)에서만 하고, n=16은 smoke test 용도로만 씁니다.
- (추론) Confirmatory(사전 지정한 비교 1~2개)와 exploratory(나머지 전부)를 표에서 구분하는 Lee & Kim의 방식은 capstone 보고서에 그대로 옮길 수 있고, "garden of forking paths" 질문에 대한 가장 간단한 답입니다.

### Gaps
- Ladder의 구체적 규칙(개선폭이 threshold를 넘을 때만 점수 갱신)은 abstract에 없어 확인하지 못했습니다 — unverified.
- Dwork et al.의 "reusable holdout / Thresholdout"(Science 2015)은 열어 확인하지 못했습니다 — unverified.
- Gelman & Loken 원문은 열지 못했고 검색 요약에만 의존했습니다. 인용 전 원문(DOI 10.1511/2014.111.460, FORRT 서지 기준) 확인이 필요합니다.
- n < 100 수준의 test set에서 adaptive overfitting의 크기를 정량화한 경험 연구는 찾지 못했습니다.

## 6. "검출 가능한 개선 없음"을 보고서에 정직하게 쓰는 법

### Takeaway
"차이 없음"이 아니라 "이 test set 크기와 run 수로는 X 미만의 차이를 검출할 수 없었다"로 쓰고, minimum detectable effect, interval, 모든 run의 count, noise floor(seed/GPU 간 churn)를 같이 제시합니다. Underpowered 설정에서 유의하게 나온 하나의 결과는 효과 크기가 과장됐을 가능성(Type-M)을 함께 적습니다.

### Cited Findings
- Card et al. (2020): underpowered 실험에서는 (i) 참 효과를 놓칠 확률이 높고, (ii) 유의하게 나온 결과는 효과를 과장(Type-M)하거나 부호가 반대(Type-S)일 가능성이 큼. Power ≈ 0.25에서 Type-M factor 1.9. 권고: power analysis를 보고하고, underpowered 비교의 장단을 명시적으로 따질 것, prediction/checkpoint를 공개할 것. — [ar5iv 2010.06595](https://ar5iv.labs.arxiv.org/html/2010.06595)
- Miller (2024): eval 결과에 standard error/CI를 붙이고, 두 모델 비교는 paired difference와 그 SE로 보고하며, 주어진 n에서의 minimum detectable effect를 계산해 제시할 것. — [arXiv:2411.00640 HTML](https://arxiv.org/html/2411.00640)
- Bouthillier et al. (2021): benchmark variance는 발표되는 개별 개선폭과 같은 order이므로 pipeline 비교 시 반드시 고려해야 함. — [ar5iv 2103.03098](https://ar5iv.labs.arxiv.org/html/2103.03098)
- Lee & Kim (2026): 판정 범주를 supported / unsupported / reversed로 나누어 보고. 자신들의 가설(probe)이 틀린 cell도 철회 사실과 함께 보고("a probe that is only ever evaluated where it succeeds is not a probe"). 실패한 seed(OOM, NaN)의 처리 규칙과 개수도 공개. — [ACL Anthology 2026.aacl-short.32](https://aclanthology.org/2026.aacl-short.32.pdf)
- Agarwal et al. (2021): 소수 run의 point estimate 대신 interval estimate를 보고하면 기존 결론이 달라지는 경우가 있음 (abstract만 확인). — [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)
- Picard (2021): mean, std, min, max 보고. — [ar5iv 2109.08203](https://ar5iv.labs.arxiv.org/html/2109.08203)
- Reimers & Gurevych (2017): 단일 점수 비교는 non-deterministic 방법 비교에 불충분 (abstract만 확인). — [arXiv:1707.09861](https://arxiv.org/abs/1707.09861)

### Inferences
- (추론) 보고서에 넣을 요소:
  1. **결과 표**: 모든 run을 한 행씩(configuration, seed, GPU, val16/val48/test52의 TP/FN/FP/TN count). 비율만 쓰지 않고 분수(9/13)로 씁니다.
  2. **Interval**: 각 recall/FPR에 Wilson 95% interval(3절 표).
  3. **Noise floor**: "같은 configuration, seed만 다름 → 52쌍 중 k쌍 예측 변화", "GPU만 다름 → 16쌍 중 1~2쌍 변화". Configuration 간 차이를 이 숫자 옆에 나란히 둡니다.
  4. **Sensitivity 문장**: "error pair 13개로는 recall 0.45와 0.70의 차이(25pp)도 검출 power가 약 10%이며, 80% power에는 약 40~65개가 필요하다(직접 계산)". 즉 "개선이 없다"가 아니라 "25pp 미만의 recall 차이는 이 설계로 판별할 수 없다"입니다.
  5. **판정 범주**: 각 비교를 supported / not detected(inconclusive) / reversed로 표기하고 confirmatory와 exploratory를 구분합니다.
  6. **유의했던 1건(FP 감소)**: discordant count, exact p, 수행한 비교 총수, seed 재현 여부(다른 seed에서도 같은 방향인지)를 같이 씁니다. 다른 seed 1개에서 같은 방향이 재현되면 가장 강한 방어 근거가 됩니다. 재현되지 않으면 그대로 보고합니다.
  7. **Limitations**: 단일~소수 seed, test set 재사용 이력, pair 간 독립 가정(같은 series/episode), unseen series 수.
- (추론) 문장 예시: "Configuration B는 A보다 test set recall이 2 case 높았으나(9/13 vs 7/13), 이는 seed만 바꿨을 때의 변동(±k case) 안에 있고 exact McNemar로 유의하지 않다. 본 test set은 25pp 미만의 recall 차이를 검출할 power가 없으므로, B의 개선 여부는 판단할 수 없다."
- (추론) "유의하지 않음 = 효과 없음"으로 쓰지 않습니다. 반대로 방향이 일관된 비유의 결과를 "경향"으로 강하게 쓰는 것도 Type-S/Type-M 논리상 피합니다.

### Gaps
- Equivalence testing(TOST)이나 "absence of evidence" 서술에 대한 통계 문헌은 이번 조사에서 열지 않았습니다. n=13에서는 equivalence margin을 의미 있게 잡을 수 없다는 점은 3절 계산에서의 추론입니다.
- Capstone/학부 보고서 수준에서의 negative result 보고 관행에 대한 출처는 찾지 않았습니다.
