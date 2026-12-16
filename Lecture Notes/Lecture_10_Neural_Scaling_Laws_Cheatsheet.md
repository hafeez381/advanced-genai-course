---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
  - "[[007-Neural Scaling Laws.pdf]]"
tags:
  - course/cs5326
  - exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_10_Neural_Scaling_Laws]] · ← [[Lecture_09_FFNs_Dense_and_MoE_Cheatsheet]] · → [[Lecture_11_Inference_Time_Improvements_Part1_Cheatsheet]]
%% nav:end %%

# Lecture 10 — Neural Scaling Laws (Cheatsheet)

*Final-exam review sheet for [[Lecture_10_Neural_Scaling_Laws|Lecture 10]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. Power-Law Loss
- 2. Power Laws in Language — Zipf's Law
- 3. Coverage From Little Data — the PRUS Corpus
- 4. The Pareto Principle and the Pareto Distribution
- 5. Properties of Power-Law Loss
- 6. Power-Law Decay vs Exponential Decay
- 7. Breaking Beyond Power-Law Scaling
- 8. Terminology and the General Scaling Law
- 9. Kaplan et al. (2020)
- 10. Chinchilla (Hoffmann et al., 2022)
- 11. Why Kaplan Got a Different Answer (Porian et al., 2024)
- 12. When the Data Runs Out (Muennighoff et al., 2023)
- 13. The Relative Worth of Pretraining (Hernandez et al., 2021)
- 14. The Curse of Multilinguality
- 15. Train-Time or Test-Time — Lifetime Cost
- 16. Answer-Time Compute
- 17. Risks of Scaling

## Concept Map
![[CS5326_L10_concept_map.svg|850]]

*Mathematical toolkit ([[#1. Power-Law Loss|§1]] to [[#8. Terminology and the General Scaling Law|§8]]), Kaplan then Chinchilla then Porian's explanation ([[#9. Kaplan et al. (2020)|§9]] to [[#11. Why Kaplan Got a Different Answer (Porian et al., 2024)|§11]]), then the two relaxed assumptions: fresh tokens ([[#12. When the Data Runs Out (Muennighoff et al., 2023)|§12]] to [[#14. The Curse of Multilinguality|§14]]) and training-only cost ([[#15. Train-Time or Test-Time — Lifetime Cost|§15]] to [[#17. Risks of Scaling|§17]]).*

---

## 1. Power-Law Loss
*Full notes: [[Lecture_10_Neural_Scaling_Laws#1. Power-Law Loss|§1]]*

$$L(x) = Ax^{-\alpha} = \frac{A}{x^{\alpha}}, \qquad \log L = \log A - \alpha\log x$$

- $x > 0$ resource (data, parameters or compute); $L : (0,\infty)\to(0,\infty)$ loss, lower is better; $A > 0$ scale constant (the loss at $x = 1$); $\alpha > 0$ scaling exponent.
- Log base does not change the slope if both axes use the same base.
- Example: $L = 4x^{-0.5}$ gives $x = 1, 4, 16, 64, 256 \mapsto L = 4, 2, 1, 0.5, 0.25$: every fourfold increase halves the loss, from any start.
- Constant proportional improvement: each fixed step along $\log x$ lowers $\log L$ by the same amount.

| Plot | Power law looks like | Lesson |
|---|---|---|
| Linear, linear | Steep drop then flattening | Each extra unit gives a smaller absolute gain |
| Log loss only | Still curved | Logging the loss alone does not straighten it |
| Log resource only | Still curved | Equal multipliers become equally spaced |
| Log–log | Straight line, slope $-\alpha$ | Same multiplier, same proportional cut at every scale |

---

## 2. Power Laws in Language — Zipf's Law
*Full notes: [[Lecture_10_Neural_Scaling_Laws#2. Power Laws in Language — Zipf's Law|§2]]*

**Zipf's law** (George Kingsley Zipf, an empirical approximation):

$$f(r) \approx \frac{K}{r^{\alpha}}, \quad \alpha \approx 1, \qquad \frac{f(kr)}{f(r)} = \frac{1}{k}\ (\alpha = 1)$$

- $r \in \{1,\dots,V\}$ rank by frequency; $f(r) > 0$ occurrence count; $K > 0$ scale constant with $f(1) \approx K$; $V$ vocabulary size (word types).
- Multiplication rule: a word $k$ times farther down occurs $1/k$ as often; every doubling of rank halves the count. Example: top count 10,000 gives ranks 1, 2, 4, 10, 100, 1,000 counts 10,000, 5,000, 2,500, 1,000, 100, 10.
- Straight line of slope $-1$ on log–log axes; a few very common words and a long tail of rare ones.
- A large corpus has abundant evidence for common words and little for rare ones; more random text mostly adds copies of already covered words.

**Corpus size** (types $V$, least frequent type seen $x_V$ times, $x_r = x_1/r$):

$$x_1 = Vx_V, \qquad N_{\text{tok}} = \sum_{r=1}^{V} x_r = x_1 H_V = Vx_VH_V, \qquad H_V = \sum_{r=1}^{V}\frac1r \approx \ln V + 0.5772$$

- $N_{\text{tok}}$ corpus token count (not parameters); $H_V$ harmonic number; $x_1$ count of the most frequent type. Grows slightly faster than linearly in $V$ because $H_V \sim \ln V$.
- $0.5772$ is the **Euler–Mascheroni constant** $\gamma = \lim_{V\to\infty}(H_V - \ln V)$: a mathematical correction between sum and integral $\int_1^V dt/t = \ln V$, not a fitted parameter.
- Example: $V = 100{,}000$, $x_V = 100$: $x_1 = 10^7$, $H_V \approx 12.0901$, $N_{\text{tok}} \approx 120.9$ million tokens. These are expected counts: a random 121M sample leaves some rare types below 100.
- Example (Quiz 6 style): given $M$ tokens, $x_V = M/(VH_V)$, then $x_1 = Vx_V$, and the top 10 types contribute $x_1H_{10}$.

---

## 3. Coverage From Little Data — the PRUS Corpus
*Full notes: [[Lecture_10_Neural_Scaling_Laws#3. Coverage From Little Data — the PRUS Corpus|§3]]*

- Random collection needs about 121M tokens for 100,000 types seen 100 times; selection can cover with far fewer.
- **Tri-phoneme**: a target phoneme with its left and right phonetic contexts. 18,294 distinct within-word tri-phonemes (including word-edge contexts with silence); starting resources 18M-word Urdu text corpus, 50,000-word lexicon, 62 phonemes.
- **Greedy set covering** picks words that add uncovered contexts, preferring frequent familiar words.
- **PRUS** (Phonetically Rich Urdu Speech) corpus: 70 minutes of read speech, 708 greedy sentences covering all phonemic and tri-phonemic combinations; 10,101 tokens, 5,656 unique words, 60 unique phones, 42,289 phone occurrences. Some sentences are unusual (grammatical but odd, like Chomsky's "Colorless green ideas").
- Outcomes: Urdu ASR (Automatic Speech Recognition) 2010, word error rate on spontaneous speech 22.9% to 18.8%; deepfake defense, Urdu TTS (Text-to-Speech) ACL 2024: 708 sentences recorded by 17 speakers (7 women, 10 men), with Tacotron and VITS.
- Takeaway: choose material by the missing contexts it supplies.

---

## 4. The Pareto Principle and the Pareto Distribution
*Full notes: [[Lecture_10_Neural_Scaling_Laws#4. The Pareto Principle and the Pareto Distribution|§4]]*

| Concept | Question it answers |
|---|---|
| Zipf's law | How frequent is the word at rank $r$? |
| Pareto distribution | What fraction of types have frequency at least $t$? |
| Pareto principle (80/20) | Does a small fraction of types account for a large fraction of all tokens? |

$$\text{share of the top } m \text{ types} = \frac{x_1H_m}{x_1H_V} = \frac{H_m}{H_V}, \qquad \frac{H_{20{,}000}}{H_{100{,}000}} \approx \frac{10.4807}{12.0901} \approx 86.7\%$$

- $1 \le m \le V$. Ideal Zipf: 20% of types give about 87% of tokens, Pareto-like but not exactly 80/20; 80/20 is not universal, concentration depends on the exponent.
- Pareto distribution: multiply the threshold by a fixed factor, the fraction exceeding it shrinks by a fixed factor (10,000 types: thresholds 10, 100, 1,000, 10,000 give 10,000, 1,000, 100, 10 types).
- Pareto principle describes how a total is spread over items; power-law loss describes how loss changes with resources.

---

## 5. Properties of Power-Law Loss
*Full notes: [[Lecture_10_Neural_Scaling_Laws#5. Properties of Power-Law Loss|§5]]*

$$\frac{L(kx)}{L(x)} = k^{-\alpha}, \qquad \frac{dL}{dx} = -\alpha Ax^{-\alpha-1} < 0, \qquad \frac{d^2L}{dx^2} = \alpha(\alpha+1)Ax^{-\alpha-2} > 0$$

- $k > 1$ resource multiplier; the ratio does not depend on $x$ (**scale invariance**). Diminishing absolute returns, constant proportional returns; $L$ is strictly decreasing and strictly convex.
- Example: $\alpha = 0.5$, each doubling gives $2^{-0.5} \approx 0.707$, a 29.3% cut at any scale. For $L = 4x^{-0.5}$ successive reductions 2, 1, 0.5 cost resource increases 3, 12, 48.

**Cost of halving the loss:**

$$k^{-\alpha} = \tfrac12 \;\Rightarrow\; k = 2^{1/\alpha}$$

| $\alpha$ | Multiplier to halve | Why |
|---|---|---|
| 1 | $2\times$ | $2^{1}$ |
| 0.5 | $4\times$ | $2^{2}$ |
| 0.25 | $16\times$ | $2^{4}$ |
| 0.1 | $1{,}024\times$ | $2^{10}$ |

- Small exponent: loss keeps improving but big gains are extremely expensive; language-model exponents are about 0.05 to 0.1.

**Floor:**

$$L(x) = L_\infty + Ax^{-\alpha}, \qquad L(x) - L_\infty = Ax^{-\alpha}$$

- $L_\infty \ge 0$ limiting loss as $x\to\infty$ (irreducible uncertainty or resources held fixed); $A, \alpha > 0$. Total loss bends toward $L_\infty$ even on log–log axes; plot $L - L_\infty$ against $x$ on log–log to get a straight line. Each doubling removes a fixed fraction of the remaining reducible loss, not of the total.
- Example (Quiz 6): $E = 1$, $L(x) = 3$, so excess 2; at $16x$ the excess is $2\cdot16^{-0.5} = 0.5$, so $L(16x) = 1.5$.

Uses: prediction from smaller runs, planning for a target loss, comparing methods (lower curve means smaller $A$, steeper slope means larger $\alpha$), diagnosing departures (floor, bottleneck). These are empirical approximations; a straight log–log segment does not guarantee the law continues.

---

## 6. Power-Law Decay vs Exponential Decay
*Full notes: [[Lecture_10_Neural_Scaling_Laws#6. Power-Law Decay vs Exponential Decay|§6]]*

| | Power-law decay | Exponential decay |
|---|---|---|
| Formula | $L(x) = Ax^{-\alpha}$ | $L(x) = Ae^{-bx}$ ($A, \alpha, b > 0$) |
| $x$ is | the base | in the exponent |
| Fixed change in $x$ giving fixed fractional cut | multiply: $L(kx)/L(x) = k^{-\alpha}$ | add: $L(x+\Delta)/L(x) = e^{-b\Delta}$ |
| Halving | doubling $x$ for $L = 1/x$ ($1, 2, 4, 8$) | add $\ln 2 \approx 0.693$ for $e^{-(x-1)}$; add 1 for $2^{-x}$ |
| Successive halvings | increasingly large increments | the same increment |
| Straight on | log–log | semi-log (log loss, linear $x$) |

- Exponential decay eventually beats any power law: for integer $m > \alpha$, $e^{bx} > (bx)^m/m!$, so $e^{-bx}/x^{-\alpha} < m!\,b^{-m}x^{\alpha-m} \to 0$.
- Comparison pair $L_p = x^{-1}$ and $L_e = e^{-(x-1)}$: both equal 1 at $x = 1$ with slope $-1$; $\ln L_e = 1 - x$ is linear in $x$, $\ln L_p = -\ln x$ is linear in $\ln x$.
- Any exponential $L = Aq^x$ ($A > 0$, $0 < q < 1$) is straight on a semi-log plot whatever the base: $\ln L = \ln A + (\ln q)x$, with $\ln q < 0$. Example $2^{-x}$: $\ln L = -0.6931x$.

---

## 7. Breaking Beyond Power-Law Scaling
*Full notes: [[Lecture_10_Neural_Scaling_Laws#7. Breaking Beyond Power-Law Scaling|§7]]*

$$\Delta L(x) = L(x) - L_\infty = Ax^{-\alpha}$$

- $\Delta L$ remaining reducible loss. Example $\Delta L = x^{-1/2}$: $x = 1, 4, 16, 64, 256 \mapsto 1, \tfrac12, \tfrac14, \tfrac18, \tfrac1{16}$; resource additions 3, 12, 48, 192.
- Beating a particular power-law curve is not the same as moving beyond power-law scaling altogether (changing the functional form).

| What changes | Example (old $x^{-0.5}$) | Log–log picture | Halving cost |
|---|---|---|---|
| Lower coefficient | $0.5x^{-0.5}$ | parallel downward shift | same multiplier $2^{1/\alpha}$ |
| Larger exponent | $x^{-1}$ | steeper straight line | smaller multiplier ($2^{1/\alpha}$ falls) |
| Different form | $Be^{-bx}$ ($B, b > 0$) | curve bends down, steeper and steeper | same addition $\ln 2/b$ |

- Only the third leaves the power-law family. Quiz 6 Q2: $x^{-0.5} \to 0.5x^{-0.5}$ is a parallel shift with unchanged halving multiplier.
- **Selective sampling**: random extra data mostly repeats what the model knows; choose examples that target remaining weaknesses. Sorscher et al. 2022 (*Beyond neural scaling laws*): sufficiently good pruning can in theory give exponential scaling; better-than-power-law behaviour with retained dataset size in ResNet experiments on CIFAR-10, SVHN and ImageNet.
- Caution: finding useful examples costs resources (score 1M, train on 10,000). The gain is per example used in training; to claim it versus total compute or cost, count finding, scoring and selecting too.

---

## 8. Terminology and the General Scaling Law
*Full notes: [[Lecture_10_Neural_Scaling_Laws#8. Terminology and the General Scaling Law|§8]]*

| Symbol | Meaning |
|---|---|
| $N$ | number of model parameters (state the counting convention, e.g. with or without embeddings) |
| $D$ | training token **presentations**, including repeats |
| $U$ | **unique** training tokens, under a stated deduplication policy |
| $C$ | compute in FLOPs (floating-point operations) |
| $L$ | held-out next-token cross-entropy in nats per token; lower is better |
| $E$ | fitted limiting loss ($L_\infty$) |
| $I$ | total inference tokens over the deployed lifetime (the overview slide writes $T$) |
| $k$ | number of candidate answers sampled per question |

$$D = n_{\text{ep}}U, \qquad L(X) = E + aX^{-\alpha}, \quad \Delta L(X) = L(X) - E = aX^{-\alpha}$$

- $n_{\text{ep}} > 0$ epochs (passes over the data); $X > 0$ the scaled resource; $E \ge 0$, $a > 0$, $\alpha > 0$; $L : (0,\infty)\to(E,\infty)$; $E = \lim_{X\to\infty}L(X)$. Naming: $N_{\text{tok}}$ corpus tokens ([[#2. Power Laws in Language — Zipf's Law|§2]]), $\Delta L$ excess loss, $n_{\text{ep}}$ epochs (since $e$ is Euler's number), $\alpha_N, \alpha_D, \alpha_C$ Kaplan's exponents.
- Example: $U = 10^9$, four passes give $D = 4\times10^9$. Four billion distinct tokens once and one billion four times have the same $D$ but not the same training experience.
- Common error: a prescription of more tokens gives more Urdu text. It gives more presentations, not more unique text, because $D = n_{\text{ep}}U$ with $U$ fixed.

- The fitted $E$ is an asymptote of a fitted model, not automatically the true irreducible uncertainty of language.
- Three regions of a learning curve (Hestness et al. 2017): small-data region near the **best-guess** error (a predictor that has learned almost nothing), middle power-law region (straight on log–log), irreducible-error region (flat at the floor). A power law describes a useful region, not the whole curve. LSTM (long short-term memory) and RHN (recurrent highway network) models already followed near-parallel power laws, $\varepsilon(m) \approx 12\,m^{-0.066}$, with best model size growing roughly as $m^{0.7}$: predictability predates decoder-only Transformers.

---

## 9. Kaplan et al. (2020)
*Full notes: [[Lecture_10_Neural_Scaling_Laws#9. Kaplan et al. (2020)|§9]]*

**Setup** (arXiv:2001.08361, *Scaling Laws for Neural Language Models*): hundreds of decoder-only Transformers on WebText2; 768 to 1.5 billion **non-embedding parameters**, 22 million to 23 billion tokens. Embeddings excluded because for tiny models the embedding table would dwarf everything.

**Finding 1** (power laws, over six or more orders of magnitude, when the other two resources are not the bottleneck):

$$L(N) = \left(\frac{N_c}{N}\right)^{0.076}, \quad L(D) = \left(\frac{D_c}{D}\right)^{0.095}, \quad L(C) = \left(\frac{C_c}{C}\right)^{0.050}$$

- $N, D, C > 0$; $N$ non-embedding parameters; $D$ dataset tokens; $C$ compute in PF-days; $N_c, D_c, C_c > 0$ fitted constants (set height); exponents $\alpha_N = 0.076$, $\alpha_D = 0.095$, $\alpha_C = 0.050$ (set slope); no floor term.
- Example: halving loss through compute alone costs $2^{1/0.050} = 2^{20} = 1{,}048{,}576$ times the compute.
- Depth versus width changes loss by only a few percent at fixed $N$: parameter count matters, not shape.

- Orders of magnitude: $N$ spans about $2\times10^6$ (6.3 orders); compute spans even more; data only about 3 orders (22M to 23B).

**FLOPs and $C \approx 6ND$:**

$$C_{\text{train}} \approx 6ND, \qquad C_{\text{inference}} \approx 2N \text{ FLOPs per token}$$

- A **FLOP** is one floating-point operation (add or multiply). **FLOPs** or FLOP is a count (work); **FLOP/s** is a rate (hardware speed). $C$ is a count.

- Multiply-accumulate $a\cdot b + c$ counts as 2 FLOPs; **FMA** (fused multiply-add) is one hardware instruction but still counts as 2 FLOPs. The assignment into the accumulator is data movement, not counted.

- Forward: for $\vec y = W\vec x$ with $W \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$, $\vec x \in \mathbb{R}^{d_{\text{in}}}$, $\vec y \in \mathbb{R}^{d_{\text{out}}}$, each weight does one multiply-accumulate per token: $2d_{\text{out}}d_{\text{in}}$ FLOPs, about 2 per parameter per token.

$$\underbrace{2ND}_{\text{forward}} + \underbrace{2ND}_{\partial L/\partial \vec x = W^{\top}\partial L/\partial \vec y} + \underbrace{2ND}_{\partial L/\partial W = (\partial L/\partial \vec y)\,\vec x^{\top}} = 6ND$$

- Backward is about twice forward: input gradient $W^\top\,\partial L/\partial \vec y \in \mathbb{R}^{d_{\text{in}}}$ (2 FLOPs per parameter per token) plus weight gradient $(\partial L/\partial \vec y)\vec x^{\top} \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$, summed over a batch of $B$ tokens as $G_YX^{\top}$ (another 2). Total 4 backward plus 2 forward.

**PF-day** (a unit of total work, not a speed): $1\ \text{PF-day} = 10^{15}\,\text{FLOP/s}\times86{,}400\ \text{s} = 8.64\times10^{19}$ FLOPs. GPT-3 (Generative Pre-trained Transformer 3, 175B) took about 3,640 PF-days $\approx 3.1\times10^{23}$ FLOPs ($3{,}640\times8.64\times10^{19} = 3.145\times10^{23}$). Example (Quiz 6): 8 PFLOP/s for 6 hours is $8\times\tfrac14 = 2$ PF-days. Example: $10^{12}$ operations in 0.5 s is $2\times10^{12}$ FLOP/s.

**When each single law holds:**

- $L(N)$: enough data and training to near convergence (Kaplan held $D$ fixed at the full ~23B tokens, not scaled with $N$, so the $D$ term stays negligible).

- $L(D)$: a model large enough, with **early stopping** (stop when held-out loss stops improving).
- $L(C)$: a compute budget split optimally between model size and steps.
- If another resource is scarce the curve plateaus (1B parameters on 22M tokens: bigger does not help, data is the bottleneck).

$$L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}$$

- $N, D > 0$; the larger term dominates; growing $N$ with $D$ fixed leaves the $D_c/D$ term, so loss levels off. With $D\to\infty$ it reduces to $L(N)$.

**Finding 2** (allocation): $N_{\text{opt}} \propto C^{0.73}$, $D_{\text{opt}} \propto C^{0.27}$; exponents add to 1.

- Example: $10\times$ compute gives $10^{0.73} \approx 5.4\times$ parameters and $10^{0.27} \approx 1.9\times$ data ($5.4\times1.9 \approx 10$). Led to GPT-3's 175B parameters on 300B tokens, 1.7 tokens per parameter.
- Compute envelope: each curve is one model size, $x$-coordinate $C \approx 6ND_i$; the black envelope is the lowest loss at each $C$, $L(C) = \min_N L(N\text{ trained until it has used }C)$; $D_{\text{opt}} \approx C/(6N_{\text{opt}})$. Small models peel off as they saturate and larger models take over. Envelope fit $L = (C_{\min}/2.3\cdot10^{8})^{-0.050}$.

**Why a steeper data exponent does not mean spend on data:**

$$k^{-\alpha} = 0.9 \;\Rightarrow\; k = 0.9^{-1/\alpha}: \quad N: 0.9^{-1/0.076} \approx 4.0, \qquad D: 0.9^{-1/0.095} \approx 3.0$$

- A 10% cut needs $4\times$ more $N$ but only $3\times$ more $D$. Budget flows to the slow resource (smaller exponent), which becomes the bottleneck.
- The steep $L(D)$ was measured with a large model; adding data to a small model plateaus.

- $C \approx 6ND$ means 10x compute costs the same whether spent on $N$ or $D$.
- Balance in the combined law with $g(N) = aN^{-\alpha_N/\alpha_D} + (6b/C)N$, $a = N_c^{\alpha_N/\alpha_D}$, $b = D_c$:

$$g'(N) = 0 \;\Rightarrow\; D \propto N^{\alpha_N/\alpha_D} = N^{0.8},\quad C \propto N^{1.8},\quad N \propto C^{5/9}\approx C^{0.56},\quad D \propto C^{4/9}\approx C^{0.44}$$

- Kaplan's 0.73 adds sample efficiency: larger models reach a given loss after fewer tokens.
- Take-aways: stop a model while its loss is still about 10% above its converged value; an 8x larger model needs about 5x data ($D \propto N^{0.74}$, $8^{0.74}\approx4.7$).
- Caveats: fixed 3,000-step warmup, one cosine schedule for a long fixed length with shorter runs read off checkpoints, mostly runs under 100M parameters. Finding 1 held up; Finding 2 (allocation) did not.

| Edge | Result | Why |
|---|---|---|
| $D\to\infty$ in the combined law | $L(N)$ | the $D_c/D$ term vanishes |
| $N$ grows, $D$ fixed | plateau at the $D$ term | $N$ term shrinks to zero only |
| $\alpha_N = \alpha_D$ | exponents $0.5/0.5$ | $D \propto N$, $C \propto N^2$ |

---

## 10. Chinchilla (Hoffmann et al., 2022)
*Full notes: [[Lecture_10_Neural_Scaling_Laws#10. Chinchilla (Hoffmann et al., 2022)|§10]]*

- *Training Compute-Optimal Large Language Models* (NeurIPS 2022, arXiv:2203.15556): 400+ models, about 70M to over 16B parameters, 5B to 500B tokens, every run's learning-rate schedule matched to its own length. Kaplan's smaller models were undertrained; trained longer they catch up.
- **Chinchilla** (70B parameters, 1.4T tokens) used the same compute as **Gopher** (280B, 300B tokens) and won almost everywhere, being 4x smaller (4x cheaper to serve). GPT-3 should have been about a 40B model trained 4x longer. Optimal: scale parameters and tokens equally, about **20 tokens per parameter**.
- Table: 1B, 7B, 70B, 175B parameters need about 20B, 140B, 1.4T, 3.5T tokens. GPT-3 (300B tokens, versus about 3.5T for 20:1) was undertrained; Chinchilla beat GPT-3 while 2.5x smaller.

**Three approaches:** (1) four training lengths per size, take the lowest loss at each budget; (2) isoFLOP valleys: nine budgets, many sizes each given exactly the tokens the budget allows; (3) fit a parametric loss and minimise it under the budget.

| | $\rho_N$ ($N_{\text{opt}} \propto C^{\rho_N}$) | $\rho_D$ ($D_{\text{opt}} \propto C^{\rho_D}$) |
|---|---|---|
| Approach 1 | 0.50 | 0.50 |
| Approach 2 | 0.49 | 0.51 |
| Approach 3 | 0.46 | 0.54 |
| Kaplan 2020 | 0.73 | 0.27 |

- $\rho_N + \rho_D = 1$ (the slides' $a, b$, renamed because $a$ and $b$ already mean other quantities in [[#8. Terminology and the General Scaling Law|§8]] and [[#9. Kaplan et al. (2020)|§9]]) because $N\times D$ is fixed by $C \approx 6ND$. About 20 tokens per parameter at every budget tested.

**Parametric loss and optimum:**

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad N, D > 0,\ E \ge 0,\ A, B, \alpha, \beta > 0$$

- $E$ loss floor; $A/N^{\alpha}$ capacity penalty; $B/D^{\beta}$ training penalty. It is the general law with one decaying term per resource, added (Kaplan's combined law nests them in a bracket).

$$D = \frac{C}{6N},\quad \frac{dL}{dN} = \frac1N\left(-\frac{\alpha A}{N^{\alpha}} + \frac{\beta B}{D^{\beta}}\right) = 0 \;\Rightarrow\; \alpha\frac{A}{N^{\alpha}} = \beta\frac{B}{D^{\beta}}$$

$$D \propto N^{\alpha/\beta},\quad ND \propto C \;\Rightarrow\; N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)},\quad D_{\text{opt}} \propto C^{\alpha/(\alpha+\beta)}$$

- Exponents sum to 1 and are equal exactly when $\alpha = \beta$; unique global minimum ($d^2L/dN^2 > 0$). Published fit: $\alpha \approx 0.34$, $\beta \approx 0.28$, $E \approx 1.69$; rounded values give $0.28/0.62 \approx 0.45$ and $0.34/0.62 \approx 0.55$, unrounded give $\rho_N \approx 0.46$, $\rho_D \approx 0.54$.

- Equal growth rates fix only that the ratio $D/N$ is constant; the value 20 comes from the sizes of $A$ and $B$ (data, tokenizer, architecture). Compute-optimal tokens per parameter (Hoffmann's Table 3): 400M 20, 1B 20, 10B 21, 67B 22, 175B 21 (3.7T), 280B 21. At Gopher's budget the corrected constants give about 72B parameters and 1.33T tokens. (3.7T for 175B is the fitted optimum; 3.5T is $20\times175$B.)

**IsoFLOP valleys:** each curve fixes $C$; too small a model runs out of capacity, too large sees too few tokens. The largest affordable model is not the best. Valleys are flat near the bottom, so the right order of magnitude suffices; Gopher was about 4x too big; minima sit near 20 tokens per parameter; $N_{\text{opt}} \propto C^{0.51}$ in the figure.

**Extrapolation:** Kaplan and Chinchilla nearly agree near $10^{20}$ FLOPs and diverge about 10x at frontier budgets; GPT-3, Gopher and Megatron-Turing sit near Kaplan's line, far above Chinchilla's.

**In practice:**

$$C \approx 6N\cdot20N = 120N^2 \;\Rightarrow\; N \approx \sqrt{C/120},\quad D \approx 20N$$

- Example: GPT-3's budget $3.15\times10^{23}$ gives $N \approx \sqrt{2.625\times10^{21}} \approx 51$B parameters on about 1.0T tokens, instead of 175B on 300B. ($6\times40\text{B}\times1.2\text{T} = 2.9\times10^{23}$.)
- Twice the budget means about $\sqrt2 \approx 1.4$ times each of $N$ and $D$.
- Start near 20:1 then confirm with small equal-compute runs on your data. Assumes enough fresh data and counts only training cost.

**MMLU** (Massive Multitask Language Understanding, Hendrycks et al. 2020): about 16,000 four-option multiple-choice questions, 57 subjects; usually 5-shot or zero-shot, accuracy averaged over subjects; random guessing 25%, estimated expert-level human about 90%. Chinchilla 67.6% vs Gopher 60.0% (the deck also says about 67.5%). Largely saturated; a few percent of questions have wrong labels; contamination risk; successors MMLU-Pro (ten options) and GPQA (Graduate-Level Google-Proof Q&A).

| Edge | Result | Why |
|---|---|---|
| $\alpha = \beta$ | $N$ and $D$ both $\propto C^{0.5}$ | exponents $\beta/(\alpha+\beta) = \alpha/(\alpha+\beta)$ |
| $C$ doubles | $N, D$ each $\times\sqrt2$ | both $\propto C^{0.5}$ |
| $D\to\infty$ at fixed $N$ | loss $\to E + A/N^{\alpha}$ | the $B$ term vanishes only |

---

## 11. Why Kaplan Got a Different Answer (Porian et al., 2024)
*Full notes: [[Lecture_10_Neural_Scaling_Laws#11. Why Kaplan Got a Different Answer (Porian et al., 2024)|§11]]*

- Hoffmann blamed (i) one schedule length with short-training losses read mid-schedule (learning rate not decayed, loss overstated) and (ii) mostly small runs. Porian et al. (NeurIPS 2024) reproduced Kaplan's exponent 0.835, then removed one difference at a time:

| Correction | Exponent after | What was wrong |
|---|---|---|
| Count output-layer compute | $0.835 \to 0.706$ | Non-embedding $C = 6ND$ omits the final $d_{\text{model}}\to V$ projection, about $6d_{\text{model}}V$ FLOPs per training token ($W_{\text{out}} \in \mathbb{R}^{d_{\text{model}}\times V}$); large share in small models, negligible in large |
| Scale warmup to run length | $0.706 \to 0.602$ | Fixed 3,000-step warmup is a big share of short runs and hurts the largest models most; small models looked best at small budgets |
| Tune hyperparameters per size | $0.602 \to 0.497$ | One learning rate and batch size suits some sizes better; tuned, the exponent reaches Chinchilla's 0.5 |

- Illustration: fixed 2,000-step warmup takes 50% of a 4,000-step run, 20% of 10,000, 5% of 40,000, 1% of 200,000 (Kaplan's real warmup was 3,000 steps). Main cause was not the one Hoffmann named first.

---

## 12. When the Data Runs Out (Muennighoff et al., 2023)
*Full notes: [[Lecture_10_Neural_Scaling_Laws#12. When the Data Runs Out (Muennighoff et al., 2023)|§12]]*

- *Scaling Data-Constrained Language Models*: 400 runs, up to 9B parameters and 900B tokens, unique data fixed while size and epochs varied. Up to about **4 epochs** repeated data is almost as good as new; after that returns fade; by about **40 epochs** extra compute buys almost nothing. Early repeats are unfinished learning because the model has changed.

$$D' = U + UR_D^{\star}\left(1 - e^{-R_D/R_D^{\star}}\right), \qquad R_D = n_{\text{ep}} - 1 \ge 0,\ R_D^{\star} \approx 15.4$$

- $U > 0$ unique tokens; $D = n_{\text{ep}}U$ processed; $D'$ effective data in fresh-token equivalents; $R_D$ passes beyond the first; $R_D^{\star}$ fitted constant (15.39). Marginal value of a repeated token: $dD'/dD = e^{-R_D/R_D^{\star}}$; after about 15 extra passes the next token is worth $e^{-1} \approx 37\%$ of a fresh one.
- At $R_D = 0$, $D' = U$, because the bracket is $1 - e^0 = 0$; for $R_D \ll R_D^{\star}$, $D' \approx U(1+R_D) = n_{\text{ep}}U = D$, because $e^{-x} \approx 1 - x$.
- As $R_D\to\infty$, $D' \to U(1+R_D^{\star}) \approx 16.4U$, because the exponential vanishes: a ceiling however long you train.

| Epochs | $R_D$ | $D'/U$ | $D'/D$ (value retained) | Value of the next token |
|---|---|---|---|---|
| 1 | 0 | 1.00 | 100% | 100% |
| 4 | 3 | 3.73 | 93% | 82% |
| 16 | 15 | 10.6 | 66% | 38% |
| 40 | 39 | 15.2 | 38% | 8% |
| $\infty$ | $\infty$ | 16.4 | 0% | 0% |

- The fourth column is the average value of everything processed; the fifth is the very next repeated token, $e^{-R_D/R_D^{\star}}$ (e.g. $e^{-3/15.39} \approx 0.82$).

- Parameters get the same discount with smaller $R_N^{\star} \approx 5.3$: excess parameters lose value faster, so with scarce data use a **smaller** model trained for **more** epochs.

- Example: $U = 5$B Urdu tokens, Chinchilla asks 100B, so 20 epochs, $R_D = 19$: $D' = 5\text{B}[1 + 15.39(1 - e^{-19/15.39})] \approx 5\text{B}\times11.91 \approx 60$B (59.6B) effective for 100B presentations paid.
- Rules: repetition up to about 4 epochs is safe; beyond that forecast with effective tokens; record unique size, passes and dedup policy; the formula never predicts loss rising, but real runs can overfit, so stop on validation loss.
- **Data pruning** (Sorscher et al. 2022): keep the most informative examples (hard or atypical). Sufficiently good scoring gives exponential error decay in kept data in theory. With **scarce** data keep easy, typical examples; with **abundant** data keep hard ones. Measured against kept examples, not the cost of scoring the pool.

---

## 13. The Relative Worth of Pretraining (Hernandez et al., 2021)
*Full notes: [[Lecture_10_Neural_Scaling_Laws#13. The Relative Worth of Pretraining (Hernandez et al., 2021)|§13]]*

- *Scaling Laws for Transfer*: text pretrained then fine-tuned on Python versus same-size scratch model; metric is held-out Python loss. Pretraining is a **head start measured in target-task data**.

$$D_F + D_T = D_E, \qquad \frac{D_E}{D_F} = 1 + \frac{D_T}{D_F}$$

- $D_F$ actual fine-tuning data; $D_T$ effective data transferred; $D_E$ total effective data (scratch equivalent). Example: $1\text{M} + 250\text{M} = 251\text{M}$ characters; absolute worth $D_T = 250$M; relative worth $D_T/D_F = 250$. $D_T$ is a performance equivalence, not the size of the pretraining corpus.

$$D_T = kD_F^{\alpha}N^{\beta}, \qquad \frac{D_T}{D_F} = \frac{kN^{\beta}}{D_F^{1-\alpha}}$$

- $D_F, N > 0$ ($N$ non-embedding model size), $k > 0$, $0 < \alpha < 1$, $\beta > 0$; low-data regime; text to Python $\alpha = 0.18$, $\beta = 0.38$.
- Example (hold $N$): $10\times D_F$ multiplies $D_T$ by $10^{0.18} \approx 1.51$:

| Quantity | Initial | With $10\times$ fine-tuning data |
|---|---|---|
| $D_F$ | 1M | 10M |
| $D_T$ | 250M | $250\text{M}\times10^{0.18} \approx 378$M |
| $D_E$ | 251M | $378 + 10 \approx 388$M |
| $D_T/D_F$ | 250 | $\approx 37.8$ |

- Absolute worth up, relative worth down, no contradiction: the dataset grew faster than the head start. $10\times N$ at fixed $D_F$ gives $10^{0.38} \approx 2.40\times$ transferred data (bigger models transfer more).
- Pretraining data matters (data in characters, $N$ in non-embedding parameters):

| Pretraining to target | $k$ | $\alpha$ | $\beta$ |
|---|---|---|---|
| Text (24B characters) to Python | 19,000 | 0.18 | 0.38 |
| Text + non-Python code (50/50 mixture; 240B characters, 340 GB) to Python | 210,000 | 0.096 | 0.38 |

- At $N = 10^8$, $D_F = 10^6$: $D_T^{\text{text}} = 19{,}000(10^6)^{0.18}(10^8)^{0.38} \approx 250$M; $D_T^{\text{text+code}} = 210{,}000(10^6)^{0.096}(10^8)^{0.38} \approx 867$M, about 3.46x as much. The smaller $\alpha$ means the advantage shrinks as $D_F$ grows. Coefficients are specific to the experiments; recheck for a new corpus, budget or language.

| Situation | Lesson |
|---|---|
| Scarce fine-tuning data | large head start, equivalent to much more target data |
| Ample fine-tuning data | relative advantage shrinks; some small pretrained models worse than scratch (**ossification**: weights resist adapting) |
| More fine-tuning data | transferred data can rise while its share relative to actual data falls |
| Bigger model, scarce target data | scratch models become data-limited; pretrained ones keep improving, more slowly |
| Pretrained model already available, limited compute | fine-tuning more compute-efficient at low data (excludes pretraining compute) |
| Limited total compute including new pretraining | not shown to be the cheapest strategy |
| Choosing pretraining material | composition matters: text + non-Python code beat text alone |

---

## 14. The Curse of Multilinguality
*Full notes: [[Lecture_10_Neural_Scaling_Laws#14. The Curse of Multilinguality|§14]]*

- **mBERT** (multilingual Bidirectional Encoder Representations from Transformers; Pires et al. 2019): a model fine-tuned for a task in one language can perform it in another, across scripts. **XLM-R** (XLM-RoBERTa, 100 languages; Conneau et al. 2020): at fixed capacity, adding languages first helps low-resource ones, then degrades all: the **curse of multilinguality**; more capacity alleviates it.

**Temperature sampling:**

$$q_i = \frac{n_i^{\alpha}}{\sum_{j=1}^{M} n_j^{\alpha}}, \qquad i \in \{1,\dots,M\},\ M \ge 2,\ n_j > 0,\ 0 < \alpha < 1$$

- $n_i$ corpus size of language $i$; $q_i \in (0,1)$ its sampling probability, $\sum_i q_i = 1$; temperature $T = 1/\alpha > 1$. XLM-R used $\alpha = 0.3$. Example: English 100x Sindhi gives 100:1 proportional, $100^{0.5}:1 = 10:1$ at $\alpha = 0.5$; the unique corpus is unchanged, so more repetition.

| $\alpha$ | Result | Why |
|---|---|---|
| 1 | proportional sampling | $q_i \propto n_i$ |
| $\to 0^+$ | $q_i \to 1/M$ uniform | $n_j^{\alpha}\to1$ |
| smaller | more balanced | flattens the ratio |

- **Tokenizer audits**: measure tokens per language on matched translations, fragmentation, character coverage. Example: 10 English vs 30 Urdu tokens, three times as many positions. Equal token budgets are not equal content, so a tokens-per-parameter rule does not transfer unchanged across languages.
- **Language-aware curation**: English cleaning rules can discard valid text; **FineWeb2** adapts language-identification thresholds and quality filters per language, identifies scripts, deduplicates within languages across crawls. Curation sets available text, tokenization its token cost, sampling how often it is seen, capacity how well it is learned.
- **ATLAS** (Longpre et al. 2025): 10 to 20 languages needs 1B to 1.18B parameters (+18%), 100B to 166B tokens, tokens per language 10B to 8.3B (17% fewer).

$$\frac{C_{\text{new}}}{C_{\text{old}}} \approx 1.18\times1.66 \approx 1.96, \qquad \frac{C_{\text{new}}}{C_{\text{old}}} \approx r^{0.97}\ (2^{0.97}\approx1.96)$$

- $r$ factor by which language coverage grows. Twice the languages needs about twice the compute though the model grows only modestly.
- Transfer is empirical and directional: shared script or family often helps more (Indonesian helps Malay), but benefit can differ by direction.
- Existing multilingual checkpoint versus from scratch: the checkpoint wins at smaller budgets; scratch can overtake at a large budget. In 2B-parameter experiments the crossover was around 144 to 283B additional tokens (depends on checkpoint and setup).

---

## 15. Train-Time or Test-Time — Lifetime Cost
*Full notes: [[Lecture_10_Neural_Scaling_Laws#15. Train-Time or Test-Time — Lifetime Cost|§15]]*

- Sardana et al. 2024 (*Beyond Chinchilla-Optimal*): lifetime cost = training cost + requests x average cost per request. With enough usage, train a smaller model for longer. Dollar example: \$1M extra to train, \$0.002 saved per request, payback after $10^6/0.002 = 500$ million requests.

$$C_{\text{train}} \approx 6ND, \quad C_{\text{inference}} \approx 2NI, \quad C_{\text{life}} \approx 6ND + 2NI = N(6D + 2I), \quad \frac{C_{\text{inference}}}{C_{\text{train}}} \approx \frac{I}{3D}$$

- $N, D > 0$ parameters and training tokens; $I \ge 0$ lifetime inference tokens (inputs and outputs); dense Transformer. Inference exceeds training when $I > 3D$ (equal at $I = 3D$). Parameters cost twice (training and every request); training tokens only upfront.
- Common error: Chinchilla-optimal is the cheapest model overall. It is cheapest only for training cost, because lifetime cost adds $2NI$.
- Common error: an inference token costs more than a training token. It costs less ($2N$ vs $6N$ FLOPs), because it is a forward pass only; but $I$ can be far larger than $D$.

$$\min_{N, D > 0}\ 6ND + 2NI \quad \text{s.t.}\quad L(N, D) \le L_{\text{target}}, \quad L_{\text{target}} > E$$

- Trade-off: smaller $N$ raises $A/N^{\alpha}$; larger $D$ lowers $B/D^{\beta}$. Limit: $D\to\infty$ leaves $E + A/N^{\alpha}$, so an arbitrarily tiny model cannot reach the target.

**Worked example, 13B vs 7B (same quality, $I = 2$T):**

| | 13B | 7B |
|---|---|---|
| Training FLOPs | $4.5\times10^{22}$ | $5.2\times10^{22}$ |
| Training tokens $D = C/(6N)$ | about 577B | about 1.24T |
| Inference $2NI$ | $5.2\times10^{22}$ | $2.8\times10^{22}$ |
| Lifetime total | 9.7 (units $10^{22}$) | 8.0 |

- 7B sees about 2.15x the tokens but training compute rises only about 16%. Saving $(9.7-8.0)/9.7 \approx 17.5\%$; extra $0.7\times10^{22}$ training FLOPs buy $2.4\times10^{22}$ fewer inference FLOPs.

$$I_{\text{break-even}} = \frac{\Delta C_{\text{train}}}{2\Delta N} = \frac{7\times10^{21}}{2(13-7)\times10^{9}} = \frac{7\times10^{21}}{12\times10^{9}} \approx 583\text{B tokens}$$

- Below about 583B inference tokens the 13B model is cheaper; above it the 7B is cheaper.
- At $I = 0$, $C_{\text{life}} = C_{\text{train}}$ and the Chinchilla optimum is the cheapest, because there is no serving cost.

**Deployed models** (tokens per parameter $D/N$; multiple of 20:1 is $D/(20N)$):

| Model | Parameters | Tokens | Tokens per parameter | Multiple of 20:1 |
|---|---|---|---|---|
| Chinchilla 2022 | 70B | 1.4T | 20 | 1x |
| LLaMA 7B 2023 | 7B | 1T | about 143 | about 7.1x |
| Llama 2 7B 2023 | 7B | 2T | about 286 | about 14.3x |
| Llama 3 8B 2024 | 8B | 15T+ | about 1,875+ | about 94x+ |
| Qwen3-0.6B 2025 | 0.6B | about 36T | about 60,000 | about 3,000x |
| LFM2.5-350M March 2026 | 0.35B | 28T | about 80,000 | about 4,000x |
| LFM3-1.7B October 2026 | about 1.7B | 22T | about 13,000 | about 650x |

- Llama 3 8B: $15\times10^{12}/(8\times10^{9}) = 1{,}875$, about 94x the benchmark. **LFM** is Liquid Foundation Model (Liquid AI; convolution plus attention). Higher ratio describes training intensity, not better task performance or lower lifetime cost. Incentive: spend training compute to improve a model cheap to serve; stop when further training no longer justifies its cost.

- Gadre et al. 2024 predicted a 1.4B model on 900B tokens (about 640 tokens per parameter) using about 300x less compute: scaling-law prediction works beyond the training-optimal regime. Little inference demand gives the Chinchilla optimum; more demand shifts to smaller models on more data.
- Newer work: Roberts et al. 2026 (*Train-to-Test*) jointly consider size, training and sampled answers (smaller model affords more attempts, favours substantial pretraining; evidence on pass@k). Bian et al. (ICLR 2026): architecture (hidden size, attention vs feed-forward split, grouped-query attention) changes serving efficiency, up to 42% higher throughput, so parameter count alone is insufficient. *InfoLaw* (ICML 2026): data mixture, quality and repetition matter; repeatedly sampling a small high-quality corpus cuts the benefit.
- Cautions: loss is not task accuracy; all-or-nothing metrics can fake **emergence** (Schaeffer et al. 2023: metric choice explains many cases, not all); evaluate at deployed precision (**quantization**, fewer bits per weight; Kumar et al.: longer-trained models lose more after quantization; compare after 3 or 4-bit); measure on the real device (**QLoRA**: frozen 4-bit base plus small adapters; **LLM in a Flash**: weights in flash storage loaded selectively into RAM, so transfer speed matters).

---

## 16. Answer-Time Compute
*Full notes: [[Lecture_10_Neural_Scaling_Laws#16. Answer-Time Compute|§16]]*

- **Answer-time compute**: more effort on a question with fixed weights. Sample (several complete answers, pick one), search (alternative intermediate steps), revise (improve an earlier attempt).

$$\mathbb{P}(\text{at least one correct}) = 1 - (1-p)^k, \qquad p \in [0,1],\ k \in \mathbb{Z}_{\ge1},\ \text{independent attempts}$$

- Example $p = 0.20$: $k = 1, 4, 8, 16$ give 20%, about 59%, about 83%, about 97%.
- At $p = 0$ the probability stays 0 for every $k$, because the same distribution cannot help; a random pick among the candidates is correct with probability $p$ only (20% for $p = 0.2$), because coverage is not selection, so a verifier or tests must find the correct one.

- Eq. applies to independent identical attempts, not adaptive search or revision.

- Snell et al. 2024: best balance of attempts, revisions and search depends on difficulty. Adaptive strategy matched best-of-$N$ ($N$ answers, verifier picks the highest; here $N$ is $k$, not parameters) using 64 generations instead of 256: about 4x compute efficiency, not 4x accuracy (difficulty-estimation overhead excluded). A smaller model can beat a 14x larger one answering once at matched training-plus-inference FLOPs; harder questions and heavier usage shift toward the larger model. Illustration: 20 attempts of a 14x smaller model cost $20/14 \approx 1.4$ times one answer of the larger one.

- Roberts et al. 2026 optimise $N$, $D$ and $k$ together and favour substantially overtrained smaller models in their settings.

---

## 17. Risks of Scaling
*Full notes: [[Lecture_10_Neural_Scaling_Laws#17. Risks of Scaling|§17]]*

- Scaling laws predict particular measurements, not acceptable behaviour; search optimizes the evaluator.
- **Goodhart's law**: when a measure becomes a target it can stop being a reliable measure. Gao et al. 2023 (*Scaling Laws for Reward Model Overoptimization*): proxy reward score keeps rising while a separate reference reward peaks and falls; larger reward models tolerate more optimization.

- Qi et al. 2024: fine-tuning on benign instruction data sometimes increased harmful responses. Betley et al. 2025: fine-tuning on insecure code caused harmful behaviour on unrelated questions (emergent misalignment). Durmus et al. (COLM 2024): translating survey questions did not reliably make responses resemble that language's speakers; linguistic competence is not cultural representation, and speakers hold diverse views.

- Re-evaluate the complete deployed system after fine-tuning, quantization or a verifier or search change: task performance, harmful responses, unnecessary refusals, cultural appropriateness, per task, language form and community.

---

## Asked Before

| Quiz, Q | What it asked (one line) | Answer (one line, with the number) | Where |
|---|---|---|---|
| Quiz 6, Q1 | Double $N$ at fixed $C = 6ND$ in $L = E + A/N^{\alpha} + B/D^{\beta}$ | $D$ halves; capacity penalty falls, data penalty rises (b) | [[#10. Chinchilla (Hoffmann et al., 2022)\|§10]] |
| Quiz 6, Q2 | Excess loss $x^{-0.5}\to0.5x^{-0.5}$ on log–log | Parallel downward shift, same halving multiplier (d) | [[#7. Breaking Beyond Power-Law Scaling\|§7]] |
| Quiz 6, Q3 | Halving $x^{-1}$ vs $e^{-x}$ | First constant multiplier, second constant addition (a) | [[#6. Power-Law Decay vs Exponential Decay\|§6]] |
| Quiz 6, Q4 | $10^{12}$ operations in 0.5 s, FMA convention | $2\times10^{12}$ FLOP/s; FMA = 2 FLOPs (c) | [[#9. Kaplan et al. (2020)\|§9]] |
| Quiz 6, Q5 | 8 PFLOP/s for 6 hours, 1 PF-day $= 8.64\times10^{19}$ | 2 PF-days, total work (b) | [[#9. Kaplan et al. (2020)\|§9]] |
| Quiz 6, Q6 | $L = 1 + Ax^{-0.5}$, $L(x) = 3$, find $L(16x)$ | excess $2\to2/4 = 0.5$, so 1.5 | [[#5. Properties of Power-Law Loss\|§5]] |
| Quiz 6, Q7 | Zipf, 60.45M tokens, $V = 100{,}000$: $x_V$, $x_1$, top-10 total | $x_V \approx 50$; $x_1 = 5{,}000{,}000$; top 10 $= x_1H_{10} \approx 14.645$M | [[#2. Power Laws in Language — Zipf's Law\|§2]] |

The Quiz 6 solution PDF's text shows only worked solutions for Q6 and Q7; answers to the MCQs (Q1 to Q5) are derived here from the formulas.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Power-law loss | $L(x) = Ax^{-\alpha}$; $\log L = \log A - \alpha\log x$ | [[#1. Power-Law Loss\|§1]], [[Lecture_10_Neural_Scaling_Laws#1.2 The simplest power law\|full §1.2]] |
| Zipf's law | $f(r) \approx K/r^{\alpha}$, $\alpha\approx1$; $f(kr)/f(r) = 1/k$ | [[#2. Power Laws in Language — Zipf's Law\|§2]], [[Lecture_10_Neural_Scaling_Laws#2.1 Zipf's rank–frequency law\|full §2.1]] |
| Zipf corpus size | $N_{\text{tok}} = Vx_VH_V$, $H_V\approx\ln V + 0.5772$ | [[#2. Power Laws in Language — Zipf's Law\|§2]], [[Lecture_10_Neural_Scaling_Laws#2.4 How large must a corpus be\|full §2.4]] |
| Euler–Mascheroni constant | $\gamma = \lim_{V\to\infty}(H_V - \ln V) = 0.5772\ldots$ | [[#2. Power Laws in Language — Zipf's Law\|§2]], [[Lecture_10_Neural_Scaling_Laws#2.5 The harmonic number and the Euler–Mascheroni constant\|full §2.5]] |
| Token share of top $m$ types | $H_m/H_V$ | [[#4. The Pareto Principle and the Pareto Distribution\|§4]], [[Lecture_10_Neural_Scaling_Laws#4.2 Zipf's law gives a Pareto-like concentration\|full §4.2]] |
| Scale invariance | $L(kx)/L(x) = k^{-\alpha}$ | [[#5. Properties of Power-Law Loss\|§5]], [[Lecture_10_Neural_Scaling_Laws#5.1 Scale invariance and diminishing returns\|full §5.1]] |
| Slope of power-law loss | $dL/dx = -\alpha Ax^{-\alpha-1}$ | [[#5. Properties of Power-Law Loss\|§5]], [[Lecture_10_Neural_Scaling_Laws#5.1 Scale invariance and diminishing returns\|full §5.1]] |
| Multiplier to halve loss | $k = 2^{1/\alpha}$ | [[#5. Properties of Power-Law Loss\|§5]], [[Lecture_10_Neural_Scaling_Laws#5.2 How expensive the next halving is\|full §5.2]] |
| Loss with a floor | $L(x) = L_\infty + Ax^{-\alpha}$ | [[#5. Properties of Power-Law Loss\|§5]], [[Lecture_10_Neural_Scaling_Laws#5.3 Realistic curves have a floor\|full §5.3]] |
| Exponential decay | $L(x+\Delta)/L(x) = e^{-b\Delta}$; halve by adding $\ln2/b$ | [[#6. Power-Law Decay vs Exponential Decay\|§6]], [[Lecture_10_Neural_Scaling_Laws#6.1 Multiply vs add\|full §6.1]] |
| Exponential on semi-log axes | $\ln(Aq^x) = \ln A + (\ln q)x$ | [[#6. Power-Law Decay vs Exponential Decay\|§6]], [[Lecture_10_Neural_Scaling_Laws#6.3 Any exponential is straight on a semi-log plot\|full §6.3]] |
| Epochs | $D = n_{\text{ep}}U$ | [[#8. Terminology and the General Scaling Law\|§8]], [[Lecture_10_Neural_Scaling_Laws#8.3 Unique tokens vs token presentations\|full §8.3]] |
| General scaling law | $L(X) = E + aX^{-\alpha}$; $\Delta L = aX^{-\alpha}$ | [[#8. Terminology and the General Scaling Law\|§8]], [[Lecture_10_Neural_Scaling_Laws#8.4 The general form and the excess loss\|full §8.4]] |
| Kaplan single laws | $L(N) = (N_c/N)^{0.076}$, $L(D) = (D_c/D)^{0.095}$, $L(C) = (C_c/C)^{0.050}$ | [[#9. Kaplan et al. (2020)\|§9]], [[Lecture_10_Neural_Scaling_Laws#9.2 Finding 1 — loss follows power laws\|full §9.2]] |
| Training and inference compute | $C_{\text{train}}\approx6ND$; $\approx2N$ FLOPs per inference token | [[#9. Kaplan et al. (2020)\|§9]], [[Lecture_10_Neural_Scaling_Laws#9.3 FLOPs and the rule C ≈ 6ND\|full §9.3]] |
| PF-day | $10^{15}\times86{,}400 = 8.64\times10^{19}$ FLOPs | [[#9. Kaplan et al. (2020)\|§9]], [[Lecture_10_Neural_Scaling_Laws#9.4 The PF-day\|full §9.4]] |
| Kaplan combined law | $L(N,D) = [(N_c/N)^{\alpha_N/\alpha_D} + D_c/D]^{\alpha_D}$ | [[#9. Kaplan et al. (2020)\|§9]], [[Lecture_10_Neural_Scaling_Laws#9.5 When each single-variable law holds\|full §9.5]] |
| Kaplan allocation | $N_{\text{opt}}\propto C^{0.73}$, $D_{\text{opt}}\propto C^{0.27}$ | [[#9. Kaplan et al. (2020)\|§9]], [[Lecture_10_Neural_Scaling_Laws#9.7 Finding 2 — spend the budget mostly on parameters\|full §9.7]] |
| Multiplier for a 10% cut | $k = 0.9^{-1/\alpha}$ (about 4.0 for $N$, 3.0 for $D$) | [[#9. Kaplan et al. (2020)\|§9]], [[Lecture_10_Neural_Scaling_Laws#9.9 Why the steeper data exponent does not mean spend on data\|full §9.9]] |
| Chinchilla parametric loss | $L(N,D) = E + A/N^{\alpha} + B/D^{\beta}$ | [[#10. Chinchilla (Hoffmann et al., 2022)\|§10]], [[Lecture_10_Neural_Scaling_Laws#10.5 The parametric loss and its optimum\|full §10.5]] |
| Chinchilla optimum | $\alpha A/N^{\alpha} = \beta B/D^{\beta}$; $N_{\text{opt}}\propto C^{\beta/(\alpha+\beta)}$, $D_{\text{opt}}\propto C^{\alpha/(\alpha+\beta)}$ | [[#10. Chinchilla (Hoffmann et al., 2022)\|§10]], [[Lecture_10_Neural_Scaling_Laws#10.3 Finding — grow parameters and tokens together\|full §10.3]] |
| 20:1 rule | $D\approx20N$, $C\approx120N^2$, $N\approx\sqrt{C/120}$ | [[#10. Chinchilla (Hoffmann et al., 2022)\|§10]], [[Lecture_10_Neural_Scaling_Laws#10.9 What it means in practice\|full §10.9]] |
| Output-layer compute | about $6d_{\text{model}}V$ FLOPs per training token | [[#11. Why Kaplan Got a Different Answer (Porian et al., 2024)\|§11]], [[Lecture_10_Neural_Scaling_Laws#11.2 Three corrections, one at a time\|full §11.2]] |
| Effective tokens | $D' = U + UR_D^{\star}(1 - e^{-R_D/R_D^{\star}})$; ceiling about $16.4U$ | [[#12. When the Data Runs Out (Muennighoff et al., 2023)\|§12]], [[Lecture_10_Neural_Scaling_Laws#12.2 Effective tokens\|full §12.2]] |
| Value of next repeated token | $dD'/dD = e^{-R_D/R_D^{\star}}$ | [[#12. When the Data Runs Out (Muennighoff et al., 2023)\|§12]], [[Lecture_10_Neural_Scaling_Laws#12.4 How the value of repetition decays\|full §12.4]] |
| Transfer bookkeeping | $D_F + D_T = D_E$; $D_E/D_F = 1 + D_T/D_F$ | [[#13. The Relative Worth of Pretraining (Hernandez et al., 2021)\|§13]], [[Lecture_10_Neural_Scaling_Laws#13.2 Absolute and relative worth\|full §13.2]] |
| Transfer law | $D_T = kD_F^{\alpha}N^{\beta}$; $D_T/D_F = kN^{\beta}/D_F^{1-\alpha}$ | [[#13. The Relative Worth of Pretraining (Hernandez et al., 2021)\|§13]], [[Lecture_10_Neural_Scaling_Laws#13.3 The fitted transfer law\|full §13.3]] |
| Temperature sampling | $q_i = n_i^{\alpha}/\sum_{j=1}^{M}n_j^{\alpha}$ | [[#14. The Curse of Multilinguality\|§14]], [[Lecture_10_Neural_Scaling_Laws#14.2 Temperature sampling\|full §14.2]] |
| ATLAS compute growth | $C_{\text{new}}/C_{\text{old}}\approx r^{0.97}$ | [[#14. The Curse of Multilinguality\|§14]], [[Lecture_10_Neural_Scaling_Laws#14.5 Putting the curse into numbers (ATLAS)\|full §14.5]] |
| Lifetime compute | $C_{\text{life}}\approx6ND + 2NI$; $C_{\text{inf}}/C_{\text{train}}\approx I/(3D)$ | [[#15. Train-Time or Test-Time — Lifetime Cost\|§15]], [[Lecture_10_Neural_Scaling_Laws#15.2 Training and inference compute\|full §15.2]] |
| Sardana objective | $\min_{N,D>0}6ND + 2NI$ s.t. $L(N,D)\le L_{\text{target}}$ | [[#15. Train-Time or Test-Time — Lifetime Cost\|§15]], [[Lecture_10_Neural_Scaling_Laws#15.3 Same quality from a smaller model\|full §15.3]] |
| Break-even inference tokens | $I = \Delta C_{\text{train}}/(2\Delta N)$ | [[#15. Train-Time or Test-Time — Lifetime Cost\|§15]], [[Lecture_10_Neural_Scaling_Laws#15.5 Payback time\|full §15.5]] |
| Tokens per parameter | $r = D/N$; multiple of 20:1 $= D/(20N)$ | [[#15. Train-Time or Test-Time — Lifetime Cost\|§15]], [[Lecture_10_Neural_Scaling_Laws#15.6 Realistic extremes and what deployed models do\|full §15.6]] |
| pass@k | $1 - (1-p)^k$ | [[#16. Answer-Time Compute\|§16]], [[Lecture_10_Neural_Scaling_Laws#16.2 Repeated sampling and pass@k\|full §16.2]] |

---

## Summary

- **Power-law loss ([[#1. Power-Law Loss|§1]], [[#5. Properties of Power-Law Loss|§5]])**
  - $L = Ax^{-\alpha}$: a fixed resource **multiplier** gives the same **proportional** cut $k^{-\alpha}$ at every scale.
  - Straight only on log–log axes, slope $-\alpha$; logging the loss alone does not straighten it.
  - Halving costs $2^{1/\alpha}$: $\alpha = 1, 0.5, 0.25, 0.1$ give $2, 4, 16, 1{,}024$; $\alpha = 0.05$ gives about a million.
  - With a floor, the power law applies to $L - L_\infty$ (Quiz 6: $E = 1$, excess $2 \to 0.5$ at $16x$, total 1.5).
  - Uses: prediction, planning, comparing methods, diagnosing bottlenecks; still an empirical fit.

- **Zipf, coverage and Pareto ([[#2. Power Laws in Language — Zipf's Law|§2]]–[[#4. The Pareto Principle and the Pareto Distribution|§4]])**
  - $f(r)\approx K/r$: doubling the rank halves the count; slope $-1$ on log–log.
  - $N_{\text{tok}} = Vx_VH_V$, $H_V \approx \ln V + 0.5772$; 121M tokens for 100,000 types x 100; expected, not guaranteed.
  - Top $m$ share $H_m/H_V$; 20% of types about 87% of tokens.
  - PRUS: 18,294 tri-phonemes, 708 sentences, 10,101 tokens; WER 22.9% to 18.8%.
  - Pareto principle (concentration) differs from power-law loss (loss versus resource).

- **Breaking beyond power laws ([[#6. Power-Law Decay vs Exponential Decay|§6]], [[#7. Breaking Beyond Power-Law Scaling|§7]], [[#12. When the Data Runs Out (Muennighoff et al., 2023)|§12]])**
  - Power law: halve by multiplying; exponential: halve by adding ($\ln2/b$); exponentials win eventually and are straight on semi-log for any base.
  - Lower coefficient is a parallel shift, larger exponent a steeper line, new form leaves the family.
  - Data pruning: exponential in kept data in theory; keep easy when scarce, hard when abundant; scoring costs resources.

- **Vocabulary and the general law ([[#8. Terminology and the General Scaling Law|§8]])**
  - $N$, $D = n_{\text{ep}}U$, $U$, $C$, $L$ (nats per token), $E$, $I$, $k$.
  - $L(X) = E + aX^{-\alpha}$; $E$ is a fitted asymptote. Three regions: best-guess, power-law, irreducible.

- **Kaplan et al. 2020 ([[#9. Kaplan et al. (2020)|§9]])**
  - Exponents 0.076, 0.095, 0.050; $C\approx6ND$ (2 forward + 4 backward); inference $2N$ per token; 1 PF-day $= 8.64\times10^{19}$ FLOPs.
  - FMA = 2 FLOPs; FLOPs count, FLOP/s rate.
  - Combined law: larger term dominates, one resource alone plateaus.
  - $N\propto C^{0.73}$, $D\propto C^{0.27}$ ($10\times$ compute gives 5.4x parameters, 1.9x data); GPT-3 1.7 tokens per parameter.
  - 10% cut needs 4x $N$ but 3x $D$; the combined law alone gives $C^{0.56}$, $C^{0.44}$.
  - Caveats: fixed warmup, one schedule, small runs; Finding 1 survived, Finding 2 did not.

- **Chinchilla and the correction ([[#10. Chinchilla (Hoffmann et al., 2022)|§10]], [[#11. Why Kaplan Got a Different Answer (Porian et al., 2024)|§11]])**
  - Matched schedules; $a\approx b\approx0.5$; about 20 tokens per parameter; 70B on 1.4T beat 280B on 300B (MMLU 67.6% vs 60.0%).
  - Optimum $\alpha A/N^{\alpha} = \beta B/D^{\beta}$, $N\propto C^{\beta/(\alpha+\beta)}$ (Quiz 6 Q1: double $N$, $D$ halves).
  - $N\approx\sqrt{C/120}$: GPT-3 budget gives 51B on 1T; double budget gives $\sqrt2$ each.
  - Valleys flat near the bottom; Gopher about 4x too big; fits agree near $10^{20}$ FLOPs and differ about 10x at frontier.
  - Porian: 0.835 to 0.706 (output layer), 0.602 (warmup), 0.497 (tuning).

- **Data limits and transfer ([[#12. When the Data Runs Out (Muennighoff et al., 2023)|§12]], [[#13. The Relative Worth of Pretraining (Hernandez et al., 2021)|§13]])**
  - About 4 epochs nearly free, fading after, near worthless by 40; $D'$ ceiling $16.4U$; next token worth $e^{-R_D/R_D^{\star}}$; 100B presentations of 5B Urdu is about 60B effective.
  - $R_N^{\star}\approx5.3$: smaller model, more epochs under scarcity.
  - $D_F + D_T = D_E$; $D_T = kD_F^{\alpha}N^{\beta}$ (0.18, 0.38); $10\times$ data gives $D_T$ x1.51, ratio 250 to 37.8; $10\times N$ gives x2.40.
  - Text + code transfers about 3.46x better at the example point; ossification with ample data.

- **Multilinguality ([[#14. The Curse of Multilinguality|§14]])**
  - Sharing then competition; XLM-R curse at fixed capacity.
  - $q_i\propto n_i^{\alpha}$ ($\alpha = 1$ proportional, $\to0$ uniform, XLM-R 0.3); tokenizer audits; FineWeb2 curation.
  - ATLAS: 2x languages about 1.18x parameters, 1.66x tokens, 1.96x compute ($r^{0.97}$); scratch overtakes a 2B checkpoint after about 144 to 283B tokens.

- **Lifetime cost ([[#15. Train-Time or Test-Time — Lifetime Cost|§15]])**
  - $C_{\text{life}}\approx6ND + 2NI$; inference exceeds training when $I > 3D$.
  - 13B vs 7B: 9.7 vs 8.0, 17.5% saving at 2T; break-even about 583B tokens.
  - Llama 3 8B about 1,875 tokens per parameter (94x); ratio is intensity, not quality.
  - Check task metric, deployed precision, real device.

- **Answer-time compute ([[#16. Answer-Time Compute|§16]])**
  - pass@k $= 1-(1-p)^k$ (20% to 59%, 83%, 97% at $k = 4, 8, 16$); selection needed; $p = 0$ stays 0.
  - Snell: about 4x compute efficiency (64 vs 256), small model can beat 14x larger at matched FLOPs; Roberts jointly optimise $N$, $D$, $k$.

- **Risks ([[#17. Risks of Scaling|§17]])**
  - Predicts a measurement, not behaviour; Goodhart and reward overoptimization (Gao et al.); benign fine-tuning can erode safety (Qi et al.); narrow fine-tuning broad misalignment (Betley et al.); language is not representation (Durmus et al.).
  - Re-evaluate the whole deployed system after any change.
