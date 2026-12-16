---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
  - "[[022-Evaluation-and-Benchmarks.pdf]]"
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_12_Evaluation_and_Benchmarks]] · ← [[Lecture_11_Inference_Time_Improvements_Part1_Cheatsheet]] · → [[Lecture_13_LLM_Agents_Cheatsheet]]
%% nav:end %%

# Lecture 12 — Evaluation and Benchmarks, Part 1 (Cheatsheet)

*Final-exam review sheet for [[Lecture_12_Evaluation_and_Benchmarks|Lecture 12]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. The Evaluation Question (three kinds of failure, three-lecture arc, notation and percentage points)
- 2. What Are We Evaluating (metric, benchmark, protocol, model vs system, validity vs reliability, five questions)
- 3. Perplexity (average surprise, geometric mean, log form and cross-entropy, context and reporting, reference points, limits)
- 4. The Similarity Ladder (reference and candidate, BLEU, clipping and brevity penalty, ROUGE and ROUGE-L, BERTScore, COMET, meta-evaluation and Kendall's $\tau$, limits)
- 5. Objective Correctness (exact match and normalization, execution-based scoring, pass@$k$ and unbiased estimator, limits)
- 6. Human Evaluation (absolute rating vs pairwise comparison, rubrics, Cohen's $\kappa$, Landis–Koch bands, limits)
- 7. LLM-as-Judge (pointwise/pairwise judging, human validation, six judge biases and remedies, limits)
- 8. Factuality and Calibration (atomic-claim factual precision, four confidence sources, expected calibration error, abstention, limits)
- 9. The Life Cycle of a Benchmark (MMLU/GSM8K/HumanEval, five stages, hidden vs open vs live benchmarks, canary strings, ceiling behaviour)
- 10. How Scores Mislead (six failure modes, contamination, Goodhart's law, standard error, 95% Wald CI, SE vs SD, required benchmark size, paired $z$ and exact binomial test, other noise)

## Concept Map

![[02 - Attachments/CS5326_L12_concept_map.svg|850]]

*A funnel from evaluation vocabulary to a chain of scoring tools (perplexity, similarity ladder, objective correctness, human evaluation, LLM-as-judge, factuality and calibration), then up to benchmark life cycles and statistical tests for reading scores with suspicion.*

---

## 1. The Evaluation Question
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#1. The Evaluation Question|§1]]*

- Core question: **what evidence convinces us that a model or agent works well and is safe to deploy?**
- **Three distinct failures** needing three kinds of evidence: (1) a **fluent answer that is wrong**, (2) a **correct answer that was memorized**, (3) a **harmful answer** produced under adversarial pressure.
- **Three-part module**: Part 1 (this lecture) covers scoring one output, benchmarks, and how numbers mislead; Part 2 covers leaderboards, RAG (retrieval-augmented generation) pipelines, and agents; Part 3 covers adversarial attacks, red teaming, and defences.
- **Percentage point ("point")**: plain difference between two percentages (88% to 90% is a gain of **2 points**, not the 2.3% relative change).

---

## 2. What Are We Evaluating
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#2. What Are We Evaluating|§2]]*

- **Four things hidden inside one reported score** (e.g. "92% on HumanEval"): metric, benchmark, protocol, and model-vs-system; changing any one changes the number.

| Term | Definition | In "92% on HumanEval" |
|---|---|---|
| **Metric** | Rule turning one or more outputs into a number | Share of problems whose generated code passes all unit tests |
| **Benchmark** | Fixed collection of tasks together with a metric | 164 Python problems with hidden unit tests |
| **Protocol** | Everything else about how the test ran: prompt wording, examples, attempt count, tools, compute budget | 1 attempt vs 10 attempts, plain prompt vs few-shot |
| **Model vs System** | **Model** = neural network alone; **System** = model plus retrieval, tools (calculator/interpreter), and control loop | A model with a calculator beating one without tells you about the calculator, not the model |

- **Never omit the protocol**: a model with single-attempt accuracy $p = 0.30$ scores **30%** at 1 attempt and **97%** at 10 attempts on the same benchmark and metric.
- Common error: two scores on the same benchmark do not compare two models fairly unless the protocol and system wrapper match, because changing attempts, prompts or attached tools moves the score without changing the model.
- **Every score is a proxy** (something easy to measure standing in for what we truly care about):
  - **Validity**: whether the proxy tracks what we actually care about (**cannot be computed**, must be argued with evidence).
  - **Reliability**: whether repeating the test gives roughly the same number.
- Example: a bathroom scale always reading 2 kg too high is **reliable and not valid**; a scale jumping randomly around true weight is **neither**.
- Common error: high precision or repeatability does not prove a score is valid, because repeating a biased test reveals reliability, never validity.
- **Five questions before trusting a number**: (1) What was the metric? (2) What was the benchmark? (3) What was the protocol? (4) Was it a model or a system? (5) Is this score a good proxy for what I care about?

---

## 3. Perplexity
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#3. Perplexity|§3]]*

- **Perplexity (PPL)** measures **average surprise** (lower is better): $\operatorname{PPL} = 20$ means the model is as uncertain as choosing among 20 equally likely tokens at every step; a loss of $3.0$ nats/token gives $\operatorname{PPL} = e^3 \approx 20.1$.
- A certain model ($p_i = 1$ for all $i$) has $\operatorname{PPL} = 1$, because $H_{\text{nat}} = 0$ and $e^0 = 1$.
- A uniform model ($p_i = 1/\lvert \mathcal{V} \rvert$, e.g. $50{,}000$) has $\operatorname{PPL} = \lvert \mathcal{V} \rvert$, because it is equivalent to choosing uniformly among all $\lvert \mathcal{V} \rvert$ tokens.

$$P(x_1, \dots, x_n) = \prod_{i=1}^{n} p(x_i \mid x_{<i}), \qquad \operatorname{PPL} = \left(\prod_{i=1}^{n} p_i\right)^{-1/n} = \exp\!\left(-\frac{1}{n}\sum_{i=1}^{n}\ln p_i\right) = e^{H_{\text{nat}}} = 2^{H_{\text{bit}}}$$

$x_i \in \mathcal{V}$ true token at position $i \in \{1, \dots, n\}$, $n \in \mathbb{Z}_{\ge 1}$ sequence length in tokens, $p_i = p(x_i \mid x_{<i}) \in (0, 1]$ predicted probability of $x_i$, $H_{\text{nat}} = -\frac{1}{n}\sum_{i=1}^n \ln p_i$ cross-entropy in nats/token, $H_{\text{bit}} = H_{\text{nat}}/\ln 2$ in bits/token.

$$\begin{aligned}
\operatorname{PPL} &= \left(\prod_{i=1}^{n} p_i\right)^{-1/n} && \text{(reciprocal of geometric-mean per-token probability)} \\
\ln \operatorname{PPL} &= -\frac{1}{n}\ln \prod_{i=1}^{n} p_i = -\frac{1}{n}\sum_{i=1}^{n} \ln p_i = H_{\text{nat}} && \text{(log power rule, then log of product = sum of logs)} \\
\operatorname{PPL} &= e^{H_{\text{nat}}} = 2^{H_{\text{bit}}} && \text{(exponentiate; log base cancels)}
\end{aligned}$$

- **Why geometric mean and logs**: raw sequence probabilities shrink with length $n$, geometric mean is the proper average for products, and adding logs avoids floating-point **underflow**.
- **LM (language model) context variants** (same PPL formula, different $p_i$): **Neural LM** conditions on full context window; **$n$-gram LM** (order $g$) conditions on previous $g - 1$ tokens; **Unigram LM** uses $p(x_i)$ alone (the only case assuming token independence).
- If any single true token has $p_i = 0$, then $\operatorname{PPL} = +\infty$, because the product is $0$ ($\ln 0 = -\infty$).
- **Four required reporting details**: (1) **model** (order and smoothing for $n$-gram), (2) **test set** (name and split), (3) **unit** (per word vs per subword token, tokenizer, OOV handling; use **BPC**, bits per character, or **BPB**, bits per byte, to compare across tokenizers), (4) **context length** (for neural LMs). **Without the unit, two perplexities are not comparable.**
- Per-word perplexity on the same text is much higher than per-subword perplexity, because one word spans multiple subword tokens and its probability multiplies their probabilities.
- Example ($n = 4$, $p_i = 0.5, 0.25, 0.1, 0.4$): product $= 0.005$; geometric mean $= 0.005^{1/4} \approx 0.266$ (below arithmetic mean $0.3125$ by AM–GM); $\operatorname{PPL} = 1/0.266 \approx 3.76$. Log check: $\ln p_i \approx -0.693, -1.386, -2.303, -0.916$, mean $-1.325$ nats/token, $e^{1.325} \approx 3.76$.
- **What perplexity cannot tell us**: does not measure usefulness, truthfulness, or safety; depends on the tokenizer; requires access to token probabilities (unavailable on many closed APIs); fooled by training-data contamination.

---

## 4. The Similarity Ladder
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#4. The Similarity Ladder|§4]]*

- Compares a **candidate** output against a human **reference** across four rungs: word overlap (BLEU/ROUGE), embedding similarity (BERTScore), learned human grader (COMET), and rubric-based LLM judge ([[#7. LLM-as-Judge|§7]]).

### BLEU and ROUGE (word overlap)

$$p_g = \frac{\sum_{w} \min(\operatorname{count}_{\text{cand}}(w),\, \operatorname{count}_{\text{ref}}(w))}{\sum_{w} \operatorname{count}_{\text{cand}}(w)}, \qquad \operatorname{BP} = \begin{cases} 1 & \text{if } \ell_c > \ell_r \\ e^{\,1 - \ell_r/\ell_c} & \text{if } \ell_c \le \ell_r \end{cases}, \qquad \operatorname{BLEU} = \operatorname{BP} \times \left(\prod_{g=1}^{G} p_g\right)^{1/G}$$

$$\operatorname{ROUGE-}g = \frac{\sum_{w} \min(\operatorname{count}_{\text{cand}}(w),\, \operatorname{count}_{\text{ref}}(w))}{\sum_{w} \operatorname{count}_{\text{ref}}(w)}$$

$g \in \{1, \dots, G\}$ $n$-gram length (typically $G = 4$), $\ell_c, \ell_r \in \mathbb{Z}_{\ge 1}$ candidate and reference word lengths ($\ell_c \ge g$ for BLEU, $\ell_r \ge g$ for ROUGE-$g$), $p_g \in [0, 1]$ clipped $g$-gram precision, $\operatorname{BP} \in (0, 1]$ brevity penalty.

- **BLEU (BiLingual Evaluation Understudy, 2002)**: built for machine translation; measures clipped $n$-gram **precision**. **Clipping** stops repetition gaming ("the the the the the the" against "the cat is on the mat" gets $2/6$, not $6/6$). **Brevity penalty** stops short-output gaming (a 4-word candidate vs 6-word reference gets $\operatorname{BP} = e^{1 - 6/4} = e^{-0.5} \approx 0.61$, losing $\approx 39.3\%$; $\operatorname{BP} = 1$ whenever $\ell_c \ge \ell_r$, continuous at $\ell_c = \ell_r$ since $e^{1-1} = 1$; long candidates need no penalty because extra words lower precision).
- Example (ref "the cat is on the mat", $\ell_r = 6$; cand "the cat sat on the mat", $\ell_c = 6$): $\operatorname{BP} = 1$, $p_1 = 5/6$, $p_2 = 3/5$, $p_3 = 1/4$. For $G=3$: $\operatorname{BLEU} = (5/6 \times 3/5 \times 1/4)^{1/3} = 0.125^{1/3} = 0.50$. For $G=4$: $p_4 = 0 \implies \operatorname{BLEU} = 0$ (sentence-level collapse; **always pool counts over a corpus, never trust single-sentence BLEU**).
- **Reading BLEU (0–100 scale)**: $<10$ useless; $10\text{–}19$ hard to get gist; $20\text{–}29$ gist clear with errors; $30\text{–}40$ understandable to good; $40\text{–}50$ high quality; $50\text{–}60$ very high quality; **$>60$ suspiciously high (check for train/test overlap)**. Caveats: 100 is not the target (human translations disagree); comparable only on the same test set, language pair, reference count, and tokenizer (morphologically rich languages like Urdu score lower); $<1$ point difference is noise.
- **ROUGE (Recall-Oriented Understudy for Gisting Evaluation, 2004)**: built for summarization; measures **recall** (same numerator as BLEU, reference count in denominator). On the example pair: $\operatorname{ROUGE-1} = 5/6$, $\operatorname{ROUGE-2} = 3/5$.
- **ROUGE-L**: drops adjacency and uses the **LCS (longest common subsequence)** in order with gaps allowed; on the example pair, LCS is "the cat on the mat" (5 of 6 words), giving $\operatorname{ROUGE-L} = 5/6$.
- **Where overlap metrics break**: punish valid paraphrases ("a feline rests upon the rug" gets near 0) and reward fluent fatal errors ("the cat is not on the mat").

### BERTScore, COMET, and meta-evaluation (Kendall's $\tau$)

$$R_{\text{BERT}} = \frac{1}{\ell_r}\sum_{i=1}^{\ell_r} \max_{1 \le j \le \ell_c} \vec x_i^\top \hat{\vec x}_j, \qquad P_{\text{BERT}} = \frac{1}{\ell_c}\sum_{j=1}^{\ell_c} \max_{1 \le i \le \ell_r} \vec x_i^\top \hat{\vec x}_j, \qquad F_{\text{BERT}} = \frac{2P_{\text{BERT}}R_{\text{BERT}}}{P_{\text{BERT}} + R_{\text{BERT}}}$$

$\vec x_1, \dots, \vec x_{\ell_r} \in \mathbb{R}^{d_{\text{emb}}}$ and $\hat{\vec x}_1, \dots, \hat{\vec x}_{\ell_c} \in \mathbb{R}^{d_{\text{emb}}}$ unit-normalized contextual embeddings ($\lVert \vec x_i \rVert_2 = \lVert \hat{\vec x}_j \rVert_2 = 1$, so dot product equals cosine similarity $\in [-1, 1]$).

- **BERTScore (2020)**: embeds candidate and reference tokens with a BERT-style encoder; **Recall** averages best match per reference row, **Precision** averages best match per candidate column, combined via harmonic mean $F_{\text{BERT}}$.
- Example (ref "the cat sleeps", $\ell_r = 3$; cand "a feline naps quietly", $\ell_c = 4$, BLEU $= 0$): row maxima $(0.82, 0.91, 0.88) \implies R_{\text{BERT}} = 0.87$; column maxima $(0.82, 0.91, 0.88, 0.35) \implies P_{\text{BERT}} = 0.74$ ("quietly" lowers precision); $F_{\text{BERT}} = 2(0.74)(0.87)/(0.74+0.87) \approx 0.80$.
- **COMET (Crosslingual Optimized Metric for Evaluation of Translation, 2020)**: neural network trained directly on human translation ratings, reading **source**, **candidate**, and **reference** (reference-free variants read source and candidate alone) to imitate a human grader.
- **Meta-evaluation**: evaluates a metric by measuring its agreement with human ratings; yearly comparisons consistently show learned metrics like COMET agree better with humans than BLEU.

$$\tau = \frac{\text{concordant pairs} - \text{discordant pairs}}{\binom{K_{\text{sys}}}{2}} \in [-1, 1]$$

$K_{\text{sys}} \ge 2$ ranked items (strict rankings without ties; $\tau_a$, whereas $\tau_b$ adjusts for ties); $\binom{K_{\text{sys}}}{2} = K_{\text{sys}}(K_{\text{sys}}-1)/2$ unordered pairs. Concordant: $(r_1(i) - r_1(j))(r_2(i) - r_2(j)) > 0$; discordant: $< 0$ (equals number of crossing lines).

- Example ($K_{\text{sys}} = 4$: humans A, B, C, D; metric A, C, B, D): $\binom{4}{2} = 6$ pairs, 5 concordant, 1 discordant (B vs C), so $\tau = (5 - 1)/6 = 2/3 \approx 0.67$.
- $\tau = +1, 0, -1$ mean identical rankings, random or cancelling rankings, and exact reverse rankings, because $\tau$ is the share of concordant pairs minus the share of discordant pairs.
- **Limits of reference-based metrics**: all require a reference (absent in open chat/agents); embedding scores barely move when one word flips meaning ("not" or wrong number); no natural scale across languages; weakest on low-resource languages; learned metrics inherit human-rating blind spots.

---

## 5. Objective Correctness
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#5. Objective Correctness|§5]]*

- For tasks with checkable answers, similarity misleads (41 is not "97% similar" to 42; it is wrong).
- **Exact match**: scores 1 if final answer matches key, 0 otherwise; benchmark average is **accuracy**. Requires **normalization** rules (extracting and cleaning `"42"`, `"42.0"`, `"$42"`), which are part of the protocol and can shift scores by several points.
- **Execution-based scoring (functional correctness)**: runs generated code against **unit tests** (passes only if all tests pass); replaced BLEU for code because distinct programs can behave identically and similar-looking ones can fail.

$$\operatorname{pass@}k = 1 - (1-p)^k, \qquad \widehat{\operatorname{pass@}k} = 1 - \frac{\binom{N - c_+}{k}}{\binom{N}{k}}$$

$k \in \mathbb{Z}_{\ge 1}$ attempts, $p \in [0, 1]$ per-attempt success rate; $N \ge k \ge 1$ i.i.d. (independent and identically distributed) generated samples per problem, $c_+ \in \{0, \dots, N\}$ passing samples (convention: $\binom{N - c_+}{k} = 0$ if $N - c_+ < k$).

- Example (true $p = 0.3$): $\operatorname{pass@}1 = 0.30$, $\operatorname{pass@}5 = 1 - 0.7^5 \approx 0.83$, $\operatorname{pass@}10 = 1 - 0.7^{10} \approx 0.97$.
- Example (estimator with $N = 10, c_+ = 3, k = 2$): $\binom{7}{2} = 21$, $\binom{10}{2} = 45$, so $\widehat{\operatorname{pass@}2} = 1 - 21/45 = 8/15 \approx 0.53$.
- If $N - c_+ < k$, then $\widehat{\operatorname{pass@}k} = 1$, because every $k$-subset must contain at least one passing sample ($\binom{N-c_+}{k} = 0$).
- At $k = 1$, $\widehat{\operatorname{pass@}1} = c_+/N$, because $\binom{N-c_+}{1}/\binom{N}{1} = (N-c_+)/N$.
- **What correctness checks miss**: pass@$k$ assumes someone/tests can pick the passing attempt; unit tests can be **incomplete** (wrong code passes) or **too strict** (right code fails); exact match penalizes unexpected phrasing.

---

## 6. Human Evaluation
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#6. Human Evaluation|§6]]*

- Used when there is no answer key or test, and serves as the gold standard for meta-evaluation.
- **Absolute rating** (score each output 1–5 against a rubric) vs **pairwise comparison** (pick the better of two outputs): pairwise is easier and more consistent because absolute rating suffers from the **calibration challenge** (people struggle to say whether an essay deserves a 3 or a 4, yet easily say which of two they prefer), but pairwise yields only a **ranking** (does not tell whether the winner is actually good enough).
- **Rubric**: written description of each score level; must be **specific** so raters share one standard.

$$\kappa = \frac{p_o - p_e}{1 - p_e}, \qquad p_e = \sum_{\ell=1}^{K} p_A(\ell)\,p_B(\ell)$$

$p_o \in [0, 1]$ observed agreement share, $p_e \in [0, 1)$ chance agreement under independent labelling with each rater's marginal rates $p_A(\ell), p_B(\ell)$ across $K \in \mathbb{Z}_{\ge 2}$ categories; $\kappa \in [-p_e/(1-p_e), 1] \subseteq [-1, 1]$.

- If $p_o = 1$ with $p_e < 1$, then $\kappa = 1$ (perfect agreement beyond chance).
- If $p_o = p_e$, then $\kappa = 0$ (agreement no better than independent guessing).
- If $p_o < p_e$, then $\kappa < 0$ (raters agree less than chance, often from reading the rubric oppositely).
- If $p_e = 1$, $\kappa$ is undefined ($0/0$), because both raters assign the exact same single label to every item.
- Example 1 (100 items: both good 60, both bad 20, A-only good 10, B-only good 10; marginals 70/30 each): $p_o = 0.80$, $p_e = 0.7^2 + 0.3^2 = 0.58$, $\kappa = (0.80 - 0.58)/(1 - 0.58) = 11/21 \approx 0.52$.
- Common error: $80\%$ raw agreement does not mean strong inter-rater reliability; raw agreement flatters when labels are imbalanced, because two raters who say "good" $70\%$ of the time agree $58\%$ by chance, giving only $\kappa \approx 0.52$ (check $\kappa$).
- Example 2 (100 items: both good 45, both bad 35, A-only good 15, B-only good 5; marginals A 60/40, B 50/50): $p_o = 0.80$, $p_e = 0.6(0.5) + 0.4(0.5) = 0.50$, $\kappa = (0.80 - 0.50)/(1 - 0.50) = 0.60$. Lopsided disagreements (15 vs 5) show Rater A is more lenient.
- **Landis & Koch (1977) bands** (conventions with no statistical basis): $<0$ poor (worse than chance), $0.00\text{–}0.20$ slight, $0.21\text{–}0.40$ fair, $0.41\text{–}0.60$ moderate, $0.61\text{–}0.80$ substantial, $0.81\text{–}1.00$ almost perfect. Stricter scales (McHugh, 2012) treat $<0.60$ as too weak and target **$\ge 0.80$** for decision-driving data.
- **Limits of human evaluation**: slow, expensive, hard to reproduce across different rater pools; raters tire and reward fluent, confident, longer answers even when wrong; scarce domain experts (medicine, law); low agreement often reflects a **faulty rubric**, not faulty raters (vague rubrics force each rater to invent a private threshold).

---

## 7. LLM-as-Judge
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#7. LLM-as-Judge|§7]]*

- An **LLM (large language model) judge** takes the task, candidate output(s), and a rubric (optionally a reference answer) in **pointwise** or **pairwise** mode, and outputs reasoning followed by a score or preference (ask for reasoning **before** the score so the score can condition on it).
- **Validation protocol** (a judge is a metric; an unvalidated judge is "an opinion with a decimal point"): (1) take a few hundred outputs, (2) have humans label them with the same rubric, (3) run the judge on the same sample, (4) compute agreement (e.g. Cohen's $\kappa$). Accept if judge–human agreement matches human–human agreement; otherwise revise rubric and repeat.

| Judge bias | What happens | Remedy |
|---|---|---|
| **Position** | Pairwise judge favours first (or second) answer | Run every pair in both orders; count only consistent verdicts |
| **Verbosity** | Longer answers win even with empty filler | Explicitly state in rubric that length earns no credit |
| **Self-preference** | Favours outputs from its own model family | Use a judge from another family, or a multi-model **jury** |
| **Leniency** | Gives high scores to almost everything | Include graded examples for every score level |
| **Limited skill** | Cannot spot errors in tasks it cannot solve itself | Provide a reference answer or tool access |
| **Sycophancy** | Scores higher if it thinks the output is the user's opinion | Remove any prompt hint attributing outputs to the user |

- **Limits**: can be confidently wrong; swayed by persuasive falsehoods; vulnerable to **prompt injection** hidden in graded text; scores **drift** when the judge model updates; never replaces inspecting a sample by hand.

---

## 8. Factuality and Calibration
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#8. Factuality and Calibration|§8]]*

- Example (Google Bard / James Webb Space Telescope demo, Feb 2023): fluent, well-pitched answer falsely claimed JWST took the first exoplanet picture (actually taken in 2004 by VLT); BLEU, skimming humans, and sourceless LLM judges all miss it—only claim checking against a source catches it.
- **Factual precision** : (1) split response into **atomic claims**, (2) verify each against a trusted source, (3) report supported claims / total atomic claims (requires $\ge 1$ claim). Example: 16 supported of 20 atomic claims $\implies 16/20 = 80\%$.
- **Calibration**: stated confidence matches actual accuracy (among answers given with 80% confidence, $\approx 80\%$ are correct).

| Confidence source | How obtained | Catch |
|---|---|---|
| **Token probability** | Softmax probability on answer token/letter | Needs probability access; free-text paraphrasing splits mass |
| **Stated confidence** | Ask "How confident are you, 0–100%?" | Works on any model, but often too high and clusters at round numbers (e.g. 90%) |
| **Agreement across samples** | Share of sampled runs giving same answer (8/10 = 80%) | Costs multiple calls per question |
| **Self-check** | Ask model "Is this answer correct?" and read $P(\text{yes})$ | Needs probabilities; model may defend its own wrong answer |

$$\operatorname{ECE} = \sum_{j=1}^{B} \frac{m_j}{M}\,\big\lvert \operatorname{acc}_j - \operatorname{conf}_j \big\rvert \in [0, 1]$$

$B \in \mathbb{Z}_{\ge 1}$ confidence bins, $m_j$ answers in bin $j$ out of $M = \sum_{j=1}^{B} m_j \in \mathbb{Z}_{\ge 1}$ total answers (empty bins contribute $0$), $\operatorname{acc}_j, \operatorname{conf}_j \in [0, 1]$ bin accuracy and mean confidence.

- Example ($M = 100$, $B = 3$ bins): Bin 1 ($m_1=20$, conf $0.55$, acc $0.50$, gap $0.05$), Bin 2 ($m_2=30$, conf $0.75$, acc $0.60$, gap $0.15$), Bin 3 ($m_3=50$, conf $0.95$, acc $0.80$, gap $0.15$). $\operatorname{ECE} = 0.20(0.05) + 0.30(0.15) + 0.50(0.15) = 0.13$. Every bin sits below the reliability-diagram diagonal (**overconfident**; mean conf $0.81$, mean acc $0.68$). Absolute values prevent over- and underconfident bins from cancelling.
- **Abstention**: answer only when confidence exceeds a threshold; evaluations must report **both** **coverage** (answer rate) and **accuracy when answering** (reporting accuracy alone rewards almost never answering).
- **Limits**: claim checking is bounded by source and checker quality and measures **precision only** (omits recall, so one true claim scores 100%); internal probabilities are often unavailable; verbalized confidence can diverge from true confidence; **ECE depends on the number of bins $B$**.

---

## 9. The Life Cycle of a Benchmark
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#9. The Life Cycle of a Benchmark|§9]]*

| Classic benchmark (~2021) | Contents | Metric |
|---|---|---|
| **MMLU** (Massive Multitask Language Understanding) | $\approx 16{,}000$ 4-option MCQs across 57 subjects | Accuracy (exact match on A/B/C/D) |
| **GSM8K** (Grade School Math 8K) | $\approx 8{,}500$ grade-school math word problems (2–8 steps) | Accuracy (exact match on final number) |
| **HumanEval** | 164 Python function-completion problems | pass@$k$ with hidden unit tests |

- **Five-stage life cycle**: **introduced** (hard, far below humans), **adopted** (reported everywhere), **targeted** (tuned on and leaked into web scrapes), **saturated** (frontier scores bunch at ceiling within noise), **replaced** (harder successors).
- **Hidden-benchmark arrangements** (developer never sees answer key): (1) **answers hidden, questions public** (server scores submissions), (2) **organizer queries model via API** (**semi-private**; provider servers still see prompts), (3) **developer hands over system** to run offline on organizer hardware (strictest; only for open/small systems).
- **Open benchmarks** rely on norms/reputation, **canary strings** (unique random GUID, globally unique identifier, popularized by BIG-bench [Beyond the Imitation Game], 2021), and post-hoc detection. **Most contamination is accidental** (copies in papers, blogs, repos scraped into training data).
- **Canary strings**: used for **filtering** (drop documents containing the GUID) and **detection** (prompt with first half; completion proves leakage). **Three limits**: voluntary, do not travel when questions are quoted elsewhere, and silence proves nothing.

| Benchmark type | Examples | What is public |
|---|---|---|
| **Fully open** | MMLU, GSM8K, HumanEval, SWE-bench, WebArena, HarmBench | Questions and answers |
| **Answers hidden** | GAIA (General AI Assistants) test, GLUE (General Language Understanding Evaluation), SuperGLUE, Kaggle | Questions only; server scores submissions |
| **Partly hidden** | ARC-AGI (Abstraction and Reasoning Corpus for Artificial General Intelligence), Humanity's Last Exam, SWE-bench Pro | Public dev split; held-out split detects overfitting |
| **Fully private** | FrontierMath, Scale AI SEAL (Safety, Evaluations and Alignment Lab), METR (Model Evaluation and Threat Research) suite | Nothing, or a few samples |
| **Live** | LiveBench, LiveCodeBench, the Arena | Old questions released; new ones post-cutoff defeat contamination by time |

- **What a saturated benchmark still tells us**: stops separating top frontier models, remains a sanity check for small/cheap/fine-tuned models; near 100%, remaining errors are mostly **benchmark labelling errors and training leakage**—a high score shows only that a model is **not weak**.

---

## 10. How Scores Mislead
*Full notes: [[Lecture_12_Evaluation_and_Benchmarks#10. How Scores Mislead|§10]]*

| Failure mode | What happens | Concrete sign |
|---|---|---|
| **Contamination** | Test items appeared in training data, testing recall instead of reasoning | Model completes test prompt verbatim, or drops on fresh/renamed items |
| **Saturation** | Scores bunch near ceiling and stop separating models | Top ten systems sit within 2 points |
| **Goodhart's law** | Once a measure becomes a target, optimizing it breaks what it measures (no cheating needed—honest nudges suffice; e.g. 1902 Hanoi rat bounty, circling boat agent) | Benchmark gains do not transfer to real use |
| **Test-set tuning** | Trying many prompts/settings and letting the test set shape the system (stronger than **cherry-picking**, reporting only best trial) | Oddly specific setup with no separate dev set |
| **Unequal budgets** | One system gets more attempts, tools, or compute | pass@10 + code interpreter vs pass@1 alone |
| **Statistical noise** | Difference is smaller than margin of error | 2-point gap on a few hundred questions |

### Standard error, 95% Wald CI, and benchmark size

$$\operatorname{Var}(X_i) = p(1-p), \qquad \operatorname{SE} = \sqrt{\frac{p(1-p)}{m}} = \frac{\operatorname{SD}}{\sqrt{m}}, \qquad \text{95\% Wald CI} = \hat p \pm 1.96\,\widehat{\operatorname{SE}}$$

$X_1, \dots, X_m \stackrel{\text{i.i.d.}}{\sim} \operatorname{Bernoulli}(p)$ over $m \in \mathbb{Z}_{\ge 1}$ questions, $\hat p = \frac{1}{m}\sum_{i=1}^m X_i$, $\operatorname{SD} = \sqrt{p(1-p)}$ per-question standard deviation, $\widehat{\operatorname{SE}} = \sqrt{\hat p(1-\hat p)/m}$; Wald CI requires $m\hat p \ge 10$ and $m(1-\hat p) \ge 10$ (CLT, central limit theorem: 68% within $\pm 1\,\operatorname{SE}$, 95% within $\pm 1.96\,\operatorname{SE}$).

- When $m\hat p < 10$ or $m(1-\hat p) < 10$ the normal approximation breaks (the interval may undercover or leave $[0, 1]$); use the Wilson score or exact Clopper–Pearson interval instead.

$$\begin{aligned}
\operatorname{Var}(X_i) &= p(1-p)^2 + (1-p)p^2 = p(1-p)[(1-p) + p] = p(1-p) && \text{(weighted squared distance from } p\text{)} \\
\operatorname{Var}(\hat p) &= \frac{1}{m^2}\sum_{i=1}^{m} \operatorname{Var}(X_i) = \frac{p(1-p)}{m} \implies \operatorname{SE} = \sqrt{\frac{p(1-p)}{m}} && \text{(variances of i.i.d. variables add)} \\
1.96\sqrt{\frac{0.09}{m}} &= 0.01 \implies m = 0.09\left(\frac{1.96}{0.01}\right)^2 \approx 3{,}457.4 && \text{(}\pm 1\text{ point at } 90\% \text{ needs } \ge 3{,}458 \approx 3{,}500\text{)}
\end{aligned}$$

- The Bernoulli variance is $0$ at $p = 0$ or $1$ and peaks at $0.25$ at $p = 0.5$, because certain outcomes have zero variance and a fair coin is most unpredictable.
- **Halving the error requires $4\times$ as many questions** (because $m$ is under the square root).
- **SD vs SE**: SD ($\sqrt{p(1-p)}$, e.g. $0.30$ at $p=0.9$) measures per-question variation and stays constant as $m$ grows; SE ($\operatorname{SD}/\sqrt{m}$) measures how the sample average wobbles across runs and shrinks with $\sqrt{m}$.
- Example (HumanEval, $m = 164$, $\hat p = 0.90$): $\widehat{\operatorname{SE}} = \sqrt{0.09/164} \approx 0.0234$ (2.3 points), 95% margin $1.96 \times 2.34 \approx 4.6$ points (report $90\% \pm 4.6$); a rival at 88% is well inside the interval. Margin at 90%: HumanEval ($164$) $\pm 4.6$, GSM8K ($1{,}319$) $\pm 1.6$, MMLU ($14{,}042$) $\pm 0.5$.
- Common error: a tight confidence interval does not prove a benchmark score is trustworthy; it measures only question-sampling luck, not contamination, protocol unfairness or validity, because a tight interval around a contaminated score is a precise measurement of the wrong thing.

### Paired comparison: paired $z$ statistic and exact binomial (McNemar) test

$$z = \frac{b - c}{\sqrt{b + c}}, \qquad P(B = k \mid m_d) = \frac{\binom{m_d}{k}}{2^{m_d}}, \qquad p\text{-value} = \min\!\left(1,\; 2\sum_{k = \max(b,c)}^{m_d} \frac{\binom{m_d}{k}}{2^{m_d}}\right)$$

$b$ = questions A alone got right, $c$ = questions B alone got right, $m_d = b + c \ge 1$ total disagreements.

$$\begin{aligned}
H_0:\ P(\text{A right}) &= P(\text{B right}) \implies P(\text{only A}) = P(\text{only B}) && \text{(shared "both right" term cancels)} \\
b \mid m_d &\sim \operatorname{Binomial}(m_d, 1/2) \implies \mathbb{E}[b \mid m_d] = \frac{m_d}{2},\ \operatorname{SD}(b \mid m_d) = \frac{\sqrt{m_d}}{2} && \text{(sum of } m_d \text{ fair flips, var } 1/4 \text{ each)} \\
z &= \frac{b - m_d/2}{\sqrt{m_d}/2} = \frac{2b - (b+c)}{\sqrt{b+c}} = \frac{b - c}{\sqrt{b + c}}
\end{aligned}$$

| Tool | Use when | Uses | Output |
|---|---|---|---|
| **SE and 95% CI** | Reporting one model (or fallback if only aggregate scores exist) | All $m$ questions | Range, e.g. $90\% \pm 4.6$ |
| **Paired $z$** | Comparing two models on the **same** questions ($m_d \ge 25$) | Only the $m_d = b + c$ disagreements | Verdict: $\lvert z \rvert > 1.96$ ($\approx 2$) suggests real difference |
| **Exact binomial (McNemar)** | Comparing two models on same questions (especially $m_d < 25$; safest default) | Only the $m_d = b + c$ disagreements | Exact two-sided $p\text{-value} < 0.05$ suggests real difference |

- For $m_d < 25$ the $z$ approximation is lumpy, so use the exact binomial (exact McNemar) test.
- Example 1 ($m = 164$, A solves 148 [90.2%], B solves 137 [83.5%]; Wald CIs overlap: 85.7–94.8% vs 77.9–89.2%; $b = 12, c = 1, m_d = 13$): $z = 11/\sqrt{13} \approx 3.05$; exact binomial $p\text{-value} = 2(\binom{13}{12} + \binom{13}{13})/2^{13} = 28/8192 \approx 0.0034 < 0.05$ (real difference hidden by overlapping CIs).
- Common error: overlapping $95\%$ CIs do not prove there is no real difference between two models; when both answered the same questions, the shared question-sampling wobble cancels in the paired test ($b = 12, c = 1$ gave $z \approx 3.05$ despite overlapping CIs).
- Example 2 ($m = 164$, A solves 148, B solves 144; $b = 10, c = 6, m_d = 16$): $z = 4/\sqrt{16} = 1.0$; exact binomial $p\text{-value} = 2(14{,}893/65{,}536) \approx 0.45$ (no evidence of a difference).
- A tie $b = c = m_d/2$ in the exact binomial test gives $p\text{-value} = 1$, because doubling the half-sum exceeds $1$ and $\min(1, \dots)$ caps it.
- **Other noise sources**: prompt wording, option order, few-shot example choice, and sampling randomness each move scores by a few points; run multiple times and report average and spread.
- **Five questions for any reported number**: (1) How many test items and what is the margin of error? (2) Could the model have seen them in training? (3) What was the protocol (attempts, tools, prompts)? (4) Were conditions equal? (5) Is the benchmark near its ceiling?

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Text probability | $P(x_1, \dots, x_n) = \prod_{i=1}^{n} p(x_i \mid x_{<i})$ | [[#3. Perplexity\|§3]], [[Lecture_12_Evaluation_and_Benchmarks#3.2 From the probability of a text to perplexity\|full §3.2]] |
| Perplexity | $\operatorname{PPL} = (\prod_{i=1}^{n} p_i)^{-1/n} = \exp(-\frac{1}{n}\sum_{i=1}^{n} \ln p_i) = e^{H_{\text{nat}}} = 2^{H_{\text{bit}}}$ ($p_i > 0$) | [[#3. Perplexity\|§3]], [[Lecture_12_Evaluation_and_Benchmarks#3.3 The log form and cross-entropy\|full §3.3]] |
| BLEU clipped precision | $p_g = \frac{\sum_w \min(\operatorname{count}_{\text{cand}}(w),\, \operatorname{count}_{\text{ref}}(w))}{\sum_w \operatorname{count}_{\text{cand}}(w)}$ ($\ell_c \ge g$) | [[#4. The Similarity Ladder\|§4]], [[Lecture_12_Evaluation_and_Benchmarks#4.3 BLEU - clipping and the brevity penalty\|full §4.3]] |
| Brevity penalty | $\operatorname{BP} = 1$ if $\ell_c > \ell_r$, else $e^{1 - \ell_r/\ell_c}$ | [[#4. The Similarity Ladder\|§4]], [[Lecture_12_Evaluation_and_Benchmarks#4.3 BLEU - clipping and the brevity penalty\|full §4.3]] |
| BLEU | $\operatorname{BLEU} = \operatorname{BP} \times (\prod_{g=1}^{G} p_g)^{1/G}$ (usually $G = 4$) | [[#4. The Similarity Ladder\|§4]], [[Lecture_12_Evaluation_and_Benchmarks#4.4 BLEU - the geometric mean and a worked example\|full §4.4]] |
| ROUGE-$g$ | $\operatorname{ROUGE-}g = \frac{\sum_w \min(\operatorname{count}_{\text{cand}}(w),\, \operatorname{count}_{\text{ref}}(w))}{\sum_w \operatorname{count}_{\text{ref}}(w)}$ ($\ell_r \ge g$) | [[#4. The Similarity Ladder\|§4]], [[Lecture_12_Evaluation_and_Benchmarks#4.6 ROUGE - recall instead of precision\|full §4.6]] |
| BERTScore | $R_{\text{BERT}} = \frac{1}{\ell_r}\sum_{i=1}^{\ell_r}\max_{1 \le j \le \ell_c} \vec x_i^\top \hat{\vec x}_j$, $P_{\text{BERT}}$ symmetric, $F_{\text{BERT}} = \frac{2P_{\text{BERT}}R_{\text{BERT}}}{P_{\text{BERT}}+R_{\text{BERT}}}$ ($\lVert \vec x_i \rVert_2 = \lVert \hat{\vec x}_j \rVert_2 = 1$) | [[#4. The Similarity Ladder\|§4]], [[Lecture_12_Evaluation_and_Benchmarks#4.8 BERTScore - comparing meanings\|full §4.8]] |
| Kendall's $\tau$ | $\tau = \frac{\text{concordant} - \text{discordant}}{\binom{K_{\text{sys}}}{2}}$ (strict rankings, no ties) | [[#4. The Similarity Ladder\|§4]], [[Lecture_12_Evaluation_and_Benchmarks#4.10 Meta-evaluation and Kendall's tau\|full §4.10]] |
| pass@$k$ | $\operatorname{pass@}k = 1 - (1-p)^k$ ($k \ge 1$ i.i.d. attempts) | [[#5. Objective Correctness\|§5]], [[Lecture_12_Evaluation_and_Benchmarks#5.3 pass@k\|full §5.3]] |
| pass@$k$ unbiased estimator | $\widehat{\operatorname{pass@}k} = 1 - \binom{N - c_+}{k}/\binom{N}{k}$ ($N \ge k \ge 1$) | [[#5. Objective Correctness\|§5]], [[Lecture_12_Evaluation_and_Benchmarks#5.4 Estimating pass@k from samples\|full §5.4]] |
| Cohen's $\kappa$ | $\kappa = \frac{p_o - p_e}{1 - p_e}$ ($p_e < 1$), $p_e = \sum_{\ell=1}^{K} p_A(\ell) p_B(\ell)$ | [[#6. Human Evaluation\|§6]], [[Lecture_12_Evaluation_and_Benchmarks#6.3 Cohen's kappa\|full §6.3]] |
| Factual precision | Supported atomic claims / total atomic claims | [[#8. Factuality and Calibration\|§8]], [[Lecture_12_Evaluation_and_Benchmarks#8.2 Factual precision\|full §8.2]] |
| Expected calibration error | $\operatorname{ECE} = \sum_{j=1}^{B} \frac{m_j}{M}\lvert \operatorname{acc}_j - \operatorname{conf}_j \rvert$ | [[#8. Factuality and Calibration\|§8]], [[Lecture_12_Evaluation_and_Benchmarks#8.4 Expected calibration error\|full §8.4]] |
| Bernoulli variance | $\operatorname{Var}(X_i) = p(1-p)$ | [[#10. How Scores Mislead\|§10]], [[Lecture_12_Evaluation_and_Benchmarks#10.4 The standard error of a score\|full §10.4]] |
| Standard error | $\operatorname{SE} = \sqrt{p(1-p)/m} = \operatorname{SD}/\sqrt{m}$ ($m$ i.i.d. questions) | [[#10. How Scores Mislead\|§10]], [[Lecture_12_Evaluation_and_Benchmarks#10.4 The standard error of a score\|full §10.4]] |
| 95% Wald confidence interval | $\hat p \pm 1.96\,\widehat{\operatorname{SE}}$ ($m\hat p, m(1-\hat p) \ge 10$) | [[#10. How Scores Mislead\|§10]], [[Lecture_12_Evaluation_and_Benchmarks#10.5 The 95% confidence interval\|full §10.5]] |
| Paired $z$ statistic | $z = \frac{b - c}{\sqrt{b + c}}$ ($m_d = b + c \ge 1$, large $m_d$) | [[#10. How Scores Mislead\|§10]], [[Lecture_12_Evaluation_and_Benchmarks#10.8 Comparing two models on the same questions\|full §10.8]] |
| Exact binomial (McNemar) test | $P(B = k \mid m_d) = \binom{m_d}{k}/2^{m_d}$, two-sided $p\text{-value} = \min(1, 2\sum_{k=\max(b,c)}^{m_d} P(B=k \mid m_d))$ | [[#10. How Scores Mislead\|§10]], [[Lecture_12_Evaluation_and_Benchmarks#10.9 The exact binomial test\|full §10.9]] |

---

## Summary

- **Evaluation vocabulary ([[#1. The Evaluation Question|§1]], [[#2. What Are We Evaluating|§2]])**
  - Three failures (fluent but wrong, memorized, harmful under pressure) require different evidence; a single score hides metric, benchmark, protocol, and model-vs-system.
  - Same model and benchmark can jump from 30% (1 attempt) to 97% (10 attempts); never omit the protocol.
  - Every score is a proxy: validity (tracks what matters, argued with evidence) differs from reliability (repeatable); a scale 2 kg high is reliable but not valid.
- **Perplexity ([[#3. Perplexity|§3]])**
  - Inverse geometric-mean token probability $\operatorname{PPL} = e^{H_{\text{nat}}} = 2^{H_{\text{bit}}}$ ($3.0$ nats/token gives $\operatorname{PPL} \approx 20$; certain $= 1$; uniform $= \lvert \mathcal{V} \rvert$).
  - Must report model, test set, unit (use BPC/BPB across tokenizers), and context; ignores usefulness/truth/safety, needs probabilities, and is fooled by contamination.
- **Similarity ladder ([[#4. The Similarity Ladder|§4]])**
  - BLEU is clipped $n$-gram precision with brevity penalty $e^{1-\ell_r/\ell_c}$ ($\ell_c \le \ell_r$) and geometric mean over $g=1\dots 4$ (corpus-level only; $>60$ suspect leakage; $<1$ point is noise); ROUGE is recall and ROUGE-L uses LCS.
  - Overlap fails on paraphrases and negation; BERTScore matches unit embeddings (row max = recall, col max = precision, $F_1$); COMET learns human ratings; Kendall's $\tau$ validates metrics against humans (COMET beats BLEU).
- **Objective correctness ([[#5. Objective Correctness|§5]])**
  - Exact match requires protocol-level normalization; code uses unit tests (functional correctness).
  - $\operatorname{pass@}k = 1 - (1-p)^k$, estimated unbiasedly by $1 - \binom{N-c_+}{k}/\binom{N}{k}$; assumes a selector can pick the passing attempt.
- **Human evaluation and LLM-as-judge ([[#6. Human Evaluation|§6]], [[#7. LLM-as-Judge|§7]])**
  - Pairwise comparison is more consistent than absolute rating but gives only a ranking; rubrics must be specific; Cohen's $\kappa = (p_o - p_e)/(1 - p_e)$ removes chance agreement (80% raw gave $0.52$ and $0.60$; $\ge 0.80$ is a common target).
  - Validate an LLM judge against a few hundred human labels; mitigate position, verbosity, self-preference, leniency, limited-skill, and sycophancy biases; still audit samples by hand.
- **Factuality and calibration ([[#8. Factuality and Calibration|§8]])**
  - Factual precision checks atomic claims against a source (precision only, no recall; catches fluent errors like Bard/JWST).
  - Calibration checks confidence (token prob, stated, sample agreement, self-check) via $\operatorname{ECE} = \sum_j \frac{m_j}{M}\lvert \operatorname{acc}_j - \operatorname{conf}_j \rvert$ (example $0.13$, overconfident; depends on bin count $B$); abstention must report coverage alongside accuracy.
- **Benchmark life cycle ([[#9. The Life Cycle of a Benchmark|§9]])**
  - MMLU, GSM8K, HumanEval all followed: introduced, adopted, targeted/leaked, saturated, replaced.
  - Hidden sets (answers hidden, semi-private API, offline handover) and live sets fight contamination; open sets rely on norms and voluntary canary strings (which do not travel with quotes). Near ceiling, benchmarks measure label errors and leakage.
- **How scores mislead ([[#10. How Scores Mislead|§10]])**
  - Six failures: contamination, saturation, Goodhart's law (Hanoi rats, circling boat, honest nudges), test-set tuning, unequal budgets, statistical noise.
  - $\operatorname{SE} = \sqrt{p(1-p)/m} = \operatorname{SD}/\sqrt{m}$, 95% Wald CI $\hat p \pm 1.96\,\widehat{\operatorname{SE}}$ ($m\hat p, m(1-\hat p) \ge 10$); HumanEval at 90% is $\pm 4.6$ points; $\pm 1$ point needs $\ge 3{,}458$ ($\approx 3{,}500$) questions; $4\times$ questions halves error.
  - On the same questions, paired $z = (b-c)/\sqrt{b+c}$ cancels shared question wobble (revealing $b=12, c=1 \implies z \approx 3.05$ despite overlapping CIs); use exact binomial (McNemar) when $m_d < 25$. A tight CI never fixes contamination or poor validity.
