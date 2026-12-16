---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
  - "[[008-Inference-timeImprovement-And-Reasoning-part1_2.pdf]]"
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_11_Inference_Time_Improvements_Part1]] · ← [[Lecture_10_Neural_Scaling_Laws_Cheatsheet]] · → [[Lecture_12_Evaluation_and_Benchmarks_Cheatsheet]]
%% nav:end %%

# Lecture 11 — Inference-Time Improvements and Reasoning, Part 1 (Cheatsheet)

*Final-exam review sheet for [[Lecture_11_Inference_Time_Improvements_Part1|Lecture 11]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. Why Inference Time (gap, three reasons, four levers, fixed compute per token, roadmap)
- 2. Decoding (softmax and logit gaps, greedy and beam search, pure sampling, temperature, top-$k$, nucleus and min-$p$, contrastive methods, DoLa, CFG, constrained decoding)
- 3. In-Context Learning and Prompting (Bayesian task inference, gradient-descent linear-attention view, brittleness and KATE, chain of thought, structured variants, chain reliability)
- 4. The System Around the Model (baseline loop, autoregressive generation, model/decoder/controller/evaluator, who implements what)
- 5. Test-Time Compute (six allocations, fixed budget and cost model, fixed/conditional/adaptive controllers, two levels of control, compute vs latency)
- 6. Sample and Aggregate (self-consistency, binomial majority and plurality, USC, Best-of-$N$, coverage vs selection, three verifier cases, cross-model ensembles)
- 7. Search over Reasoning (PRMs and PRM beam search, reasoning trees, Tree of Thoughts, multi-armed bandits, UCT, four phases of MCTS, RAP, LATS, search cost and limits)

## Concept Map

![[02 - Attachments/CS5326_L11_concept_map.svg|850]]

*A ladder of inference-time methods around a frozen model—framed by the four levers, system components, and compute budget—stepping from decoding to prompting, sample-and-aggregate, and search over reasoning as each layer closes the gap left by the last.*

---

## 1. Why Inference Time
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#1. Why Inference Time|§1]]*

- **Inference-time methods**: everything done after training to close the gap between what a frozen model can do and what it does by default; weights stay frozen while the conditions of the exam change.
- Usage differences on the same frozen model are often larger than the gap between consecutive model generations.
- **Three reasons to work at inference time**: (1) weights are often behind an API (Application Programming Interface) where we only send and receive text; (2) training is slow and expensive, whereas inference-time changes are immediate and reversible; (3) fresh knowledge (retrieval), exact arithmetic (calculator), and long deliberate reasoning (working space) are easier to build around a model than into its weights.

| Lever | What changes | Section |
|---|---|---|
| **The readout** | How tokens are chosen from the output distribution | [[#2. Decoding\|§2]] |
| **The input** | What the model sees in its context window | [[#3. In-Context Learning and Prompting\|§3]] |
| **The computation** | How many tokens and calls are spent per answer, and how they are organized | [[#5. Test-Time Compute\|§5]]–[[#7. Search over Reasoning\|§7]] |
| **The system** | What surrounds the model: tools, verifiers, caches, routers | [[#4. The System Around the Model\|§4]] |

- **Fixed computation per token**: a transformer with $L_{\text{layers}} \in \mathbb{Z}_{\ge 1}$ layers runs every token through the same $L_{\text{layers}}$ layers regardless of problem difficulty.
- **Two ways to add compute with frozen weights**: (1) **produce more tokens** inside the transformer (every generated token adds one forward pass that reads all prior tokens); (2) **make more calls** outside the transformer (parallel or sequential calls combined afterward).
- Slogan: **generate more, then select well**—most methods pair structured compute generation with a selection rule.

| Topic (Roadmap) | Core idea | Gap that remains |
|---|---|---|
| **Decoding** | Choose each token more wisely | Works one token at a time; cannot repair a wrong plan |
| **Prompting** | Change the input and let the model write reasoning | One chain is one unchecked sample |
| **Sample and aggregate** | Draw many chains and vote or score | Independent samples waste compute on chains that failed early |
| **Search** | Evaluate partial solutions and expand promising ones | The evaluator is usually the same model that made the mistake |
| **Refinement loops** | Improve one answer using external feedback | Still hand-designed scaffolding |
| **Reasoning models** | Train the model to do scaffolding internally | No amount of thinking produces a fact the model never saw |
| **Context augmentation** | Bring missing knowledge into the context window | Treats the model as a black box |
| **Activation steering** | Intervene on internal activations | Every method so far costs more tokens |
| **Efficiency** | Make each token cheaper | The frozen-weights definition has fuzzy edges |

---

## 2. Decoding
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#2. Decoding|§2]]*

### Softmax, logit gaps, and temperature

$$p_i = \operatorname{softmax}(\vec z)_i = \frac{e^{z_i}}{\sum_{j=1}^{\lvert \mathcal{V} \rvert} e^{z_j}}, \qquad \frac{p_i}{p_j} = e^{z_i - z_j}, \qquad p_i(T) = \operatorname{softmax}(\vec z / T)_i = \frac{e^{z_i/T}}{\sum_{j=1}^{\lvert \mathcal{V} \rvert} e^{z_j/T}}$$

$\vec z = (z_1, \dots, z_{\lvert \mathcal{V} \rvert})^\top \in \mathbb{R}^{\lvert \mathcal{V} \rvert}$ logits over vocabulary $\mathcal{V}$ of size $\lvert \mathcal{V} \rvert \in \mathbb{Z}_{\ge 1}$, $\vec p \in \Delta^{\lvert \mathcal{V} \rvert - 1}$ next-token probability distribution, $T > 0$ temperature.

$$\begin{aligned}
\frac{p_i(T)}{p_j(T)} &= \frac{e^{z_i/T} / \sum_{k=1}^{\lvert \mathcal{V} \rvert} e^{z_k/T}}{e^{z_j/T} / \sum_{k=1}^{\lvert \mathcal{V} \rvert} e^{z_k/T}} && \text{(cancel shared denominator)} \\
&= e^{(z_i - z_j)/T} && \text{(fixed logit gap divided by } T \text{ sets the ratio)}
\end{aligned}$$

- **Decoding** is the rule that turns $\vec p$ into one emitted token; the exponential makes scores positive and stretches gaps, and dividing by the sum makes probabilities sum to $1$.
- Common error: lowering the temperature does not remove the unreliable tail; it reshapes all gaps but never removes any token (truncation is needed), because $e^{z_i/T} > 0$ for all finite logits $z_i$.
- Common error: better decoding cannot fix a wrong reasoning plan; decoding acts one token at a time, and a token-level readout cannot alter the global trajectory once committed.
- **A fixed gap in logits is a fixed ratio in probabilities**: every drop of $1$ in logit divides probability by $e \approx 2.72$ (independent of other tokens).
- Example: $\vec z = (2, 1, 0, -1)^\top \in \mathbb{R}^4$ gives $e^{\vec z} \approx (7.389, 2.718, 1, 0.368)^\top$ (sum $\approx 11.475$), so at $T=1$, $\vec p(1) \approx (0.644, 0.237, 0.087, 0.032)^\top$ ($p_A/p_B = e \approx 2.72$); at $T = 0.5$, $\vec p(0.5) \approx (0.865, 0.117, 0.016, 0.002)^\top$ ($p_A/p_B = e^2 \approx 7.39$); at $T = 2$, $\vec p(2) \approx (0.455, 0.276, 0.167, 0.102)^\top$ ($p_A/p_B = e^{0.5} \approx 1.65$).
- At $T \to 0^+$ decoding becomes greedy ($\arg\max_i p_i$, or uniform on ties), because the divided logit gaps diverge to $+\infty$ and put mass $1$ on the maximizer(s).
- At $0 < T < 1$ the distribution is sharper and the favourite pulls ahead, because logit gaps are stretched by $1/T > 1$.
- At $T = 1$ the model's unmodified distribution is used, because logit gaps are unchanged.
- At $T > 1$ the distribution is flatter, more varied and more error-prone, because logit gaps are shrunk by $1/T < 1$.
- As $T \to +\infty$, $p_i(T) \to 1/\lvert \mathcal{V} \rvert$ (uniform), because all scaled gaps $(z_i - z_j)/T \to 0$.

### Greedy, beam search, pure sampling, and truncation

- **Greedy decoding** picks $\arg\max_{i \in \{1, \dots, \lvert \mathcal{V} \rvert\}} p_i$ at every step; **beam search** keeps the $b \in \mathbb{Z}_{\ge 1}$ most probable partial sequences (beam width $b$) and extends all of them.
- Common error: high-likelihood decoding (greedy or beam) does not produce the best open-ended text; it produces bland, repetitive loops, because generic continuations have the highest probability and repeating a phrase makes repeating it again even more probable (human text is not the most probable text).
- **Pure sampling** draws from $\vec p$ directly, exposing generation to the long tail of tens of thousands of unlikely tokens whose probability estimates are unreliable; one bad draw can derail the text.
- **Truncation** restricts sampling to a nonempty subset $\mathcal{S} \subseteq \{1, \dots, \lvert \mathcal{V} \rvert\}$, renormalizes $\tilde p_i = p_i / \sum_{j \in \mathcal{S}} p_j$ for $i \in \mathcal{S}$ ($\tilde p_i = 0$ otherwise), and samples from $\tilde{\vec p}$.

| Method | Kept set $\mathcal{S}$ | Behaviour |
|---|---|---|
| **Top-$k$** | $k_{\text{top}} \in \{1, \dots, \lvert \mathcal{V} \rvert\}$ most probable tokens | Rigid: $k_{\text{top}} = 50$ is too many when certain, too few when uncertain |
| **Nucleus (top-$p$)** | Smallest prefix of sorted tokens with cumulative mass $\ge p_{\text{nuc}} \in (0, 1]$ | Shrinks when confident, grows when unsure |
| **Min-$p$** | $\{i : p_i \ge r \cdot \max_{1 \le j \le \lvert \mathcal{V} \rvert} p_j\}$ for ratio $r \in (0, 1]$ | Threshold scales with the model's confidence |

- Example: six tokens $(0.50, 0.25, 0.12, 0.08, 0.03, 0.02)$. Top-$k$ ($k_{\text{top}}=3$) keeps first 3 (sum $0.87$), renormalized $(0.575, 0.287, 0.138)$; top-$p$ ($p_{\text{nuc}}=0.9$) has cumulative sums $(0.50, 0.75, 0.87, 0.95)$ so keeps **4** tokens; min-$p$ ($r=0.2$) has threshold $0.2 \times 0.50 = 0.10$ so keeps first **3** tokens.
- Setting $k_{\text{top}} = 1$, $p_{\text{nuc}} \to 0^+$ or $r = 1$ keeps only the top token(s), because the top token alone meets the cutoff, so $\mathcal{S}$ is always nonempty.
- Setting $k_{\text{top}} = \lvert \mathcal{V} \rvert$ or $p_{\text{nuc}} = 1$ keeps the full vocabulary (pure sampling), because no tail token is excluded.

### Contrastive methods, DoLa, CFG, and constrained decoding

$$\operatorname{score}(x) = \ln p_{\text{strong}}(x) - \ln p_{\text{weak}}(x) = \ln \frac{p_{\text{strong}}(x)}{p_{\text{weak}}(x)}, \qquad x \in \mathcal{V}_{\text{plaus}} = \left\{v \in \mathcal{V} : p_{\text{strong}}(v) \ge r \cdot \max_{u \in \mathcal{V}} p_{\text{strong}}(u)\right\}$$

$p_{\text{strong}}(x), p_{\text{weak}}(x) > 0$ next-token probabilities of the strong and weak predictors, $\mathcal{V}_{\text{plaus}} \subseteq \mathcal{V}$ plausibility-filtered set (min-$p$ filter, e.g. $r = 0.1$).

- **Plausibility safeguard**: without filtering to $\mathcal{V}_{\text{plaus}}$, a token with $p_{\text{strong}} = 10^{-9}$ and $p_{\text{weak}} = 10^{-12}$ would score huge even though the strong model rejects it.
- Example ("Barack Obama was born in Honolulu, Hawaii. He was born in", threshold $0.1 \times 0.40 = 0.04$): Hawaii $(0.40, 0.60)$ scores $\ln(0.40/0.60) \approx -0.41$; 1961 $(0.30, 0.05)$ scores $+1.79$; the $(0.20, 0.10)$ scores $+0.69$. All pass plausibility; **1961 wins** whereas greedy on $p_{\text{strong}}$ would repeat "Hawaii".
- If $p_{\text{strong}}(x) = p_{\text{weak}}(x)$ the contrastive score is $0$, because $\ln 1 = 0$: tokens both predictors like equally get no boost.

| Method | Weak predictor | What the contrast isolates |
|---|---|---|
| **Contrastive decoding** | Much smaller model | What the large model knows beyond the small one |
| **DoLa** (Decoding by cOntrasting LAyers) | Earlier layer of same model read via output head | What later layers added (often factual knowledge) |
| **CFG** (Classifier-Free Guidance) | Same model run without the prompt | What the prompt contributed, enforcing prompt adherence |

$$\vec z_{\text{guided}} = \vec z_{\text{without prompt}} + \gamma\big(\vec z_{\text{with prompt}} - \vec z_{\text{without prompt}}\big)$$

$\vec z_{\text{without prompt}}, \vec z_{\text{with prompt}}, \vec z_{\text{guided}} \in \mathbb{R}^{\lvert \mathcal{V} \rvert}$ logit vectors, $\gamma \in \mathbb{R}$ guidance strength (typically $\gamma \ge 1$).

- Example: $\vec z_{\text{with}} = (2, 1, 0)^\top$, $\vec z_{\text{w/o}} = (1.5, 1.2, 0)^\top$, $\gamma = 1.5$ gives $\vec z_{\text{guided}} = (2.25, 0.9, 0)^\top$; token 1 probability rises from $\approx 0.665$ to $\approx 0.733$.
- With $\gamma = 1$, CFG reduces to ordinary prompted decoding ($\vec z_{\text{with prompt}}$), because the unprompted terms $\vec z_{\text{without prompt}}$ cancel.
- With $\gamma > 1$, CFG overshoots in the prompt direction, because it amplifies prompt-induced logit shifts.
- **Cost and limits of contrastive methods**: require logit access (unavailable on most closed APIs), usually need a second forward pass, and pushed too hard damage fluency because the output is not any real model's distribution.
- **Constrained decoding**: a grammar or JSON schema define valid output, a parser tracks outputs and lists valid next tokens and then sets illegal token logits to $-\infty$ ($e^{-\infty} = 0$, probability $0$) before sampling; guarantees valid format (strict structured outputs and tool calls) but **not** correct content.
- Example: schema allowing only `{"sentiment": "pos"}` or `{"sentiment": "neg"}` forces every token except the single choice between `pos` and `neg`.
- With only one legal token, that token is forced regardless of logits, because all other logits are $-\infty$.
- **Schema ordering rule**: place a reasoning field **before** the answer field, because autoregressive tokens written earlier are context for later tokens, never the reverse.
- Common error: contrastive and constrained decoding do not do the same thing; contrastive re-weights tokens softly (shifting logits by $\ln(p_{\text{strong}}/p_{\text{weak}})$), while constrained forbids illegal tokens outright (masking their logits to $-\infty$); the two can be combined.

---

## 3. In-Context Learning and Prompting
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#3. In-Context Learning and Prompting|§3]]*

- **In-context learning (ICL)**: placing $m \in \mathbb{Z}_{\ge 1}$ worked examples $D = \{(x_i, y_i)\}_{i=1}^{m}$ in the prompt makes a frozen model perform a new task with no gradient update; two complementary views explain it.

### View 1 — Bayesian task inference

$$p(y \mid x, D) = \sum_{\theta \in \Theta} p(y \mid x, \theta)\, p(\theta \mid D), \qquad p(\theta \mid D) \propto p(\theta) \prod_{i=1}^{m} p(y_i \mid x_i, \theta)$$

$\theta \in \Theta$ hidden task in discrete task space $\Theta$ (integral if continuous; **not** model weights), $D = \{(x_i, y_i)\}_{i=1}^{m}$ demonstrations, $x$ query input, $y$ output, $p(D) > 0$.

$$\begin{aligned}
p(\theta \mid D) &= \frac{p(D \mid \theta)\,p(\theta)}{p(D)} && \text{(Bayes' rule, } p(D) > 0\text{)} \\
&= \frac{p(\theta)\prod_{i=1}^{m} p(x_i, y_i \mid \theta)}{p(D)} && \text{(chain rule + A1: examples cond. indep. given } \theta\text{)} \\
&= p(\theta)\prod_{i=1}^{m} p(y_i \mid x_i, \theta) \cdot \frac{\prod_{i=1}^{m} p(x_i)}{p(D)} && \text{(product rule + A2: } p(x_i \mid \theta) = p(x_i)\text{)}
\end{aligned}$$

- Equation for $p(y \mid x, D)$ uses the **sum rule** (law of total probability) plus $p(y \mid x, D, \theta) = p(y \mid x, \theta)$ and $p(\theta \mid x, D) = p(\theta \mid D)$ (from A2).
- **How the transformer implements it**: not explicitly (no stored task list or Bayes step); the optimal next-token predictor on multi-task pretraining text must behave like this, with attention gathering evidence and the residual stream summing log-likelihoods ($\ln \prod = \sum \ln$).
- Example (capital $\theta_1$ vs largest city $\theta_2$, equal prior $0.5$, correct city prob $0.9$, other city $0.02$): Example 1 (France, Paris) fits both ($0.9$ each) so posterior stays $(0.5, 0.5)$—carries zero information. Example 2 (Australia, Canberra) gives $0.9$ under $\theta_1$ and $0.02$ under $\theta_2$, so $p(\theta_1 \mid D) = 0.45/0.46 = 45/46 \approx 0.978$, $p(\theta_2 \mid D) = 1/46 \approx 0.022$. Query Turkey (law of total probability): $P(\text{Ankara} \mid D) = 0.9(45/46) + 0.02(1/46) \approx 0.881$, $P(\text{Istanbul} \mid D) = 0.02(45/46) + 0.9(1/46) \approx 0.039$.
- Practical rule: **examples consistent with several tasks teach nothing (equal likelihoods cancel during renormalization, so the posterior is unchanged); choose examples that tell tasks apart.**

### View 2 — Forward pass as gradient descent (linear attention)

$$\mathcal{L}(\vec w) = \frac{1}{2m}\sum_{i=1}^{m}(\vec w^\top \vec x_i - y_i)^2, \qquad \hat y_q = \vec w_1^\top \vec x_q = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,(\vec x_i^\top \vec x_q)$$

$\vec x_i, \vec x_q, \vec w \in \mathbb{R}^d$ example inputs, query input, and weight vector; $y_i \in \mathbb{R}$ scalar labels; $m \in \mathbb{Z}_{\ge 1}$ examples; $\eta > 0$ learning rate.

$$\begin{aligned}
\nabla \mathcal{L}(\vec w) &= \frac{1}{m}\sum_{i=1}^{m}(\vec w^\top \vec x_i - y_i)\,\vec x_i && \text{(differentiate } \mathcal{L} \text{ with chain rule)} \\
\vec w_1 &= \vec w_0 - \eta\,\nabla \mathcal{L}(\vec w_0) = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,\vec x_i && \text{(one GD step from } \vec w_0 = \vec 0\text{)} \\
\hat y_q &= \vec w_1^\top \vec x_q = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,(\vec x_i^\top \vec x_q) && \text{(linear attention: keys } \vec x_i\text{, values } y_i\text{, query } \vec x_q\text{)}
\end{aligned}$$

- Weights stay frozen and store the **learning procedure**; the task solution lives only in activations and disappears when the prompt ends; deeper layers act as additional optimization iterations.
- Example ($d=1$, $m=3$, $y = 2x$): examples $(1, 2), (2, 4), (3, 6)$, query $x_q = 4$. Similarities: $4, 8, 12$. Weighted sum: $2(4) + 4(8) + 6(12) = 112$. Scaling by $\eta/m = 1/14$ ($\eta = 3/14$) gives $\hat y_q = 112/14 = 8$.
- For real language tasks the Bayesian view is usually the better description; both mechanisms are established in controlled settings.

### ICL brittleness, KATE, and Chain of Thought (CoT)

- **ICL brittleness**: sensitive to which examples are chosen, their order (models over-weight recent examples, unlike the order-invariant Bayesian product), and format/label balance (majority label bias).
- **KATE** (k-nearest-neighbour-augmented in-context example selection; per-query demonstration selection / retrieval-based few-shot prompting): retrieves the nearest neighbours of the current query; helped under both views (stronger task evidence and larger $\vec x_i^\top \vec x_q$).
- **Chain of thought (CoT)**: asks the model to write intermediate steps before the final answer (via few-shot worked examples or "think step by step").
- **Why CoT works**: each written token is appended to the context and read back by attention in later passes, turning the context into an external **scratchpad** so sequential computation grows with tokens written rather than being bounded by $L_{\text{layers}}$; fixed-depth transformers can solve problems with CoT that they cannot solve in one pass.
- Example (pen problem: 3 pens for 20 rupees, buy 12, pay 100): direct answer often slips to $40$ ($100 - 3 \times 20$); CoT breaks it into $12/3 = 4$ groups, $4 \times 20 = 80$, $100 - 80 = 20$.
- **Structured single-chain variants**: **Least-to-most** (decompose into easier subproblems, solve in order feeding each answer into the next), **Plan-and-solve** (write a plan then execute it; reduces skipped steps, but a wrong plan contaminates the whole trajectory), **Step-back** (ask for the general principle first, then apply to the specific case). Least-to-most and plan-and-solve decompose before solving; step-back abstracts before solving.

$$P(\text{chain correct}) = q^k$$

$k \in \mathbb{Z}_{\ge 1}$ independent steps, $q \in [0, 1]$ per-step success probability, assuming any single error ruins the chain (no self-correction).

- Example: $q = 0.95, k = 10 \implies 0.95^{10} \approx 0.60$ (fails 4 in 10 problems); at $k = 30$, $0.95^{30} \approx 0.21$; at $q = 0.90, k = 10$, $0.90^{10} \approx 0.35$.
- If $q = 1$ then $P(\text{chain correct}) = 1$, and if $k = 1$ then $P(\text{chain correct}) = q$, because there is no compounding error across steps.
- If $q < 1$ and $k$ is large, $q^k \to 0$ exponentially, because independent per-step errors multiply without recovery.
- Common error: CoT alone does not guarantee reliable multi-step answers; one CoT chain is one unchecked sample whose reliability decays as $q^k$, because an early mistake propagates to the end and nothing checks the result.

---

## 4. The System Around the Model
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#4. The System Around the Model|§4]]*

$$\pi_{\theta_{\text{model}}}(y_t \mid x, y_{<t}) \in \Delta^{\lvert \mathcal{V} \rvert - 1}$$

$x \in \mathcal{V}^*$ prompt, $y_t \in \mathcal{V}$ token at step $t \in \mathbb{Z}_{\ge 1}$, $y_{<t} = (y_1, \dots, y_{t-1}) \in \mathcal{V}^{t-1}$ generated prefix, $\theta_{\text{model}}$ fixed model parameters.

- Example (baseline): "Three boxes contain 12 pencils each; five students receive 2 each; how many remain?" gives **26** ($3 \times 12 - 5 \times 2$); a number like "26" is not necessarily one token (tokenization decides).
- **The length of the displayed answer does not reveal the computation used to obtain it**, because hidden internal loops or multi-call procedures may run behind one user-visible reply.

| Component | Role | Example |
|---|---|---|
| **Language model** | Computes next-token probabilities from current context | Assigns probabilities to calculation continuations |
| **Decoder** | Selects tokens, applies generation settings and stopping rules | Greedy selection or stochastic sampling |
| **Controller** (scaffold / harness / orchestrator) | Ordinary software organizing the overall answering procedure | Requests 5 attempts, stores them, decides next action |
| **Evaluator or tool** | Supplies judgments, checks, calculations, or observations | Scores a solution, runs unit tests, evaluates arithmetic |

- Common error: "decoder" in this table does not mean the transformer's decoder blocks; it means the token-selection procedure of [[#2. Decoding|§2]], because the transformer itself is the "language model" component.
- **Every inference-time method in this lecture is a different controller design**; the model only proposes text while the controller decides whether to generate again, evaluate, call a tool, or return.
- Common error: writing "use a calculator" in the prompt does not run a calculator, and a model generating "I should check this with Python" does not execute Python; each only outputs text, because the model has no execution ability inside its forward pass, so a connected tool and controller software must parse the request, run it, and return the result.
- **Who implements what**: users do simple prompting; application developers build repeatable multi-call procedures; providers may embed procedures inside their service.

---

## 5. Test-Time Compute
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#5. Test-Time Compute|§5]]*

- **Test-time compute**: all computation spent on the current problem after training (includes more than final-answer tokens).
- **Test-time compute is the resource; the inference procedure determines its use**; the controller executes that procedure.

| Allocation | What the system does | Potential gain |
|---|---|---|
| **Depth** | Extends one reasoning trajectory | More intermediate calculations, checking, or reconsideration |
| **Breadth** | Generates several complete attempts | Alternative approaches |
| **Verification** | Evaluates answers or steps | Evidence about which attempts are trustworthy |
| **Revision** | Improves an existing attempt using feedback | Correction of identified weaknesses |
| **Search** | Explores alternative partial solutions | A better route before completing an answer |
| **Tools** | Executes calculations, tests, or retrieval | External computation or new information |

$$C_{\text{total}} \approx C_{\text{prompt}} + N L c_g + N c_v + C_{\text{tools}}$$

$N \in \mathbb{Z}_{\ge 1}$ number of attempts, $L > 0$ average generated tokens per attempt, $c_g \ge 0$ cost per generated token (FLOPs, seconds, or dollars), $c_v \ge 0$ evaluation cost per attempt, $C_{\text{prompt}}, C_{\text{tools}} \ge 0$ prompt-processing and tool costs (same unit).

- Example: a 6,000-token budget can be spent as $1 \times 6{,}000$, $3 \times 2{,}000$, or $6 \times 1{,}000$. All have identical generation cost $NL = 6{,}000$, but differ in verification cost $N c_v$, selection need, and latency; none is universally best.
- Common error: equal total compute does not mean equal latency; parallel attempts finish much faster than sequential revisions, because revisions depend on prior answers and feedback and so cannot be parallelized.

| Controller type | Behaviour | Example |
|---|---|---|
| **Fixed in advance** | Follows a predetermined sequence regardless of intermediate results | Generate 5 solutions, then vote |
| **Conditional** | Chooses next action via an explicit rule | Generate code; revise only if tests fail |
| **Adaptive** | Uses available evidence (agreement, scores, tests, spent/remaining budget) to choose next step | Sample another solution, check a disputed step, or stop |

- **Crucial limit**: an adaptive controller ordinarily **does not know whether the current answer is correct**; it decides from imperfect evidence.
- **Two levels of control**: (1) **within one trajectory** (the model generates tokens expressing calculation, reconsideration, or a proposed tool call); (2) **across generations and external operations** (the controller manages calls, candidates, tool execution, search, and stopping).

---

## 6. Sample and Aggregate
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#6. Sample and Aggregate|§6]]*

- Two decisions: (1) **how to sample** ($N$ diverse candidates using $T > 0$); (2) **how to combine**: by **agreement** (self-consistency), by a **scorer** (Best-of-$N$), or by a **judge** (universal self-consistency and cross-model ensembles).

### Self-consistency, binomial majority, and plurality

- **Self-consistency**: sample $N$ reasoning chains at $T > 0$, ignore the reasoning, extract each final answer, and return the most frequent one. Works because there are few ways to be right and many ways to be wrong, so errors scatter.
- Example (pen problem, 5 chains): three differently worded chains give `20`, one gives `40`, one has right reasoning until a final arithmetic slip giving `30`; counting final answers only returns `20`.

$$P(\text{majority of } N \text{ correct}) = \sum_{k = \lfloor N/2 \rfloor + 1}^{N} \binom{N}{k}\, p^k (1-p)^{N-k}, \qquad \binom{N}{k} = \frac{N!}{k!(N-k)!}$$

$N \in \mathbb{Z}_{\ge 1}$ i.i.d. (independent and identically distributed) $\operatorname{Bernoulli}(p)$ chains on a two-answer question, $p \in [0, 1]$ single-chain accuracy, $k$ number of correct chains (strictly $> N/2$; for even $N$, ties at $k = N/2$ are excluded).

$$\begin{aligned}
N = 3:\quad P &= p^3 + 3p^2(1-p) && \text{(at } p=0.6\text{: } 0.216 + 0.432 = 0.648\text{)} \\
N = 5:\quad P &= \binom{5}{3}p^3(1-p)^2 + \binom{5}{4}p^4(1-p) + p^5 && \text{(at } p=0.6\text{: } 0.3456 + 0.2592 + 0.07776 \approx 0.683\text{)}
\end{aligned}$$

- Example (two answers, $p = 0.6$ vs $p = 0.4$): $N=1$: $0.600$ / $0.400$; $N=3$: $0.648$ / $0.352$; $N=5$: $0.683$ / $0.317$; $N=9$: $0.733$ / $0.267$; $N=15$: $0.787$ / $0.213$; $N=25$: $0.846$ / $0.154$; $N=41$: $0.903$ / $0.097$. For odd $N$, $P(\text{maj}; 1-p) = 1 - P(\text{maj}; p)$; moving from $0.60$ to $0.90$ requires **41 chains** (diminishing returns per extra pair).
- With two answers and $p < 0.5$, voting accuracy $\to 0$ as $N \to \infty$, because all wrong chains agree on the same wrong answer, so voting amplifies it.
- With two answers, $p = 0.5$ and odd $N$, accuracy stays $0.5$, because of the exact symmetry between right and wrong.
- **Majority vs plurality**: majority means strictly more than half of votes; **plurality** means more votes than any other single answer. Self-consistency uses plurality in practice.
- Example (plurality): 100 chains give A (correct): 40, B: 20, C: 20, D: 20—**A wins even though 60% are wrong**. Under i.i.d. multinomial $(0.4, 0.2, 0.2, 0.2)$, plurality accuracy is $\approx 0.51$ ($N=5$), $\approx 0.69$ ($N=15$), $\approx 0.89$ ($N=41$).
- **Condition for voting to help**: correct answer probability $p_0 > \max_{1 \le j \le M-1} p_j$ (more common than every single wrong answer, not necessarily $> 0.5$, because wrong votes scatter across several wrong answers while correct votes concentrate).
- **Two caveats & cost**: (1) chains from one model are **not independent** (shared misconceptions cause real gains to level off); (2) temperature must be $> 0$ (at $T = 0$ all chains are identical). Cost is $N\times$ tokens ($N L c_g$), parallelizable so paid in compute rather than latency.
- Common error: voting does not know which answer is true; it only amplifies the most common answer, so under shared misconceptions, or with two answers and $p < 0.5$, it amplifies the wrong answer.
- **Universal self-consistency (USC)**: for free-form outputs that cannot be exact-matched (e.g. summaries), show all $N$ candidates to a judge model in one prompt and ask it to pick the candidate most consistent with the others (differs from self-aggregation, which may write a new merged answer).

### Best-of-N (BoN), coverage, and three verifier cases

$$P(\text{coverage}) = 1 - (1-p)^N, \qquad P(\text{returned correct}) = P(\text{coverage}) \times P(\text{correct selected} \mid \text{coverage})$$

$N \in \mathbb{Z}_{\ge 1}$ i.i.d. candidates, $p \in [0, 1]$ per-candidate accuracy. Coverage is also reported as **pass@$N$**.

- **Best-of-$N$ (BoN)**: generate $N$ candidates, score each with a **verifier** (unit tests, trained reward model, or judge model), and return the top one. **The generator sets the ceiling (coverage); the verifier sets how much of it is delivered.**
- Example ($p = 0.2$): coverage $= 0.20$ ($N=1$), $1 - 0.8^5 \approx 0.67$ ($N=5$), $1 - 0.8^{10} \approx 0.89$ ($N=10$), $1 - 0.8^{20} \approx 0.99$ ($N=20$).

$$P_{\text{Case 2}}(\text{selected correct}) \xrightarrow{N \to \infty} \frac{p\,a_{\text{TP}}}{p\,a_{\text{TP}} + (1-p)\,b_{\text{FP}}}, \qquad P_{\text{Case 3}}(\text{returned correct}) = (1 - p_{\text{mis}})^N - p_{\text{ord}}^N$$

$a_{\text{TP}} \in [0, 1]$ verifier true-positive rate, $b_{\text{FP}} \in [0, 1]$ false-positive rate (with $p_{\text{acc}} = p\,a_{\text{TP}} + (1-p)\,b_{\text{FP}} > 0$); $p_{\text{mis}}$ probability a candidate is wrong and misleading (high score), $p_{\text{ord}} = 1 - p - p_{\text{mis}}$ wrong and ordinary (low score).

$$\begin{aligned}
\text{Case 2:}\quad P(\text{correct} \mid \text{accepted}) &= \frac{p\,a_{\text{TP}}}{p\,a_{\text{TP}} + (1-p)\,b_{\text{FP}}} && \text{(Bayes' rule; } 1 - (1 - p_{\text{acc}})^N \to 1\text{)} \\
\text{Case 3:}\quad P(\text{correct returned}) &= P(\text{no misleading}) - P(\text{all ordinary wrong}) && (\{\text{all ord. wrong}\} \subseteq \{\text{no misl.}\}) \\
&= (1 - p_{\text{mis}})^N - p_{\text{ord}}^N && \text{(for } p=0.2, p_{\text{mis}}=0.04\text{: } 0.96^N - 0.76^N\text{)}
\end{aligned}$$

| Verifier case | Formula ($p = 0.2$) | Large-$N$ behaviour | Example numbers |
|---|---|---|---|
| **Case 1: Perfect** ($a_{\text{TP}}=1, b_{\text{FP}}=0$, e.g. thorough unit tests) | $1 - (1-p)^N$ | Approaches $1$ (equals coverage) | $0.20, 0.67, 0.89, 0.99$ at $N=1,5,10,20$ |
| **Case 2: Noisy accept/reject** ($a_{\text{TP}}=0.9, b_{\text{FP}}=0.1$) | $\to \frac{p a_{\text{TP}}}{p a_{\text{TP}} + (1-p) b_{\text{FP}}}$ | Plateaus at verifier precision | $0.18/(0.18+0.08) = 9/13 \approx 0.69$ ceiling |
| **Case 3: Foolable scorer** (5% of wrong are misleading: $p_{\text{mis}}=0.04, p_{\text{ord}}=0.76$) | $0.96^N - 0.76^N$ | Peaks then collapses to $0$ | Peaks at $N=8$ ($0.610$, $N^* \approx 8.16$); at $N=50$ coverage $1.000$ but delivered $0.130$ (lost in selection $0.870$) |

- **Lost in selection** $=$ coverage $-$ delivered accuracy (a correct candidate was in the pool, but the verifier returned a wrong one).
- Incomplete unit tests ($b_{\text{FP}} > 0$) turn Case 1 into Case 2, because wrong programs slip through and cap accuracy at the verifier's precision.

### Cross-model ensembles and the sampling gap

- **Mixture-of-agents**: multiple different models propose answers; an aggregator model combines them (can stack in layers).
- **Multi-agent debate**: multiple model instances answer, read each other's reasoning, and revise over rounds; final answer by vote or judge.
- **Fair baseline rule**: 3 agents $\times$ 3 rounds costs $\ge 9$ calls, so compare against self-consistency with the **same number of calls**.
- **Gap that remains**: independent samples run failed chains all the way to the end—**we pay full price for every failure.**

---

## 7. Search over Reasoning
*Full notes: [[Lecture_11_Inference_Time_Improvements_Part1#7. Search over Reasoning|§7]]*

- Core idea: judge **partial solutions**, abandon bad branches early, and spend saved compute on promising ones.
- **Reasoning tree**: **root** = problem, **node** = partial solution (steps so far), **edge** = one candidate next thought, **root-to-leaf path** = complete solution.
- **Three ingredients of any search**: (1) **proposer** (model generating next thoughts), (2) **evaluator** (model, trained scorer, or external check), (3) **search strategy** (which node to expand next).

### Process Reward Models (PRMs) and PRM beam search

- **PRM (Process Reward Model)**: a separate, usually small model trained to score **intermediate reasoning steps** (unlike an ORM, outcome reward model, which scores only final answers).
- Step labels come from human annotators or automatic rollouts (completing from that step many times and measuring how often the final answer is right).
- **PRM beam search** (beam width $b \in \mathbb{Z}_{\ge 1}$, branching factor $k_{\text{br}} \in \mathbb{Z}_{\ge 1}$):
  1. Keep $b$ partial solutions (the beam).
  2. Sample $k_{\text{br}}$ candidate next steps from each, yielding $b \times k_{\text{br}}$ candidates.
  3. Score all $b \times k_{\text{br}}$ candidates with the PRM and keep the best $b$ **overall** (not best per parent—both survivors can come from one parent).
  4. Repeat until complete, then return the highest-scoring solution.
- Example (pen problem, $b=2, k_{\text{br}}=3$): 6 candidates scored, top 2 kept (0.95 from Beam 1 and 0.80 from Beam 2). With $b=4, k_{\text{br}}=4$, each round scores 16 and keeps 4.
- **Limitation**: a PRM must be trained and works only in its training domain.

### Tree of Thoughts (ToT)

- **ToT (Tree of Thoughts)** uses the **same model** as both proposer (**propose prompt**) and evaluator (**value prompt**, rating states **sure**, **likely**, or **impossible**), organized by **BFS** (breadth-first search: keep best $b$ at each level, identical to PRM beam search with the model replacing the PRM) or **DFS** (depth-first search: follow best branch and backtrack on dead ends).
- Example (Game of 24 on `4 9 10 13`, BFS $b=2$): Level 1 keeps A ($13-9=4$, rated sure) and B ($10+13=23$, rated likely), pruning C and D (impossible); Level 2 expands A and B, exposes B's dead ends, and keeps $10-4=6$; Level 3 yields $(10-4)(13-9) = 24$. Uses $4$ propose + $9$ value $= 13$ calls (vs 1 for CoT). Paper accuracy: **4%** (CoT), **45%** (ToT $b=1$), **74%** (ToT $b=5$)—the beam insures against wrong ratings.
- **Weakness of ToT**: trusts the evaluator's first impression and discards branches permanently.

### Multi-armed bandits, UCT, and Monte Carlo Tree Search (MCTS)

- **Multi-armed bandit** ($K \in \mathbb{Z}_{\ge 2}$ arms, unknown expected rewards $\mu_i \in [0, 1]$, horizon $H \in \mathbb{Z}_{\ge 1}$ plays): trade off **exploitation** (play best average so far) vs **exploration** (try less-played arms).
- **Expected cumulative regret**: $\operatorname{Regret}(H) = H\mu^* - \sum_{t=1}^{H} \mathbb{E}[\mu_{A_t}]$ where $\mu^* = \max_{1 \le i \le K} \mu_i$. Never exploring gives **linear** regret; optimal strategies achieve **logarithmic** regret in $H$.
- **Three bandit strategies**: (1) **Epsilon-greedy** (random arm with prob $\epsilon \in (0, 1)$; explores blindly); (2) **UCB** (upper confidence bound: mean plus bonus shrinking with plays—optimism in proportion to ignorance); (3) **Thompson sampling** (sample from each arm's posterior belief and play the highest—each arm is played with its posterior probability of being best).
- **Beta belief (Thompson sampling)**: the belief over an arm's payout rate is a Beta distribution; its standard deviation shrinks roughly like $1/\sqrt{n_i}$ after $n_i$ plays.
- Example: arm A ($0.7$ over 15 plays) has belief with mean $\approx 0.68$ and SD $\approx 0.11$; arm C ($0.4$ over 1 play) has belief with mean $\approx 0.47$ and SD $\approx 0.25$.

$$\operatorname{UCT}(s, a) = Q(s, a) + c\sqrt{\frac{\ln N(s)}{N(s, a)}}$$

$Q(s, a) \in [0, 1]$ average value of branch $(s, a)$, $N(s) \in \mathbb{Z}_{\ge 1}$ parent visits, $N(s, a) \in \mathbb{Z}_{\ge 1}$ child/edge visits, $c > 0$ exploration constant ($c = \sqrt{2}$ in classic UCB1 from Hoeffding's inequality); unvisited children ($N(s, a) = 0$) get $\operatorname{UCT} = +\infty$.

- Why each piece of UCT (upper confidence bound applied to trees): $\ln N(s)$ slowly grows a neglected child's bonus; $N(s, a)$ in the denominator shrinks it on each visit; $\sqrt{\cdot}$ reflects the $1/\sqrt{n_i}$ standard error of a mean; larger $c$ explores more and $c \to 0^+$ is pure exploitation, because $c$ scales the bonus relative to $Q(s, a)$.
- Example ($N(s) = 20, \ln 20 \approx 3.00, c = 1$; A: $0.7$ in 15, B: $0.5$ in 4, C: $0.4$ in 1): Iter 1 scores A $1.15$, B $1.37$, C **$2.13$**, selecting C ($v=0$), updating C to avg $0.20$ over 2 tries. Iter 2 ($N(s)=21$) scores A $1.15$, B $1.37$, C **$1.43$**, selecting C again ($v=0$), updating C to avg $0.13$ over 3 tries. Iter 3 ($N(s)=22$) scores A $1.15$, B **$1.38$**, C $1.15$, selecting B ($v=0.9$), updating B to avg $0.58$ over 5 tries (leading Iter 4 at $1.37$ vs $1.16$).
- **Four phases of MCTS (Monte Carlo Tree Search)** (per iteration: 1 propose call + $\ge 1$ evaluate call):
  1. **Select**: from root, follow highest UCT child until reaching a node with fewer than $k_{\text{br}}$ children.
  2. **Expand**: sample one next thought as a new child $u$ initialized with $N(u) = 0, Q(u) = 0$.
  3. **Evaluate**: assign value $v \in [0, 1]$ via model rating or quick rollout + check.
  4. **Backpropagate**: for every node $u$ on the path from new child to root, update count first, then running mean:

$$N(u) \leftarrow N(u) + 1, \qquad Q(u) \leftarrow Q(u) + \frac{v - Q(u)}{N(u)}$$

$$\begin{aligned}
Q_{\text{new}} &= \frac{Q_{\text{old}}(N_{\text{new}} - 1) + v}{N_{\text{new}}} && \text{(recover sum of prior } N_{\text{new}} - 1 \text{ values, add } v\text{)} \\
&= Q_{\text{old}} + \frac{v - Q_{\text{old}}}{N_{\text{new}}} && \text{(holds even at } N_{\text{new}} = 1 \implies Q_{\text{new}} = v\text{)}
\end{aligned}$$

- Common error: MCTS backpropagation does not compute gradients; it propagates the scalar evaluation $v$ up the tree to update $N(u)$ and $Q(u)$, because no weights change and no derivatives are taken.
- **Final answer selection**: walk down the **most visited** child at each level (visit counts beat averages because an average can rest on one lucky evaluation). **Nothing is ever pruned from the tree**; phases only decide where the next call goes.
- **Game trees vs reasoning trees**: in board games, rules supply legal moves and win/loss rewards; in reasoning, the model usually supplies both, so the evaluator matters more than the search strategy.
- Common error: tree search does not fix a flawed self-evaluator; it organizes the model's judgment more efficiently, not more trustworthily, because a model that thinks a wrong step is right will both propose it and rate it highly.

### RAP, LATS, search cost, and limits

| Dimension     | RAP (Reasoning via Planning)                                          | LATS (Language Agent Tree Search)                                            |
| ------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Search        | MCTS                                                                  | MCTS                                                                         |
| Action effect | Imagined by model acting as **world model** (explicit state per node) | Executed in a **real environment** returning an **observation**              |
| Evaluation    | Model's action likelihood + predicted-state match to goal             | Environment observation (e.g. fraction of unit tests passed) + model rating  |
| After failure | Nothing                                                               | Written **reflection** on why it failed, seen by later attempts              |
| Requirement   | None beyond the model                                                 | Environment must allow returning to earlier states (read-only or resettable) |

- Example (RAP on Blocksworld): agent proposes actions ("unstack yellow from red"), world model predicts next explicit state ("hand holding yellow, red clear"), all inside imagination—unchecked against reality.
- Example (LATS on median function): executes candidate code, observes "3 of 5 tests pass, fails on even length" (score $0.6$ + model rating), reflects ("average two middle elements for even length") for next attempt. LATS is the first method whose evaluation is not purely the model's own opinion (the agent loop).
- An irreversible action in LATS (e.g. sending an email) breaks MCTS, because MCTS repeatedly returns to earlier nodes to explore alternatives.
- **When search pays off**: (1) task decomposes into steps, (2) partial states can be reliably evaluated, (3) mistakes are detectable before the end (puzzles, math, code satisfy all three; open-ended writing does not).

$$\text{BFS search calls} \le b \times k_{\text{br}} \times d_{\text{depth}} \quad (\text{exact from single root: } k_{\text{br}} + (d_{\text{depth}} - 1) b k_{\text{br}})$$

$b \in \mathbb{Z}_{\ge 1}$ beam width, $k_{\text{br}} \in \mathbb{Z}_{\ge 1}$ candidates per kept node, $d_{\text{depth}} \in \mathbb{Z}_{\ge 1}$ depth (generations plus a similar number of evaluations).

- Example: $b = 5, k_{\text{br}} = 5, d_{\text{depth}} = 3 \implies$ up to $75$ generations + $75$ evaluations ($55$ from a single root if level 1 proposes $5$).
- **Equal-budget rule**: justify search by measurement at equal token budget; Best-of-$N$ with a good verifier is often competitive.

| Evaluator \ Strategy | BFS / DFS | Beam search | MCTS |
|---|---|---|---|
| Model's own judgment | Tree of Thoughts | — | RAP |
| Trained scorer (PRM) | — | PRM beam search | — |
| Environment feedback | — | — | LATS (plus model rating) |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Softmax | $p_i = e^{z_i} / \sum_{j=1}^{\lvert \mathcal{V} \rvert} e^{z_j}$, $\vec z \in \mathbb{R}^{\lvert \mathcal{V} \rvert}$ | [[#2. Decoding\|§2]], [[Lecture_11_Inference_Time_Improvements_Part1#2.1 From logits to probabilities\|full §2.1]] |
| Logit gap to probability ratio | $p_i / p_j = e^{z_i - z_j}$ | [[#2. Decoding\|§2]], [[Lecture_11_Inference_Time_Improvements_Part1#2.1 From logits to probabilities\|full §2.1]] |
| Temperature scaling | $p_i(T) = e^{z_i/T} / \sum_{j=1}^{\lvert \mathcal{V} \rvert} e^{z_j/T}$ ($T > 0$); ratio $e^{(z_i - z_j)/T}$ | [[#2. Decoding\|§2]], [[Lecture_11_Inference_Time_Improvements_Part1#2.4 Temperature\|full §2.4]] |
| Min-$p$ threshold | Keep $i$ if $p_i \ge r \cdot \max_{1 \le j \le \lvert \mathcal{V} \rvert} p_j$, $r \in (0, 1]$ | [[#2. Decoding\|§2]], [[Lecture_11_Inference_Time_Improvements_Part1#2.5 Truncation - top-k, nucleus and min-p\|full §2.5]] |
| Contrastive score | $\operatorname{score}(x) = \ln p_{\text{strong}}(x) - \ln p_{\text{weak}}(x)$, $x \in \mathcal{V}_{\text{plaus}}$ | [[#2. Decoding\|§2]], [[Lecture_11_Inference_Time_Improvements_Part1#2.6 Contrastive methods\|full §2.6]] |
| Classifier-free guidance (CFG) | $\vec z_{\text{guided}} = \vec z_{\text{w/o}} + \gamma(\vec z_{\text{with}} - \vec z_{\text{w/o}})$, $\vec z \in \mathbb{R}^{\lvert \mathcal{V} \rvert}$ | [[#2. Decoding\|§2]], [[Lecture_11_Inference_Time_Improvements_Part1#2.8 Classifier-free guidance and the cost of contrast\|full §2.8]] |
| ICL Bayesian prediction | $p(y \mid x, D) = \sum_{\theta \in \Theta} p(y \mid x, \theta)\,p(\theta \mid D)$ | [[#3. In-Context Learning and Prompting\|§3]], [[Lecture_11_Inference_Time_Improvements_Part1#3.2 View one - the model infers which task it is in\|full §3.2]] |
| ICL task posterior | $p(\theta \mid D) \propto p(\theta)\prod_{i=1}^{m} p(y_i \mid x_i, \theta)$ | [[#3. In-Context Learning and Prompting\|§3]], [[Lecture_11_Inference_Time_Improvements_Part1#3.2 View one - the model infers which task it is in\|full §3.2]] |
| One GD step as linear attention | $\hat y_q = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,(\vec x_i^\top \vec x_q)$, $\vec x_i, \vec x_q \in \mathbb{R}^d$, $\eta > 0$ | [[#3. In-Context Learning and Prompting\|§3]], [[Lecture_11_Inference_Time_Improvements_Part1#3.5 View two - the forward pass runs a learning algorithm\|full §3.5]] |
| Chain reliability | $P(\text{chain correct}) = q^k$ ($k \in \mathbb{Z}_{\ge 1}$ indep. steps, $q \in [0, 1]$) | [[#3. In-Context Learning and Prompting\|§3]], [[Lecture_11_Inference_Time_Improvements_Part1#3.11 The cost of a chain\|full §3.11]] |
| Autoregressive next-token distribution | $\pi_{\theta_{\text{model}}}(y_t \mid x, y_{<t}) \in \Delta^{\lvert \mathcal{V} \rvert - 1}$ | [[#4. The System Around the Model\|§4]], [[Lecture_11_Inference_Time_Improvements_Part1#4.2 The token-generation loop\|full §4.2]] |
| Test-time compute cost | $C_{\text{total}} \approx C_{\text{prompt}} + N L c_g + N c_v + C_{\text{tools}}$ | [[#5. Test-Time Compute\|§5]], [[Lecture_11_Inference_Time_Improvements_Part1#5.2 A fixed budget and a cost model\|full §5.2]] |
| Majority of 3 chains | $p^3 + 3p^2(1-p)$ (i.i.d., two answers) | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.4 Majority of three chains\|full §6.4]] |
| Binomial coefficient | $\binom{N}{k} = \frac{N!}{k!(N-k)!}$ ($0 \le k \le N$) | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.5 Majority of five chains\|full §6.5]] |
| Majority of $N$ chains | $\sum_{k = \lfloor N/2 \rfloor + 1}^{N} \binom{N}{k} p^k (1-p)^{N-k}$ (i.i.d., two answers) | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.6 The general majority formula\|full §6.6]] |
| Coverage (pass@$N$) | $1 - (1-p)^N$ (i.i.d.; equals delivered accuracy if verifier is perfect) | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.12 Coverage - is there a correct candidate at all\|full §6.12]] |
| Delivered accuracy | $P(\text{coverage}) \times P(\text{correct selected} \mid \text{coverage})$ | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.12 Coverage - is there a correct candidate at all\|full §6.12]] |
| Noisy verifier precision (Case 2) | $\frac{p\,a_{\text{TP}}}{p\,a_{\text{TP}} + (1-p)\,b_{\text{FP}}}$ ($\approx 0.69$ for $p=0.2, a_{\text{TP}}=0.9, b_{\text{FP}}=0.1$) | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.14 Case 2 - a noisy accept-or-reject verifier\|full §6.14]] |
| Foolable scorer (Case 3) | $(1 - p_{\text{mis}})^N - p_{\text{ord}}^N = 0.96^N - 0.76^N$ (peaks at $N=8, \approx 0.610$) | [[#6. Sample and Aggregate\|§6]], [[Lecture_11_Inference_Time_Improvements_Part1#6.15 Case 3 - a scorer that can be fooled\|full §6.15]] |
| Bandit cumulative regret | $\operatorname{Regret}(H) = H\mu^* - \sum_{t=1}^{H} \mathbb{E}[\mu_{A_t}]$ (optimal: $O(\ln H)$) | [[#7. Search over Reasoning\|§7]], [[Lecture_11_Inference_Time_Improvements_Part1#7.6 The multi-armed bandit problem\|full §7.6]] |
| UCT selection rule | $\operatorname{UCT}(s, a) = Q(s, a) + c\sqrt{\ln N(s) / N(s, a)}$ ($N(s), N(s, a) \ge 1, c > 0$) | [[#7. Search over Reasoning\|§7]], [[Lecture_11_Inference_Time_Improvements_Part1#7.7 The selection rule (UCT)\|full §7.7]] |
| MCTS backpropagation | $N(u) \leftarrow N(u) + 1$, $Q(u) \leftarrow Q(u) + (v - Q(u))/N(u)$ | [[#7. Search over Reasoning\|§7]], [[Lecture_11_Inference_Time_Improvements_Part1#7.9 The four phases of MCTS\|full §7.9]] |
| BFS search call bound | $\le b \times k_{\text{br}} \times d_{\text{depth}}$ generations plus similar evaluations | [[#7. Search over Reasoning\|§7]], [[Lecture_11_Inference_Time_Improvements_Part1#7.13 When search pays off, and what it costs\|full §7.13]] |

---

## Summary

- **Why inference time ([[#1. Why Inference Time|§1]])**
  - Weights remain frozen; changing readout, input, computation, or surrounding system can shift scores more than jumping a model generation.
  - A single forward pass gives fixed compute per token ($L_{\text{layers}}$ layers), so extra compute comes only from more tokens inside the model or more calls outside it: generate more, then select well.
  - Each method family closes the gap left by the previous one, moving from decoding to prompting, sample-and-aggregate, and search over reasoning.
- **Decoding ([[#2. Decoding|§2]])**
  - Softmax turns a logit gap $\Delta z$ into probability ratio $e^{\Delta z}$; temperature $T > 0$ divides every gap by $T$ ($T \to 0^+$ gives greedy, $T \to +\infty$ gives uniform) without ever removing the tail.
  - Greedy and beam search produce bland, repetitive open-ended text; pure sampling risks the unreliable long tail; top-$k$, nucleus (top-$p$), and min-$p$ truncate the tail before renormalizing.
  - Contrastive scoring $\ln p_{\text{strong}} - \ln p_{\text{weak}}$ (guarded by a min-$p$ plausibility filter) isolates what the strong predictor knows; weak predictors yield contrastive decoding (small model), DoLa (early layer), and CFG (no prompt, $\vec z_{\text{guided}} = \vec z_{\text{w/o}} + \gamma(\vec z_{\text{with}} - \vec z_{\text{w/o}})$).
  - Constrained decoding masks illegal logits to $-\infty$, guaranteeing valid format (not correct content); put reasoning fields before answer fields. Decoding cannot fix a wrong plan.
- **In-context learning and prompting ([[#3. In-Context Learning and Prompting|§3]])**
  - Bayesian view: prompt examples update the task posterior $p(\theta \mid D) \propto p(\theta)\prod_i p(y_i \mid x_i, \theta)$ and prediction averages over tasks; ambiguous examples (Paris) carry zero information while disambiguating ones (Canberra) shift the posterior sharply.
  - Learning-algorithm view: one gradient step from $\vec w_0 = \vec 0$ on squared-error loss equals linear attention $\hat y_q = \frac{\eta}{m}\sum_i y_i(\vec x_i^\top \vec x_q)$ with keys $\vec x_i$ and values $y_i$; weights store the learning procedure, activations hold the task solution.
  - ICL is brittle to example choice, order, and label balance; retrieving per-query nearest neighbours (KATE) reliably helps.
  - CoT turns written tokens into an external scratchpad read back by attention, letting sequential compute grow with token count; variants add structure (least-to-most, plan-and-solve, step-back), but a $k$-step chain succeeds with $q^k$ ($0.95^{10} \approx 0.60$) and goes unchecked.
- **System and test-time compute ([[#4. The System Around the Model|§4]], [[#5. Test-Time Compute|§5]])**
  - Four components: language model, decoder (token selector), controller (scaffold/harness/orchestrator), and evaluator or tool; displayed answer length hides true compute, and text instructions alone never run tools.
  - Six compute allocations (depth, breadth, verification, revision, search, tools) with cost $C_{\text{total}} \approx C_{\text{prompt}} + NLc_g + Nc_v + C_{\text{tools}}$; fixed, conditional, or adaptive controllers act on imperfect evidence.
  - Parallel attempts trade compute for lower latency, whereas sequential revisions cannot be parallelized.
- **Sample and aggregate ([[#6. Sample and Aggregate|§6]])**
  - Self-consistency samples $N$ chains at $T > 0$ and votes on final answers; binary majority follows the binomial tail ($p=0.6$ gives $0.648, 0.683, 0.903$ at $N=3,5,41$), hurts when $p < 0.5$ with two answers, and helps under plurality whenever $p_0 > \max_{j \ge 1} p_j$; USC uses a judge for free-form outputs.
  - Best-of-$N$ splits into coverage $1-(1-p)^N$ (generator ceiling) and selection (verifier): a perfect verifier delivers full coverage, a noisy accept/reject verifier plateaus at precision $p a_{\text{TP}}/(p a_{\text{TP}} + (1-p)b_{\text{FP}})$, and a foolable scorer ($0.96^N - 0.76^N$) peaks ($N=8, 0.610$) and falls ($N=50, 0.130$).
  - Cross-model ensembles (mixture-of-agents, multi-agent debate) add diversity but must beat equal-call self-consistency; independent sampling still pays full price for failed chains.
- **Search over reasoning ([[#7. Search over Reasoning|§7]])**
  - Reasoning trees evaluate partial solutions to prune early; PRM beam search keeps the best $b$ of $b \times k_{\text{br}}$ extensions overall (domain-bound), while ToT uses the model to propose and rate (sure/likely/impossible) under BFS/DFS (Game of 24: 4% for CoT, 45% at $b=1$, and 74% at $b=5$, using 13 calls for the small example).
  - MCTS fixes ToT's irreversible pruning by balancing exploitation and exploration via $\operatorname{UCT}(s, a) = Q(s, a) + c\sqrt{\ln N(s)/N(s, a)}$ through select, expand, evaluate, and running-mean backpropagate; nothing is pruned and the final path follows most-visited children.
  - RAP runs MCTS in imagination (model as agent + world model, unchecked); LATS executes actions in a resettable real environment, combining observations with ratings and reflections on failure.
  - Search pays off when tasks decompose, partial states are scorable, and errors appear early (cost $\le b k_{\text{br}} d_{\text{depth}}$ generations plus evaluations); compare at equal budget, and note that self-evaluation search organizes judgment without making it more trustworthy.
