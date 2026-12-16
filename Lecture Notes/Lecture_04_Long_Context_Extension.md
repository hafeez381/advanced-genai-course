---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[002-Long Context Extension - Complete.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE]] · [[Lecture_05_Attention_and_Multi_Head_Attention]] → · Cheatsheet: [[Lecture_04_Long_Context_Extension_Cheatsheet]] · Merged L5–7: [[Lectures_05-07_The_Transformer_Block]] →
Concepts: [[Long-Context Extension]]
%% nav:end %%

> [!info] Study time: about 1 h 15 min
> Reading about 45 min and taking notes about 30 min. Estimated from the note's length (5,147 words) read at 100 words per minute (maths-heavy: 59 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# Long-Context Extension (CS5326 — Advanced GenAI and Agents, Lecture 4)

*The [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3. Rotary Position Embeddings (RoPE)|RoPE (rotary positional embedding) notes]] ended with three problems RoPE alone doesn't solve: unfamiliar rotations at long distances, lost local detail under uniform compression, and attention dilution. This lecture covers the progression of fixes—==PI (position interpolation)==, ==NTK (neural tangent kernel)==-aware scaling, NTK-by-parts, and ==YaRN (Yet another RoPE extensioN)==—plus ==ALiBi (Attention with Linear Biases)== as an alternative branch.*

## Topic Inventory

- 1. The Problem and the Setup
  - 1.1 The central question and readings
  - 1.2 Conventions: four rotating hands
  - 1.3 The running baseline
- 2. Why Extrapolation Fails, Precisely
  - 2.1 The unseen-angle diagnosis
  - 2.2 Turns completed in training, $r_i$
  - 2.3 Where the crossover lands
  - 2.4 Empirical evidence
- 3. Position Interpolation
- 4. NTK-Aware Scaling
  - 4.1 Idea and mechanism
  - 4.2 Choosing the new base
  - 4.3 Running example and flaw
  - 4.4 Dynamic scaling
- 5. NTK-by-Parts
- 6. YaRN
  - 6.1 Part 1: by-parts frequencies
  - 6.2 The second problem: attention got flatter
  - 6.3 Part 2: attention temperature
  - 6.4 What sharpening can and cannot restore
  - 6.5 The running example under all methods
- 7. ALiBi: A Different Branch
- 8. Comparing the Methods
- 9. The NTK Background Behind the Name

---

## Concept Map

![[02 - Attachments/CS5326_L04_concept_map.svg|850]]

*The map follows the lecture's ladder of fixes. The setup ([[#1. The Problem and the Setup|§1]]) and the diagnosis of why extrapolation fails ([[#2. Why Extrapolation Fails, Precisely|§2]]) lead to position interpolation ([[#3. Position Interpolation|§3]]), then NTK-aware scaling ([[#4. NTK-Aware Scaling|§4]]), NTK-by-parts ([[#5. NTK-by-Parts|§5]]) and YaRN ([[#6. YaRN|§6]]), each keyed to a finer quantity than the last. ALiBi ([[#7. ALiBi A Different Branch|§7]]) branches off by dropping rotation, the NTK background ([[#9. The NTK Background Behind the Name|§9]]) explains the name in [[#4. NTK-Aware Scaling|§4]], and the comparison ([[#8. Comparing the Methods|§8]]) collects every method.*

**The lecture in one walk-through.**

1. The question is how to fit a longer sequence into the model's positional experience without blurring nearby tokens; each RoPE pair has angle $\phi_i(p)=p\,\omega_i$ with $\omega_i=b^{-2i/d_k}$, and the baseline pair gives $\cos 1\approx 0.5403$ at distance 10 ([[#1. The Problem and the Setup|§1]]).
2. Extrapolation fails because slow pairs only saw an arc of angles in training. The number of turns a pair completed, $r_i=L\omega_i/(2\pi)$, decides which pairs are in danger; for $d_k=128$ and $L=4096$ the crossover is at $i\approx 45$, leaving the last 18 pairs ($i=46,\dots,63$) under one turn ([[#2. Why Extrapolation Fails, Precisely|§2]]).
3. Position interpolation replaces $p$ by $p/s$, so no unseen angle ever appears, but every pair is slowed equally: the baseline contribution moves from $\approx 0.5403$ to $\cos 0.25\approx 0.9689$ and fast pairs lose local resolution ([[#3. Position Interpolation|§3]]).
4. NTK-aware scaling keeps the fast pairs and slows the slow ones by raising the base to $b'=b\,s^{d_k/(d_k-2)}$, but its schedule follows the pair index, not the turns completed ([[#4. NTK-Aware Scaling|§4]]).
5. NTK-by-parts keys the slowdown on $r_i$: pairs under one turn are fully interpolated, pairs over 32 turns are untouched, and a linear ramp joins them ([[#5. NTK-by-Parts|§5]]).
6. YaRN adds an attention temperature to by-parts, because softmax over $s\times$ more keys is flatter ($\approx 66\%$ falls to $\approx 11\%$ in the toy case); scaling the score by $c^2=1/t$ with $c=0.1\ln s+1$ restores it ([[#6. YaRN|§6]]).
7. ALiBi is a different branch: it drops rotation and subtracts $m(p-j)$ (for head slope $m>0$ and $p\ge j$) from the score, which extrapolates for free but caps long-range retrieval ([[#7. ALiBi A Different Branch|§7]]).
8. The comparison table lists each method's idea against its downside, and the NTK background explains that the name records a motivation (do not destroy high-frequency detail), not a computed kernel. [[#8. Comparing the Methods|§8]], [[#9. The NTK Background Behind the Name|§9]]

---

## 1. The Problem and the Setup

### 1.1 The central question and readings

> **How do we fit a longer sequence into a model's positional experience while preserving useful distinctions between nearby tokens?**

The two halves conflict. ==Making long distances familiar means compressing positions, and compressing positions squeezes neighbours together.== Every method answers "compress **what**, by **how much**, and **where**".

| # | Topic | Reference |
|---|---|---|
| 1 | Sinusoidal PE (positional encoding) | Vaswani et al. 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762), Section 3.5 only |
| 2 | RoPE | Su et al. 2024 (RoFormer (the paper that introduced RoPE)), [arXiv:2104.09864](https://arxiv.org/abs/2104.09864), Sections 3.2–3.4 incl. long-term decay |
| 3 | Position interpolation | Chen et al. 2023, [arXiv:2306.15595](https://arxiv.org/abs/2306.15595), Section 2 + bound in Section 3 |
| 4 | NTK-aware | bloc97, Reddit r/LocalLLaMA, June 2023 (cited by Code Llama, Qwen) |
| 5 | Dynamic NTK | emozilla, Reddit r/LocalLLaMA, June 2023 |
| 6 | NTK-by-parts & YaRN | Peng et al., ICLR 2024, [arXiv:2309.00071](https://arxiv.org/abs/2309.00071), all of Section 3 |
| 7 | ALiBi | Press, Smith, Lewis, ICLR 2022, [arXiv:2108.12409](https://arxiv.org/abs/2108.12409) |

Optional: Jacot et al. 2018 (NTK, [arXiv:1806.07572](https://arxiv.org/abs/1806.07572), Sections 1, 2, 5) and Tancik et al. 2020 (Fourier features, [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)). See [[#9. The NTK Background Behind the Name|§9]].

**A formula can outgrow its training.** ==$\phi_i(p) = p\,\omega_i$ is perfectly defined at $p = 12{,}000$ even if training stopped at 4,000. The formula doesn't break; **what the model learned** about those angles doesn't generalize.== Scenario: a model trained at 4k tokens needs to handle 12-16k at inference.

### 1.2 Conventions: four rotating hands

**Notation used throughout this note.** Every vector is a column: for a single 2D RoPE pair, $\vec q, \vec k \in \mathbb{R}^2$ are the unrotated projected query and key (full head vectors lie in $\mathbb{R}^{d_k}$ with even head width $d_k$), and $\vec q_p = R_p\vec q$, $\vec k_j = R_j\vec k$ are the rotated vectors at integer query position $p \ge 0$ and key position $j \ge 0$. Pair $i \in \{0, \dots, d_k/2 - 1\}$ has angular frequency $\omega_i = b^{-2i/d_k}$ (in radians per token) and rotation angle $\phi_i(p) = p\,\omega_i$ (in radians). *Notation made precise:* the slides write $d$ for head width, alternate between $\omega_i$ and $\theta_i$ for angular frequency, alternate between $(p, j)$ and $(m, n)$ for positions, and reuse $b$ for both the RoPE base and a content angle, $p$ for both position and an exponent, $\alpha, \beta$ for both content angles and turn thresholds, and $\gamma$ for both the NTK-by-parts ramp and Fourier features. Here each symbol keeps one meaning throughout: $d_k$ is head width, $\omega_i$ is angular frequency, $b > 1$ is the RoPE base, $p$ and $j$ are query and key positions (freeing $m > 0$ for the ALiBi slope in [[#7. ALiBi A Different Branch|§7]]), $\alpha_i, \beta_i$ are content angles (matching [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.4 Why rotation gives pure relative position|Lecture 3 §3.4]]), $r_{\text{low}}, r_{\text{high}}$ are the turn thresholds, $\gamma_i$ is the by-parts ramp, and $\vec\varphi$ is the Fourier feature map.

| Symbol | Meaning | Example |
|---|---|---|
| ==$L$== | ==training context length (tokens)== | 4,000 |
| ==$L'$== | ==target context length (tokens)== | 16,000 |
| ==$s = L'/L$== | ==extension factor ($s > 1$)== | 4 |
| ==$d_k$== | ==Q/K head dimension (even)== | 8 |
| ==$b$== | ==RoPE base ($b > 1$)== | ==10,000== |
| $i$ | pair index, $i \in \{0, \dots, d_k/2 - 1\}$ | 0–3 |

$$\omega_i = b^{-2i/d_k},\qquad \phi_i(p) = p\,\omega_i\ \ (\text{angle} = \text{position} \times \text{angular frequency})$$

==With $d_k = 8$, $b = 10^4$: $\omega_i = 10^{-i}\text{ rad/token}$.==

| Pair $i$ | $\omega_i$ (rad/token) | Angle $\phi_i(10)$ (rad) |
|---|---|---|
| 0 | 1 | 10 |
| 1 | 0.1 | 1 |
| 2 | 0.01 | 0.1 |
| 3 | 0.001 | 0.01 |

**Clock picture:** pair 0 is the second hand (fast, fine detail) and pair 3 the hour hand (slow, far distances). Extending context means making the hour hand cover more ground **without ruining the second hand**.

### 1.3 The running baseline

This recaps [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.4 Why rotation gives pure relative position|Lecture 3 §3.4]]. For one 2D pair $\vec q, \vec k \in \mathbb{R}^2$ with unrotated polar (content) angles $\alpha, \beta$ and frequency $\omega$, rotating query $\vec q$ by $p\omega$ and key $\vec k$ by $j\omega$ yields the relative angle $(p - j)\omega + (\alpha - \beta)$, so

$$\vec q_p^\top \vec k_j = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos\big((p - j)\omega + (\alpha - \beta)\big)$$

==In matrix form, with $2\times 2$ rotation matrix $R(\phi) \in \mathbb{R}^{2\times 2}$: $(R(p\omega)\vec q)^\top(R(j\omega)\vec k) = \vec q^\top R(-p\omega)R(j\omega)\vec k = \vec q^\top R((j-p)\omega)\vec k$ (transposing reverses a rotation; rotations add).==

==**Baseline tracked through every method:** $p = 10$, $j = 0$, pair $i = 1$ ($\omega_1 = 0.1\text{ rad/token}$), $s = 4$, $\vec q = \vec k = (1,0)^\top \in \mathbb{R}^2$== ($\lVert\vec q\rVert_2 = \lVert\vec k\rVert_2 = 1$, $\alpha = \beta = 0$):

$$\vec q_{10}^\top \vec k_0 = \cos(10\times 0.1) = \cos 1 \approx \boxed{0.5403}$$

The rotation $(1,0)^\top \mapsto (\cos\phi, \sin\phi)^\top$ gives $(\cos 1, \sin 1)^\top \approx (0.5403, 0.8415)^\top$ at $\phi = 1$: the arrow turns and its length stays 1. Real attention sums all four pairs; we look at one for clarity.

---

## 2. Why Extrapolation Fails, Precisely

### 2.1 The unseen-angle diagnosis

With the setup fixed, the first question is why a formula that still computes fine produces a model that fails, and exactly which pairs are to blame. Every method in this lecture is built on this diagnosis.


==In causal training over length $L$, the relative distance $p - j$ ranges over $\{0, 1, \dots, L-1\}$, so $(p-j)\omega_i$ spans $[0, (L-1)\omega_i] \approx [0, L\omega_i]$.==
- ==**Fast pairs** ($L\omega_i \gg 2\pi$): saw every angle, many times. Nothing is unfamiliar.==
- ==**Slow pairs** ($L\omega_i < 2\pi$): only saw an arc, and $W_Q, W_K$ shaped $\alpha_i, \beta_i$ assuming the offset stays in that arc.==

==A slow pair barely rotates, so the model repurposes it as a **near-absolute channel**== ("this key is early in the document"). Past $L$ it reports an angle with no learned meaning and the score becomes arbitrary. ==That is why perplexity (the exponential of the average next-token loss; lower is better) **blows up within a few hundred tokens past $L$**, not gradually: the channel leaves its domain rather than accumulating error.==

### 2.2 Turns completed in training, $r_i$

$$\lambda_i = \frac{2\pi}{\omega_i}\ \text{(tokens per turn)},\qquad \boxed{r_i = \frac{L}{\lambda_i} = \frac{L\omega_i}{2\pi}}\ \text{(turns during training)}$$

==$r_i \gg 1$ means the pair saw the whole circle; $r_i < 1$ means it only saw an arc.== **The one number every method keys off.**

### 2.3 Where the crossover lands

LLaMA (Meta's family of open large language models)-style: ==$d_k = 128$ (64 pairs, $i \in \{0, \dots, 63\}$), $L = 4096$ tokens, $b = 10{,}000$.==
- ==Pair 0: $\omega_0 = 1\text{ rad/token}$, $\lambda_0 = 2\pi \approx 6.3$ tokens, $r_0 \approx 652$ turns.==
- ==Pair 63: $\omega_{63} = 10000^{-126/128} \approx 1.155\times 10^{-4}\text{ rad/token}$, $\lambda_{63} \approx 54{,}410$ tokens, $r_{63} \approx 0.075$ turns.==

==**Crossover** ($\lambda_i = L$, i.e. $r_i = 1$): $\omega_i = 2\pi/4096 \approx 1.534\times 10^{-3}\text{ rad/token}$. Since $\omega_i = 10000^{-2i/128} = 10^{-i/16}$, solving $-i/16 = \log_{10}(1.534\times 10^{-3}) \approx -2.814$== gives

$$\boxed{i \approx 45.03 \approx 45}$$

==The first 46 pairs ($i = 0, \dots, 45$, with $r_{45} \approx 1.004 > 1$) saw the full circle; **the last 18 pairs ($i = 46, \dots, 63$) never completed a turn, and that is where extrapolation dies.**== PI squeezes all 64 when only 18 need help; NTK-by-parts locates this boundary exactly.

### 2.4 Empirical evidence

![[02 - Attachments/Pasted image 20260917163224.png]]
*Chen et al. 2023, Fig. 2: attention scores fitted on [0, 2048] are fine inside the range, **explode past 8000** outside it (breaking attention), and stay smooth under interpolation. Via amaarora.github.io.*

Literature (via kaiokendev's analysis):
- **Anil et al. 2022:** fine-tuning approaches fail to fix length-generalization pathologies.
- **Press et al. 2022:** ==Transformers overfit to trained position embeddings, even with RoPE, memorizing position-token pairs. This motivated ALiBi== ([[#7. ALiBi A Different Branch|§7]]).
- **Liu et al. 2023:** small logit fluctuations cause catastrophic long-range failure.
- **Chi et al. 2022:** constraining the receptive field *improves* extrapolation.
- **Tao et al. 2023:** ==rear position embeddings get fewer updates in training.==

---

## 3. Position Interpolation

==**Never show the model an unseen angle.**== "**Keep the tokens, change the ruler.**"

$$p' = \frac{p\,L_{\text{train}}}{L_{\text{new}}} = \frac{p}{s}$$

Writing the RoPE map $f : \mathbb{R}^{d_k} \times \mathbb{R}_{\ge 0} \to \mathbb{R}^{d_k}$ as $f(\vec x, p) = R_p \vec x$, PI replaces ==$f(\vec x, p)$ with $f'(\vec x, p) = f(\vec x, p/s) = R_{p/s}\vec x$: rotate the token at $p$ as if it were at $p/s$.==

| Actual $p$ | 0 | 1 | 4 | 12,000 | 15,999 |
|---|---|---|---|---|---|
| RoPE coordinate $p/4$ | 0 | 0.25 | 1 | 3,000 | 3,999.75 |

(With $L = 4096$, $s = 2$: position 8,192 gets the rotation of 4,096, the largest trained angle.)

![[02 - Attachments/L04_slide13.png|600]]

*Every token is kept; only the positional coordinates are compressed into the familiar 0–4,000 range.*

![[02 - Attachments/L04_pi_vs_extrapolation.png|600]]

*Top: extrapolation samples angles in an unseen range (red). Bottom: PI, $f'(\vec x, p) = f(\vec x, p/2)$, samples more densely inside the pretrained range.*

==**Scaling position equals scaling frequency:** $\frac{p}{s}\omega_i = p\,\frac{\omega_i}{s}$.== A fast pair's $20^\circ$/token becomes $5^\circ$/token; a slow pair's $1^\circ$/token becomes $0.25^\circ$/token.

> [!warning] Do one or the other, never both
> ==Doing both divides the angle by $s^2 = 16$. PI slows the **entire spectrum uniformly**.==

**Why it helps:** ==the slowest pair ($\omega_3 = 0.001\text{ rad/token}$) spans $4000\times 0.001 = 4\text{ rad}$ in training. Unadjusted at 16k tokens it would span $16\text{ rad}$ (unseen), but with PI, $16000\times 0.00025 = 4\text{ rad}$: the **same span as training**.==

**What it costs:** ==the relative separation becomes $\frac{p-j}{s}\omega$. Ten tokens apart at $\omega_1 = 0.1\text{ rad/token}$: $1\text{ rad}$ shrinks to $0.25\text{ rad}$, so the contribution moves from $\cos 1 \approx 0.5403$ to $\cos 0.25 \approx \boxed{0.9689}$.== Tokens have come "closer".

> [!note]
> ==This doesn't mean PI always raises attention; that depends on Q/K content. What is reliable is that positional **differences shrink**.==

![[02 - Attachments/L04_slide22.png|600]]

*After $4\times$ PI, positions 0 to 4 map to 0, 0.25, 0.5, 0.75, and 1.0. Similarly, positions 100, 101, 102, and 103 map to 25.0, 25.25, 25.5, and 25.75: 100 tokens occupy 25 old units.*

==**Resolution loss:** adjacent tokens differ by $\omega_i/s$ instead of $\omega_i$. For pair 0 ($\omega_0 = 1\text{ rad/token}$) with $s = 8$: gaps 1 and 2 go from $1\text{ rad}$ apart to $0.125\text{ rad}$, which is what **1/8 of a token** used to look like.== The fast pairs were the ruler for local order, so this becomes catastrophic at high ratios. ==**Large distances become familiar; small distances become hard to tell apart.**==

==**Score under PI (one pair):** $\vec q_p^\top \vec k_j = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos\big(\frac{p-j}{s}\omega + (\alpha-\beta)\big)$. The content term is untouched.==

**When is PI applied?** ==To an already-trained RoPE model: change the mapping, optionally keep training, and **keep the mapping at inference**.== The fine-tuning data is ordinary text with next-token prediction (for example, the Pile in long windows): load the model, replace $p$ by $p/4$, feed sequences of up to 16k tokens, predict the next tokens, and backpropagate. ==No labels are needed. The model relearns a ruler whose ticks moved; it learns no new knowledge.==

**Limits:** Chen et al. bound how far the attention score can move between two neighbouring (trained) positions. ==Because interpolated positions always fall *between* trained ones, the score is pinned by nearby known values, and the bound comes out about **600× tighter** than for extrapolated positions==, which have no trained neighbours on the far side. So PI is not just a heuristic. But ==it needs fine-tuning (to relearn the shrunken spacing) and **degrades beyond ~8×**, because by then the fast pairs' resolution loss is too large.==

---

## 4. NTK-Aware Scaling

### 4.1 Idea and mechanism

Pairs 0-45 never needed help, yet PI squeezed all 64. **Why slow every hand equally?** Keep the second hand's detail and extend the hour hand's range.

![[02 - Attachments/L04_slide24.png|600]]

*$d = 64$: pair 0 at 1 rad/token (one turn per 6.28 tokens) vs pair 28 at 0.000316 (one turn per 19,869). Over the same 64 tokens, one is a blur and the other barely moves. An intuition about scale, not a rule on what pairs can learn.*

"**Frequency-dependent scaling**" is a family: NTK-aware and NTK-by-parts are members, and YaRN picks one member and adds a temperature. Theory ([[#9. The NTK Background Behind the Name|§9]]): ==networks are bad at learning high-frequency structure from compressed inputs, so **don't destroy high-frequency detail**.==

==**NTK = Neural Tangent Kernel**, but you never compute one. The name records the motivation only.==

==**Basic idea:** $\omega_{\text{new}} = \omega_{\text{old}}^{\,\eta}$ with exponent $\eta > 1$ (written $p$ on the slide; renamed so $p$ stays a token position). Since $1^\eta = 1$, the fastest pair is untouched and smaller frequencies slow proportionally more.== With $\eta = 2$ (illustrative only): $1$ stays $1$, $0.1$ drops to $0.01$ ($10\times$ slower), and $0.01$ drops to $0.0001$ ($100\times$ slower).

==**Implemented as a base change** $b \mapsto b' > b$, with target $\omega_i' = \omega_i/s_i$ and per-pair slowdown $s_i = k^{2i/d_k}$:==

$$\frac{\omega_i'}{\omega_i} = \left(\frac{b}{b'}\right)^{2i/d_k} = \frac{1}{k^{2i/d_k}},\qquad k = \frac{b'}{b} > 1$$

==A larger $i$ means both a slower original frequency and a stronger slowdown, so one knob gives a graded schedule.==

![[02 - Attachments/L04_slide25.png|600]]

*Speed retained $\omega_i'/\omega_i$ vs. pair index $i$: PI (dashed) is flat at $0.25$; NTK-aware (solid) starts at $1$ and falls to $0.25$ at the slowest pair.*

> [!note]
> =="Slower frequencies shrink more" means a larger **percentage** reduction, not a larger absolute one.==

==**PI** keeps the frequencies' ratios and changes the position indices; **NTK** keeps the indices and changes the frequencies unequally.==

### 4.2 Choosing the new base

For even head dimension $d_k > 2$ and extension factor $s > 1$,

$$\boxed{b' = b\,s^{d_k/(d_k-2)}}$$

==This leaves the fastest pair ($i = 0$) unchanged and slows the slowest pair ($i = d_k/2 - 1$) by exactly $s$.== It is a construction rule, not a guarantee of useful $s$-fold extension. ==**Why the exponent:** the last pair is $i = (d_k-2)/2$, and requiring $(b/b')^{(d_k-2)/d_k} = 1/s$ gives $b'/b = s^{d_k/(d_k-2)}$ (hence $\omega_i'/\omega_i = s^{-2i/(d_k-2)}$ for all $i \in \{0, \dots, d_k/2-1\}$). It is a boundary condition.==

==Example ($d_k = 8$, $s = 4$): $b' = 10000\cdot 4^{8/6} \approx 63{,}496$ ($k = b'/b \approx 6.35$), so $\omega_i'/\omega_i = s^{-2i/(d_k-2)} = 4^{-i/3}$.==

### 4.3 Running example and flaw

| Pair $i$ | $\omega_i$ (rad/token) | Retained $4^{-i/3}$ | $\omega_i'$ (rad/token) | Slowdown |
|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1× |
| 1 | 0.1 | $\approx 0.6300$ | $\approx 0.06300$ | $\approx 1.59\times$ |
| 2 | 0.01 | $\approx 0.3969$ | $\approx 0.003969$ | $\approx 2.52\times$ |
| 3 | 0.001 | 0.25 | 0.00025 | 4× |

Check: $(63496/10000)^{-1/4} \approx 0.6300$. **The fast end stays fast, the slow end gets the full extension, and the middle changes gradually.**

Pair $i = 16$ in a $d_k = 64$ head ($\omega_{16} = 10000^{-32/64} = 0.01\text{ rad/token}$, $s = 4$):

| Method | Speed retained | New frequency $\omega'_{16}$ (rad/token) |
|---|---|---|
| RoPE | 100% | 0.010000 |
| PI | 25.0% | 0.0025000 |
| NTK-aware | $\approx 48.9\%$ | $\approx 0.0048894$ |

Same target $s$, different per-pair slowdowns. ==**Baseline:** $\omega'_1 \approx 0.06300\text{ rad/token}$, giving $\cos(10\omega'_1) \approx \cos(0.63) \approx \boxed{0.8080}$, between RoPE's $\approx 0.5403$ and PI's $\approx 0.9689$.==

==**Flaw: the schedule follows index $i$, not coverage $r_i$.** Slow-but-not-slowest pairs get squeezed by less than $s$ while $\lambda > L$, so they still poke off-arc. Mid pairs with dozens of turns get squeezed for nothing. It works without fine-tuning only for modest $s$.==

### 4.4 Dynamic scaling

Static PI/NTK force a choice upfront: a large factor hurts short sequences, a small one limits extension. ==**Dynamic scaling** uses exact positions up to $L$ and scales only as needed: positions 0-2048 use scale 1.0, 4096 uses 2.0, 8192 uses 4.0.==

![[02 - Attachments/L04_bloc97_ntk_perplexity.png|550]]

*bloc97, LLaMA 7B, no fine-tuning: baseline (gray) blows up past 2k; linear interpolation at scale 4 (blue dashed) is better; NTK-aware with α = 8 (green) keeps perplexity low across much longer contexts.*

![[02 - Attachments/L04_dynamic_scaling_perplexity.png|550]]

*Dynamic variants: **Dynamic NTK (orange) is best overall**, low perplexity at all lengths, and all dynamic methods avoid the static methods' catastrophic failure.*

---

## 5. NTK-by-Parts

==**Decide by turns, not by index: use $r_i$ directly.**==
- ==Many turns (high frequency, local order): already seen the whole circle, so **leave it alone**.==
- ==Under one turn (low frequency, long range): would go off-range, so **fully interpolate** by $s$.==
- ==In between: **blend**.==

High frequencies encode local patterns (interpolate little); low frequencies encode global ones (scale fully).

==With lower and upper turn thresholds $r_{\text{low}} = 1$ and $r_{\text{high}} = 32$ turns== (written $\alpha = 1, \beta = 32$ in Peng et al. and on the slides; renamed so $\alpha, \beta$ stay reserved for content angles), define the continuous piecewise-linear ramp $\gamma : \mathbb{R}_{\ge 0} \to [0, 1]$ by

$$\gamma_i = \gamma(r_i) = \begin{cases}0 & r_i < 1\\ \dfrac{r_i - 1}{31} & 1 \le r_i \le 32\\ 1 & r_i > 32\end{cases}\qquad \boxed{\omega_i' = (1-\gamma_i)\frac{\omega_i}{s} + \gamma_i\omega_i = \omega_i\left[\frac{1-\gamma_i}{s} + \gamma_i\right]}$$

==$\gamma_i \in [0, 1]$ is **how much the pair keeps its original speed**. Since $s > 1$, the multiplier $(1-\gamma_i)/s + \gamma_i$ lies in $[1/s, 1]$.==
- ==**Below 1 turn ($r_i < 1$):** the pair only saw an arc, so any extrapolation is off-arc and it must be fully interpolated ($\gamma_i = 0$, $\omega_i' = \omega_i/s$).==
- ==**Above 32 turns ($r_i > 32$):** the pair is fully periodic, and slowing it only costs resolution ($\gamma_i = 1$, $\omega_i' = \omega_i$).==
- ==**The ramp** avoids a cliff between adjacent pairs. **32 was chosen empirically.**==

==Setting $\gamma_i = 0$ for all $i$ recovers PI; YaRN is this rule plus a temperature.==

![[02 - Attachments/L04_slide40.png|600]]

*Speed retained vs. original revolutions $r$ ($s = 4$): 0.25 (full slowdown) for $r \le 1$, a linear ramp to 1 (unchanged) at $r = 32$.*

**YaRN config** ==($d_k = 128$, $L = 4096$, $s = 16$, $L' = 65{,}536$): the boundaries fall at $r_i = 32 \Rightarrow i \approx 21$ and $r_i = 1 \Rightarrow i \approx 45$.==

| Pair $i$ | $r_i$ (turns) | $\gamma_i$ | Multiplier | Effect |
|---|---|---|---|---|
| 0 | $\approx 652$ | 1 | 1 | untouched |
| 20 | $\approx 36.7$ | 1 | 1 | untouched |
| 30 | $\approx 8.7$ | $\approx 0.25$ | $\approx 0.30$ ($\approx 1/3.4$) | partly slowed |
| 40 | $\approx 2.1$ | $\approx 0.034$ | $\approx 0.095$ ($\approx 1/10.6$) | mostly slowed |
| 63 | $\approx 0.075$ | 0 | $1/16 = 0.0625$ | fully slowed |

Checks: ==pair 63 at position $65{,}536$ reaches $65536\,\omega_{63}/16 = 4096\,\omega_{63}$, exactly its training max. Pair 0 keeps $1\text{ rad/token}$.==

**One pair end to end** ($d_k = 64$, $L = 4000$, $s = 4$, pair $i = 16$): starting from $\omega_{16} = 10000^{-32/64} = 0.01\text{ rad/token}$,

$$r_{16} = \frac{4000\,\omega_{16}}{2\pi} \approx 6.3662,\qquad \gamma_{16} = \frac{r_{16}-1}{31} \approx 0.1731,\qquad \omega'_{16} = \left[\frac{1-\gamma_{16}}{4} + \gamma_{16}\right]\omega_{16} \approx 0.0037983\text{ rad/token}$$

==**Buys:** avoids both PI's blur and NTK-aware's late blowup. **Leaves open:** empirical thresholds, blended pairs still partly off-distribution, and **nothing done about attention diluted over $s\times$ more keys.**==

---

## 6. YaRN

==**YaRN = NTK-by-parts (fixes geometry) + attention temperature (fixes concentration).** It changes **no weights and no attention kernel**. It only edits the RoPE cos/sin table (a per-pair multiplier plus one global scalar), then fine-tunes briefly (often < 1% of pretraining compute).== It reaches 128K+ with minimal perplexity loss and keeps fine positional detail.

### 6.1 Part 1: by-parts frequencies

This is [[#5. NTK-by-Parts|§5]] unchanged: (1) $r_i = L\omega_i/(2\pi)$; (2) $\gamma_i$ with thresholds $r_{\text{low}} = 1$ and $r_{\text{high}} = 32$; (3) $\omega_i' = (1-\gamma_i)\omega_i/s + \gamma_i\omega_i$.

### 6.2 The second problem: attention got flatter

This happens **even with perfect positions**.

==**Cause 1, more competitors:** for target key $\ell^*$ with logit $z^*$ among keys $\ell$, the softmax weight is $w = e^{z^*}/\big(e^{z^*} + \sum_{\ell \ne \ell^*} e^{z_\ell}\big)$.== Toy example with the right key at logit 9 and all others at 0:
- ==4,096 keys: $e^9/(e^9 + 4095) \approx 66.4\%$ ($\approx 66\%$).==
- ==65,536 keys: $e^9/(e^9 + 65535) \approx 11.0\%$ ($\approx 11\%$).==

Same logits, **$6\times$ less focus**, and every higher layer was trained on the 66% version.

==**Cause 2, slowed pairs make keys look alike:** smaller angle differences mean clustered logits, which means a flatter softmax. This is **created by Part 1**, which is why the two parts go together.==

Frequency scaling changes geometry; it doesn't set softmax concentration. Toy: one score of 2.5 against others at 0 gets **$\approx 80.2\%$** with 3 competitors but **$\approx 28.2\%$** with 31.

### 6.3 Part 2: attention temperature

For temperature $t \in (0, 1)$ (so inverse temperature $1/t > 1$), the softmax over all keys $j$ in the context becomes

$$\operatorname{softmax}_j\!\left(\frac{1}{t}\cdot\frac{\vec q_p^\top \vec k_j}{\sqrt{d_k}}\right),\qquad \frac{1}{t} > 1$$

==The flattening is **order-preserving** (relevant scores are still higher, just bunched), so multiplying every score by more than 1 stretches the gaps and restores the preference that was already there.== The later layers expect a certain peakiness, and how much to restore depends on $s$.

==**Baked into the RoPE cache:** multiply the cosine/sine table by $c = \sqrt{1/t} > 1$. Both $\vec q$ and $\vec k$ pick up $c$:==

$$(cR_p\vec q)^\top(cR_j\vec k) = c^2(R_p\vec q)^\top(R_j\vec k) = \frac{1}{t}\,\vec q_p^\top \vec k_j$$

One constant, ==**no attention-code change**, works with fused kernels, **zero inference overhead**.==

> [!note] Watch the squares
> ==$c$ multiplies $\vec q$ and $\vec k$; $c^2 = 1/t$ multiplies the score.== Sources quote both.

**Choosing it** (YaRN empirical fit for $s \ge 1$):

$$\boxed{\sqrt{1/t} = c = 0.1\ln s + 1}$$

==Each doubling of $s$ adds $0.1\ln 2 \approx 0.069 \approx 0.07$: sharpen a little, and more slowly as context grows.==

| $s$ | $c$ (on $\vec q, \vec k$) | $c^2$ (on score) |
|---|---|---|
| 8 | ==$\approx 1.21$== | ==$\approx 1.46$== |
| 16 | ==$\approx 1.28$== | ==$\approx 1.63$== |
| 32 | ==$\approx 1.35$== | ==$\approx 1.81$== |

> [!warning] Column labels
> The slide leaves these columns unlabeled and uses "$1/t$" for both. Check: $0.1\ln 8 + 1 \approx 1.208$ (column 1) and $1.208^2 \approx 1.459$ (column 2).

Example: ==31 competitors with advantage 2.5 at $s = 4$, where $c = 1 + 0.1\ln 4 \approx 1.139$ and $t = 1/c^2 \approx 0.771$: weight rises from **$\approx 28.2\%$ to $\approx 45.2\%$**. **Equal scores stay equal.**==

### 6.4 What sharpening can and cannot restore

![[02 - Attachments/L04_dilution_a.png|650]]
![[02 - Attachments/L04_dilution_b.png|650]]

*Three relevant tokens (logits 3.0, 2.5, 2.0) among $N - 3$ distractors near 0, for total length $N \in \{10, 30, 60\}$. Left column: no scaling (score multiplier $\kappa = 1/t = 1$). Right column: sharpened by $\kappa > 1$.*

- ==**Order is preserved:**== $3.0 > 2.5 > 2.0$ in every panel. ==Dilution changes heights, not ranking.==
- **Flattening is pure dilution:** the relevant share is $\approx 85\%$ at $N = 10$, $\approx 59\%$ at $N = 30$, and $\approx 40\%$ at $N = 60$. Twenty extra distractors at $\approx 1.5\%$ each add up.
- **The restoring $\kappa$ grows slowly:** $\kappa \approx 1.51$ brings $N = 30$ back to $\approx 85\%$; $N = 60$ needs $\kappa \approx 1.79$. Doubling $s$ (from 3 to 6) adds only $0.28$, which is the logarithmic behaviour behind $0.1\ln s + 1$.
- ==**Average-case, not exact:**== the top token comes back at $\approx 50\%$ / $\approx 54\%$, not the original $\approx 43\%$. ==Uniform sharpening restores the **winners' share**, not the distribution's **shape**. It helps focused heads, mildly hurts diffuse ones, and its constants were fitted on one model family, hence brief fine-tuning.==

### 6.5 The running example under all methods

Pair $i = 1$, $d_k = 8$, $p = 10$, $j = 0$, $\vec q = \vec k = (1,0)^\top \in \mathbb{R}^2$, $s = 4$ ($L = 4000$):

| Method | $\omega_1'$ (rad/token) | Angle diff (rad) | Contribution |
|---|---|---|---|
| RoPE | 0.1 | 1 | ==$\cos 1 \approx 0.5403$== |
| PI | 0.025 | 0.25 | ==$\cos 0.25 \approx 0.9689$== |
| NTK-aware | $\approx 0.06300$ | $\approx 0.6300$ | ==$\cos 0.63 \approx 0.8080$== |
| YaRN | 0.1 | 1 | ==$\cos 1 \approx 0.5403$, multiplied by $c^2 \approx 1.2965$, giving **$\approx 0.7005$**== |

==YaRN leaves this pair alone: it completed $r_1 = 4000\cdot 0.1/(2\pi) \approx 63.66$ revolutions ($> 32$), so $\gamma_1 = 1$.== PI and NTK slowed it needlessly. ==The temperature then multiplies the score by $c^2 \approx 1.29648$.==

> [!warning] Which constant is 1.29648?
> The slide calls it "$c$", but $0.1\ln 4 + 1 \approx 1.1386$ and $1.1386^2 \approx 1.2965$, so it is the score multiplier $c^2$.

Scope: this is one pair. Real attention sums all $d_k/2$ pairs, divides by $\sqrt{d_k}$, then applies softmax. Shifting both tokens by 100 ($p = 110$, $j = 100$) gives the same $\cos((110-100)\cdot 0.1) = \cos 1 = \cos(-1) \approx 0.5403$: relative only.

---

## 7. ALiBi: A Different Branch

ALiBi isn't the next RoPE extension. ==It **drops rotation** and adds distance as a score bias.==

| | RoPE family | ALiBi |
|---|---|---|
| Mechanism | ==Rotate projected $\vec q, \vec k$== | ==Bias the content score== |
| Score (causal, $p \ge j$) | ==$\vec q^\top R((j-p)\omega)\vec k$ (one pair; divided by $\sqrt{d_k}$ in full attention)== | ==$\vec q_p^\top \vec k_j/\sqrt{d_k} - m(p-j)$== |
| Effect | ==Position changes geometry== | ==Distance adds a recency preference== |

Here $m > 0$ is a fixed head-specific slope and $p \ge j$ in causal attention (for bidirectional attention the penalty is $-m|p - j|$). **Distance fee** with head slope $m = 0.10$ and equal content score $u = 6.0$:

| Distance $D = p - j$ | Content $u$ | Penalty $-mD$ | Final score $u - mD$ |
|---|---|---|---|
| 2 (near) | 6.0 | $-0.20$ | 5.80 |
| 20 (far) | 6.0 | $-2.00$ | 4.00 |

==**Linear fee equals exponential discount:**== for scaled content score $u \in \mathbb{R}$ and distance $D = p - j \ge 0$,

$$\exp(u - mD) = \exp(u)\cdot\exp(-mD)$$

Unnormalized support equals content support times distance discount.

![[02 - Attachments/L04_slide46.png|550]]

*$\exp(-mD)$ with $m = 0.1$ decays smoothly from 1 toward 0 over 100 tokens. It is a multiplier, not a probability.*

==**A bias, not a ban:** the extra penalty is $0.1\times(20-2) = 1.8$. With equal content, near gets $1/(1+e^{-1.8}) \approx 85.8\%$ and far $\approx 14.2\%$. A content advantage above 1.8 flips it.==

==**Trade-off:** extrapolates to any length for free (no procedure, no fine-tuning), but the fixed recency bias caps long-range retrieval, gives one monotone distance signal instead of a multi-frequency fingerprint, and loses RoPE's relative-position richness.==

---

## 8. Comparing the Methods

| Method           | Core idea / exact change                                            | Downside                                                                                                                     |
| ---------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| **RoPE**         | ==Rotate Q, K by angle ∝ position; score depends on distance==      | ==Slow pairs hit unseen angles past $L$; collapse within a few hundred tokens==                                              |
| **PI**           | ==Divide every position (frequency) by $s$==                        | ==Blurs fast pairs (local order); needs fine-tuning; degrades beyond ~8×==                                                   |
| **NTK-aware**    | ==Raise the base: fast pairs ≈ untouched, slow pairs compressed==   | ==Schedule by index, not coverage; some pairs still off-arc, mid pairs squeezed for nothing; zero-shot only for modest $s$== |
| **NTK-by-parts** | ==By turns: <1 compress, >32 keep, blend between==                  | ==Empirical thresholds; blended pairs partly off-distribution; ignores dilution==                                            |
| **YaRN**         | ==By-parts + logit sharpening $c = 0.1\ln s + 1$, brief fine-tune== | ==One average temperature (helps focused, hurts diffuse heads); constants may not transfer; still needs fine-tuning==        |
| **ALiBi**        | ==No rotation; subtract $m\times$ distance==                        | ==Free extrapolation, but recency bias caps retrieval; no multi-frequency fingerprint==                                      |

**A longer coordinate range still needs learned behaviour and affordable compute.** ==These methods teach nothing new; they keep what was learned applicable.== (The slide figures are illustrative mathematics, not benchmarks.)

---

## 9. The NTK Background Behind the Name

"NTK-aware" has been used since [[#4. NTK-Aware Scaling|§4]] without justifying the name. This section supplies the theory; nothing in it is needed to *apply* the methods, but it explains why preserving the fast pairs matters.


- ==**NTK (Jacot et al. 2018):** a very wide network trained by gradient descent behaves like a fixed kernel method.== Some patterns are learned fast, others slowly.
- **Eigen-directions** are the basic patterns the network can learn; the **eigenvalue** is how fast it learns each one. The network learns the target one eigen-direction at a time. ==For a 1-D position input: slowly varying (low frequency) patterns have large eigenvalues and are learned fast; rapidly varying (high frequency) ones have small eigenvalues and are learned slowly. This is **spectral bias**, and it means a raw position index makes fine structure hard to learn.==
- ==**Fourier features (Tancik et al. 2020):** feed $\vec\varphi(x) = (\sin(\omega_1 x), \cos(\omega_1 x), \dots, \sin(\omega_K x), \cos(\omega_K x))^\top \in \mathbb{R}^{2K}$ instead of the scalar $x \in \mathbb{R}$.== *Notation made precise:* Tancik et al. and the slide write $\gamma(x)$ and $K(x, x')$; here we write $\vec\varphi : \mathbb{R} \to \mathbb{R}^{2K}$ and $K_{\text{NTK}}$ so that $\gamma_i$ stays the NTK-by-parts ramp of [[#5. NTK-by-Parts|§5]] and $K$ stays the attention key matrix. The kernel changes from $K_{\text{NTK}}(x, x')$ to $K_{\text{NTK}}(\vec\varphi(x), \vec\varphi(x'))$ because its inputs changed. $x = 100$ and $101$ are near-identical scalars, but their high-frequency features can differ a lot, so ==high-frequency patterns get larger effective eigenvalues.== Analogy: make the important difference **visible** (red vs. blue), not bigger. ==RoPE's multi-frequency rotations *are* such Fourier features.==

**Painter analogy.** The network is a painter and its input features are brushes. It learns broad strokes fast and fine detail almost never **unless the fine detail is already in its inputs**. It can't invent a fine brush. Slow waves are broad brushes; fast waves are fine brushes. RoPE's fast pairs are the fine brushes that separate "the token right before me" from "two back". ==**PI shrinks every brush by $s$**, and fine-tuning can't fix that: *you can't train a painter to draw hairlines with a roller.*==

==So "**NTK-aware**" means **aware that resolution is capped by the finest brush you provide**.== Keep the fine brushes and enlarge only the broad ones (which are what run out of canvas). NTK-aware does this with one base change; NTK-by-parts does it brush by brush, by turns completed. ==The name comes from the motivation; no NTK is ever computed.==

All four lectures so far treated attention itself as a black box that consumes rotated $\vec q$ and $\vec k$. [[Lecture_05_Attention_and_Multi_Head_Attention]] opens that box, including the $\sqrt{d_k}$ scaling that YaRN's temperature adjusts.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Pair frequency / angle | ==$\omega_i = b^{-2i/d_k}$; $\phi_i(p) = p\,\omega_i$==, $i \in \{0,\dots,d_k/2-1\}$ | [[#1.2 Conventions four rotating hands\|§1.2]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#4. Scaling RoPE to Full Dimensions\|L3 §4]] |
| RoPE score (one pair) | ==$\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((p-j)\omega + (\alpha-\beta))$; $\vec q^\top R((j-p)\omega)\vec k$== | [[#1.3 The running baseline\|§1.3]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.4 Why rotation gives pure relative position\|L3 §3.4]] |
| Wavelength / turns | ==$\lambda_i = 2\pi/\omega_i$; $r_i = L/\lambda_i = L\omega_i/(2\pi)$== | [[#2.2 Turns completed in training, $r_i$\|§2.2]] |
| Crossover | ==$\omega_i = 2\pi/L$== | [[#2.3 Where the crossover lands\|§2.3]] |
| Extension factor | ==$s = L'/L$== ($s > 1$) | [[#1.2 Conventions four rotating hands\|§1.2]] |
| PI | ==$p' = p/s \equiv \omega_i' = \omega_i/s$ (not both)== | [[#3. Position Interpolation\|§3]] |
| PI score (unit pair) | ==$\cos(\frac{p-j}{s}\omega + (\alpha-\beta))$== | [[#3. Position Interpolation\|§3]], [[#6.5 The running example under all methods\|§6.5]] |
| NTK-aware | ==$\omega_{\text{new}} = \omega_{\text{old}}^\eta$; $b' = b\,s^{d_k/(d_k-2)}$; $\omega_i'/\omega_i = (b/b')^{2i/d_k} = s^{-2i/(d_k-2)}$== | [[#4.1 Idea and mechanism\|§4.1]], [[#4.2 Choosing the new base\|§4.2]], [[#4.3 Running example and flaw\|§4.3]] |
| By-parts ramp | ==$\gamma_i$: $0$ if $r_i<1$; $(r_i-1)/31$ if $1\le r_i\le 32$; $1$ if $r_i>32$== | [[#5. NTK-by-Parts\|§5]], [[#6.1 Part 1 by-parts frequencies\|§6.1]] |
| By-parts frequency | ==$\omega_i' = \omega_i[(1-\gamma_i)/s + \gamma_i]$== | [[#5. NTK-by-Parts\|§5]], [[#6.1 Part 1 by-parts frequencies\|§6.1]] |
| Dilution | ==$e^{z^*}/(e^{z^*} + \sum_{\ell \ne \ell^*} e^{z_\ell})$; toy: $e^g/(e^g+N)$== | [[#6.2 The second problem attention got flatter\|§6.2]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#6.3 Attention dilution in long contexts\|L3 §6.3]] |
| YaRN temperature | ==$\operatorname{softmax}_j(\frac{1}{t}\cdot\frac{\vec q_p^\top\vec k_j}{\sqrt{d_k}})$; $c = \sqrt{1/t} = 0.1\ln s + 1$== | [[#6.3 Part 2 attention temperature\|§6.3]] |
| Cache trick | ==$(cR_p\vec q)^\top(cR_j\vec k) = c^2(R_p\vec q)^\top(R_j\vec k)$== | [[#6.3 Part 2 attention temperature\|§6.3]] |
| ALiBi | ==$\vec q_p^\top\vec k_j/\sqrt{d_k} - m(p-j)$ ($p \ge j$); $\exp(u - mD) = e^u e^{-mD}$== | [[#7. ALiBi A Different Branch\|§7]] |
| Fourier features | ==$\vec\varphi(x) = (\sin(\omega_1 x), \cos(\omega_1 x), \dots, \sin(\omega_K x), \cos(\omega_K x))^\top \in \mathbb{R}^{2K}$== | [[#9. The NTK Background Behind the Name\|§9]] |

---

## Summary

- **The problem ([[#1. The Problem and the Setup|§1]], [[#2. Why Extrapolation Fails, Precisely|§2]])**
  - The question is how to fit a longer sequence into the model's positional experience without blurring nearby tokens; every method answers "compress what, by how much, and where" ([[#1.1 The central question and readings|§1.1]]).
  - Pair $i$ has angular frequency $\omega_i=b^{-2i/d_k}$ and angle $\phi_i(p)=p\,\omega_i$; the formula never breaks past $L$, but what the model learned about those angles does not generalize ([[#1.2 Conventions four rotating hands|§1.2]], [[#1.3 The running baseline|§1.3]]).
  - A slow pair saw only an arc of angles in training and acts as a near-absolute channel, so perplexity blows up within a few hundred tokens past $L$ ([[#2.1 The unseen-angle diagnosis|§2.1]]).
  - The one number every method keys off is the turns completed in training, $r_i=L\omega_i/(2\pi)$; for $d_k=128$, $L=4096$ the crossover is $i\approx 45$ and the last 18 pairs ($i=46,\dots,63$) never complete a turn ([[#2.2 Turns completed in training, $r_i$|§2.2]], [[#2.3 Where the crossover lands|§2.3]], [[#2.4 Empirical evidence|§2.4]]).
- **Position interpolation ([[#3. Position Interpolation|§3]])**
  - Replace $p$ by $p/s$ (equivalently divide every frequency by $s$, never both) so no unseen angle appears.
  - It slows every pair equally: the baseline $\cos 1\approx 0.5403$ becomes $\cos 0.25\approx 0.9689$, and fast pairs lose local resolution.
  - It needs fine-tuning on ordinary text, has a bound about $600\times$ tighter than extrapolation, and degrades beyond ${\sim}8\times$.
- **NTK-aware scaling ([[#4. NTK-Aware Scaling|§4]])**
  - Frequency-dependent scaling keeps fast pairs and slows slow ones; it is implemented as a base change $b'=b\,s^{d_k/(d_k-2)}$ ([[#4.1 Idea and mechanism|§4.1]], [[#4.2 Choosing the new base|§4.2]]).
  - The baseline becomes $\cos 0.63\approx 0.8080$; the flaw is that the schedule follows the index $i$, not the coverage $r_i$ ([[#4.3 Running example and flaw|§4.3]]).
  - Dynamic scaling uses exact positions up to $L$ and scales only as needed ([[#4.4 Dynamic scaling|§4.4]]).
- **NTK-by-parts ([[#5. NTK-by-Parts|§5]])**
  - Decide by turns: $r_i<1$ fully interpolated, $r_i>32$ untouched, a linear ramp $\gamma_i=(r_i-1)/31$ between, giving $\omega_i'=\omega_i[(1-\gamma_i)/s+\gamma_i]$; $\gamma_i=0$ everywhere recovers PI.
  - The thresholds are empirical, blended pairs stay partly off-distribution, and nothing is done about attention dilution.
- **YaRN ([[#6. YaRN|§6]])**
  - YaRN is by-parts frequencies plus an attention temperature; it edits only the RoPE cosine/sine table and then fine-tunes briefly ([[#6.1 Part 1 by-parts frequencies|§6.1]]).
  - Softmax over $s\times$ more keys is flatter ($\approx 66\%$ falls to $\approx 11\%$ in the toy case), and slowed pairs make keys look alike, which Part 1 itself creates ([[#6.2 The second problem attention got flatter|§6.2]]).
  - Multiplying the table by $c=0.1\ln s+1$ multiplies scores by $c^2=1/t$ at no inference cost; $c$ acts on $\vec q$ and $\vec k$, $c^2$ on the score ([[#6.3 Part 2 attention temperature|§6.3]]).
  - Sharpening restores the winners' share, not the distribution's shape, and equal scores stay equal ([[#6.4 What sharpening can and cannot restore|§6.4]]); on the baseline YaRN changes the contribution from $\approx 0.5403$ to $\approx 0.7005$ ([[#6.5 The running example under all methods|§6.5]]).
- **ALiBi ([[#7. ALiBi A Different Branch|§7]])**
  - It drops rotation and subtracts $m(p-j)$ from the score; a linear fee is an exponential discount $e^{-mD}$.
  - It is a recency bias, not a ban, and extrapolates for free, but the fixed bias caps long-range retrieval.
- **Comparison and background ([[#8. Comparing the Methods|§8]], [[#9. The NTK Background Behind the Name|§9]])**
  - PI divides all, NTK-aware keys on the index, by-parts on turns, YaRN on turns plus a temperature, ALiBi has no rotation; none teaches anything new, they keep learned behaviour applicable.
  - The name "NTK-aware" records a motivation: networks learn high-frequency detail only if it is in the inputs (Fourier features), so do not destroy fast pairs; no NTK is ever computed.
