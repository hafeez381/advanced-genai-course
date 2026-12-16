---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[002-Long Context Extension - Complete.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_04_Long_Context_Extension]] · ← [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE_Cheatsheet]] · → [[Lecture_05_Attention_and_Multi_Head_Attention_Cheatsheet]]
%% nav:end %%

# Lecture 4 — Long-Context Extension (Cheatsheet)

*Final-exam review sheet for [[Lecture_04_Long_Context_Extension|Lecture 4]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- [[#1. The Problem and the Setup|1. The Problem and the Setup]]
- [[#2. Why Extrapolation Fails, Precisely|2. Why Extrapolation Fails, Precisely]]
- [[#3. Position Interpolation|3. Position Interpolation]]
- [[#4. NTK-Aware Scaling|4. NTK-Aware Scaling]]
- [[#5. NTK-by-Parts|5. NTK-by-Parts]]
- [[#6. YaRN|6. YaRN]]
- [[#7. ALiBi — A Different Branch|7. ALiBi — A Different Branch]]
- [[#8. Comparing the Methods|8. Comparing the Methods]]
- [[#9. The NTK Background Behind the Name|9. The NTK Background Behind the Name]]

## Concept Map

![[CS5326_L04_concept_map.svg|850]]

*Traces the ladder of context-extension fixes from unseen slow-pair angles through PI, NTK-aware, NTK-by-parts, and YaRN, alongside ALiBi as a non-rotary branch and the NTK Fourier-feature motivation.*

---

## 1. The Problem and the Setup
*Full notes: [[Lecture_04_Long_Context_Extension#1. The Problem and the Setup|§1]]*

### 1.1 The central question and readings

- Central tension: fitting a longer sequence into the model's positional experience requires compressing positions, which squeezes nearby tokens together.
- **A formula can outgrow its training:** $\phi_i(p) = p\,\omega_i$ is defined at $p = 12{,}000$ even if training stopped at $4{,}000$; what fails is what the model **learned** about those angles.

### 1.2 Conventions — four rotating hands

$$\omega_i = b^{-2i/d_k},\qquad \phi_i(p) = p\,\omega_i,\qquad s = \frac{L'}{L}$$

$L$ training context length (tokens), $L'$ target context length, $s > 1$ extension factor, $d_k$ even Q/K head width, $b > 1$ Rotary Positional Embedding (RoPE) base (typically $10{,}000$), $i \in \{0, \dots, d_k/2 - 1\}$ pair index, $\omega_i$ angular frequency (rad/token), $p, j \ge 0$ query and key positions.

- Example ($d_k = 8$, $b = 10^4$): $\omega_i = 10^{-i}\text{ rad/token}$ ($\omega_0 = 1$, $\omega_1 = 0.1$, $\omega_2 = 0.01$, $\omega_3 = 0.001$); at $p = 10$, angles $\phi_i(10)$ are $10, 1, 0.1, 0.01\text{ rad}$.

### 1.3 The running baseline

$$\vec q_p^\top \vec k_j = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos\big((p - j)\omega + (\alpha - \beta)\big) = \vec q^\top R((j - p)\omega)\vec k$$

$\vec q, \vec k \in \mathbb{R}^2$ unrotated projected pair with polar content angles $\alpha, \beta$; $R(\phi) \in \mathbb{R}^{2\times 2}$ rotation matrix ($(R(p\omega)\vec q)^\top(R(j\omega)\vec k) = \vec q^\top R(-p\omega)R(j\omega)\vec k$).

- **Running baseline** ($p = 10$, $j = 0$, $i = 1$, $\omega_1 = 0.1\text{ rad/token}$, $s = 4$, $\vec q = \vec k = (1, 0)^\top$): $\vec q_{10}^\top \vec k_0 = \cos(10 \times 0.1) = \cos 1 \approx 0.5403$.

---

## 2. Why Extrapolation Fails, Precisely
*Full notes: [[Lecture_04_Long_Context_Extension#2. Why Extrapolation Fails, Precisely|§2]]*

### 2.1 The unseen-angle diagnosis

- In causal training over length $L$, relative distance $p - j \in \{0, \dots, L - 1\}$, so $(p - j)\omega_i$ spans $[0, (L - 1)\omega_i] \approx [0, L\omega_i]$.
- **Fast pairs** ($L\omega_i \gg 2\pi$) saw every angle many times; **slow pairs** ($L\omega_i < 2\pi$) saw only an arc and act as a **near-absolute channel**, so past $L$ they leave their domain and perplexity (exponential of average next-token loss) **blows up within a few hundred tokens**.

### 2.2 Turns completed in training, $r_i$

$$\lambda_i = \frac{2\pi}{\omega_i}\ \text{(tokens/turn)},\qquad r_i = \frac{L}{\lambda_i} = \frac{L\omega_i}{2\pi}\ \text{(turns in training)}$$

$r_i \gg 1$: pair saw the full circle; $r_i < 1$: pair saw only an arc (fails first on extrapolation).

### 2.3 Where the crossover lands

- Crossover ($\lambda_i = L \iff r_i = 1$): $\omega_i = 2\pi / L$.
- Example (LLaMA-style $d_k = 128$, $64$ pairs, $L = 4096$, $b = 10{,}000$): pair $0$ has $\omega_0 = 1$, $\lambda_0 \approx 6.3$, $r_0 \approx 652$ turns; pair $63$ has $\omega_{63} = 10000^{-126/128} \approx 1.155 \times 10^{-4}$, $\lambda_{63} \approx 54{,}410$, $r_{63} \approx 0.075$ turns. Solving $\omega_i = 10^{-i/16} = 2\pi / 4096 \approx 1.534 \times 10^{-3}$ gives $i \approx 45.03 \approx 45$: the first $46$ pairs ($i = 0\dots 45$, $r_{45} \approx 1.004$) completed a turn, while the **last $18$ pairs ($i = 46\dots 63$)** never completed a turn.

### 2.4 Empirical evidence

- Chen et al. 2023: attention scores fitted on $[0, 2048]$ explode past $8000$ under extrapolation but stay smooth under interpolation.
- Press et al. 2022: Transformers overfit to trained position embeddings even with RoPE (motivating Attention with Linear Biases, ALiBi); Tao et al. 2023: rear position embeddings receive fewer training updates.

---

## 3. Position Interpolation
*Full notes: [[Lecture_04_Long_Context_Extension#3. Position Interpolation|§3]]*

$$p' = \frac{p\,L_{\text{train}}}{L_{\text{new}}} = \frac{p}{s}$$

so the rotation and the score become

$$f'(\vec x, p) = f\!\left(\vec x, \frac{p}{s}\right) = R_{p/s}\vec x,\qquad \vec q_p^\top \vec k_j = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos\!\left(\frac{p - j}{s}\omega + (\alpha - \beta)\right)$$

- **Position Interpolation (PI):** never show an unseen angle; scaling position equals scaling frequency ($\frac{p}{s}\omega_i = p\frac{\omega_i}{s}$), so **do one or the other, never both** (doing both divides by $s^2$). PI slows the entire spectrum uniformly.
- Why it helps: slowest pair ($\omega_3 = 0.001$) spans $4000 \times 0.001 = 4\text{ rad}$ in training; at $16\text{k}$ with $s = 4$, $16000 \times 0.00025 = 4\text{ rad}$ (same span).
- Running baseline ($s = 4$, $\omega_1 = 0.1$, $p - j = 10$): angle shrinks from $1$ to $0.25\text{ rad}$, contribution moves from $\cos 1 \approx 0.5403$ to $\cos 0.25 \approx 0.9689$. Positional differences shrink, but this does not always raise attention: reducing $(p-j)\omega/s$ moves $\cos(\cdot)$ toward $\cos(\alpha-\beta)$, which can rise or fall depending on Q/K content.
- **Cost 1, resolution loss:** adjacent tokens differ by $\omega_i / s$; for pair $0$ ($\omega_0 = 1$) at $s = 8$, adjacent gap shrinks from $1$ to $0.125\text{ rad}$ ($1/8$ of a token). Large distances become familiar, small distances become hard to distinguish.
- **Cost 2, fine-tuning and a limit:** applied to an already-trained RoPE model, fine-tuned on ordinary next-token prediction (no labels; relearns the ruler, learns no new knowledge), and kept at inference. Chen et al.'s interpolation error bound is $\approx 600\times$ tighter than extrapolation, but PI needs fine-tuning and **degrades beyond $\approx 8\times$**.

---

## 4. NTK-Aware Scaling
*Full notes: [[Lecture_04_Long_Context_Extension#4. NTK-Aware Scaling|§4]]*

### 4.1 Idea and mechanism

$$\omega_{\text{new}} = \omega_{\text{old}}^{\,\eta}\ (\eta > 1),\qquad \frac{\omega_i'}{\omega_i} = \left(\frac{b}{b'}\right)^{2i/d_k},\qquad b' > b \text{ the new base}$$

- **Why the name.** Networks learn low-frequency patterns quickly and high-frequency ones slowly (spectral bias), so an input that loses its fast frequencies loses fine detail for good. The NTK is the theory behind that bias; full background in [[#9. The NTK Background Behind the Name|§9]].
- **Neural Tangent Kernel (NTK)-aware scaling** preserves high-frequency detail (fast pairs) and compresses slow pairs proportionally more (larger **percentage** reduction) via a single base change $b \mapsto b' > b$. No NTK is ever computed; the name records the motivation only. How large $b'$ must be in terms of $s$ is fixed in [[#4.2 Choosing the new base|§4.2]].
- **PI** keeps frequency ratios and scales positions; **NTK-aware** keeps positions and changes frequencies unequally.

### 4.2 Choosing the new base

$$b' = b\,s^{d_k/(d_k-2)},\qquad \frac{\omega_i'}{\omega_i} = s^{-2i/(d_k-2)}\qquad (d_k > 2\text{ even},\ s > 1)$$

- Derivation skeleton (boundary condition: slow the last pair $i = d_k/2 - 1$ by exactly $1/s$, leaving $i = 0$ unchanged):

$$
\begin{aligned}
\omega_{\text{slow}} &= b^{-2(d_k/2 - 1)/d_k} = b^{-(d_k-2)/d_k} &&\text{last pair } i = d_k/2 - 1\\
\frac{\omega_{\text{slow}}'}{\omega_{\text{slow}}} &= \left(\frac{b}{b'}\right)^{(d_k-2)/d_k} = \frac{1}{s} &&\text{require } \omega_{\text{slow}}' = \omega_{\text{slow}}/s\\
\implies \frac{b'}{b} &= s^{d_k/(d_k-2)} \implies b' = b\,s^{d_k/(d_k-2)} &&\text{raise both sides to } d_k/(d_k-2)
\end{aligned}
$$

- Example ($d_k = 8$, $s = 4$): $b' = 10000 \cdot 4^{8/6} \approx 63{,}496$ ($b'/b \approx 6.35$), speed retained $= 4^{-i/3}$: pair $0 \to 1$, pair $1 \to 0.6300$ ($\omega_1' \approx 0.06300$), pair $2 \to 0.3969$, pair $3 \to 0.25$ ($4\times$ slower).
- **Boundary check:** pair $i = 0$ is unchanged ($(b/b')^0 = 1$) while the last pair $i = d_k/2 - 1$ is slowed by exactly $1/s$, because its exponent $(d_k-2)/d_k$ cancels $d_k/(d_k-2)$.
- **Common mistake:** $b' = bs$ does not slow the slowest pair by $1/s$. That pair has exponent $(d_k-2)/d_k$, so $b' = bs$ slows it by only $s^{-(d_k-2)/d_k}$; use $b' = b\,s^{d_k/(d_k-2)}$.

### 4.3 Running example and flaw

- Running baseline ($i = 1$, $s = 4$): $\cos(10 \times 0.06300) \approx \cos 0.63 \approx 0.8080$ (between RoPE's $0.5403$ and PI's $0.9689$).
- Example ($d_k = 64$, $i = 16$, $\omega_{16} = 0.01$, $s = 4$): PI keeps $25.0\%$ ($0.0025$), NTK-aware keeps $\approx 48.9\%$ ($0.0048894$).
- **Flaw:** schedule follows **index $i$, not coverage $r_i$**: slow-but-not-slowest pairs with $\lambda_i > L$ get squeezed by $< s$ and still go off-arc, while mid pairs with many turns get squeezed needlessly; works zero-shot only for modest $s$.

### 4.4 Dynamic scaling

- Uses exact positions up to $L$ and scales only as sequence length grows (e.g. $0$–$2048$ uses scale $1.0$, $4096$ uses $2.0$, $8192$ uses $4.0$), avoiding short-sequence degradation; Dynamic NTK outperforms static variants across lengths.

---

## 5. NTK-by-Parts
*Full notes: [[Lecture_04_Long_Context_Extension#5. NTK-by-Parts|§5]]*

$$\gamma_i = \gamma(r_i) = \begin{cases}0 & r_i < 1\\ \dfrac{r_i - 1}{31} & 1 \le r_i \le 32\\ 1 & r_i > 32\end{cases},\qquad \omega_i' = (1 - \gamma_i)\frac{\omega_i}{s} + \gamma_i\omega_i = \omega_i\!\left[\frac{1 - \gamma_i}{s} + \gamma_i\right]$$

$r_{\text{low}} = 1$, $r_{\text{high}} = 32$ turns (written $\alpha = 1, \beta = 32$ in Peng et al.; $32$ is empirical); $\gamma_i \in [0, 1]$ is how much original speed pair $i$ keeps, so multiplier $\in [1/s, 1]$.

- **Decides by turns $r_i$, not index $i$:** $r_i < 1$ fully interpolated ($\gamma_i = 0$, $\omega_i' = \omega_i/s$); $r_i > 32$ untouched ($\gamma_i = 1$, $\omega_i' = \omega_i$); $1 \le r_i \le 32$ linearly blended to avoid a cliff. Setting $\gamma_i = 0$ everywhere recovers PI.
- Example ($d_k = 128$, $L = 4096$, $s = 16$, $L' = 65{,}536$): boundaries at $r_i = 32 \Rightarrow i \approx 21$ and $r_i = 1 \Rightarrow i \approx 45$; pair $0$ keeps $1\text{ rad/token}$ ($\gamma_0 = 1$), pair $63$ ($r_{63} \approx 0.075$) gets $\gamma_{63} = 0$, multiplier $1/16$, reaching $65536\,\omega_{63}/16 = 4096\,\omega_{63}$ (exact training max).
- Example end-to-end ($d_k = 64$, $L = 4000$, $s = 4$, $i = 16$, $\omega_{16} = 0.01$): $r_{16} = 4000(0.01)/(2\pi) \approx 6.3662$, $\gamma_{16} = (r_{16} - 1)/31 \approx 0.1731$, $\omega_{16}' = [(1 - \gamma_{16})/4 + \gamma_{16}](0.01) \approx 0.0037983\text{ rad/token}$.
- **Leaves open:** empirical thresholds, blended pairs partly off-distribution, and **nothing done about attention dilution over $s\times$ more keys** (YaRN adds this in [[#6. YaRN|§6]]).

---

## 6. YaRN
*Full notes: [[Lecture_04_Long_Context_Extension#6. YaRN|§6]]*

**Yet another RoPE extensioN (YaRN)** = NTK-by-parts (geometry) + attention temperature (concentration). Changes **no weights and no attention kernel**: edits only the RoPE cos/sin table, then fine-tunes briefly (often $< 1\%$ of pretraining compute).

### 6.1 Part 1 — by-parts frequencies

- Identical to [[#5. NTK-by-Parts|§5]]: compute $r_i = L\omega_i/(2\pi)$, ramp $\gamma_i$ on $[1, 32]$, set $\omega_i' = \omega_i[(1 - \gamma_i)/s + \gamma_i]$.

### 6.2 The second problem — attention got flatter

Part 1 fixes the geometry but leaves the softmax flatter. The weight $w$ on the target key $\ell^*$, with logit $z^* \in \mathbb{R}$ against competitor logits $z_\ell$, is the dilution of [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE_Cheatsheet#6.3 Attention dilution in long contexts|Lecture 3 §6.3]], now with $s\times$ more keys:

$$w = \frac{e^{z^*}}{e^{z^*} + \sum_{\ell \ne \ell^*} e^{z_\ell}}$$

Two causes make $w$ fall:

- **Cause 1 (more competitors):** target logit $9$ vs all others at $0$ gives $e^9/(e^9 + 4095) \approx 66.4\%$ at $4{,}096$ keys, falling to $e^9/(e^9 + 65535) \approx 11.0\%$ at $65{,}536$ keys ($6\times$ less focus); logit $2.5$ vs $0$ drops from $\approx 80.2\%$ ($3$ competitors) to $\approx 28.2\%$ ($31$ competitors).
- **Cause 2 (slowed pairs):** Part 1 shrinks angle differences, clustering logits and flattening softmax further.

### 6.3 Part 2 — attention temperature

To sharpen the softmax again, divide the logits by a temperature $t \in (0, 1)$:

$$\operatorname{softmax}_j\!\left(\frac{1}{t}\cdot\frac{\vec q_p^\top \vec k_j}{\sqrt{d_k}}\right)$$

Here $\kappa = 1/t > 1$ is the score multiplier. It is applied for free through a multiplier $c = \sqrt{1/t} > 1$ on the RoPE cos/sin table, which multiplies $\vec q$ and $\vec k$ ($c$ each), so the score picks up $c^2 = \kappa$:

$$(cR_p\vec q)^\top(cR_j\vec k) = c^2(R_p\vec q)^\top(R_j\vec k) = \frac{1}{t}\,\vec q_p^\top \vec k_j,\qquad c = \sqrt{\frac{1}{t}} = 0.1\ln s + 1$$

- **Cache trick:** multiplying RoPE's cos/sin cache by $c = \sqrt{1/t}$ scales logits by $1/t$ with **no attention-code change**, fused-kernel compatibility, and **zero inference overhead**.
- Each doubling of $s$ adds $0.1\ln 2 \approx 0.069 \approx 0.07$ to $c$. Examples: $s = 8 \implies c \approx 1.21,\ c^2 \approx 1.46$; $s = 16 \implies c \approx 1.28,\ c^2 \approx 1.63$; $s = 32 \implies c \approx 1.35,\ c^2 \approx 1.81$.
- Example ($31$ competitors, advantage $2.5$, $s = 4$): $c = 1 + 0.1\ln 4 \approx 1.139$, $t = 1/c^2 \approx 0.771$, raising weight from $\approx 28.2\%$ to $\approx 45.2\%$; equal scores stay equal, since multiplying equal logits by $c^2$ preserves equality.

### 6.4 What sharpening can and cannot restore

- Dilution is **order-preserving** (changes heights, not ranking).
- Uniform sharpening is **average-case, not exact:** restores the **winners' share**, not the distribution's **shape**; helps focused heads, mildly hurts diffuse heads, and fitted constants may not transfer across families (hence brief fine-tuning).

### 6.5 The running example under all methods

Pair $i = 1$, $d_k = 8$, $p = 10$, $j = 0$, $\vec q = \vec k = (1, 0)^\top$, $s = 4$ ($L = 4000$, $r_1 = 4000(0.1)/(2\pi) \approx 63.66 > 32 \implies \gamma_1 = 1$, $c^2 \approx 1.2965$):

| Method | $\omega_1'$ (rad/token) | Angle diff (rad) | Contribution |
|---|---|---|---|
| RoPE | $0.1$ | $1$ | $\cos 1 \approx 0.5403$ |
| PI | $0.025$ | $0.25$ | $\cos 0.25 \approx 0.9689$ |
| NTK-aware | $\approx 0.06300$ | $\approx 0.6300$ | $\cos 0.63 \approx 0.8080$ |
| YaRN | $0.1$ | $1$ | $c^2 \cos 1 \approx 1.2965 \times 0.5403 \approx 0.7005$ |

---

## 7. ALiBi — A Different Branch
*Full notes: [[Lecture_04_Long_Context_Extension#7. ALiBi A Different Branch|§7]]*

$$\text{score}(p, j) = \frac{\vec q_p^\top \vec k_j}{\sqrt{d_k}} - m(p - j)\quad (p \ge j),\qquad \exp(u - mD) = \exp(u)\cdot\exp(-mD)$$

$m > 0$ fixed head-specific slope, $D = p - j \ge 0$ causal distance (bidirectional uses $-m\lvert p - j\rvert$), $u \in \mathbb{R}$ scaled content score.

- **Drops rotation** and biases scores with a **linear fee = exponential distance discount** $\exp(-mD)$ (a multiplier, not a probability).
- Example ($m = 0.10$, equal content $u = 6.0$): near ($D = 2$) gives $5.80$, far ($D = 20$) gives $4.00$ (extra penalty $1.8$), yielding softmax weights $1/(1 + e^{-1.8}) \approx 85.8\%$ near vs $14.2\%$ far; a content advantage $> 1.8$ flips it (**a bias, not a ban**).
- **Trade-off:** extrapolates to any length for free (no fine-tuning), but fixed recency bias caps long-range retrieval and gives one monotone distance signal rather than a multi-frequency fingerprint.

---

## 8. Comparing the Methods
*Full notes: [[Lecture_04_Long_Context_Extension#8. Comparing the Methods|§8]]*

| Method | Core idea / exact change | Downside |
|---|---|---|
| **RoPE** | Rotate $\vec q, \vec k$ by angle $\propto$ position; score depends on distance | Slow pairs hit unseen angles past $L$; collapse within a few hundred tokens |
| **PI** | Divide every position (or frequency) by $s$ | Blurs fast pairs (local order); needs fine-tuning; degrades beyond $\approx 8\times$ |
| **NTK-aware** | Raise base $b' = b\,s^{d_k/(d_k-2)}$: fast $\approx$ untouched, slow compressed | Keyed to index $i$, not $r_i$; some pairs off-arc, mid pairs squeezed needlessly; zero-shot only for modest $s$ |
| **NTK-by-parts** | Keyed to $r_i$: $< 1$ compress, $> 32$ keep, linear ramp between | Empirical thresholds; blended pairs partly off-distribution; ignores dilution |
| **YaRN** | By-parts + logit sharpening $c = 0.1\ln s + 1$, brief fine-tune | Single average temperature (helps focused, hurts diffuse heads); constants may not transfer; brief fine-tune |
| **ALiBi** | No rotation; subtract $m(p - j)$ from score | Free extrapolation, but recency bias caps retrieval; no multi-frequency fingerprint |

- None of these methods teaches new knowledge; they keep learned positional behaviour applicable.

---

## 9. The NTK Background Behind the Name
*Full notes: [[Lecture_04_Long_Context_Extension#9. The NTK Background Behind the Name|§9]]*

$$\vec\varphi(x) = \big(\sin(\omega_1 x),\, \cos(\omega_1 x),\, \dots,\, \sin(\omega_K x),\, \cos(\omega_K x)\big)^\top \in \mathbb{R}^{2K}$$

- **NTK (Jacot et al. 2018):** very wide networks trained by gradient descent behave like fixed kernel methods; **spectral bias** gives low-frequency eigen-directions large eigenvalues (learned fast) and high-frequency ones small eigenvalues (learned slowly).
- **Fourier features (Tancik et al. 2020):** mapping scalar $x \in \mathbb{R}$ to $\vec\varphi(x)$ changes the kernel to $K_{\text{NTK}}(\vec\varphi(x), \vec\varphi(x'))$, giving high-frequency patterns larger effective eigenvalues; RoPE's multi-frequency rotations are Fourier features.
- **NTK-aware meaning:** resolution is capped by the finest input frequency provided ("you can't train a painter to draw hairlines with a roller"); PI shrinks every brush by $s$, whereas NTK-aware and NTK-by-parts keep fine brushes and enlarge only broad ones.

---

## Asked Before

| Quiz, Q | What it asked | Answer | Where |
|---|---|---|---|
| Quiz 3, Q1 | Left uncorrected, length extrapolation beyond $L$ fails first for which pairs? | Low-frequency (slow) pairs | [[#2.1 The unseen-angle diagnosis\|§2.1]], [[#2.2 Turns completed in training, $r_i$\|§2.2]] |
| Quiz 3, Q2 | How does NTK-by-parts primarily improve upon static NTK-aware base scaling? | By assigning scaling factors using training rotation counts ($r_i$) rather than pair indices ($i$) | [[#4.3 Running example and flaw\|§4.3]], [[#5. NTK-by-Parts\|§5]] |
| Quiz 3, Q3 | For RoPE with $b = 10{,}000$, $d = 8$, $i = 2$, what is the approximate wavelength $\lambda_i$? | $628$ ($\omega_2 = 10000^{-4/8} = 0.01$, $\lambda_2 = 2\pi / 0.01 \approx 628$) | [[#1.2 Conventions — four rotating hands\|§1.2]], [[#2.2 Turns completed in training, $r_i$\|§2.2]] |
| Quiz 3, Q4 | How does YaRN implement logit temperature $\kappa = 1/t > 1$ without modifying attention kernels? | By scaling the RoPE cosine and sine components by $\sqrt{1/t}$ | [[#6.3 Part 2 — attention temperature\|§6.3]] |
| Quiz 3, Q5 | In RoPE, if base $b$ increases with $d$ fixed, how do frequencies redistribute? | Lower frequencies decrease more, while the highest frequency ($i = 0$) remains unchanged | [[#4.1 Idea and mechanism\|§4.1]] |
| Quiz 3, Q6 | Why does static NTK-aware scaling use $b' = b\,s^{d/(d-2)}$ instead of $b' = bs$? Show mathematically. | Slowest pair $i = d/2 - 1$ has exponent $(d-2)/d$, so $s^{d/(d-2)}$ scales $\omega_{\text{slow}}'$ by exactly $1/s$ | [[#4.2 Choosing the new base\|§4.2]] |
| Quiz 3, Q7 | What PI limitation does NTK-aware fix, and what static NTK-aware limitation remains? | Fixes PI's distortion of high-frequency local pairs; remaining limit: scales by index not $r_i$, or still suffers attention dilution | [[#4.1 Idea and mechanism\|§4.1]], [[#4.3 Running example and flaw\|§4.3]] |
| Quiz 3, Q8 | What does YaRN stand for? | Yet another RoPE extensioN | [[#6. YaRN\|§6]] |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Pair frequency / angle | $\omega_i = b^{-2i/d_k}$; $\phi_i(p) = p\,\omega_i$, $i \in \{0, \dots, d_k/2 - 1\}$ | [[#1.2 Conventions — four rotating hands\|§1.2]], [[Lecture_04_Long_Context_Extension#1.2 Conventions four rotating hands\|full §1.2]] |
| Extension factor | $s = L'/L$ ($s > 1$) | [[#1.2 Conventions — four rotating hands\|§1.2]], [[Lecture_04_Long_Context_Extension#1.2 Conventions four rotating hands\|full §1.2]] |
| RoPE score (one pair) | $\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((p - j)\omega + (\alpha - \beta)) = \vec q^\top R((j - p)\omega)\vec k$ | [[#1.3 The running baseline\|§1.3]], [[Lecture_04_Long_Context_Extension#1.3 The running baseline\|full §1.3]] |
| Wavelength / turns | $\lambda_i = 2\pi/\omega_i$; $r_i = L/\lambda_i = L\omega_i/(2\pi)$ | [[#2.2 Turns completed in training, $r_i$\|§2.2]], [[Lecture_04_Long_Context_Extension#2.2 Turns completed in training, $r_i$\|full §2.2]] |
| Crossover | $\omega_i = 2\pi/L$ ($r_i = 1$) | [[#2.3 Where the crossover lands\|§2.3]], [[Lecture_04_Long_Context_Extension#2.3 Where the crossover lands\|full §2.3]] |
| Position Interpolation | $p' = p/s \equiv \omega_i' = \omega_i/s$ (never both); score $\cos(\frac{p-j}{s}\omega + (\alpha-\beta))$ | [[#3. Position Interpolation\|§3]], [[Lecture_04_Long_Context_Extension#3. Position Interpolation\|full §3]] |
| NTK-aware scaling | $\omega_{\text{new}} = \omega_{\text{old}}^\eta$; $b' = b\,s^{d_k/(d_k-2)}$; $\omega_i'/\omega_i = (b/b')^{2i/d_k} = s^{-2i/(d_k-2)}$ | [[#4.1 Idea and mechanism\|§4.1]], [[Lecture_04_Long_Context_Extension#4.2 Choosing the new base\|full §4.2]] |
| By-parts ramp | $\gamma_i = 0$ ($r_i < 1$), $(r_i - 1)/31$ ($1 \le r_i \le 32$), $1$ ($r_i > 32$) | [[#5. NTK-by-Parts\|§5]], [[Lecture_04_Long_Context_Extension#5. NTK-by-Parts\|full §5]] |
| By-parts frequency | $\omega_i' = \omega_i[(1 - \gamma_i)/s + \gamma_i]$ | [[#5. NTK-by-Parts\|§5]], [[Lecture_04_Long_Context_Extension#5. NTK-by-Parts\|full §5]] |
| Softmax dilution | $w = e^{z^*} / (e^{z^*} + \sum_{\ell \ne \ell^*} e^{z_\ell})$ | [[#6.2 The second problem — attention got flatter\|§6.2]], [[Lecture_04_Long_Context_Extension#6.2 The second problem attention got flatter\|full §6.2]] |
| YaRN temperature | $\operatorname{softmax}_j(\frac{1}{t}\cdot\frac{\vec q_p^\top\vec k_j}{\sqrt{d_k}})$; $c = \sqrt{1/t} = 0.1\ln s + 1$ | [[#6.3 Part 2 — attention temperature\|§6.3]], [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature\|full §6.3]] |
| YaRN cache trick | $(cR_p\vec q)^\top(cR_j\vec k) = c^2(R_p\vec q)^\top(R_j\vec k) = \frac{1}{t}\vec q_p^\top\vec k_j$ | [[#6.3 Part 2 — attention temperature\|§6.3]], [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature\|full §6.3]] |
| ALiBi score / discount | $\vec q_p^\top\vec k_j/\sqrt{d_k} - m(p - j)$ ($p \ge j$); $\exp(u - mD) = e^u e^{-mD}$ | [[#7. ALiBi — A Different Branch\|§7]], [[Lecture_04_Long_Context_Extension#7. ALiBi A Different Branch\|full §7]] |
| Fourier features | $\vec\varphi(x) = (\sin(\omega_1 x), \cos(\omega_1 x), \dots, \sin(\omega_K x), \cos(\omega_K x))^\top \in \mathbb{R}^{2K}$ | [[#9. The NTK Background Behind the Name\|§9]], [[Lecture_04_Long_Context_Extension#9. The NTK Background Behind the Name\|full §9]] |

---

## Summary

- **Setup and why extrapolation fails ([[#1. The Problem and the Setup|§1]], [[#2. Why Extrapolation Fails, Precisely|§2]])**
  - Pair $i$ has $\omega_i = b^{-2i/d_k}$ and completes $r_i = L\omega_i/(2\pi)$ turns in training; fast pairs ($r_i \gg 1$) saw the full circle, whereas slow pairs ($r_i < 1$) saw only an arc and act as near-absolute channels, causing perplexity collapse within a few hundred tokens past $L$ (for $d_k = 128, L = 4096$, crossover is $i \approx 45$, leaving $18$ vulnerable pairs).
- **Position Interpolation ([[#3. Position Interpolation|§3]])**
  - Maps $p \mapsto p/s$ (or $\omega_i \mapsto \omega_i/s$, never both), keeping all angles in-range with a $\approx 600\times$ tighter score bound than extrapolation, but uniformly blurs fast pairs, needs fine-tuning, and degrades past $\approx 8\times$.
- **NTK-aware scaling ([[#4. NTK-Aware Scaling|§4]])**
  - Raises base to $b' = b\,s^{d_k/(d_k-2)}$ so pair $0$ stays unchanged and pair $d_k/2 - 1$ slows by $1/s$; keyed to index $i$ rather than $r_i$, so some slow pairs still go off-arc and mid pairs are over-squeezed; Dynamic NTK scales only past $L$.
- **NTK-by-parts and YaRN ([[#5. NTK-by-Parts|§5]], [[#6. YaRN|§6]])**
  - NTK-by-parts keys scaling on $r_i$: interpolate fully for $r_i < 1$, keep unchanged for $r_i > 32$, linear ramp $\gamma_i = (r_i - 1)/31$ between.
  - YaRN adds attention temperature $1/t = c^2$ with $c = 0.1\ln s + 1$ baked into the RoPE cos/sin cache (zero kernel change, zero inference overhead) to counter softmax dilution and logit clustering, restoring winners' share (not exact shape) with brief fine-tuning.
- **ALiBi, comparison, and NTK theory ([[#7. ALiBi — A Different Branch|§7]], [[#8. Comparing the Methods|§8]], [[#9. The NTK Background Behind the Name|§9]])**
  - ALiBi drops rotation and subtracts $m(p - j)$ (exponential discount $e^{-mD}$): free extrapolation, but fixed recency bias caps long-range retrieval.
  - "NTK-aware" reflects spectral bias and Fourier features (networks need high-frequency inputs to learn fine detail); no NTK is computed, and none of the methods teaches new knowledge.
