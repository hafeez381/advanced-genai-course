---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-3.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE]] · ← [[Lecture_02_Sinusoidal_Positional_Encoding_Cheatsheet]] · → [[Lecture_04_Long_Context_Extension_Cheatsheet]]
%% nav:end %%

# Lecture 3 — From Sinusoidal Limitations to RoPE (Cheatsheet)

*Final-exam review sheet for [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE|Lecture 3]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- [[#1. How Sinusoidal Encoding Enters the Model|1. How Sinusoidal Encoding Enters the Model]]
- [[#2. The Entanglement Problem|2. The Entanglement Problem]]
- [[#3. Rotary Position Embeddings (RoPE)|3. Rotary Position Embeddings (RoPE)]]
- [[#4. Scaling RoPE to Full Dimensions|4. Scaling RoPE to Full Dimensions]]
- [[#5. Does Rotation Corrupt Semantic Meaning?|5. Does Rotation Corrupt Semantic Meaning?]]
- [[#6. Limitations of RoPE|6. Limitations of RoPE]]

## Concept Map

![[CS5326_L03_concept_map.svg|850]]

*Contrasts additive sinusoidal entanglement with RoPE's post-projection rotation, scales RoPE to full head width via block-diagonal pairs, defends semantic preservation, and previews aliasing, extrapolation, and dilution limits.*

---

## 1. How Sinusoidal Encoding Enters the Model
*Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#1. How Sinusoidal Encoding Enters the Model|§1]]*

$$\vec p_m^\top \vec p_n = \sin(m\omega)\sin(n\omega) + \cos(m\omega)\cos(n\omega) = \cos(\omega(m-n)),\qquad \text{full: }\vec p_m^\top \vec p_n = \sum_{i=0}^{d_{\text{model}}/2-1}\cos(\omega_i(m-n))$$

$$\vec x_m = \vec e_m + \vec p_m \in \mathbb{R}^{d_{\text{model}}},\qquad \vec q_m = W_Q^\top\vec e_m + W_Q^\top\vec p_m \in \mathbb{R}^{d_k},\qquad \vec k_n = W_K^\top\vec e_n + W_K^\top\vec p_n \in \mathbb{R}^{d_k}$$

$m, n \in \{0, 1, 2, \dots\}$ integer positions, $\vec e_m \in \mathbb{R}^{d_{\text{model}}}$ token embedding, $\vec p_m \in \mathbb{R}^{d_{\text{model}}}$ sinusoidal positional encoding (PE), $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ ($d_k$ even head width), $\omega, \omega_i > 0$ angular frequency (rad/token).

- **Two separate sin/cos properties:** (1) **dot product property** $\vec p_m^\top \vec p_n = \cos(\omega(m-n))$ (equals cosine similarity since $\lVert\vec p_m\rVert_2 = \lVert\vec p_n\rVert_2 = 1$, absolute positions vanish), useful in $\vec q^\top \vec k$; (2) **linear shift property** $\vec p_{m+k} = M_k\vec p_m$ with $M_k$ the position-independent rotation matrix of [[Lecture_02_Sinusoidal_Positional_Encoding_Cheatsheet#8.2 The rotation matrix|Lecture 2 §8.2]], useful for linear layers $W_Q, W_K$.
- Adding position to the embedding gives each query and key a **semantic part** plus a **positional part**.

---

## 2. The Entanglement Problem
*Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#2. The Entanglement Problem|§2]]*

$$
\begin{aligned}
\vec q_m^\top \vec k_n &= (W_Q^\top\vec e_m)^\top(W_K^\top\vec e_n) &&\text{Term 1: semantic} \times \text{semantic}\\
&\quad + (W_Q^\top\vec e_m)^\top(W_K^\top\vec p_n) &&\text{Term 2: meaning of } m \text{ vs. position of } n\\
&\quad + (W_Q^\top\vec p_m)^\top(W_K^\top\vec e_n) &&\text{Term 3: position of } m \text{ vs. meaning of } n\\
&\quad + (W_Q^\top\vec p_m)^\top(W_K^\top\vec p_n) &&\text{Term 4: position} \times \text{position}
\end{aligned}
$$

- Clean $\cos(\omega(m-n))$ lives only in Term 4, and even Term 4 equals $\vec p_m^\top W_Q W_K^\top \vec p_n$, so arbitrary $W_Q, W_K$ need not preserve relative-only scores.
- Terms 2 and 3 are cross-term noise mixing content with absolute position; $W_Q, W_K$ must project meaning and preserve position simultaneously.
- Relative position is never stored ($\vec p_5$ is always absolute "position 5"), and **addition removes the boundary** between content and position.

| Weakness | What goes wrong |
|---|---|
| **Unstructured interaction** | Cross terms between content and absolute position |
| **No guaranteed relative-only score** | Relative relationships are expressible, but learned $W_Q, W_K$ need not preserve them |
| **Additive fusion** | Content and position enter as a sum with no explicit separation |

- **Root cause:** position is added to the embedding before projection; fix is to apply position as an operation on $\vec q, \vec k$ just before attention.

---

## 3. Rotary Position Embeddings (RoPE)
*Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3. Rotary Position Embeddings (RoPE)|§3]]*

Used in modern Large Language Models (LLMs: LLaMA, Mistral, Gemma, Phi).

### 3.1 The design goal

$$\vec q_m^\top \vec k_n = f(\vec q,\, \vec k,\, m - n)$$

$\vec q = W_Q^\top \vec e_m \in \mathbb{R}^{d_k}$ and $\vec k = W_K^\top \vec e_n \in \mathbb{R}^{d_k}$ unrotated projected vectors, $f : \mathbb{R}^{d_k} \times \mathbb{R}^{d_k} \times \mathbb{Z} \to \mathbb{R}$; score depends only on meaning and relative distance $m - n$.

### 3.2 The key insight — reorder the operations

- **Apply position after $W_Q, W_K$ projection, not before:** $W_Q, W_K$ handle meaning alone, then **rotation** applies position to $\vec q$ and $\vec k$.

### 3.3 The rotation operation in two dimensions

$$\vec q_m = R(m\omega)\vec q = \begin{bmatrix}\cos(m\omega) & -\sin(m\omega)\\ \sin(m\omega) & \cos(m\omega)\end{bmatrix}\begin{bmatrix}q_0\\ q_1\end{bmatrix},\qquad q_0^{\text{new}} = q_0\cos(m\omega) - q_1\sin(m\omega),\quad q_1^{\text{new}} = q_0\sin(m\omega) + q_1\cos(m\omega)$$

$\vec q = (q_0, q_1)^\top \in \mathbb{R}^2$, $R(m\omega) \in \mathbb{R}^{2\times 2}$ counterclockwise rotation by $m\omega$, $\vec k_n = R(n\omega)\vec k$; vector length is unchanged and only direction encodes position.

### 3.4 Why rotation gives pure relative position

$$\vec q_m^\top \vec k_n = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos\big((\alpha - \beta) + (m - n)\omega\big)$$

$\vec q = \lVert\vec q\rVert_2(\cos\alpha, \sin\alpha)^\top$, $\vec k = \lVert\vec k\rVert_2(\cos\beta, \sin\beta)^\top$ with polar angles $\alpha, \beta$; rotating adds $m\omega$ and $n\omega$, leaving semantic angle $\alpha - \beta$ untouched plus purely relative $(m - n)\omega$.

- Common error: $\alpha, \beta$ are not raw token-embedding angles; they are the directions of the projected $\vec q = W_Q^\top\vec e$ and $\vec k = W_K^\top\vec e$, because gradient descent shapes $W_Q, W_K$ so attending pairs have small $\alpha - \beta$.

### 3.5 The same result through matrix algebra

$$
\begin{aligned}
\vec q_m^\top \vec k_n &= (R_m\vec q)^\top(R_n\vec k) = \vec q^\top R_m^\top R_n\vec k &&\text{transpose of product}\\
&= \vec q^\top R_{-m} R_n\vec k = \vec q^\top R_{n-m}\vec k &&\text{orthogonality } R_m^\top = R_m^{-1} = R_{-m},\text{ angle addition}
\end{aligned}
$$

$R_m = R(m\omega) \in \mathbb{R}^{2\times 2}$; only $n - m$ survives.

### 3.6 How exactly is this better than sinusoidal?

- Example: moving the same content from positions $(5, 8)$ to $(105, 108)$ keeps $(5 - 8)\omega = (105 - 108)\omega = -3\omega$, so the RoPE score is identical (for fixed $\vec q, \vec k$), whereas additive sinusoidal's cross terms depend on absolute position.

| Additive sinusoidal | RoPE |
|---|---|
| Content interacts with absolute position encodings | Content interacts with relative rotations |
| A common shift can change the score | A common shift leaves the score unchanged (fixed content) |

- RoPE is **explicitly relative**, gives **same content + same separation $\implies$ same score**, and **preserves vector lengths**; it does not eliminate content-position interaction, it gives that interaction guaranteed relative structure, because $\cos((\alpha-\beta)+(m-n)\omega)$ couples content angle and relative distance cleanly (attention needs both).

---

## 4. Scaling RoPE to Full Dimensions
*Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#4. Scaling RoPE to Full Dimensions|§4]]*

$$\omega_i = \frac{1}{10000^{2i/d_k}},\quad i \in \{0, 1, \dots, d_k/2 - 1\},\qquad R_m = \operatorname{diag}\big(R(m\omega_0),\, \dots,\, R(m\omega_{d_k/2-1})\big) \in \mathbb{R}^{d_k \times d_k}$$

$$\vec q_m^\top \vec k_n = \vec q^\top R_{n-m}\vec k = \sum_{i=0}^{d_k/2-1} \lVert\vec q^{(i)}\rVert_2\lVert\vec k^{(i)}\rVert_2\cos\big((\alpha_i - \beta_i) + (m - n)\omega_i\big)$$

Even head width $d_k$ (e.g. $64, 128$) splits into $d_k/2$ non-mixing pairs $\vec q^{(i)} = (q_{2i}, q_{2i+1})^\top \in \mathbb{R}^2$; early pairs rotate fast, late pairs slowly; in row-stacked $Q = XW_Q$, row $m$ becomes $\vec q^\top R_m^\top$.

- Example ($d_k = 6$): $(q_0, q_1)^\top$ rotates by $m\omega_0$, $(q_2, q_3)^\top$ by $m\omega_1$, $(q_4, q_5)^\top$ by $m\omega_2$; pairs stay in their slots and are never mixed during rotation.

---

## 5. Does Rotation Corrupt Semantic Meaning?
*Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#5. Does Rotation Corrupt Semantic Meaning?|§5]]*

$$\lVert R\vec v\rVert_2^2 = (R\vec v)^\top(R\vec v) = \vec v^\top R^\top R\vec v = \lVert\vec v\rVert_2^2 \implies \lVert R\vec v\rVert_2 = \lVert\vec v\rVert_2$$

- Meaning in attention is the **angle $\alpha - \beta$ between $\vec q$ and $\vec k$** (in post-projection Q/K space, learned by gradient descent), not the direction of one vector; $\alpha - \beta$ stays intact inside the cosine because both vectors rotate by their own positions; the rotation does not corrupt meaning by changing $\vec q$'s direction.
- **Same position ($m = n$):** score equals the unrotated $\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos(\alpha - \beta)$; **lengths are preserved** for any orthogonal $R \in \mathbb{R}^{d_k \times d_k}$, because the relative angle $(m - n)\omega = 0$ gives the exact unrotated score.

---

## 6. Limitations of RoPE
*Full notes: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#6. Limitations of RoPE|§6]]*

### 6.1 Aliasing

$$(g_1 - g_2)\,\omega_i = 2\pi k,\qquad k \in \mathbb{Z}\setminus\{0\}$$

$g_1, g_2 \in \mathbb{Z}$ two distinct gaps that look identical in pair $i$ because cosine repeats every $2\pi$ rad.

- **Fast pairs** ($\omega_0 = 1\text{ rad/token}$) alias every $2\pi \approx 6.28$ tokens (gap 1 and gap 7 differ by $6\text{ rad} \approx 2\pi - 0.28\text{ rad}$), which is fine for short-range precision; **slow pairs** ($\omega_i \approx 10^{-4}\text{ rad/token}$) repeat only after $\approx 62{,}832$ tokens.
- The multi-frequency spectrum prevents full collision because two gaps would have to alias in **every** pair simultaneously.

### 6.2 Encoding a position is not the same as using it

- Attention sees relative angle $\Delta\theta_i = (m - n)\omega_i$; beyond the training context (e.g. 4k tokens), the formula still runs, but **learned patterns fail** on unseen arcs and unseen cross-pair combinations.
- Example: a slow unit-norm pair with matching content ($\alpha_i = \beta_i$) trained on $0^\circ$–$30^\circ$ gives $\cos 30^\circ = \sqrt{3}/2 \approx +0.866$ at max training distance, but at $4\times$ distance hits $120^\circ$ giving $\cos 120^\circ = -0.5$ (cosine is negative on $(90^\circ, 270^\circ)$, flipping support to opposition).
- Fast pairs already completed many full rotations during training, so their sign changes are familiar; slow pairs only explored a small arc. There is no universal "breaking angle", and one pair wrapping does not make the encoding repeat.

### 6.3 Attention dilution in long contexts

$$P(\text{relevant}) = \frac{e^g}{e^g + N}$$

$g \in \mathbb{R}$ logit of one relevant token, $N \ge 0$ competitors each at logit $0$; $P(\text{relevant})$ is the softmax attention **weight** (not probability of relevance).

- Example ($g = 2.5$, $e^{2.5} \approx 12.18$): weight drops from $\approx 80.2\%$ at $N = 3$ to $\approx 28.2\%$ at $N = 31$.
- Example ($g = 2$, $e^2 \approx 7.39$): $\approx 71.1\%$ ($N = 3$), $\approx 45.1\%$ ($N = 9$), $\approx 6.9\%$ ($N = 99$). RoPE alone does not solve dilution.
- As $N \to \infty$ at fixed $g$, $P(\text{relevant}) = e^g/(e^g + N) \to 0$, because the softmax denominator absorbs probability mass across competitors.

### 6.4 What a context-extension method must fix

| Problem | Direction |
|---|---|
| Longer distances give unfamiliar rotations | **Position interpolation**: compress positions into the familiar range |
| Uniform compression shrinks nearby distinctions | **Frequency-dependent scaling**: keep fast-frequency detail, slow other pairs |
| Attention concentration changes with length | **YaRN** (Yet another RoPE extensioN): selective frequency scaling + attention-score scaling |

---

## Asked Before

| Quiz, Q | What it asked | Answer | Where |
|---|---|---|---|
| Quiz 3, Q1 | Left uncorrected, length extrapolation beyond training length $L$ fails first for which pairs? | Low-frequency (slow) pairs | [[#6.2 Encoding a position is not the same as using it\|§6.2]] |
| Quiz 3, Q3 | For RoPE with $b = 10{,}000$, $d = 8$, $i = 2$, what is the approximate wavelength $\lambda_i$? | $628$ ($\omega_2 = 10000^{-4/8} = 0.01$, $\lambda_2 = 2\pi / 0.01 \approx 628$) | [[#4. Scaling RoPE to Full Dimensions\|§4]], [[#6.1 Aliasing\|§6.1]] |
| Quiz 3, Q8 | What does YaRN stand for? | Yet another RoPE extensioN | [[#6.4 What a context-extension method must fix\|§6.4]] |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Sinusoidal dot product | $\vec p_m^\top\vec p_n = \cos(\omega(m-n))$; full: $\sum_{i=0}^{d_{\text{model}}/2-1}\cos(\omega_i(m-n))$ | [[#1. How Sinusoidal Encoding Enters the Model\|§1]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#1. How Sinusoidal Encoding Enters the Model\|full §1]] |
| Additive input | $\vec x_m = \vec e_m + \vec p_m \in \mathbb{R}^{d_{\text{model}}}$ | [[#1. How Sinusoidal Encoding Enters the Model\|§1]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#1. How Sinusoidal Encoding Enters the Model\|full §1]] |
| Four-term expansion | $(W_Q^\top\vec e_m)^\top(W_K^\top\vec e_n) + (W_Q^\top\vec e_m)^\top(W_K^\top\vec p_n) + (W_Q^\top\vec p_m)^\top(W_K^\top\vec e_n) + (W_Q^\top\vec p_m)^\top(W_K^\top\vec p_n)$ | [[#2. The Entanglement Problem\|§2]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#2. The Entanglement Problem\|full §2]] |
| RoPE goal | $\vec q_m^\top \vec k_n = f(\vec q, \vec k, m - n)$ | [[#3.1 The design goal\|§3.1]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.1 The design goal\|full §3.1]] |
| 2D rotation | $q_0^{\text{new}} = q_0\cos(m\omega) - q_1\sin(m\omega)$; $q_1^{\text{new}} = q_0\sin(m\omega) + q_1\cos(m\omega)$ | [[#3.3 The rotation operation in two dimensions\|§3.3]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.3 The rotation operation in two dimensions\|full §3.3]] |
| RoPE score (one pair) | $\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((\alpha-\beta) + (m-n)\omega)$ | [[#3.4 Why rotation gives pure relative position\|§3.4]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.6 How exactly is this better than sinusoidal?\|full §3.6]] |
| Matrix form | $\vec q_m^\top \vec k_n = \vec q^\top R_{n-m}\vec k$, $R_m^\top = R_{-m}$ | [[#3.5 The same result through matrix algebra\|§3.5]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#3.5 The same result through matrix algebra\|full §3.5]] |
| Length preservation | $\lVert R\vec v\rVert_2^2 = \vec v^\top R^\top R\vec v = \lVert\vec v\rVert_2^2$ | [[#5. Does Rotation Corrupt Semantic Meaning?\|§5]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#5. Does Rotation Corrupt Semantic Meaning?\|full §5]] |
| Pair frequency | $\omega_i = 1/10000^{2i/d_k}$, $i \in \{0, \dots, d_k/2 - 1\}$ | [[#4. Scaling RoPE to Full Dimensions\|§4]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#4. Scaling RoPE to Full Dimensions\|full §4]] |
| Block-diagonal $R_m$ | $\operatorname{diag}(R(m\omega_0), \dots, R(m\omega_{d_k/2-1})) \in \mathbb{R}^{d_k\times d_k}$ | [[#4. Scaling RoPE to Full Dimensions\|§4]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#4. Scaling RoPE to Full Dimensions\|full §4]] |
| Aliasing | $(g_1 - g_2)\omega_i = 2\pi k$ ($k \in \mathbb{Z}\setminus\{0\}$) | [[#6.1 Aliasing\|§6.1]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#6.1 Aliasing\|full §6.1]] |
| Attention dilution | $P(\text{relevant}) = e^g / (e^g + N)$ | [[#6.3 Attention dilution in long contexts\|§6.3]], [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#6.3 Attention dilution in long contexts\|full §6.3]] |

---

## Summary

- **Sinusoidal encoding inside the model and entanglement ([[#1. How Sinusoidal Encoding Enters the Model|§1]], [[#2. The Entanglement Problem|§2]])**
  - Adding $\vec x_m = \vec e_m + \vec p_m$ before $W_Q, W_K$ splits $\vec q_m^\top \vec k_n$ into four terms: clean relative $\cos(\omega(m-n))$ sits only in Term 4 and need not survive $W_Q W_K^\top$, while Terms 2 and 3 add content-position cross noise.
- **RoPE mechanism and advantage ([[#3. Rotary Position Embeddings (RoPE)|§3]])**
  - Project with $W_Q, W_K$ first, then rotate $\vec q, \vec k$ by $m\omega, n\omega$, yielding $\vec q_m^\top \vec k_n = \vec q^\top R_{n-m}\vec k = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((\alpha-\beta)+(m-n)\omega)$.
  - RoPE guarantees explicitly relative content-position interaction (common shifts leave scores unchanged) while preserving vector norms.
- **Full dimensions and semantic preservation ([[#4. Scaling RoPE to Full Dimensions|§4]], [[#5. Does Rotation Corrupt Semantic Meaning?|§5]])**
  - $d_k$ splits into $d_k/2$ non-mixing pairs in block-diagonal $R_m$ with $\omega_i = 10000^{-2i/d_k}$.
  - Meaning is the learned post-projection angle $\alpha - \beta$ between $\vec q$ and $\vec k$, preserved intact (and recovered at $m = n$).
- **Limitations of RoPE ([[#6. Limitations of RoPE|§6]])**
  - Pair aliasing occurs when $(g_1 - g_2)\omega_i = 2\pi k$, resolved across the full spectrum; beyond training length, slow pairs hit unseen arcs (e.g. $30^\circ \to 120^\circ$ flips cosine from $+0.866$ to $-0.5$); softmax dilution $e^g/(e^g+N)$ shrinks relevant weight as $N$ grows, motivating position interpolation, frequency-dependent scaling, and YaRN.
