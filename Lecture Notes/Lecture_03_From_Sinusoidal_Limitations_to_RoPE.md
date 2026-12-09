---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-3.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_02_Sinusoidal_Positional_Encoding]] · [[Lecture_04_Long_Context_Extension]] →
Concepts: [[Rotary Position Embedding]], [[Sinusoidal Positional Encoding]]
%% nav:end %%

> [!info] Study time: about 45 min
> Reading about 30 min and taking notes about 15 min. Estimated from the note's length (2,721 words) read at 100 words per minute (maths-heavy: 57 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# From Sinusoidal Limitations to RoPE (CS5326 — Advanced GenAI and Agents, Lecture 3)

*Deck slides 80-121. [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|Lecture 2]] built sinusoidal encoding in isolation. This lecture asks how it is actually used inside the Transformer; the answer exposes a problem that RoPE (rotary positional embedding) fixes.*

## Topic Inventory

- [[#1. How Sinusoidal Encoding Enters the Model|1. How Sinusoidal Encoding Enters the Model]]
- [[#2. The Entanglement Problem|2. The Entanglement Problem]]
- [[#3. Rotary Position Embeddings (RoPE)|3. Rotary Position Embeddings (RoPE)]]
  - [[#3.1 The design goal|3.1 The design goal]]
  - [[#3.2 The key insight: reorder the operations|3.2 The key insight: reorder the operations]]
  - [[#3.3 The rotation operation in two dimensions|3.3 The rotation operation in two dimensions]]
  - [[#3.4 Why rotation gives pure relative position|3.4 Why rotation gives pure relative position]]
  - [[#3.5 The same result through matrix algebra|3.5 The same result through matrix algebra]]
  - [[#3.6 How exactly is this better than sinusoidal?|3.6 How exactly is this better than sinusoidal?]]
- [[#4. Scaling RoPE to Full Dimensions|4. Scaling RoPE to Full Dimensions]]
- [[#5. Does Rotation Corrupt Semantic Meaning?|5. Does Rotation Corrupt Semantic Meaning?]]
- [[#6. Limitations of RoPE|6. Limitations of RoPE]]
  - [[#6.1 Aliasing|6.1 Aliasing]]
  - [[#6.2 Encoding a position is not the same as using it|6.2 Encoding a position is not the same as using it]]
  - [[#6.3 Attention dilution in long contexts|6.3 Attention dilution in long contexts]]
  - [[#6.4 What a context-extension method must fix|6.4 What a context-extension method must fix]]

---

## Concept Map

![[CS5326_L03_concept_map.svg|850]]

*The map is a before-and-after contrast read as a snake. The top row shows how sinusoidal encoding enters the model ([[#1. How Sinusoidal Encoding Enters the Model|§1]]), the entanglement it causes ([[#2. The Entanglement Problem|§2]]), and RoPE's goal and trick ([[#3.1 The design goal|§3.1]], [[#3.2 The key insight: reorder the operations|§3.2]]). The middle row implements the trick as a rotation ([[#3.3 The rotation operation in two dimensions|§3.3]], [[#3.4 Why rotation gives pure relative position|§3.4]], [[#3.5 The same result through matrix algebra|§3.5]]), compares it with sinusoidal encoding ([[#3.6 How exactly is this better than sinusoidal?|§3.6]]) and defends it ([[#5. Does Rotation Corrupt Semantic Meaning?|§5]]). The bottom row scales it to full dimensions ([[#4. Scaling RoPE to Full Dimensions|§4]]) and ends with its limits ([[#6. Limitations of RoPE|§6]]), which call for context extension ([[#6.4 What a context-extension method must fix|§6.4]]).*

**The lecture in one walk-through.**

1. Sinusoidal encoding has a dot product property, $\vec p_m^\top\vec p_n=\cos(\theta(m-n))$, and a linear shift property, but in the model position is simply added: $\text{input}_m=\text{embed}_m+PE_m$, so $Q_m=W_q\,\text{embed}_m+W_q\,PE_m$ ([[#1. How Sinusoidal Encoding Enters the Model|§1]]).
2. Multiplying query and key gives four terms (content with content, two content with position, position with position), and the clean $\cos(\theta(m-n))$ lives only in the last; relative position is never stored, and addition fuses content and position, all because position is added ([[#2. The Entanglement Problem|§2]]).
3. RoPE's goal is $Q_m\cdot K_n=f(\text{semantics},m-n)$, reached by applying position after the projection by $W_q,W_k$, as a rotation ([[#3. Rotary Position Embeddings (RoPE)|§3]], [[#3.1 The design goal|§3.1]], [[#3.2 The key insight: reorder the operations|§3.2]]).
4. Rotating $(q_0,q_1)$ by $m\theta$ and the key by $n\theta$ gives $Q_m\cdot K_n=\cos((\alpha-\beta)+(m-n)\theta)$, and in matrix form $Q^\top R_{n-m}K$ because rotations are orthogonal and angles add ([[#3.3 The rotation operation in two dimensions|§3.3]], [[#3.4 Why rotation gives pure relative position|§3.4]], [[#3.5 The same result through matrix algebra|§3.5]]).
5. This is better than sinusoidal encoding not because it avoids mixing content and position but because the dependence is explicitly relative: moving the same content from positions $(5,8)$ to $(105,108)$ leaves $(m-n)\theta=-3\theta$ and the score unchanged ([[#3.6 How exactly is this better than sinusoidal?|§3.6]]).
6. The objection that rotation corrupts meaning fails, since meaning is the angle $\alpha-\beta$ between $Q$ and $K$, which stays inside the cosine, and rotation preserves length, $\lVert Rv\rVert=\lVert v\rVert$ ([[#5. Does Rotation Corrupt Semantic Meaning?|§5]]).
7. For real heads the $d$ dimensions are split into $d/2$ pairs rotated at $\theta_i=1/10000^{2i/d}$, so $R_m$ is block diagonal ([[#4. Scaling RoPE to Full Dimensions|§4]]).
8. RoPE still has limits: aliasing when $(g_1-g_2)\theta_i=2\pi k$, harmless for fast pairs because the spectrum fingerprints each gap; unfamiliar rotations beyond the trained range (30$^\circ$ giving $+0.866$ becomes 120$^\circ$ giving $-0.5$); and softmax dilution $e^g/(e^g+N)$, which falls from 80.2% to 28.2% at $g=2.5$ when the competitors grow from 3 to 31 ([[#6. Limitations of RoPE|§6]]).
9. A context-extension method must therefore fix all three, through position interpolation, frequency-dependent scaling and YaRN, which the [[Lecture_04_Long_Context_Extension#1. The Problem and the Setup|next lecture]] develops ([[#6.4 What a context-extension method must fix|§6.4]]).

---

## 1. How Sinusoidal Encoding Enters the Model

**Two separate properties of sin/cos.** Both need sine and cosine, but for different reasons:
- ==**Dot product property:** the dot product of two encodings is $\cos(\theta(m-n))$, which depends only on relative position. This matters inside attention, where $q \cdot k$ is computed.==
- ==**Linear shift property:** a fixed $M_k$ maps the positional encoding (PE) $PE_{pos}$ to $PE_{pos+k}$== ([[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix|Lecture 2 §8.2]]). ==This matters for linear layers like $W_q, W_k$.==

The sin/cos pair was designed in [[Lecture_02_Sinusoidal_Positional_Encoding#8. Why Both Sine and Cosine?|Lecture 2 §8]] for the linear shift property. The dot product property falls out of the same geometry, since both encodings are points on the same circle.

**Deriving the dot product property.** ==With positions $m, n$, a frequency $\theta$ and unit vectors $\vec p_m = (\sin m\theta, \cos m\theta) \in \mathbb{R}^2$ and $\vec p_n = (\sin n\theta, \cos n\theta) \in \mathbb{R}^2$, applying $\cos(A-B) = \cos A\cos B + \sin A\sin B$:==

$$\vec p_m^\top\vec p_n = \sin m\theta\sin n\theta + \cos m\theta\cos n\theta = \boxed{\cos(\theta(m-n))}$$

==Since both have norm 1, this is also their cosine similarity. For the full encoding, $PE_m^\top PE_n = \sum_i\cos(\theta_i(m-n))$. The absolute positions vanish.==

==**Position is added to the embedding:**==

$$\text{input}_m = \text{embed}_m + PE_m$$
$$Q_m = W_q\,\text{embed}_m + W_q\,PE_m,\qquad K_n = W_k\,\text{embed}_n + W_k\,PE_n$$

==Each query and key now has a **semantic part** plus a **positional part**, and attention works on the sums.==

---

## 2. The Entanglement Problem

==**Four terms.** Multiplying the two sums:==

$$
\begin{aligned}
Q_m\cdot K_n &= (W_q\,\text{embed}_m)\cdot(W_k\,\text{embed}_n) &&\text{Term 1: semantic × semantic}\\
&+ (W_q\,\text{embed}_m)\cdot(W_k\,PE_n) &&\text{Term 2: meaning of } m \text{ vs position of } n\\
&+ (W_q\,PE_m)\cdot(W_k\,\text{embed}_n) &&\text{Term 3: position of } m \text{ vs meaning of } n\\
&+ (W_q\,PE_m)\cdot(W_k\,PE_n) &&\text{Term 4: position × position}
\end{aligned}
$$

==The clean $\cos(\theta(m-n))$ lives **only in Term 4**. Even that is not guaranteed after arbitrary $W_q, W_k$ projections, because the identity holds only for the unprojected dot product.==

**Cross terms are a burden.** The model only sees the sum. ==Terms 2 and 3 are noise that mixes content with position, and nothing isolates Term 4, so the model must learn to use it on its own. $W_q, W_k$ end up doing two jobs: projecting meaning usefully and preserving positional structure.==

**Absolute vs relative.** ==$PE_5$ always means "position 5".== The model wants "these two are 9 apart", but ==relative position is never stored. It only appears as a byproduct in Term 4, after the dot product, so the model must learn it with no guarantee.==

**Position is fused with meaning.** ==Once added, $\text{embed}_m + PE_m$ can't be separated: **addition removes the boundary**.== Later layers that need only meaning or only position are stuck with the mixture.

| Weakness | What goes wrong |
|---|---|
| ==**Unstructured interaction**== | ==Cross terms between content and absolute position== |
| ==**No guaranteed relative-only score**== | ==Relative relationships are expressible, but learned Q/K projections need not preserve them== |
| ==**Additive fusion**== | ==Content and position enter as a sum with no explicit separation== |

==**One root cause: position is added to the embedding.**== What if we instead applied position as an ==**operation on Q and K**, just before attention==?

---

## 3. Rotary Position Embeddings (RoPE)

RoPE (Su et al., 2021) is used in almost every modern LLM (LLaMA (Meta's family of open large language models), Mistral (Mistral AI's open-weight LLM family), Gemma (Google's open-weight LLM family), Phi (Microsoft's family of small open-weight LLMs)).

### 3.1 The design goal

$$Q_m\cdot K_n = f(\text{semantics},\ m-n)$$

==The score should depend on meaning and relative distance, and nothing else: no cross terms, no entanglement.==

### 3.2 The key insight: reorder the operations

==Sinusoidal: add position **first**, then multiply by $W_q, W_k$, which produces the cross terms. RoPE leaves the embedding alone: $W_q, W_k$ project first, then position is applied to the resulting Q and K. **Apply position after the projection, not before.**== Now $W_q, W_k$ only handle meaning and the positional operation only handles position. ==The operation is **rotation**.==

### 3.3 The rotation operation in two dimensions

==For $Q = (q_0, q_1)$ at position $m$ with frequency $\theta$, rotate by $m\theta$:==

$$\begin{bmatrix}q_0^{new}\\ q_1^{new}\end{bmatrix} = \begin{bmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{bmatrix}\begin{bmatrix}q_0\\ q_1\end{bmatrix}$$

$$q_0^{new} = q_0\cos m\theta - q_1\sin m\theta,\qquad q_1^{new} = q_0\sin m\theta + q_1\cos m\theta$$

These are the same sin/cos values as before, but used to **rotate**, not add. Position 1 rotates by $\theta$, position 100 by $100\theta$. ==Length is unchanged; only direction encodes position. The key at position $n$ is rotated by $n\theta$ the same way.==

### 3.4 Why rotation gives pure relative position

==Let the query point at angle $\alpha$ and the key at angle $\beta$ (the semantic content produced by $W_q$, $W_k$). For unit vectors, $Q\cdot K = \cos(\alpha - \beta)$.==

![[L03_rope_semantic_angle.png|500]]

*The dot product depends only on the angle between Q and K, $(\alpha - \beta)$: the "semantic angle".*

==Rotation adds to the angles: $Q_m$ points at $\alpha + m\theta$ and $K_n$ at $\beta + n\theta$. So==

$$Q_m\cdot K_n = \cos((\alpha + m\theta) - (\beta + n\theta)) = \boxed{\cos\big((\alpha-\beta) + (m-n)\theta\big)}$$

==$(\alpha - \beta)$ is the untouched **semantic** relationship; $(m-n)\theta$ is a **purely relative** positional piece.== This is exactly the goal in [[#3.1 The design goal|§3.1]].

> [!note] Animations
> Deck slides 95 and 107 are embedded animations (black in the PDF) showing two vectors rotated by their positions with the angle between them fixed under a common shift.

### 3.5 The same result through matrix algebra

Write $R_m \in \mathbb{R}^{2\times2}$ for the rotation matrix of [[#3.3 The rotation operation in two dimensions|§3.3]] with angle $m\theta$. Then

$$Q_m\cdot K_n = (R_mQ)^\top(R_nK) = Q^\top R_m^\top R_nK$$

==Rotations are **orthogonal**, so $R_m^\top = R_m^{-1} = R_{-m}$, and angles add, so $R_{-m}R_n = R_{n-m}$:==

$$\boxed{Q_m\cdot K_n = Q^\top R_{n-m}K}$$

Only $n - m$ survives.

### 3.6 How exactly is this better than sinusoidal?

The obvious answer is slightly wrong. ==**Mixing content and position is not the problem: attention needs both.** RoPE's improvement is that the positional dependence is **explicitly relative**:==

$$\text{score} = \|q\|\|k\|\cos\big(\underbrace{(\alpha-\beta)}_{\text{content angle}} + \underbrace{(m-n)\theta}_{\text{relative positional angle}}\big)$$

==Moving the same content from positions (5, 8) to (105, 108): under sinusoidal, the cross terms compare content against **absolute** position, so the score can change. Under RoPE, $(5-8)\theta = (105-108)\theta = -3\theta$, so the score is identical for fixed Q/K.== This holds for every pair, and so for their sum.

| Additive sinusoidal | RoPE |
|---|---|
| ==Content interacts with absolute position encodings== | ==Content interacts with relative rotations== |
| ==A common shift can change the score== | ==A common shift leaves the score unchanged (fixed content)== |

==RoPE is **explicitly relative**, gives **same content + same separation → same score**, and **preserves vector lengths** (position affects only alignment). It doesn't eliminate content-position interaction; it gives that interaction a **guaranteed relative structure**.==

---

## 4. Scaling RoPE to Full Dimensions

Real heads have $d$ = 64 or 128. ==**Split into $d/2$ pairs** $(q_0,q_1),\dots,(q_{d-2},q_{d-1})$ and rotate each at its own frequency:==

$$\theta_i = \frac{1}{10000^{2i/d}}$$

This is the same spectrum as sinusoidal PE (positional encoding, [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies|Lecture 2 §4]]): ==early pairs rotate fast, late pairs slowly. There is no mixing across pairs. The full rotation is **block diagonal**:==

$$R_m = \text{diag}\big(R(m\theta_0), R(m\theta_1), \dots, R(m\theta_{d/2-1})\big)$$

For $d = 6$, with $c_i = \cos m\theta_i$ and $s_i = \sin m\theta_i$:

$$R_m = \begin{bmatrix}c_0&-s_0&0&0&0&0\\ s_0&c_0&0&0&0&0\\ 0&0&c_1&-s_1&0&0\\ 0&0&s_1&c_1&0&0\\ 0&0&0&0&c_2&-s_2\\ 0&0&0&0&s_2&c_2\end{bmatrix},\qquad R_mq = \begin{bmatrix}c_0q_0 - s_0q_1\\ s_0q_0 + c_0q_1\\ c_1q_2 - s_1q_3\\ s_1q_2 + c_1q_3\\ c_2q_4 - s_2q_5\\ s_2q_4 + c_2q_5\end{bmatrix}$$

==$(q_0,q_1)$ rotates by $m\theta_0$, $(q_2,q_3)$ by $m\theta_1$, $(q_4,q_5)$ by $m\theta_2$. The pairs stay in their slots and are never summed.==

---

## 5. Does Rotation Corrupt Semantic Meaning?

**Objection:** Q's direction $\alpha$ is meaning, and rotation changes direction, so rotation corrupts meaning.

==**Flaw:** meaning in attention is **not the direction of one vector**. It is the angle **between** Q and K, $\alpha - \beta$, which still sits intact inside $\cos((\alpha-\beta) + (m-n)\theta)$. Position is combined with meaning, not substituted for it.==

**Sanity checks.**
- ==**Same position** ($m = n$): the score is $\cos(\alpha - \beta)$, exactly the un-rotated value.==
- ==**Length preserved:** $\|Rv\|^2 = v^\top R^\top Rv = v^\top v$, since $R^\top R = I$. Magnitude (which can carry learned information) is untouched.==

==**What $\alpha$, $\beta$ really are.** They are **not** embedding angles. They are the directions of $Q = W_q\,\text{embed}$ and $K = W_k\,\text{embed}$, **after** projection, in Q/K space.== Why would $(\alpha - \beta)$ mean anything? **Training.** ==Gradient descent shapes $W_q, W_k$ so that tokens that should attend get a small angle (high cosine, high score) and tokens that shouldn't get a large one.== The meaning is **learned**, and RoPE rotates within that learned space.

---

## 6. Limitations of RoPE

### 6.1 Aliasing

==Cosine repeats every $2\pi$, so two gaps look identical in pair $i$ when==

$$(g_1 - g_2)\,\theta_i = 2\pi k$$

This is ==**aliasing**==.
- ==**Fast pairs** ($\theta \approx 1$) alias every ≈ 6 tokens (gap 1 ≈ gap 7). That's fine: they only serve short-range precision.==
- ==**Slow pairs** ($\theta \approx 0.0001$) don't repeat until $2\pi\cdot10{,}000 \approx 62{,}832$ tokens, so they never alias in normal contexts.==

==**The spectrum saves us:** for two gaps to be truly indistinguishable, they'd have to alias in **every** pair at once (fast, medium, and slow periods together).== The combination gives each gap a unique fingerprint, the same argument as unique positions in [[Lecture_02_Sinusoidal_Positional_Encoding#3.2 What the denominator does|Lecture 2 §3.2]].

### 6.2 Encoding a position is not the same as using it

==RoPE's angle is $m\omega_i$, and attention sees $\Delta\theta_i = (m-n)\omega_i$. A model trained on 4k tokens has only learned how the rotations behave over that range. Beyond it the formula still works, but the **learned patterns may fail**.==

Example: one slow pair with matching content contributes $\cos\Delta\theta$ and only saw 0°-30° during training.

| Distance | Relative angle | Contribution |
|---|---|---|
| Max training distance | ==30°== | ==+0.866== |
| 4× that | ==120°== | ==−0.5== |

==Content that always **supported** a match now **counts against** it (cosine is negative between 90° and 270°).==

==**Don't fast pairs change sign too?** Yes, but they completed many rotations during training, so those sign changes are familiar. Slow pairs only explored a small arc.== Long distances also produce unfamiliar **combinations** across pairs. ==The real problem is **extrapolating learned behaviour past the distances it was learned on**. There is no universal "breaking angle", and one pair wrapping doesn't make the encoding repeat.==

### 6.3 Attention dilution in long contexts

==Even with perfect positions, softmax $P(j) = e^{z_j}/\sum_k e^{z_k}$ spreads mass over more tokens. With one relevant token at score $g$ and $N$ others at 0:==

$$P(\text{relevant}) = \frac{e^g}{e^g + N}$$

==$g = 2.5$ ($e^{2.5} = 12.18$): **80.2%** with 3 competitors, **28.2%** with 31.==

| $N$ | Total tokens | Weight at $g = 2$ ($e^2 = 7.39$) |
|---|---|---|
| 3 | 4 | 71.1% |
| 9 | 10 | 45.1% |
| 99 | 100 | 6.9% |

The relevant token still beats each competitor, but together they take more of the mass. ==$P$ is the attention **weight**, not the probability of relevance. **RoPE alone doesn't solve this.**==

### 6.4 What a context-extension method must fix

The goal: **extend positional range while preserving useful distinctions and effective attention.**

| Problem | Direction |
|---|---|
| ==Longer distances give unfamiliar rotations== | ==**Position interpolation**: compress positions into the familiar range== |
| ==Uniform compression also shrinks nearby distinctions== | ==**Frequency-dependent scaling**: keep fast-frequency detail, slow other pairs== |
| ==Attention concentration changes with length== | ==**YaRN** (Yet another RoPE extensioN): selective frequency scaling + attention-score scaling== |

These help, but reliable extension may still need extra training.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Pair dot product | ==$\vec p_m^\top\vec p_n = \cos(\theta(m-n))$; full: $\sum_i\cos(\theta_i(m-n))$== | [[#1. How Sinusoidal Encoding Enters the Model\|§1]] |
| Additive input | ==$\text{input}_m = \text{embed}_m + PE_m$== | [[#1. How Sinusoidal Encoding Enters the Model\|§1]], [[#2. The Entanglement Problem\|§2]] |
| Four-term expansion | ==$(W_qe_m)(W_ke_n) + (W_qe_m)(W_kPE_n) + (W_qPE_m)(W_ke_n) + (W_qPE_m)(W_kPE_n)$== | [[#2. The Entanglement Problem\|§2]] |
| RoPE goal | ==$Q_m\cdot K_n = f(\text{semantics}, m-n)$== | [[#3.1 The design goal\|§3.1]] |
| 2D rotation | ==$q_0' = q_0\cos m\theta - q_1\sin m\theta$; $q_1' = q_0\sin m\theta + q_1\cos m\theta$== | [[#3.3 The rotation operation in two dimensions\|§3.3]], [[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix\|L2 §8.2]] |
| RoPE score | ==$\lVert Q\rVert\lVert K\rVert\cos((\alpha-\beta) + (m-n)\theta)$== | [[#3.4 Why rotation gives pure relative position\|§3.4]], [[#3.6 How exactly is this better than sinusoidal?\|§3.6]] |
| Matrix form | ==$Q_m\cdot K_n = Q^\top R_{n-m}K$, $R_m^\top = R_{-m}$== | [[#3.5 The same result through matrix algebra\|§3.5]] |
| Length preservation | ==$\lVert Rv\rVert^2 = v^\top R^\top Rv = \lVert v\rVert^2$== | [[#5. Does Rotation Corrupt Semantic Meaning?\|§5]] |
| Pair frequency | ==$\theta_i = 1/10000^{2i/d}$== | [[#4. Scaling RoPE to Full Dimensions\|§4]], [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies\|L2 §4]] |
| Block-diagonal $R_m$ | ==$\operatorname{diag}(R(m\theta_0),\dots,R(m\theta_{d/2-1}))$== | [[#4. Scaling RoPE to Full Dimensions\|§4]] |
| Aliasing | ==$(g_1-g_2)\theta_i = 2\pi k$== | [[#6.1 Aliasing\|§6.1]] |
| Dilution | ==$P(\text{relevant}) = e^g/(e^g + N)$== | [[#6.3 Attention dilution in long contexts\|§6.3]] |

---

## Summary

- **Sinusoidal encoding inside the model ([[#1. How Sinusoidal Encoding Enters the Model|§1]], [[#2. The Entanglement Problem|§2]])**
  - The dot product of two encodings is $\cos(\theta(m-n))$, which depends only on relative position, and a fixed $M_k$ shifts $PE_{pos}$ to $PE_{pos+k}$ ([[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix|Lecture 2 §8.2]]).
  - Position is added to the embedding, so $Q_m$ and $K_n$ each hold a content part and a position part ([[#1. How Sinusoidal Encoding Enters the Model|§1]]).
  - Their product has four terms; the clean $\cos(\theta(m-n))$ lives only in position times position, and does not survive arbitrary $W_q,W_k$ ([[#2. The Entanglement Problem|§2]]).
  - The cross terms are noise, relative position is never stored, and addition fuses content and position; all three come from position being added ([[#2. The Entanglement Problem|§2]]).
- **RoPE ([[#3. Rotary Position Embeddings (RoPE)|§3]])**
  - The goal is $Q_m\cdot K_n=f(\text{semantics},m-n)$ ([[#3.1 The design goal|§3.1]]).
  - The method is to project with $W_q,W_k$ first and then rotate $Q$ and $K$ by their positions ([[#3.2 The key insight reorder the operations|§3.2]]).
  - A 2D rotation by $m\theta$ keeps the length and changes only the direction ([[#3.3 The rotation operation in two dimensions|§3.3]]).
  - The score becomes $\cos((\alpha-\beta)+(m-n)\theta)$, a content angle plus a purely relative angle ([[#3.4 Why rotation gives pure relative position|§3.4]]); in matrix form $Q^\top R_{n-m}K$ ([[#3.5 The same result through matrix algebra|§3.5]]).
  - Mixing content and position is not the flaw of sinusoidal encoding; RoPE gives the interaction a guaranteed relative structure, so shifting both tokens leaves the score unchanged ([[#3.6 How exactly is this better than sinusoidal?|§3.6]]).
- **Full dimensions ([[#4. Scaling RoPE to Full Dimensions|§4]])**
  - Split $d$ into $d/2$ pairs rotated at $\theta_i=1/10000^{2i/d}$, the same spectrum as sinusoidal encoding; the rotation is block diagonal and pairs are never mixed.
- **Rotation and meaning ([[#5. Does Rotation Corrupt Semantic Meaning?|§5]])**
  - Meaning is the angle $\alpha-\beta$ between $Q$ and $K$, which stays inside the cosine; at $m=n$ the score is the unrotated $\cos(\alpha-\beta)$, and lengths are preserved.
  - $\alpha,\beta$ are directions after projection, and their meaning is learned by training.
- **Limitations of RoPE ([[#6. Limitations of RoPE|§6]])**
  - Aliasing when $(g_1-g_2)\theta_i=2\pi k$: fast pairs repeat every about 6 tokens, slow ones only after about 62,832, and all pairs together fingerprint each gap ([[#6.1 Aliasing|§6.1]]).
  - Beyond the trained distance the learned behaviour fails: a slow pair trained up to $30^\circ$ ($+0.866$) meets $120^\circ$ ($-0.5$) ([[#6.2 Encoding a position is not the same as using it|§6.2]]).
  - Softmax dilution $e^g/(e^g+N)$ shrinks the weight of a relevant token as the context grows, at any positional encoding ([[#6.3 Attention dilution in long contexts|§6.3]]).
  - A context-extension method must fix these: position interpolation, frequency-dependent scaling, and YaRN (selective frequency scaling plus attention-score scaling) ([[#6.4 What a context-extension method must fix|§6.4]]).
