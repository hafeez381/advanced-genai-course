---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-3.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_02_Sinusoidal_Positional_Encoding]] · [[Lecture_04_Long_Context_Extension]] → · Cheatsheet: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE_Cheatsheet]]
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

![[02 - Attachments/CS5326_L03_concept_map.svg|850]]

*The map is a before-and-after contrast read as a snake. The top row shows how sinusoidal encoding enters the model ([[#1. How Sinusoidal Encoding Enters the Model|§1]]), the entanglement it causes ([[#2. The Entanglement Problem|§2]]), and RoPE's goal and trick ([[#3.1 The design goal|§3.1]], [[#3.2 The key insight: reorder the operations|§3.2]]). The middle row implements the trick as a rotation ([[#3.3 The rotation operation in two dimensions|§3.3]], [[#3.4 Why rotation gives pure relative position|§3.4]], [[#3.5 The same result through matrix algebra|§3.5]]), compares it with sinusoidal encoding ([[#3.6 How exactly is this better than sinusoidal?|§3.6]]) and defends it ([[#5. Does Rotation Corrupt Semantic Meaning?|§5]]). The bottom row scales it to full dimensions ([[#4. Scaling RoPE to Full Dimensions|§4]]) and ends with its limits ([[#6. Limitations of RoPE|§6]]), which call for context extension ([[#6.4 What a context-extension method must fix|§6.4]]).*

**The lecture in one walk-through.**

1. Sinusoidal encoding has a dot product property, $\vec p_m^\top\vec p_n=\cos(\omega(m-n))$, and a linear shift property, but in the model position is simply added: $\vec x_m=\vec e_m+\vec p_m$, so $\vec q_m=W_Q^\top\vec e_m+W_Q^\top\vec p_m$ ([[#1. How Sinusoidal Encoding Enters the Model|§1]]).
2. Multiplying query and key gives four terms (content with content, two content with position, position with position), and the clean $\cos(\omega(m-n))$ lives only in the last; relative position is never stored, and addition fuses content and position, all because position is added ([[#2. The Entanglement Problem|§2]]).
3. RoPE's goal is $\vec q_m^\top\vec k_n=f(\text{semantics},m-n)$, reached by applying position after the projection by $W_Q,W_K$, as a rotation ([[#3. Rotary Position Embeddings (RoPE)|§3]], [[#3.1 The design goal|§3.1]], [[#3.2 The key insight: reorder the operations|§3.2]]).
4. Rotating $(q_0,q_1)^\top$ by $m\omega$ and the key by $n\omega$ gives $\vec q_m^\top\vec k_n=\cos((\alpha-\beta)+(m-n)\omega)$ for unit vectors, and in matrix form $\vec q^\top R_{n-m}\vec k$ because rotations are orthogonal and angles add ([[#3.3 The rotation operation in two dimensions|§3.3]], [[#3.4 Why rotation gives pure relative position|§3.4]], [[#3.5 The same result through matrix algebra|§3.5]]).
5. This is better than sinusoidal encoding not because it avoids mixing content and position but because the dependence is explicitly relative: moving the same content from positions $(5,8)$ to $(105,108)$ leaves $(m-n)\omega=-3\omega$ and the score unchanged ([[#3.6 How exactly is this better than sinusoidal?|§3.6]]).
6. The objection that rotation corrupts meaning fails, since meaning is the angle $\alpha-\beta$ between $\vec q$ and $\vec k$, which stays inside the cosine, and rotation preserves length, $\lVert R\vec v\rVert_2=\lVert\vec v\rVert_2$ ([[#5. Does Rotation Corrupt Semantic Meaning?|§5]]).
7. For real heads the $d_k$ dimensions are split into $d_k/2$ pairs rotated at $\omega_i=1/10000^{2i/d_k}$, so $R_m\in\mathbb{R}^{d_k\times d_k}$ is block diagonal ([[#4. Scaling RoPE to Full Dimensions|§4]]).
8. RoPE still has limits: aliasing when $(g_1-g_2)\omega_i=2\pi k$ ($k\in\mathbb{Z}\setminus\{0\}$), harmless for fast pairs because the spectrum fingerprints each gap; unfamiliar rotations beyond the trained range ($30^\circ$ giving $\approx+0.866$ becomes $120^\circ$ giving $-0.5$); and softmax dilution $e^g/(e^g+N)$, which falls from $\approx 80.2\%$ to $\approx 28.2\%$ at $g=2.5$ when the competitors grow from 3 to 31 ([[#6. Limitations of RoPE|§6]]).
9. A context-extension method must therefore fix all three, through position interpolation, frequency-dependent scaling and YaRN, which the [[Lecture_04_Long_Context_Extension#1. The Problem and the Setup|next lecture]] develops ([[#6.4 What a context-extension method must fix|§6.4]]).

---

## 1. How Sinusoidal Encoding Enters the Model

**Notation used throughout this note.** Every vector is a column: at integer positions $m, n \in \{0, 1, 2, \dots\}$, $\vec e_m \in \mathbb{R}^{d_{\text{model}}}$ is the token embedding, $\vec p_m \in \mathbb{R}^{d_{\text{model}}}$ is the sinusoidal positional encoding of [[Lecture_02_Sinusoidal_Positional_Encoding#3.1 The formula and the sin/cos pair|Lecture 2 §3.1]], and $\vec x_m = \vec e_m + \vec p_m \in \mathbb{R}^{d_{\text{model}}}$ is the combined input. Matching [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]], the projection matrices have shape $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ (where $d_k$ is the even query/key head width), so row $m$ of $Q = XW_Q$ is $\vec q_m^\top = \vec x_m^\top W_Q$ and the corresponding column vectors are $\vec q_m = W_Q^\top \vec x_m \in \mathbb{R}^{d_k}$ and $\vec k_n = W_K^\top \vec x_n \in \mathbb{R}^{d_k}$. Angular frequencies are written $\omega$ or $\omega_i > 0$ (radians per token), matching [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies|Lecture 2]]. *Notation made precise:* the slides write capital $Q_m, K_n$ for single-token vectors, write $W_q\,\text{embed}_m$ without a transpose, write $d$ for head width, and alternate between $\theta_i$ and $\omega_i$ for angular frequency (using $\theta_i$ in the RoPE literature's style); here we use lowercase arrowed vectors, $W_Q^\top$ and $W_K^\top$, $d_k$ for head width, and $\omega_i$ for angular frequency throughout, reserving $\Delta\theta_i$ for relative angles in [[#6.2 Encoding a position is not the same as using it|§6.2]]. Also note that $m, n$ index two token positions here, whereas $n$ denotes sequence length in [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1]] and [[Lecture_05_Attention_and_Multi_Head_Attention#7.1 Notation|Lecture 5]].

**Two separate properties of sine and cosine.** Both need sine and cosine, but for different reasons:
- ==**Dot product property:** the dot product of two encodings is $\cos(\omega(m-n))$, which depends only on relative position. This matters inside attention, where $\vec q^\top \vec k$ is computed.==
- ==**Linear shift property:** a fixed $M_k$ maps the positional encoding (PE) $\vec p_{\text{pos}}$ to $\vec p_{\text{pos}+k}$== ([[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix|Lecture 2 §8.2]]). ==This matters for linear layers like $W_Q, W_K$.==

The sine/cosine pair was designed in [[Lecture_02_Sinusoidal_Positional_Encoding#8. Why Both Sine and Cosine?|Lecture 2 §8]] for the linear shift property. The dot product property falls out of the same geometry, since both encodings are points on the same circle.

**Deriving the dot product property.** ==With positions $m, n$, an angular frequency $\omega > 0$ and unit column vectors $\vec p_m = (\sin(m\omega),\, \cos(m\omega))^\top \in \mathbb{R}^2$ and $\vec p_n = (\sin(n\omega),\, \cos(n\omega))^\top \in \mathbb{R}^2$, applying $\cos(A-B) = \cos A\cos B + \sin A\sin B$:==

$$\vec p_m^\top\vec p_n = \sin(m\omega)\sin(n\omega) + \cos(m\omega)\cos(n\omega) = \boxed{\cos(\omega(m-n))}$$

==Since both have norm 1 ($\lVert\vec p_m\rVert_2 = \lVert\vec p_n\rVert_2 = 1$), this is also their cosine similarity. For the full encoding $\vec p_m, \vec p_n \in \mathbb{R}^{d_{\text{model}}}$, $\vec p_m^\top \vec p_n = \sum_{i=0}^{d_{\text{model}}/2-1}\cos(\omega_i(m-n))$. The absolute positions vanish.==

==**Position is added to the embedding:**==

$$\vec x_m = \vec e_m + \vec p_m \in \mathbb{R}^{d_{\text{model}}}$$
$$\vec q_m = W_Q^\top \vec x_m = W_Q^\top\vec e_m + W_Q^\top\vec p_m \in \mathbb{R}^{d_k},\qquad \vec k_n = W_K^\top \vec x_n = W_K^\top\vec e_n + W_K^\top\vec p_n \in \mathbb{R}^{d_k}$$

==Each query and key now has a **semantic part** plus a **positional part**, and attention works on the sums.==

---

## 2. The Entanglement Problem

==**Four terms.** Multiplying the two sums:==

$$
\begin{aligned}
\vec q_m^\top \vec k_n &= (W_Q^\top\vec e_m)^\top(W_K^\top\vec e_n) &&\text{Term 1: semantic } \times \text{ semantic}\\
&+ (W_Q^\top\vec e_m)^\top(W_K^\top\vec p_n) &&\text{Term 2: meaning of } m \text{ vs. position of } n\\
&+ (W_Q^\top\vec p_m)^\top(W_K^\top\vec e_n) &&\text{Term 3: position of } m \text{ vs. meaning of } n\\
&+ (W_Q^\top\vec p_m)^\top(W_K^\top\vec p_n) &&\text{Term 4: position } \times \text{ position}
\end{aligned}
$$

==The clean $\cos(\omega(m-n))$ lives **only in Term 4**. Even that is not guaranteed after arbitrary $W_Q, W_K$ projections, because Term 4 equals $\vec p_m^\top W_Q W_K^\top \vec p_n$, whereas the relative-distance identity holds only for the unprojected dot product $\vec p_m^\top \vec p_n$.==

**Cross terms are a burden.** The model only sees the sum. ==Terms 2 and 3 are noise that mixes content with position, and nothing isolates Term 4, so the model must learn to use it on its own. $W_Q, W_K$ end up doing two jobs: projecting meaning usefully and preserving positional structure.==

**Absolute vs. relative.** ==$\vec p_5$ always means "position 5".== The model wants "these two are 9 apart", but ==relative position is never stored. It only appears as a byproduct in Term 4, after the dot product, so the model must learn it with no guarantee.==

**Position is fused with meaning.** ==Once added, $\vec e_m + \vec p_m$ can't be separated: **addition removes the boundary**.== Later layers that need only meaning or only position are stuck with the mixture.

| Weakness | What goes wrong |
|---|---|
| ==**Unstructured interaction**== | ==Cross terms between content and absolute position== |
| ==**No guaranteed relative-only score**== | ==Relative relationships are expressible, but learned Q/K projections need not preserve them== |
| ==**Additive fusion**== | ==Content and position enter as a sum with no explicit separation== |

==**One root cause: position is added to the embedding.**== What if we instead applied position as an ==**operation on $\vec q$ and $\vec k$**, just before attention==?

---

## 3. Rotary Position Embeddings (RoPE)

RoPE (Su et al., 2021) is used in almost every modern LLM (LLaMA (Meta's family of open large language models), Mistral (Mistral AI's open-weight LLM family), Gemma (Google's open-weight LLM family), Phi (Microsoft's family of small open-weight LLMs)).

### 3.1 The design goal

Write $\vec q = W_Q^\top \vec e_m \in \mathbb{R}^{d_k}$ and $\vec k = W_K^\top \vec e_n \in \mathbb{R}^{d_k}$ for the unrotated projected query and key (dropping the token subscript to isolate position), and $\vec q_m, \vec k_n \in \mathbb{R}^{d_k}$ for their position-encoded versions at positions $m$ and $n$. We want a function $f : \mathbb{R}^{d_k} \times \mathbb{R}^{d_k} \times \mathbb{Z} \to \mathbb{R}$ such that

$$\vec q_m^\top \vec k_n = f(\vec q,\, \vec k,\, m - n)$$

==The score should depend on meaning (through $\vec q$ and $\vec k$) and relative distance $m - n$, and nothing else: no cross terms, no entanglement.==

### 3.2 The key insight: reorder the operations

==Sinusoidal: add position **first**, then multiply by $W_Q, W_K$, which produces the cross terms. RoPE leaves the embedding alone: $W_Q, W_K$ project first, then position is applied to the resulting $\vec q$ and $\vec k$. **Apply position after the projection, not before.**== Now $W_Q, W_K$ only handle meaning and the positional operation only handles position. ==The operation is **rotation**.==

### 3.3 The rotation operation in two dimensions

==For a 2D query column vector $\vec q = (q_0, q_1)^\top \in \mathbb{R}^2$ at position $m$ with angular frequency $\omega > 0$, rotate counterclockwise by $m\omega$ using the $2\times 2$ rotation matrix $R(m\omega) \in \mathbb{R}^{2\times 2}$:==

$$\vec q_m = \begin{bmatrix}q_0^{\text{new}}\\ q_1^{\text{new}}\end{bmatrix} = \begin{bmatrix}\cos(m\omega) & -\sin(m\omega)\\ \sin(m\omega) & \cos(m\omega)\end{bmatrix}\begin{bmatrix}q_0\\ q_1\end{bmatrix} = R(m\omega)\vec q$$

$$q_0^{\text{new}} = q_0\cos(m\omega) - q_1\sin(m\omega),\qquad q_1^{\text{new}} = q_0\sin(m\omega) + q_1\cos(m\omega)$$

These are the same sine and cosine values as before, but used to **rotate**, not add. Position 1 rotates by $\omega$, position 100 by $100\omega$. ==Length is unchanged; only direction encodes position. The key $\vec k = (k_0, k_1)^\top \in \mathbb{R}^2$ at position $n$ is rotated by $n\omega$ the same way: $\vec k_n = R(n\omega)\vec k$.==

### 3.4 Why rotation gives pure relative position

==Let the unrotated 2D query $\vec q$ point at polar angle $\alpha$ and the key $\vec k$ at polar angle $\beta$ (the semantic content produced by $W_Q$, $W_K$), so $\vec q = \lVert\vec q\rVert_2(\cos\alpha, \sin\alpha)^\top$ and $\vec k = \lVert\vec k\rVert_2(\cos\beta, \sin\beta)^\top$. For unit vectors ($\lVert\vec q\rVert_2 = \lVert\vec k\rVert_2 = 1$), $\vec q^\top \vec k = \cos(\alpha - \beta)$.==

![[02 - Attachments/L03_rope_semantic_angle.png|500]]

*The dot product depends only on the angle between $\vec q$ and $\vec k$, $(\alpha - \beta)$: the "semantic angle".*

==Counterclockwise rotation adds to the polar angles (by the angle-addition identities): $\vec q_m$ points at $\alpha + m\omega$ and $\vec k_n$ at $\beta + n\omega$. For unit vectors,==

$$\vec q_m^\top \vec k_n = \cos\big((\alpha + m\omega) - (\beta + n\omega)\big) = \boxed{\cos\big((\alpha-\beta) + (m-n)\omega\big)}$$

==$(\alpha - \beta)$ is the untouched **semantic** relationship; $(m-n)\omega$ is a **purely relative** positional piece.== This is exactly the goal in [[#3.1 The design goal|§3.1]].

> [!note] Animations
> Deck slides 95 and 107 are embedded animations (black in the PDF) showing two vectors rotated by their positions with the angle between them fixed under a common shift.

### 3.5 The same result through matrix algebra

Write $R_m = R(m\omega) \in \mathbb{R}^{2\times 2}$ for the 2D rotation matrix of [[#3.3 The rotation operation in two dimensions|§3.3]] with angle $m\omega$. Then

$$\vec q_m^\top \vec k_n = (R_m\vec q)^\top(R_n\vec k) = \vec q^\top R_m^\top R_n\vec k$$

==Rotations are **orthogonal**, so $R_m^\top = R_m^{-1} = R_{-m}$ (since $\cos(-m\omega)=\cos(m\omega)$ and $-\sin(-m\omega)=\sin(m\omega)$), and angles add by the angle-addition identities, so $R_{-m}R_n = R_{n-m}$:==

$$\boxed{\vec q_m^\top \vec k_n = \vec q^\top R_{n-m}\vec k}$$

Only $n - m$ survives (and $\vec q^\top R_{n-m}\vec k = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos(\alpha - (\beta + (n-m)\omega)) = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((\alpha-\beta) + (m-n)\omega)$, matching [[#3.4 Why rotation gives pure relative position|§3.4]]).

### 3.6 How exactly is this better than sinusoidal?

The obvious answer is slightly wrong. ==**Mixing content and position is not the problem: attention needs both.** RoPE's improvement is that the positional dependence is **explicitly relative** (for any general magnitudes $\lVert\vec q\rVert_2, \lVert\vec k\rVert_2 \ge 0$):==

$$\operatorname{score} = \lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos\big(\underbrace{(\alpha-\beta)}_{\text{content angle}} + \underbrace{(m-n)\omega}_{\text{relative positional angle}}\big)$$

==Moving the same content from positions (5, 8) to (105, 108): under sinusoidal, the cross terms compare content against **absolute** position, so the score can change. Under RoPE, $(5-8)\omega = (105-108)\omega = -3\omega$, so the score is identical for fixed $\vec q, \vec k$.== This holds for every pair, and so for their sum.

| Additive sinusoidal | RoPE |
|---|---|
| ==Content interacts with absolute position encodings== | ==Content interacts with relative rotations== |
| ==A common shift can change the score== | ==A common shift leaves the score unchanged (fixed content)== |

==RoPE is **explicitly relative**, gives **same content and same separation implies same score**, and **preserves vector lengths** (position affects only alignment). It doesn't eliminate content-position interaction; it gives that interaction a **guaranteed relative structure**.==

---

## 4. Scaling RoPE to Full Dimensions

Real attention heads have even head width $d_k = 64$ or $128$. ==**Split $\vec q \in \mathbb{R}^{d_k}$ into $d_k/2$ pairs** $\vec q^{(0)} = (q_0,q_1)^\top, \dots, \vec q^{(d_k/2-1)} = (q_{d_k-2},q_{d_k-1})^\top \in \mathbb{R}^2$ and rotate each at its own angular frequency:==

$$\omega_i = \frac{1}{10000^{2i/d_k}},\qquad i \in \{0, 1, \dots, d_k/2 - 1\}$$

This is the same spectrum as sinusoidal PE (positional encoding, [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies|Lecture 2 §4]], now with head width $d_k$ in place of $d_{\text{model}}$): ==early pairs rotate fast, late pairs slowly. There is no mixing across pairs. The full rotation matrix $R_m \in \mathbb{R}^{d_k \times d_k}$ is **block diagonal**:==

$$R_m = \operatorname{diag}\big(R(m\omega_0),\, R(m\omega_1),\, \dots,\, R(m\omega_{d_k/2-1})\big) \in \mathbb{R}^{d_k \times d_k}$$

where each diagonal block $R(m\omega_i) \in \mathbb{R}^{2\times 2}$ is the 2D rotation of [[#3.3 The rotation operation in two dimensions|§3.3]] and all off-diagonal $2\times 2$ blocks are zero. Because every block is orthogonal and obeys $R(m\omega_i)^\top R(n\omega_i) = R((n-m)\omega_i)$, the full matrix satisfies $R_m^\top R_n = R_{n-m}$ and the full-head score is $\vec q_m^\top \vec k_n = \vec q^\top R_{n-m}\vec k = \sum_{i=0}^{d_k/2-1} \lVert\vec q^{(i)}\rVert_2\lVert\vec k^{(i)}\rVert_2\cos\big((\alpha_i - \beta_i) + (m-n)\omega_i\big)$. In [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1]]'s row-stacked matrix $Q = XW_Q$, rotating column $\vec q$ to $R_m\vec q$ transforms row $m$ from $\vec q^\top$ to $(R_m\vec q)^\top = \vec q^\top R_m^\top$.

For $d_k = 6$, with $c_i = \cos(m\omega_i)$ and $s_i = \sin(m\omega_i)$:

$$R_m = \begin{bmatrix}c_0&-s_0&0&0&0&0\\ s_0&c_0&0&0&0&0\\ 0&0&c_1&-s_1&0&0\\ 0&0&s_1&c_1&0&0\\ 0&0&0&0&c_2&-s_2\\ 0&0&0&0&s_2&c_2\end{bmatrix} \in \mathbb{R}^{6\times 6},\qquad R_m\vec q = \begin{bmatrix}c_0q_0 - s_0q_1\\ s_0q_0 + c_0q_1\\ c_1q_2 - s_1q_3\\ s_1q_2 + c_1q_3\\ c_2q_4 - s_2q_5\\ s_2q_4 + c_2q_5\end{bmatrix} \in \mathbb{R}^6$$

==$(q_0,q_1)^\top$ rotates by $m\omega_0$, $(q_2,q_3)^\top$ by $m\omega_1$, $(q_4,q_5)^\top$ by $m\omega_2$. The pairs stay in their slots and are never summed during the rotation.==

---

## 5. Does Rotation Corrupt Semantic Meaning?

**Objection:** $\vec q$'s direction $\alpha$ is meaning, and rotation changes direction, so rotation corrupts meaning.

==**Flaw:** meaning in attention is **not the direction of one vector**. It is the angle **between** $\vec q$ and $\vec k$, $\alpha - \beta$, which still sits intact inside $\cos((\alpha-\beta) + (m-n)\omega)$. Position is combined with meaning, not substituted for it.==

**Sanity checks.**
- ==**Same position** ($m = n$): the score is $\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos(\alpha - \beta)$ (or $\cos(\alpha - \beta)$ for unit vectors), exactly the unrotated value.==
- ==**Length preserved:** for any orthogonal matrix $R \in \mathbb{R}^{d_k \times d_k}$ ($R^\top R = I_{d_k}$) and any $\vec v \in \mathbb{R}^{d_k}$, $\lVert R\vec v\rVert_2^2 = (R\vec v)^\top(R\vec v) = \vec v^\top R^\top R\vec v = \vec v^\top \vec v = \lVert\vec v\rVert_2^2$, hence $\lVert R\vec v\rVert_2 = \lVert\vec v\rVert_2$. Magnitude (which can carry learned information) is untouched.==

==**What $\alpha$, $\beta$ really are.** They are **not** embedding angles. They are the directions of the projected vectors $\vec q = W_Q^\top \vec e$ and $\vec k = W_K^\top \vec e$, **after** projection, in Q/K space.== Why would $(\alpha - \beta)$ mean anything? **Training.** ==Gradient descent shapes $W_Q, W_K$ so that tokens that should attend get a small angle (high cosine, high score) and tokens that shouldn't get a large one.== The meaning is **learned**, and RoPE rotates within that learned space.

---

## 6. Limitations of RoPE

### 6.1 Aliasing

==Cosine repeats every $2\pi$ radians, so two distinct integer gaps $g_1, g_2 \in \mathbb{Z}$ look identical in pair $i$ when==

$$(g_1 - g_2)\,\omega_i = 2\pi k,\qquad k \in \mathbb{Z}\setminus\{0\}$$

This is ==**aliasing**==.
- ==**Fast pairs** ($\omega_0 = 1\text{ rad/token}$) alias every $2\pi \approx 6.28$ tokens (so gap 1 and gap 7 differ by $6\text{ rad} \approx 2\pi - 0.28\text{ rad}$, nearly identical). That's fine: they only serve short-range precision.==
- ==**Slow pairs** ($\omega_i \approx 10^{-4}\text{ rad/token}$) don't repeat until $2\pi\cdot10{,}000 \approx 62{,}832$ tokens, so they never alias in normal contexts.==

==**The spectrum saves us:** for two gaps to be truly indistinguishable, they'd have to alias in **every** pair at once (fast, medium, and slow periods together).== The combination gives each gap a unique fingerprint, the same argument as unique positions in [[Lecture_02_Sinusoidal_Positional_Encoding#3.2 What the denominator does|Lecture 2 §3.2]].

### 6.2 Encoding a position is not the same as using it

==RoPE's angle is $m\omega_i$, and attention sees the relative rotation angle $\Delta\theta_i = (m-n)\omega_i$. A model trained on 4k tokens has only learned how the rotations behave over that range. Beyond it the formula still works, but the **learned patterns may fail**.==

Example: one slow unit-norm pair with matching content ($\alpha_i = \beta_i$) contributes $\cos(\Delta\theta_i)$ and only saw $0^\circ$ to $30^\circ$ during training.

| Distance | Relative angle | Contribution |
|---|---|---|
| Max training distance | ==$30^\circ$== | ==$\approx +0.866$ ($\sqrt{3}/2$)== |
| 4× that | ==$120^\circ$== | ==$-0.5$== |

==Content that always **supported** a match now **counts against** it (cosine is negative on $(90^\circ, 270^\circ)$).==

==**Don't fast pairs change sign too?** Yes, but they completed many rotations during training, so those sign changes are familiar. Slow pairs only explored a small arc.== Long distances also produce unfamiliar **combinations** across pairs. ==The real problem is **extrapolating learned behaviour past the distances it was learned on**. There is no universal "breaking angle", and one pair wrapping doesn't make the encoding repeat.==

### 6.3 Attention dilution in long contexts

==Even with perfect positions, the softmax attention weight $P(j) = e^{z_j}/\sum_{r=1}^{N+1} e^{z_r}$ (written $A_{ij}$ in [[Lecture_05_Attention_and_Multi_Head_Attention#7.4 The trouble with large scores|Lecture 5 §7.4]], for $N+1$ keys with logits $z_1, \dots, z_{N+1} \in \mathbb{R}$) spreads mass over more tokens. With one relevant token at score $g \in \mathbb{R}$ and $N \ge 0$ competitors at score 0:==

$$P(\text{relevant}) = \frac{e^g}{e^g + N}$$

==$g = 2.5$ ($e^{2.5} \approx 12.18$): **$\approx 80.2\%$** with $N = 3$ competitors, **$\approx 28.2\%$** with $N = 31$.==

| $N$ | Total tokens ($N+1$) | Weight at $g = 2$ ($e^2 \approx 7.39$) |
|---|---|---|
| 3 | 4 | $\approx 71.1\%$ |
| 9 | 10 | $\approx 45.1\%$ |
| 99 | 100 | $\approx 6.9\%$ |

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
| Pair dot product | ==$\vec p_m^\top\vec p_n = \cos(\omega(m-n))$; full: $\sum_{i=0}^{d_{\text{model}}/2-1}\cos(\omega_i(m-n))$== | [[#1. How Sinusoidal Encoding Enters the Model\|§1]] |
| Additive input | ==$\vec x_m = \vec e_m + \vec p_m \in \mathbb{R}^{d_{\text{model}}}$== | [[#1. How Sinusoidal Encoding Enters the Model\|§1]], [[#2. The Entanglement Problem\|§2]] |
| Four-term expansion | ==$(W_Q^\top\vec e_m)^\top(W_K^\top\vec e_n) + (W_Q^\top\vec e_m)^\top(W_K^\top\vec p_n) + (W_Q^\top\vec p_m)^\top(W_K^\top\vec e_n) + (W_Q^\top\vec p_m)^\top(W_K^\top\vec p_n)$== | [[#2. The Entanglement Problem\|§2]] |
| RoPE goal | ==$\vec q_m^\top \vec k_n = f(\vec q, \vec k, m-n)$== | [[#3.1 The design goal\|§3.1]] |
| 2D rotation | ==$q_0^{\text{new}} = q_0\cos(m\omega) - q_1\sin(m\omega)$; $q_1^{\text{new}} = q_0\sin(m\omega) + q_1\cos(m\omega)$== | [[#3.3 The rotation operation in two dimensions\|§3.3]], [[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix\|L2 §8.2]] |
| RoPE score (one pair) | ==$\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((\alpha-\beta) + (m-n)\omega)$== | [[#3.4 Why rotation gives pure relative position\|§3.4]], [[#3.6 How exactly is this better than sinusoidal?\|§3.6]] |
| Matrix form | ==$\vec q_m^\top \vec k_n = \vec q^\top R_{n-m}\vec k$, $R_m^\top = R_{-m}$== | [[#3.5 The same result through matrix algebra\|§3.5]] |
| Length preservation | ==$\lVert R\vec v\rVert_2^2 = \vec v^\top R^\top R\vec v = \lVert\vec v\rVert_2^2$== | [[#5. Does Rotation Corrupt Semantic Meaning?\|§5]] |
| Pair frequency | ==$\omega_i = 1/10000^{2i/d_k}$==, $i \in \{0,\dots,d_k/2-1\}$ | [[#4. Scaling RoPE to Full Dimensions\|§4]], [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies\|L2 §4]] |
| Block-diagonal $R_m$ | ==$\operatorname{diag}(R(m\omega_0),\dots,R(m\omega_{d_k/2-1})) \in \mathbb{R}^{d_k\times d_k}$== | [[#4. Scaling RoPE to Full Dimensions\|§4]] |
| Aliasing | ==$(g_1-g_2)\omega_i = 2\pi k$ ($k \in \mathbb{Z}\setminus\{0\}$)== | [[#6.1 Aliasing\|§6.1]] |
| Dilution | ==$P(\text{relevant}) = e^g/(e^g + N)$== | [[#6.3 Attention dilution in long contexts\|§6.3]] |

---

## Summary

- **Sinusoidal encoding inside the model ([[#1. How Sinusoidal Encoding Enters the Model|§1]], [[#2. The Entanglement Problem|§2]])**
  - The dot product of two encodings is $\cos(\omega(m-n))$, which depends only on relative position, and a fixed $M_k$ shifts $\vec p_{\text{pos}}$ to $\vec p_{\text{pos}+k}$ ([[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix|Lecture 2 §8.2]]).
  - Position is added to the embedding, so $\vec q_m$ and $\vec k_n$ each hold a content part and a position part ([[#1. How Sinusoidal Encoding Enters the Model|§1]]).
  - Their product has four terms; the clean $\cos(\omega(m-n))$ lives only in position times position, and does not survive arbitrary $W_Q,W_K$ ([[#2. The Entanglement Problem|§2]]).
  - The cross terms are noise, relative position is never stored, and addition fuses content and position; all three come from position being added ([[#2. The Entanglement Problem|§2]]).
- **RoPE ([[#3. Rotary Position Embeddings (RoPE)|§3]])**
  - The goal is $\vec q_m^\top\vec k_n=f(\vec q,\vec k,m-n)$ ([[#3.1 The design goal|§3.1]]).
  - The method is to project with $W_Q,W_K$ first and then rotate $\vec q$ and $\vec k$ by their positions ([[#3.2 The key insight reorder the operations|§3.2]]).
  - A 2D rotation by $m\omega$ keeps the length and changes only the direction ([[#3.3 The rotation operation in two dimensions|§3.3]]).
  - The score becomes $\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos((\alpha-\beta)+(m-n)\omega)$, a content angle plus a purely relative angle ([[#3.4 Why rotation gives pure relative position|§3.4]]); in matrix form $\vec q^\top R_{n-m}\vec k$ ([[#3.5 The same result through matrix algebra|§3.5]]).
  - Mixing content and position is not the flaw of sinusoidal encoding; RoPE gives the interaction a guaranteed relative structure, so shifting both tokens leaves the score unchanged ([[#3.6 How exactly is this better than sinusoidal?|§3.6]]).
- **Full dimensions ([[#4. Scaling RoPE to Full Dimensions|§4]])**
  - Split $d_k$ into $d_k/2$ pairs rotated at $\omega_i=1/10000^{2i/d_k}$, the same spectrum as sinusoidal encoding; $R_m\in\mathbb{R}^{d_k\times d_k}$ is block diagonal and pairs are never mixed.
- **Rotation and meaning ([[#5. Does Rotation Corrupt Semantic Meaning?|§5]])**
  - Meaning is the angle $\alpha-\beta$ between $\vec q$ and $\vec k$, which stays inside the cosine; at $m=n$ the score is the unrotated $\lVert\vec q\rVert_2\lVert\vec k\rVert_2\cos(\alpha-\beta)$, and lengths are preserved.
  - $\alpha,\beta$ are directions after projection, and their meaning is learned by training.
- **Limitations of RoPE ([[#6. Limitations of RoPE|§6]])**
  - Aliasing when $(g_1-g_2)\omega_i=2\pi k$ ($k\in\mathbb{Z}\setminus\{0\}$): fast pairs repeat every about 6.3 tokens, slow ones only after about 62,832, and all pairs together fingerprint each gap ([[#6.1 Aliasing|§6.1]]).
  - Beyond the trained distance the learned behaviour fails: a slow pair trained up to $30^\circ$ ($\approx+0.866$) meets $120^\circ$ ($-0.5$) ([[#6.2 Encoding a position is not the same as using it|§6.2]]).
  - Softmax dilution $e^g/(e^g+N)$ shrinks the weight of a relevant token as the context grows, at any positional encoding ([[#6.3 Attention dilution in long contexts|§6.3]]).
  - A context-extension method must fix these: position interpolation, frequency-dependent scaling, and YaRN (selective frequency scaling plus attention-score scaling) ([[#6.4 What a context-extension method must fix|§6.4]]).
