---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-1.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_01_Position_and_Ordering]] · → [[Lecture_02_Sinusoidal_Positional_Encoding_Cheatsheet]]
%% nav:end %%

# Lecture 1 — Position and Ordering (Cheatsheet)

*Final-exam review sheet for [[Lecture_01_Position_and_Ordering|Lecture 1]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- [[#1. Why Sequence Position Matters|1. Why Sequence Position Matters]]
- [[#2. Positional Information in Recurrent Architectures|2. Positional Information in Recurrent Architectures]]
- [[#3. The Transformer's Positional Blind Spot|3. The Transformer's Positional Blind Spot]]
- [[#4. Designing a Positional Encoding|4. Designing a Positional Encoding]]

## Concept Map

![[CS5326_L01_concept_map.svg|850]]

*Contrasts implicit ordering in recurrence with the Transformer's positional blind spot, then traces raw integers, normalized positions, and binary vectors to smooth waves.*

---

## 1. Why Sequence Position Matters
*Full notes: [[Lecture_01_Position_and_Ordering#1. Why Sequence Position Matters|§1]]*

- A bag of words records which words occur, not where; indexing makes order explicit ($\text{The}_1\ \text{dog}_2\ \text{hit}_3 \dots \text{rat}_{12}$).
- Recurrent Neural Networks (RNNs) and Long Short-Term Memory networks (LSTMs) never needed explicit positional encodings because they encode position implicitly through recurrence.

---

## 2. Positional Information in Recurrent Architectures
*Full notes: [[Lecture_01_Position_and_Ordering#2. Positional Information in Recurrent Architectures|§2]]*

### 2.1 Order as an implicit property of recurrence

$$\vec h_t = f(\vec x_t, \vec h_{t-1}) = f\big(\vec x_t,\ f(\vec x_{t-1},\ f(\vec x_{t-2}, \ldots f(\vec x_1, \vec h_0)\ldots))\big)$$

$\vec x_t \in \mathbb{R}^{d_x}$ input, $\vec h_t \in \mathbb{R}^{d_h}$ hidden state, $\vec h_0 \in \mathbb{R}^{d_h}$ fixed initial state (usually $\vec 0$), $f : \mathbb{R}^{d_x} \times \mathbb{R}^{d_h} \to \mathbb{R}^{d_h}$; shared weights $W_{xh}, W_{hh}, W_{hy}$ are reused at every step.

- $\vec x_t$ cannot be processed until $\vec x_1, \dots, \vec x_{t-1}$ have been, so $\vec h_t$ summarizes the prefix in exact order; vanilla RNNs forget distant context.
- Reordering changes the nested computation: "dog, bites, man" vs "man, bites, dog" yield $\vec h_3 \ne \vec h_3'$ in general.
- Identical tokens at different slots get different states: "cat" at position 1 gives $\vec h_1 = f(\vec x_{\text{cat}}, \vec h_0)$, while at position 20 it gives $\vec h_{20} = f(\vec x_{\text{cat}}, \vec h_{19})$ with 19 steps of history.

### 2.2 The LSTM's memory mechanism

$$
\begin{aligned}
\vec f_t &= \sigma(U_f \vec h_{t-1} + W_f \vec x_t + \vec b_f), & \vec i_t &= \sigma(U_i \vec h_{t-1} + W_i \vec x_t + \vec b_i), & \vec o_t &= \sigma(U_o \vec h_{t-1} + W_o \vec x_t + \vec b_o)\\
\tilde{\vec c}_t &= \tanh(U_g \vec h_{t-1} + W_g \vec x_t + \vec b_g), & \vec c_t &= \vec f_t \odot \vec c_{t-1} + \vec i_t \odot \tilde{\vec c}_t, & \vec h_t &= \vec o_t \odot \tanh(\vec c_t),\quad \hat{\vec y}_t = \phi_o(W_{hy}\vec h_t + \vec b_y)
\end{aligned}
$$

$\vec x_t \in \mathbb{R}^{d_x}$, $\vec h_{t-1}, \vec c_{t-1} \in \mathbb{R}^{d_h}$, $U_\ast \in \mathbb{R}^{d_h \times d_h}$, $W_\ast \in \mathbb{R}^{d_h \times d_x}$, $\vec b_\ast \in \mathbb{R}^{d_h}$ ($\ast \in \{f, i, o, g\}$: forget, input, output, candidate), $\hat{\vec y}_t \in \mathbb{R}^{d_y}$, $W_{hy} \in \mathbb{R}^{d_y \times d_h}$, $\vec b_y \in \mathbb{R}^{d_y}$, elementwise $\sigma$ and $\tanh$, elementwise product $\odot$, output nonlinearity $\phi_o$.

- Cell state $\vec c_t$ is a gated highway that preserves long-range context better than a vanilla RNN, while ordering identically via $\vec c_{t-1}$ and $\vec h_{t-1}$.

### 2.3 Ordering vs. absolute position

- In RNNs and LSTMs, **order is intrinsic** ("arrived after these tokens"), whereas **absolute position is only implicit** ("token 37").
- A counter dimension $(\vec h_t)_j = (\vec h_{t-1})_j + 1$ ($0, 1, 2, \dots$) could be learned, but nothing requires it.

---

## 3. The Transformer's Positional Blind Spot
*Full notes: [[Lecture_01_Position_and_Ordering#3. The Transformer's Positional Blind Spot|§3]]*

### 3.1 Sequential computation vs. parallel computation — the RNN/Transformer trade-off

- RNNs compute $\vec h_1, \dots, \vec h_T$ sequentially ($\vec h_{100}$ needs $\vec h_1, \dots, \vec h_{99}$), blocking parallelism; Transformers process all $n$ tokens $\vec x_1, \dots, \vec x_n$ in parallel.

| Property | RNN | Transformer |
|---|---|---|
| Computation | Sequential | Parallel |
| Order | Comes for free | Disappears |
| Cost | Poor parallelism, weak long-range memory | Must explicitly add position |

### 3.2 Self-attention and permutation equivariance

$$X = \begin{bmatrix}\vec x_1^\top\\ \vdots\\ \vec x_n^\top\end{bmatrix} \in \mathbb{R}^{n \times d_{\text{model}}},\quad Q = XW_Q,\ K = XW_K,\ V = XW_V,\quad \operatorname{Attention}(X) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$\vec x_i = \vec e_{w_i} \in \mathbb{R}^{d_{\text{model}}}$, $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, $Q, K \in \mathbb{R}^{n \times d_k}$, $V \in \mathbb{R}^{n \times d_v}$, $QK^\top \in \mathbb{R}^{n \times n}$, $\operatorname{Attention}(X) \in \mathbb{R}^{n \times d_v}$; $\operatorname{softmax}$ is row-wise; $\vec q_i = W_Q^\top \vec x_i \in \mathbb{R}^{d_k}$; $Q, K$ share width $d_k$, while $d_v$ may differ.

### 3.3 Why order becomes invisible in raw self-attention

$$\operatorname{score}(\text{dog}, \text{bites}) = \vec q_{\text{dog}}^\top \vec k_{\text{bites}} = \vec e_{\text{dog}}^\top W_Q W_K^\top \vec e_{\text{bites}} \in \mathbb{R}$$

- Embeddings are looked up by **token identity, not position**, so "Dog bites man" and "Man bites dog" have identical attention matrices up to row/column relabelling; raw self-attention treats a sequence as a **set**.

### 3.4 Permutation invariance vs. permutation equivariance

$P \in \{0, 1\}^{n \times n}$ permutation matrix (one 1 per row and column, $P^\top P = I$); $f : \mathbb{R}^{n \times d_{\text{model}}} \to \mathbb{R}^{n \times d'}$.

| Property | Definition | Example |
|---|---|---|
| **Invariance** | $f(PX) = f(X)$: output unchanged | Sum: $\{2, 5, 7\}$ and $\{7, 2, 5\}$ both give $14$ |
| **Equivariance** | $f(PX) = Pf(X)$: output reordered identically | $ABC \mapsto abc$, so $CAB \mapsto cab$ |

- Proof that raw self-attention is **permutation-equivariant**:

$$
\begin{aligned}
X \mapsto PX &\implies Q \mapsto PQ,\ K \mapsto PK,\ V \mapsto PV &&\text{linear projections}\\
\operatorname{Attention}(PX) &= \operatorname{softmax}\!\left(\frac{PQK^\top P^\top}{\sqrt{d_k}}\right)PV = P\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)P^\top PV = P\operatorname{Attention}(X) &&\text{row softmax commutes, } P^\top P = I
\end{aligned}
$$

- Common error: raw self-attention is not permutation-invariant; it is permutation-equivariant, because reordering the rows of $X$ reorders the output rows identically: $\operatorname{Attention}(PX) = P\operatorname{Attention}(X)$.

### 3.5 Why equivariance without position still breaks language understanding

$$\vec x_i \mapsto \vec x_i + \vec p_i$$

$\vec p_i \in \mathbb{R}^{d_{\text{model}}}$ positional encoding (PE) vector added to $\vec x_i \in \mathbb{R}^{d_{\text{model}}}$.

- For $S_1$ ("dog bites man") and $S_2 = PS_1$ ("man bites dog"), equivariance gives the exact same $\vec h_{\text{dog}} \in \mathbb{R}^{d'}$ in both; permutation-invariant pooling $g : \mathbb{R}^{n \times d'} \to \mathbb{R}^{d'}$ (sum/mean) yields $g(f(S_1)) = g(f(S_2))$, making them indistinguishable.
- Common error: equivariance itself is not the flaw; the missing positional dependence is, because without $\vec p_i$ representations cannot depend on slot, and invariant pooling collapses reordered sentences.
- With $\vec p_1 \ne \vec p_3$, $\vec e_{\text{dog}} + \vec p_1 \ne \vec e_{\text{dog}} + \vec p_3$, letting attention distinguish token roles.
- Common error: a causal mask is not a positional encoding; it adds earlier/later asymmetry by restricting which tokens are seen, but never encodes where a token sits or distances.

---

## 4. Designing a Positional Encoding
*Full notes: [[Lecture_01_Position_and_Ordering#4. Designing a Positional Encoding|§4]]*

### 4.1 Attempt 1 — raw position integers

$$\vec x_{\text{pos}}' = \vec x_{\text{pos}} + \text{pos}\cdot\vec 1$$

$\vec x_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$, zero-based $\text{pos} \in \{0, 1, \dots\}$, all-ones vector $\vec 1 \in \mathbb{R}^{d_{\text{model}}}$.

- Example: $\vec x = (0.32, -0.71, 0.15, 0.58)^\top$ is unchanged at $\text{pos} = 0$ (adding $0\cdot\vec 1$ leaves the embedding intact), $(1.32, 0.29, 1.15, 1.58)^\top$ at $\text{pos} = 1$, $(100.32, 99.29, 100.15, 100.58)^\top$ at $\text{pos} = 100$, and $(500.32, 499.29, 500.15, 500.58)^\top$ at $\text{pos} = 500$.
- Fails on **scale** (adding 500 buries embeddings in $\approx [-1, 1]$), **no upper bound** (trained on length 512 seeing $0$–$511$, inference at 1024 meets out-of-distribution values up to $1023$), and **inconsistent distance** ($1 \to 2$ is $+100\%$ vs $500 \to 501$ is $+0.2\%$).

### 4.2 Attempt 2 — normalizing positions into the unit interval

$$p(\text{pos}) = \frac{\text{pos}}{L - 1}$$

$\text{pos} \in \{0, \dots, L - 1\}$, $L \ge 2$ sequence length, $p : \{0, \dots, L - 1\} \to [0, 1]$.

- Example ($L = 512$): $0 \mapsto 0.0$, $255 \mapsto 0.5$, $511 \mapsto 1.0$ (bounded, fixing scale).
- Fails on **spacing** ($L = 10$ gives gap $0.11$ vs $L = 1000$ gives $0.001$, a 100× shift) and **same position, different values** (position 5 is $5/9 \approx 0.556$ at $L = 10$ vs $5/999 \approx 0.005$ at $L = 1000$).
- Root cause: **relative to sequence length** ("how far through am I"), giving neither consistent identity nor spacing.
- With $L$ fixed, the denominator $L - 1$ is constant, so position values are stabilized; but padding wastes $O(L^2)$ compute and large $L$ shrinks the step $1/(L-1)$.

### 4.3 Attempt 3 — binary encoding vectors

$$\text{pos} = \sum_{j=0}^{m-1} b_j 2^j, \qquad m = \lceil\log_2 L\rceil, \qquad \vec b(\text{pos}) \in \{0, 1\}^m$$

$b_j \in \{0, 1\}$ bit $j$ (written MSB $b_{m-1}$ down to LSB $b_0$), $m$ bits for max length $L$.

- Example: $L = 512$ uses $9$ bits ($\text{pos} = 5 \mapsto [0,0,0,0,0,0,1,0,1]$, $255 \mapsto [0,1,1,1,1,1,1,1,1]$, $511 \mapsto [1,1,1,1,1,1,1,1,1]$); $10$ bits cover $1{,}024$ positions and $20$ bits cover $1{,}048{,}576$.
- **Bounded** ($0/1$), **unique**, **length-independent** (position 5 is identical for any $L$), and **slowly growing dimension**.

### 4.4 The frequency structure hidden inside binary encoding

$$\text{period of bit } j = 2^{\,j+1}, \qquad j \in \{0, \dots, m - 1\}$$

- Bit $j$ flips every $2^j$ positions; each bit halves the frequency of the previous bit.
- Bit 0 (least significant bit, LSB): flips every $1$, period $2$, finest grain ($256$ cycles per $512$). Bit 8 (most significant bit, MSB): flips every $256$, period $512$, coarsest grain ($1$ cycle per $512$).
- Binary is a **multi-frequency encoding** (low bits fine, high bits coarse).

### 4.5 The discontinuity problem and the bridge to smooth encodings

- Example (3 bits): adjacent $3 = [0,1,1]$ and $4 = [1,0,0]$ flip all 3 bits (Euclidean distance $\sqrt{3} \approx 1.73$), whereas $2 = [0,1,0]$ and $3 = [0,1,1]$ flip 1 bit (distance $1$).
- **Carries** (at $2^k - 1 \to 2^k$ all $k$ lower 1-bits reset to 0 and bit $k$ toggles, so $k + 1$ bits flip at once) cause wildly inconsistent adjacent distances; neural networks learn smooth functions best.
- **Fix:** keep the multi-frequency vector structure and periods, replacing discrete $0/1$ square-wave jumps with smooth **sine and cosine** waves.

---

## Asked Before

| Quiz, Q | What it asked | Answer | Where |
|---|---|---|---|
| Quiz 2, Q2 | Self-attention with uniform attention matrix ($\text{Output}_i = \frac{1}{n}\sum_{j=1}^n \vec v_j$): what symmetry? | Permutation invariant (every slot outputs the same unweighted mean) | [[#3.4 Permutation invariance vs. permutation equivariance\|§3.4]] |
| Quiz 2, Q7 | Normalized PE $\text{pos}/(L-1)$ with constant max $L$: what is fixed, why, and what limitation remains? | Fixes "same position, different value" via fixed $L-1$; remaining limit: $O(L^2)$ padding waste, tiny step $1/(L-1)$, or out-of-distribution $>1.0$/truncation | [[#4.2 Attempt 2 — normalizing positions into the unit interval\|§4.2]] |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| RNN recurrence | $\vec h_t = f(\vec x_t, \vec h_{t-1})$, $\vec x_t \in \mathbb{R}^{d_x}$, $\vec h_t \in \mathbb{R}^{d_h}$ | [[#2.1 Order as an implicit property of recurrence\|§2.1]], [[Lecture_01_Position_and_Ordering#2.1 Order as an implicit property of recurrence\|full §2.1]] |
| Nested RNN | $\vec h_t = f(\vec x_t, f(\vec x_{t-1}, \dots f(\vec x_1, \vec h_0)))$ | [[#2.1 Order as an implicit property of recurrence\|§2.1]], [[Lecture_01_Position_and_Ordering#2.1 Order as an implicit property of recurrence\|full §2.1]] |
| LSTM gates & candidate | $\vec f_t = \sigma(U_f\vec h_{t-1} + W_f\vec x_t + \vec b_f)$ (likewise $\vec i_t, \vec o_t$); $\tilde{\vec c}_t = \tanh(U_g\vec h_{t-1} + W_g\vec x_t + \vec b_g)$ | [[#2.2 The LSTM's memory mechanism\|§2.2]], [[Lecture_01_Position_and_Ordering#2.2 The LSTM's memory mechanism\|full §2.2]] |
| LSTM cell, hidden, output | $\vec c_t = \vec f_t \odot \vec c_{t-1} + \vec i_t \odot \tilde{\vec c}_t$; $\vec h_t = \vec o_t \odot \tanh(\vec c_t)$; $\hat{\vec y}_t = \phi_o(W_{hy}\vec h_t + \vec b_y)$ | [[#2.2 The LSTM's memory mechanism\|§2.2]], [[Lecture_01_Position_and_Ordering#2.2 The LSTM's memory mechanism\|full §2.2]] |
| Self-attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k})V$, $Q = XW_Q$, $K = XW_K$, $V = XW_V$ | [[#3.2 Self-attention and permutation equivariance\|§3.2]], [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance\|full §3.2]] |
| Unscaled score | $\operatorname{score}(u, v) = \vec q_u^\top \vec k_v = \vec e_u^\top W_Q W_K^\top \vec e_v \in \mathbb{R}$ | [[#3.3 Why order becomes invisible in raw self-attention\|§3.3]], [[Lecture_01_Position_and_Ordering#3.3 Why order becomes invisible in raw self-attention\|full §3.3]] |
| Equivariance / invariance | $f(PX) = Pf(X)$ / $f(PX) = f(X)$, $P \in \{0, 1\}^{n \times n}$ permutation matrix | [[#3.4 Permutation invariance vs. permutation equivariance\|§3.4]], [[Lecture_01_Position_and_Ordering#3.4 Permutation invariance vs. permutation equivariance\|full §3.4]] |
| Position injection | $\vec x_i \mapsto \vec x_i + \vec p_i$, $\vec p_i \in \mathbb{R}^{d_{\text{model}}}$ | [[#3.5 Why equivariance without position still breaks language understanding\|§3.5]], [[Lecture_01_Position_and_Ordering#3.5 Why equivariance without position still breaks language understanding\|full §3.5]] |
| Attempt 1 | $\vec x_{\text{pos}}' = \vec x_{\text{pos}} + \text{pos}\cdot\vec 1$ | [[#4.1 Attempt 1 — raw position integers\|§4.1]], [[Lecture_01_Position_and_Ordering#4.1 Attempt 1 — raw position integers\|full §4.1]] |
| Attempt 2 | $p(\text{pos}) = \text{pos}/(L - 1)$ | [[#4.2 Attempt 2 — normalizing positions into the unit interval\|§4.2]], [[Lecture_01_Position_and_Ordering#4.2 Attempt 2 — normalizing positions into the unit interval\|full §4.2]] |
| Attempt 3 | $m = \lceil\log_2 L\rceil$ bits; period of bit $j = 2^{j+1}$ | [[#4.3 Attempt 3 — binary encoding vectors\|§4.3]], [[Lecture_01_Position_and_Ordering#4.4 The frequency structure hidden inside binary encoding\|full §4.4]] |

---

## Summary

- **Why position matters ([[#1. Why Sequence Position Matters|§1]])**
  - Bags of words lose token order; RNNs and LSTMs needed no explicit positional encoding because recurrence encodes order implicitly.
- **Position in recurrent networks ([[#2. Positional Information in Recurrent Architectures|§2]])**
  - Recurrence $\vec h_t = f(\vec x_t, \vec h_{t-1})$ nests prior tokens in order, changing states on reordering or slot shifts; LSTMs add gated cell-state memory $\vec c_t$ with the same implicit ordering ([[#2.1 Order as an implicit property of recurrence|§2.1]], [[#2.2 The LSTM's memory mechanism|§2.2]]).
  - Order is intrinsic in RNNs/LSTMs, while absolute position is only implicit ([[#2.3 Ordering vs. absolute position|§2.3]]).
- **The Transformer's positional blind spot ([[#3. The Transformer's Positional Blind Spot|§3]])**
  - Transformers gain parallelism by dropping recurrence, making raw self-attention treat sequences as sets via token-identity lookup and permutation equivariance $f(PX) = Pf(X)$ ([[#3.1 Sequential computation vs. parallel computation — the RNN/Transformer trade-off|§3.1]], [[#3.2 Self-attention and permutation equivariance|§3.2]], [[#3.3 Why order becomes invisible in raw self-attention|§3.3]], [[#3.4 Permutation invariance vs. permutation equivariance|§3.4]]).
  - Equivariance leaves $\vec h_{\text{dog}}$ identical in swapped sentences and invariant pooling collapses them; adding $\vec p_i$ fixes this, whereas a causal mask only restricts visibility ([[#3.5 Why equivariance without position still breaks language understanding|§3.5]]).
- **Designing a positional encoding ([[#4. Designing a Positional Encoding|§4]])**
  - Raw integers fail on scale, unboundedness, and inconsistent jumps; $\text{pos}/(L-1)$ fixes scale but ties values and spacing to length $L$ ([[#4.1 Attempt 1 — raw position integers|§4.1]], [[#4.2 Attempt 2 — normalizing positions into the unit interval|§4.2]]).
  - Binary vectors ($\lceil\log_2 L\rceil$ bits, bit $j$ period $2^{j+1}$) are bounded, unique, length-independent, and multi-frequency, but carries create discontinuous jumps, motivating smooth sine and cosine waves ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]], [[#4.4 The frequency structure hidden inside binary encoding|§4.4]], [[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]).
