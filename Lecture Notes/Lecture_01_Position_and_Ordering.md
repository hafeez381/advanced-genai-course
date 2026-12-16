---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-1.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · [[Lecture_02_Sinusoidal_Positional_Encoding]] → · Cheatsheet: [[Lecture_01_Position_and_Ordering_Cheatsheet]]
Concepts: [[Positional Encoding]]
%% nav:end %%

> [!info] Study time: about 30 min
> Reading about 15 min and taking notes about 15 min. Estimated from the note's length (2,816 words) read at 130 words per minute (moderate maths: 37 formulas per 1,000 words), plus note-taking at 40% of the reading time. Blank-page recall and practice questions are extra.

# Position and Ordering (CS5326 — Advanced GenAI and Agents, Fall 2026, Agha Ali Raza)

## Topic Inventory

- [[#1. Why Sequence Position Matters|1. Why Sequence Position Matters]]
- [[#2. Positional Information in Recurrent Architectures|2. Positional Information in Recurrent Architectures]]
  - [[#2.1 Order as an implicit property of recurrence|2.1 Order as an implicit property of recurrence]]
  - [[#2.2 The LSTM's memory mechanism|2.2 The LSTM's memory mechanism]]
  - [[#2.3 Ordering vs. absolute position|2.3 Ordering vs. absolute position]]
- [[#3. The Transformer's Positional Blind Spot|3. The Transformer's Positional Blind Spot]]
  - [[#3.1 Sequential computation vs. parallel computation: the RNN/Transformer trade-off|3.1 Sequential computation vs. parallel computation: the RNN/Transformer trade-off]]
  - [[#3.2 Self-attention and permutation equivariance|3.2 Self-attention and permutation equivariance]]
  - [[#3.3 Why order becomes invisible in raw self-attention|3.3 Why order becomes invisible in raw self-attention]]
  - [[#3.4 Permutation invariance vs. permutation equivariance|3.4 Permutation invariance vs. permutation equivariance]]
  - [[#3.5 Why equivariance without position still breaks language understanding|3.5 Why equivariance without position still breaks language understanding]]
- [[#4. Designing a Positional Encoding|4. Designing a Positional Encoding]]
  - [[#4.1 Attempt 1 — raw position integers|4.1 Attempt 1 — raw position integers]]
  - [[#4.2 Attempt 2 — normalizing positions into the unit interval|4.2 Attempt 2 — normalizing positions into the unit interval]]
  - [[#4.3 Attempt 3 — binary encoding vectors|4.3 Attempt 3 — binary encoding vectors]]
  - [[#4.4 The frequency structure hidden inside binary encoding|4.4 The frequency structure hidden inside binary encoding]]
  - [[#4.5 The discontinuity problem and the bridge to smooth encodings|4.5 The discontinuity problem and the bridge to smooth encodings]]

---

## Concept Map

![[02 - Attachments/CS5326_L01_concept_map.svg|850]]

*The map reads in a snake. The top row asks why position needs handling ([[#1. Why Sequence Position Matters|§1]]), answers with recurrence, where order comes free ([[#2. Positional Information in Recurrent Architectures|§2]]), and contrasts it with the Transformer, where order disappears ([[#3. The Transformer's Positional Blind Spot|§3]]). The Transformer's problem is then stated precisely as equivariance, and the lower rows are a fix chain: raw integers ([[#4.1 Attempt 1 — raw position integers|§4.1]]), normalized positions ([[#4. Designing a Positional Encoding|§4]]), binary vectors ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]]), whose frequency structure and jumps ([[#4.4 The frequency structure hidden inside binary encoding|§4.4]], [[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]) lead to the sinusoidal encoding of the [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|next lecture]].*

**The lecture in one walk-through.**

1. The lecture asks why position needed explicit handling in Transformers when RNNs and LSTMs never needed it, and the in-class answer is that RNNs encode position implicitly through recurrence ([[#1. Why Sequence Position Matters|§1]]).
2. In a recurrent network $\vec h_t=f(\vec x_t,\vec h_{t-1})$, so the computation is nested in order: "dog bites man" and "man bites dog" give different $\vec h_3$, and the same token at positions 1 and 20 gets different states. An LSTM adds gates and a cell state $\vec c_t=\vec f_t\odot \vec c_{t-1}+\vec i_t\odot\tilde{\vec c}_t$ but behaves the same for position, so recurrence gives ordering but only an implicit absolute position ([[#2. Positional Information in Recurrent Architectures|§2]]).
3. The Transformer trades this away for parallelism: it processes all $n$ tokens $\vec x_1,\dots,\vec x_n$ at once, embeddings are looked up by token identity, and the scores of "Dog bites man" and "Man bites dog" are the same up to relabelling rows and columns, so self-attention sees a set ([[#3. The Transformer's Positional Blind Spot|§3]], [[#3.3 Why order becomes invisible in raw self-attention|§3.3]]).
4. Self-attention is permutation-equivariant, $f(PX)=Pf(X)$, not invariant, $f(PX)=f(X)$. Hence $\vec h_{\text{dog}}$ is the same vector in both sentences, and a pooling that is invariant makes the two sentences indistinguishable; the fix is to inject position with $\vec x_i\to \vec x_i+\vec p_i$, and a causal mask is not such an encoding ([[#3.4 Permutation invariance vs. permutation equivariance|§3.4]], [[#3.5 Why equivariance without position still breaks language understanding|§3.5]]).
5. The first design adds the raw position to every entry, $\vec x_{\text{pos}}'=\vec x_{\text{pos}}+\text{pos}\cdot\vec 1$. It fails on scale (position 500 buries embeddings that live in about $[-1,1]$), has no upper bound (a model trained on 512 positions meets 1023 at inference), and gives inconsistent distance ($1\to2$ is a 100% jump, $500\to501$ is 0.2%) ([[#4.1 Attempt 1 — raw position integers|§4.1]]).
6. Normalizing, $p(\text{pos})=\text{pos}/(L-1)$, bounds the values but makes them relative to the length: the gap between neighbours is 0.11 at $L=10$ and 0.001 at $L=1000$, and position 5 is 0.556 or 0.005 ([[#4.2 Attempt 2 — normalizing positions into the unit interval|§4.2]]).
7. Using a vector instead of one number, the binary representation with $\lceil\log_2 L\rceil$ bits (9 for $L=512$) is bounded, unique and independent of the length ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]]).
8. Reading the bit columns, bit $j$ has period $2^{j+1}$, so binary is a multi-frequency encoding with the lowest bit fine and the highest coarse; but carries make positions 3 and 4 differ in all three low bits while 2 and 3 differ in one, so the encoding is not smooth. The fix is to keep the periods and replace the square waves by sines and cosines, which is the [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|next lecture]] ([[#4.4 The frequency structure hidden inside binary encoding|§4.4]], [[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]).

---

## 1. Why Sequence Position Matters

Take the sentence *"The dog hit the cat with a bat while favoring the rat"*. As a bare bag of words, a model knows **which** words occur but not **where**. Indexing makes order explicit: $\text{The}_1\ \text{dog}_2\ \text{hit}_3 \dots \text{rat}_{12}$.

The question driving the lecture: **why did position suddenly need explicit handling with Transformers, when ==RNNs (recurrent neural networks)== and ==LSTMs (long short-term memory networks)== never needed it?**

> **[In-class poll]** "Why didn't we discuss positional information in RNNs?" Answer: ==**RNNs encode position implicitly**, through recurrence== ([[#2. Positional Information in Recurrent Architectures|§2]]).

---

## 2. Positional Information in Recurrent Architectures

### 2.1 Order as an implicit property of recurrence

==Order is built into the recurrence:==

$$\vec h_t = f(\vec x_t, \vec h_{t-1})$$

**Notation used throughout this note.** Every vector is a column: the input at step $t$ is $\vec x_t \in \mathbb{R}^{d_x}$ (a $d_x \times 1$ column), the hidden state is $\vec h_t \in \mathbb{R}^{d_h}$, and $f : \mathbb{R}^{d_x} \times \mathbb{R}^{d_h} \to \mathbb{R}^{d_h}$. When tokens are later stacked into a matrix (from [[#3.2 Self-attention and permutation equivariance|§3.2]] on), each token becomes a **row** $\vec x_i^\top$, so a sequence of $n$ tokens is a matrix in $\mathbb{R}^{n \times d_{\text{model}}}$; there the token width is $d_{\text{model}}$ (the $d_x$ of [[#2. Positional Information in Recurrent Architectures|§2]]) and the length is $n$ (the $T$ of [[#2. Positional Information in Recurrent Architectures|§2]]). The embedding of a token type $w$ is $\vec e_w \in \mathbb{R}^{d_{\text{model}}}$, and $\vec x_i = \vec e_{w_i}$ is the embedding of the token $w_i$ at position $i$. Positions are counted from 1 in [[#2. Positional Information in Recurrent Architectures|§2]]–[[#3. The Transformer's Positional Blind Spot|§3]] and from 0 in [[#4. Designing a Positional Encoding|§4]], as on the slides.

==$\vec x_t$ cannot be processed until $\vec x_1,\dots,\vec x_{t-1}$ have been. The hidden state is a running summary of everything so far, **in that order**.==

![[02 - Attachments/L01_slide4.png|600]]

*==The same weights ($W_{xh}, W_{hh}, W_{hy}$) are reused at every step.== The slide's analogy: $\vec h_t$ is a smoothie blended one ingredient at a time ("You", "played", "the", ... "home"). The newest flavour is strongest and older ones fade, which is why vanilla RNNs **forget** distant context.*

==**Order changes the computation.** "dog → bites → man" gives $\vec h_3 = f(\vec x_{\text{man}}, f(\vec x_{\text{bites}}, f(\vec x_{\text{dog}}, \vec h_0)))$, while "man → bites → dog" gives a different chain, so in general $\vec h_3 \ne \vec h_3'$.==

==**The same token at different positions gets different states.**== If "cat" appears as $\vec x_1$ and $\vec x_{20}$, the embeddings are equal but ==$\vec h_1 = f(\vec x_{\text{cat}}, \vec h_0)$ while $\vec h_{20} = f(\vec x_{\text{cat}}, \vec h_{19})$ carries 19 steps of history (the initial state $\vec h_0 \in \mathbb{R}^{d_h}$ is a fixed vector, usually $\vec 0$). The RNN never stores "this is position 20"; position is baked into the nesting:==

$$\vec h_t = f\big(\vec x_t,\ f(\vec x_{t-1},\ f(\vec x_{t-2}, \ldots f(\vec x_1, \vec h_0)\ldots))\big)$$

### 2.2 The LSTM's memory mechanism

==Inputs at step $t$: $\vec x_t \in \mathbb{R}^{d_x}$, $\vec h_{t-1} \in \mathbb{R}^{d_h}$, $\vec c_{t-1} \in \mathbb{R}^{d_h}$. $\sigma$ is the sigmoid and $\tanh$ the hyperbolic tangent, both applied elementwise, and $\odot$ is the elementwise product.==

$$
\begin{aligned}
\vec f_t &= \sigma(U_f \vec h_{t-1} + W_f \vec x_t + \vec b_f) &&\text{forget gate: how much old cell to keep}\\
\vec i_t &= \sigma(U_i \vec h_{t-1} + W_i \vec x_t + \vec b_i) &&\text{input gate: how much new info to admit}\\
\vec o_t &= \sigma(U_o \vec h_{t-1} + W_o \vec x_t + \vec b_o) &&\text{output gate: how much cell to expose}\\
\tilde{\vec c}_t &= \tanh(U_g \vec h_{t-1} + W_g \vec x_t + \vec b_g) &&\text{candidate memory}\\
\vec c_t &= \vec f_t \odot \vec c_{t-1} + \vec i_t \odot \tilde{\vec c}_t\\
\vec h_t &= \vec o_t \odot \tanh(\vec c_t),\qquad \hat{\vec y}_t = \phi_o(W_{hy}\vec h_t + \vec b_y)
\end{aligned}
$$

==Shapes (hidden size $d_h$, input size $d_x$, output size $d_y$): $U_\ast \in \mathbb{R}^{d_h \times d_h}$, $W_\ast \in \mathbb{R}^{d_h \times d_x}$, $\vec b_\ast \in \mathbb{R}^{d_h}$ for $\ast \in \{f, i, o, g\}$, so each gate is $[d_h\times1] = \sigma([d_h\times d_h][d_h\times1] + [d_h\times d_x][d_x\times1] + [d_h\times1])$; the output is $\hat{\vec y}_t \in \mathbb{R}^{d_y}$ with $W_{hy} \in \mathbb{R}^{d_y \times d_h}$, $\vec b_y \in \mathbb{R}^{d_y}$, and $\phi_o$ the output nonlinearity (for example a softmax over $d_y$ classes).==

*Notation made precise:* the slides call the input size $V$ and the hidden size $d$; here they are $d_x$ and $d_h$ so that $V$ is free for the attention value matrix, and the lowercase vector symbols replace the slides' capital $X_t, H_t, C_t$, which stood for column vectors, not matrices.

![[02 - Attachments/Pasted image 20260914125559.png|470]]
*LSTM cell (Olah, "Understanding LSTM Networks"). ==The horizontal cell state $\vec c_t$ is a highway that information flows along, gated only where the network writes or erases.==*

==For position the LSTM is the same as the RNN: $\vec c_t$ depends on $\vec c_{t-1}$ and $\vec h_t$ on $\vec h_{t-1}$, so order comes for free. It just preserves long-range information better.==

### 2.3 Ordering vs. absolute position

==The RNN gets **ordering** ("I arrived here after these tokens"), not **absolute position** ("I am token 37").== It *could* learn a counter, e.g. ==one dimension with $(\vec h_t)_j = (\vec h_{t-1})_j + 1$ giving $0,1,2,\dots$, but nothing requires it.==

==**In RNNs/LSTMs, order is intrinsic; absolute position is only implicit.**==

---

## 3. The Transformer's Positional Blind Spot

### 3.1 Sequential computation vs. parallel computation: the RNN/Transformer trade-off

> "Did we just learn RNNs were better than Transformers, and spend two lectures solving what RNNs already solved?"

No. The RNN's free ordering has a price. ==$\vec h_1 \to \vec h_2 \to \dots \to \vec h_T$ is strictly sequential ($\vec h_{100}$ needs $\vec h_1,\dots,\vec h_{99}$), so training can't be parallelized, and RNNs forget distant context (LSTMs only partly fix this). A Transformer processes all $n$ tokens $\vec x_1,\dots,\vec x_n$ **in parallel**.==

| | RNN | Transformer |
|---|---|---|
| Computation | ==Sequential== | ==Parallel== |
| Order | ==Comes for free== | ==Disappears== |
| Cost | ==Poor parallelism, weak long-range memory== | ==**Must explicitly add position**== |

### 3.2 Self-attention and permutation equivariance

==Self-attention takes the $n$ token embeddings, stacked as rows,==

$$X = \begin{bmatrix}\vec x_1^\top\\ \vec x_2^\top\\ \vec x_3^\top\end{bmatrix} \in \mathbb{R}^{n \times d_{\text{model}}}\quad (n = 3 \text{ here}),\qquad \vec x_i \in \mathbb{R}^{d_{\text{model}}},$$

==and computes==

$$Q = XW_Q,\ K = XW_K,\ V = XW_V,\qquad \text{Attention}(X) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

with the learned weights $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ and $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, so $Q, K \in \mathbb{R}^{n \times d_k}$, $V \in \mathbb{R}^{n \times d_v}$, the score matrix $QK^\top \in \mathbb{R}^{n \times n}$, the softmax acts on each row separately, and $\text{Attention}(X) \in \mathbb{R}^{n \times d_v}$. Row $i$ of $Q$ is $\vec q_i^\top = \vec x_i^\top W_Q$, i.e. $\vec q_i = W_Q^\top \vec x_i \in \mathbb{R}^{d_k}$, and likewise for $\vec k_i$ and $\vec v_i$. $Q$ and $K$ must share the width $d_k$ for $QK^\top$ to exist; $d_v$ may differ.

*Notation made precise:* the slide writes $X = [x_1; x_2; x_3]$, which with column vectors would stack into one $3d_{\text{model}} \times 1$ column; each $\vec x_i$ enters as a row $\vec x_i^\top$ so that $X$ is $n \times d_{\text{model}}$.

==Nothing says "$\vec x_1$ came before $\vec x_2$": permute the inputs and the outputs are permuted the same way (**permutation equivariance**==, [[#3.4 Permutation invariance vs. permutation equivariance|§3.4]]).

### 3.3 Why order becomes invisible in raw self-attention

=="dog" has the same embedding $\vec e_{\text{dog}} \in \mathbb{R}^{d_{\text{model}}}$ at position 1 or 3 ($\vec x_1 = \vec e_{\text{dog}}$ in one sentence, $\vec x_3 = \vec e_{\text{dog}}$ in the other), so the (unscaled) score==

$$\text{score}(\text{dog}, \text{bites}) = \vec q_{\text{dog}}^\top \vec k_{\text{bites}} = (W_Q^\top \vec e_{\text{dog}})^\top (W_K^\top \vec e_{\text{bites}}) = \vec e_{\text{dog}}^\top W_Q W_K^\top \vec e_{\text{bites}} \in \mathbb{R}$$

==is identical in "Dog bites man" and "Man bites dog". Every pair behaves this way, so the two attention matrices are the same up to relabeling rows and columns:==

| "Dog bites man" | Dog  | bites | man  |
| --------------- | ---- | ----- | ---- |
| **Dog**         | 0.34 | 0.41  | 0.25 |
| **bites**       | 0.30 | 0.38  | 0.32 |
| **man**         | 0.22 | 0.44  | 0.34 |

| "Man bites dog" | Man | bites | dog |
|---|---|---|---|
| **Man** | 0.34 | 0.44 | 0.22 |
| **bites** | 0.32 | 0.38 | 0.30 |
| **dog** | 0.25 | 0.41 | 0.34 |

==Embeddings are looked up by **token identity, not position**. Without positional information, self-attention treats a sequence as a **set**: it knows what tokens are present and how they relate, not their order.==

### 3.4 Permutation invariance vs. permutation equivariance

> **[In-class poll]** Same thing or different? **Different.**

| | Definition | Example |
|---|---|---|
| **Invariance** | ==$f(PX) = f(X)$: input reordered, output unchanged== | ==Sum: $\{2,5,7\}$ and $\{7,2,5\}$ both give 14== |
| **Equivariance** | ==$f(PX) = Pf(X)$: output reordered the same way== | ==$ABC \to abc$, so $CAB \to cab$== |

==$P \in \{0,1\}^{n \times n}$ is a **permutation matrix** (exactly one 1 in each row and column), which just reorders the rows of $X \in \mathbb{R}^{n \times d_{\text{model}}}$, i.e. the tokens:==

$$X = \begin{bmatrix}\vec a^\top\\ \vec b^\top\\ \vec c^\top\end{bmatrix},\quad P = \begin{bmatrix}0&0&1\\1&0&0\\0&1&0\end{bmatrix},\quad PX = \begin{bmatrix}\vec c^\top\\ \vec a^\top\\ \vec b^\top\end{bmatrix}$$

Here $f : \mathbb{R}^{n \times d_{\text{model}}} \to \mathbb{R}^{n \times d'}$ maps one output row to each token.

![[02 - Attachments/L01_slide18.png|520]]

*Equivariance: reorder the input and the output is reordered the same way. Invariance: reorder the input and one pooled output stays unchanged.*

==**Vanilla self-attention without position is permutation-equivariant**, not invariant.== *Proof:* replacing $X$ by $PX$ gives $Q \mapsto PQ$, $K \mapsto PK$, $V \mapsto PV$, so the scores become $PQK^\top P^\top$; a row-wise softmax commutes with reordering rows and columns, and $P^\top P = I$, so $\operatorname{softmax}(PQK^\top P^\top/\sqrt{d_k})\,PV = P\operatorname{softmax}(QK^\top/\sqrt{d_k})P^\top P V = P\,\text{Attention}(X)$.

### 3.5 Why equivariance without position still breaks language understanding

==Let $S_1 \in \mathbb{R}^{3 \times d_{\text{model}}}$ be "dog bites man" with $f(S_1) = [\vec h_{\text{dog}}^\top; \vec h_{\text{bites}}^\top; \vec h_{\text{man}}^\top]$ (rows $\vec h \in \mathbb{R}^{d'}$). Since $S_2 = PS_1$, with $P$ here the permutation that swaps rows 1 and 3, equivariance gives $f(S_2) = [\vec h_{\text{man}}^\top; \vec h_{\text{bites}}^\top; \vec h_{\text{dog}}^\top]$. So $\vec h_{\text{dog}}$ is **exactly the same vector** in both sentences==, even though dog is the agent in one and the patient in the other. The only thing that changed was *where* the words sit, and attention can't see that.

It gets worse ==with a permutation-invariant pooling $g : \mathbb{R}^{n \times d'} \to \mathbb{R}^{d'}$ (sum/mean over rows, for classification): $g(f(S_1)) = g(f(S_2))$, so the two sentences are **indistinguishable**.== ==Equivariance is not the flaw. The flaw is that **a token's representation cannot depend on its position without an explicit mechanism**. The fix is to inject position by adding a positional encoding (PE) vector $\vec p_i \in \mathbb{R}^{d_{\text{model}}}$ (written $PE_i$ in the slides; renamed so $P$ stays the permutation matrix), of the same size as $\vec x_i$, to each token's embedding $\vec x_i$:==

$$\vec x_i \to \vec x_i + \vec p_i$$

==Then, as long as $\vec p_1 \ne \vec p_3$, $\vec e_{\text{dog}} + \vec p_1 \ne \vec e_{\text{dog}} + \vec p_3$, so attention can learn "dog before bites" ≠ "dog after bites".==

==**Aside: a causal mask is not a positional encoding.**==

![[02 - Attachments/L01_slide24.png|520]]

*Unmasked: every token sees every token. Causal: a token sees only its prefix. ==The mask adds an earlier/later **asymmetry**, but never encodes a distance like "7 tokens apart". The mask restricts **which** tokens are seen; the encoding tells the model **where** each token sits.==*

---

## 4. Designing a Positional Encoding

Each attempt below fixes the previous one's failure.

### 4.1 Attempt 1 — raw position integers

$$\vec x_{\text{pos}}' = \vec x_{\text{pos}} + \text{pos}\cdot\vec 1$$

Here $\vec x_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ is the embedding of the token at position $\text{pos} \in \{0, 1, \dots\}$, $\vec 1 \in \mathbb{R}^{d_{\text{model}}}$ is the all-ones vector, and so the integer $\text{pos}$ is added to every entry.

"Dog bites man" and "Man bites dog" now differ. Example with one embedding $\vec x = (0.32, -0.71, 0.15, 0.58)^\top \in \mathbb{R}^4$ ($d_{\text{model}} = 4$) placed at each position:

| Token (pos) | Position added | $\vec x' = \vec x + \text{pos}\cdot\vec 1$ (entries) |
|---|---|---|
| This (0) | 0 | 0.32, −0.71, 0.15, 0.58 |
| quick (1) | 1 | 1.32, 0.29, 1.15, 1.58 |
| fox (100) | 100 | 100.32, 99.29, 100.15, 100.58 |
| dog (500) | 500 | 500.32, 499.29, 500.15, 500.58 |

![[02 - Attachments/L01_slide29.png|600]]

*Position 0 leaves the embedding intact. At position 500 every dimension becomes ≈ 500 (500.6, 499.6, ...), and the token's pattern of small ± values is buried.*

Three failures:
- ==**Scale:** embeddings live in about $[-1, 1]$==, so adding 500 ==buries the semantic content==. Early and late tokens end up in completely different numeric ranges purely because of where they sit.
- ==**No upper bound:**== ==a model trained on length 512 has only seen positions 0-511. At inference with 1024 tokens it meets values up to 1023==, an ==**out-of-distribution** problem==.
- ==**Inconsistent distance:**== ==1 → 2 is a 100% jump; 500 → 501 is 0.2%==, so =="the next token" has no consistent meaning==.

### 4.2 Attempt 2 — normalizing positions into the unit interval

$$p(\text{pos}) = \frac{\text{pos}}{L-1}$$

Here $\text{pos} \in \{0,\dots,L-1\}$ is the position index, $L \ge 2$ is the sequence length (the $n$ of [[#3. The Transformer's Positional Blind Spot|§3]]; the slides write $L$), and $p : \{0,\dots,L-1\} \to [0,1]$ gives one number per position (the slides write $PE$; $p$ is a scalar here, not the vector $\vec p_i$ of [[#3.5 Why equivariance without position still breaks language understanding|§3.5]]).

==For $L = 512$: 0 → 0.0, 255 → 0.5, 511 → 1.0. Bounded, so scale is fixed.== Two new problems:
- ==**Spacing:**== ==$L = 10$ gives a gap of 0.11 between neighbours; $L = 1000$ gives 0.001==. "One token apart" means a 100× different distance depending on length.
- ==**Same position, different values:**== ==position 5 is $5/9 \approx 0.556$ at $L = 10$ but $5/999 \approx 0.005$ at $L = 1000$.== A model trained on short sequences learns "0.5 ≈ middle of a sentence", which is wrong when 0.5 means position 500.

Root cause: ==the scheme is **relative to sequence length**. It encodes "how far through am I", not a fixed position identity==, so there is no consistent identity and no consistent spacing.

### 4.3 Attempt 3 — binary encoding vectors

Both attempts used **one number** per position. Instead, ==use a **vector**==: ==the binary representation of the position==, a vector $\vec b(\text{pos}) \in \{0,1\}^{m}$, whose entries are the bits $b_{m-1}, \dots, b_1, b_0$ (most significant first, as in the table) with $\text{pos} = \sum_{j=0}^{m-1} b_j 2^j$, with ==$m = \lceil\log_2 L\rceil$ bits== ==(9 bits for $L = 512$)==.

| Position | Binary vector |
|---|---|
| 0 | [0,0,0,0,0,0,0,0,0] |
| 1 | [0,0,0,0,0,0,0,0,1] |
| 2 | [0,0,0,0,0,0,0,1,0] |
| 5 | [0,0,0,0,0,0,1,0,1] |
| 255 | [0,1,1,1,1,1,1,1,1] |
| 511 | [1,1,1,1,1,1,1,1,1] |

It fixes everything so far:
- ==**Bounded:** entries are 0/1.==
- ==**Unique per position.**==
- ==**Length-independent:**== ==position 5 is the same vector whatever the sequence length.==
- ==**Slowly growing dimension:** 10 bits cover 1024 positions, 20 bits cover 1,048,576.==

### 4.4 The frequency structure hidden inside binary encoding

Read each bit column down positions 0-7:

| Pos | Bit 2 | Bit 1 | Bit 0 |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 |
| 2 | 0 | 1 | 0 |
| 3 | 0 | 1 | 1 |
| 4 | 1 | 0 | 0 |
| 5 | 1 | 0 | 1 |
| 6 | 1 | 1 | 0 |
| 7 | 1 | 1 | 1 |

==Bit 0 flips every position (period 2), bit 1 every 2 (period 4), bit 2 every 4 (period 8). In general:==

$$\text{period of bit } j = 2^{\,j+1}, \qquad j \in \{0, \dots, m-1\}$$

| Bit | Flips every | Period | Role |
|---|---|---|---|
| ==0 (least significant bit, LSB)== | ==1== | ==2== | ==Finest grain== |
| 1 | 2 | 4 | |
| 2 | 4 | 8 | |
| 3 | 8 | 16 | |
| ⋮ | | | |
| ==8 (most significant bit, MSB)== | ==256== | ==512== | ==Coarsest grain== |

![[02 - Attachments/L01_slide42.png|550]]

*==Cycles per 512 positions: bit 0 = 256, bit 1 = 128, ..., bit 8 = 1. Each bit halves the frequency of the one before.==*

![[02 - Attachments/Pasted image 20260914125749.png]]
*The bits as stacked square waves. Low bits oscillate fast (odd/even, fine position); high bits oscillate slowly (which half of the sequence, coarse position).*

This is the key observation: ==binary is a **multi-frequency encoding**.== ==The lowest bit gives fine position, the highest bit gives coarse position.== This directly motivates sinusoidal encoding.

### 4.5 The discontinuity problem and the bridge to smooth encodings

==Positions 3 = [0,1,1] and 4 = [1,0,0] are adjacent, but every bit flips== (in this 3-bit encoding; with $m = 9$ bits they differ in 3 of the 9), so they are far apart in vector space: Euclidean distance $\sqrt 3 \approx 1.73$. Positions 2 = [0,1,0] and 3 = [0,1,1] differ in one bit, distance 1. ==Adjacent positions have wildly inconsistent distances.== ==The cause is **carries**: when the lower bits are all 1, incrementing flips them all to 0 and flips the next bit.==

==Neural nets learn smooth functions best (nearby inputs → nearby outputs), so the model can't learn a smooth notion of "nearby positions".==

| Keep | Fix |
|---|---|
| ==Multi-frequency structure (fast bits = fine, slow bits = coarse)== | ==Discrete 0/1 jumps== |
| Vector representation | |

==**Fix:** keep the periods, replace the square waves with smooth **sine/cosine** waves.==

![[02 - Attachments/Pasted image 20260914125845.png]]
*"Keep the periods, remove the jumps": binary square waves at periods 8, 16, 32, the motivation for sinusoidal encoding.*

The source deck is Part 1 of Naveen Reddy's *Positional Encoding Explained: From Position to Binary Encoding*. Sinusoidal encoding comes in the [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|next lecture]].

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| RNN recurrence | ==$\vec h_t = f(\vec x_t, \vec h_{t-1})$==, $\vec x_t \in \mathbb{R}^{d_x}$, $\vec h_t \in \mathbb{R}^{d_h}$ | [[#2.1 Order as an implicit property of recurrence\|§2.1]] |
| Nested RNN computation | ==$\vec h_t = f(\vec x_t, f(\vec x_{t-1}, \ldots f(\vec x_1, \vec h_0)))$== | [[#2.1 Order as an implicit property of recurrence\|§2.1]] |
| LSTM gates | ==$\vec f_t = \sigma(U_f \vec h_{t-1} + W_f \vec x_t + \vec b_f)$, and likewise $\vec i_t$, $\vec o_t$ with their own $U_\ast, W_\ast, \vec b_\ast$==, each in $\mathbb{R}^{d_h}$ | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| LSTM candidate | ==$\tilde{\vec c}_t = \tanh(U_g \vec h_{t-1} + W_g \vec x_t + \vec b_g)$== | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| LSTM cell / hidden | ==$\vec c_t = \vec f_t \odot \vec c_{t-1} + \vec i_t \odot \tilde{\vec c}_t$; $\vec h_t = \vec o_t \odot \tanh(\vec c_t)$== | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| LSTM output | ==$\hat{\vec y}_t = \phi_o(W_{hy}\vec h_t + \vec b_y)$==, $\hat{\vec y}_t \in \mathbb{R}^{d_y}$ | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| Self-attention | ==$\operatorname{softmax}(QK^\top/\sqrt{d_k})V$, $Q = XW_Q$, $K = XW_K$, $V = XW_V$==, $X \in \mathbb{R}^{n \times d_{\text{model}}}$, $Q,K \in \mathbb{R}^{n \times d_k}$, $V \in \mathbb{R}^{n \times d_v}$ | [[#3.2 Self-attention and permutation equivariance\|§3.2]], [[#3.3 Why order becomes invisible in raw self-attention\|§3.3]] |
| Equivariance / invariance | ==$f(PX) = Pf(X)$ / $f(PX) = f(X)$==, $P \in \{0,1\}^{n \times n}$ a permutation matrix | [[#3.4 Permutation invariance vs. permutation equivariance\|§3.4]], [[#3.5 Why equivariance without position still breaks language understanding\|§3.5]] |
| Position injection | ==$\vec x_i \to \vec x_i + \vec p_i$==, $\vec p_i \in \mathbb{R}^{d_{\text{model}}}$ | [[#3.5 Why equivariance without position still breaks language understanding\|§3.5]] |
| Attempt 1 | ==$\vec x_{\text{pos}}' = \vec x_{\text{pos}} + \text{pos}\cdot\vec 1$== | [[#4.1 Attempt 1 — raw position integers\|§4.1]] |
| Attempt 2 | ==$p(\text{pos}) = \text{pos}/(L-1)$== | [[#4.2 Attempt 2 — normalizing positions into the unit interval\|§4.2]] |
| Attempt 3 | ==$\lceil\log_2 L\rceil$ bits; period of bit $j$ = $2^{j+1}$== | [[#4.3 Attempt 3 — binary encoding vectors\|§4.3]], [[#4.4 The frequency structure hidden inside binary encoding\|§4.4]] |

---

## Summary

- **Why position matters ([[#1. Why Sequence Position Matters|§1]])**
  - A bag of words keeps which words occur but not where, so order must be represented somehow.
  - RNNs and LSTMs never needed explicit handling because they encode position implicitly through recurrence.
- **Position in recurrent networks ([[#2. Positional Information in Recurrent Architectures|§2]])**
  - The recurrence $\vec h_t=f(\vec x_t,\vec h_{t-1})$ nests the whole history in order, so reordering the words changes $\vec h_3$ and the same token at different positions gets different states ([[#2.1 Order as an implicit property of recurrence|§2.1]]).
  - The LSTM adds gates and a cell state $\vec c_t$ that keeps long-range information better, but orders the same way ([[#2.2 The LSTM's memory mechanism|§2.2]]).
  - Recurrence gives ordering, not absolute position; a counter could be learned but nothing requires it ([[#2.3 Ordering vs. absolute position|§2.3]]).
- **The Transformer's positional blind spot ([[#3. The Transformer's Positional Blind Spot|§3]])**
  - The price of the RNN's free order is sequential computation and weak long-range memory; the Transformer is parallel but order disappears ([[#3.1 Sequential computation vs. parallel computation the RNN/Transformer trade-off|§3.1]]).
  - Self-attention is permutation-equivariant, $f(PX)=Pf(X)$ ([[#3.2 Self-attention and permutation equivariance|§3.2]]).
  - Embeddings are looked up by token identity, so "Dog bites man" and "Man bites dog" give the same attention matrices up to relabelling, and attention sees a set ([[#3.3 Why order becomes invisible in raw self-attention|§3.3]]).
  - Invariance, $f(PX)=f(X)$, is a different property from equivariance ([[#3.4 Permutation invariance vs. permutation equivariance|§3.4]]).
  - Equivariance makes $\vec h_{\text{dog}}$ identical in both sentences, and invariant pooling makes the sentences indistinguishable; the fix is $\vec x_i\to \vec x_i+\vec p_i$, and a causal mask only restricts which tokens are seen ([[#3.5 Why equivariance without position still breaks language understanding|§3.5]]).
- **Designing a positional encoding ([[#4. Designing a Positional Encoding|§4]])**
  - Raw integers $\vec x_{\text{pos}}'=\vec x_{\text{pos}}+\text{pos}\cdot\vec 1$ fail on scale, have no upper bound, and give inconsistent distances ([[#4.1 Attempt 1 — raw position integers|§4.1]]).
  - Normalizing $\text{pos}/(L-1)$ bounds the values but makes the spacing and the value of a position depend on the length ([[#4.2 Attempt 2 — normalizing positions into the unit interval|§4.2]]).
  - Binary vectors with $\lceil\log_2 L\rceil$ bits are bounded, unique and length-independent ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]]).
  - Bit $j$ has period $2^{j+1}$, so binary is a multi-frequency encoding: low bits give fine position, high bits coarse position ([[#4.4 The frequency structure hidden inside binary encoding|§4.4]]).
  - Carries make adjacent positions far apart (3 and 4 differ in all three low bits, 2 and 3 in one); the fix is to keep the periods and use smooth sine and cosine waves ([[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]).
