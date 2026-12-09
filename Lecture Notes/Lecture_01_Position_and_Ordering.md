---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-1.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · [[Lecture_02_Sinusoidal_Positional_Encoding]] →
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

![[CS5326_L01_concept_map.svg|850]]

*The map reads in a snake. The top row asks why position needs handling ([[#1. Why Sequence Position Matters|§1]]), answers with recurrence, where order comes free ([[#2. Positional Information in Recurrent Architectures|§2]]), and contrasts it with the Transformer, where order disappears ([[#3. The Transformer's Positional Blind Spot|§3]]). The Transformer's problem is then stated precisely as equivariance, and the lower rows are a fix chain: raw integers ([[#4.1 Attempt 1 — raw position integers|§4.1]]), normalized positions ([[#4. Designing a Positional Encoding|§4]]), binary vectors ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]]), whose frequency structure and jumps ([[#4.4 The frequency structure hidden inside binary encoding|§4.4]], [[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]) lead to the sinusoidal encoding of the [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|next lecture]].*

**The lecture in one walk-through.**

1. The lecture asks why position needed explicit handling in Transformers when RNNs and LSTMs never needed it, and the in-class answer is that RNNs encode position implicitly through recurrence ([[#1. Why Sequence Position Matters|§1]]).
2. In a recurrent network $h_t=f(x_t,h_{t-1})$, so the computation is nested in order: "dog bites man" and "man bites dog" give different $h_3$, and the same token at positions 1 and 20 gets different states. An LSTM adds gates and a cell state $C_t=F_t\odot C_{t-1}+I_t\odot\tilde C_t$ but behaves the same for position, so recurrence gives ordering but only an implicit absolute position ([[#2. Positional Information in Recurrent Architectures|§2]]).
3. The Transformer trades this away for parallelism: it processes $x_1,\dots,x_T$ at once, embeddings are looked up by token identity, and the scores of "Dog bites man" and "Man bites dog" are the same up to relabelling rows and columns, so self-attention sees a set ([[#3. The Transformer's Positional Blind Spot|§3]], [[#3.3 Why order becomes invisible in raw self-attention|§3.3]]).
4. Self-attention is permutation-equivariant, $f(PX)=Pf(X)$, not invariant, $f(PX)=f(X)$. Hence $h_{dog}$ is the same vector in both sentences, and a pooling that is invariant makes the two sentences indistinguishable; the fix is to inject position with $x_i\to x_i+PE_i$, and a causal mask is not such an encoding ([[#3.4 Permutation invariance vs. permutation equivariance|§3.4]], [[#3.5 Why equivariance without position still breaks language understanding|§3.5]]).
5. The first design adds the raw integer, $e_i'=e_i+i$. It fails on scale (position 500 buries embeddings that live in about $[-1,1]$), has no upper bound (a model trained on 512 positions meets 1023 at inference), and gives inconsistent distance ($1\to2$ is a 100% jump, $500\to501$ is 0.2%) ([[#4.1 Attempt 1 — raw position integers|§4.1]]).
6. Normalizing, $PE(\text{pos})=\text{pos}/(L-1)$, bounds the values but makes them relative to the length: the gap between neighbours is 0.11 at $L=10$ and 0.001 at $L=1000$, and position 5 is 0.556 or 0.005 ([[#4. Designing a Positional Encoding|§4]]).
7. Using a vector instead of one number, the binary representation with $\lceil\log_2 L\rceil$ bits (9 for $L=512$) is bounded, unique and independent of the length ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]]).
8. Reading the bit columns, bit $i$ has period $2^{i+1}$, so binary is a multi-frequency encoding with the lowest bit fine and the highest coarse; but carries make positions 3 and 4 differ in every bit, so the encoding is not smooth. The fix is to keep the periods and replace the square waves by sines and cosines, which is the [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|next lecture]] ([[#4.4 The frequency structure hidden inside binary encoding|§4.4]], [[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]).

---

## 1. Why Sequence Position Matters

Take the sentence *"The dog hit the cat with a bat while favoring the rat"*. As a bare bag of words, a model knows **which** words occur but not **where**. Indexing makes order explicit: $\text{The}_1\ \text{dog}_2\ \text{hit}_3 \dots \text{rat}_{12}$.

The question driving the lecture: **why did position suddenly need explicit handling with Transformers, when ==RNNs (recurrent neural networks)== and ==LSTMs (long short-term memory networks)== never needed it?**

> **[In-class poll]** "Why didn't we discuss positional information in RNNs?" Answer: ==**RNNs encode position implicitly**, through recurrence== ([[#2. Positional Information in Recurrent Architectures|§2]]).

---

## 2. Positional Information in Recurrent Architectures

### 2.1 Order as an implicit property of recurrence

==Order is built into the recurrence:==

$$h_t = f(x_t, h_{t-1})$$

==$x_t$ cannot be processed until $x_1,\dots,x_{t-1}$ have been. The hidden state is a running summary of everything so far, **in that order**.==

![[L01_slide4.png|600]]

*==The same weights ($W_{xh}, W_{hh}, W_{hy}$) are reused at every step.== The slide's analogy: $h_t$ is a smoothie blended one ingredient at a time ("You", "played", "the", ... "home"). The newest flavour is strongest and older ones fade, which is why vanilla RNNs **forget** distant context.*

==**Order changes the computation.** "dog → bites → man" gives $h_3 = f(x_{man}, f(x_{bites}, f(x_{dog}, h_0)))$, while "man → bites → dog" gives a different chain, so in general $h_3 \ne h_3'$.==

==**The same token at different positions gets different states.**== If "cat" appears as $x_1$ and $x_{20}$, the embeddings are equal but ==$h_1 = f(x_{cat}, h_0)$ while $h_{20} = f(x_{cat}, h_{19})$ carries 19 steps of history. The RNN never stores "this is position 20"; position is baked into the nesting:==

$$h_t = f\big(x_t,\ f(x_{t-1},\ f(x_{t-2}, \ldots f(x_1, h_0)\ldots))\big)$$

### 2.2 The LSTM's memory mechanism

==Inputs at step $t$: $X_t$, $H_{t-1}$, $C_{t-1}$. $\sigma$ is the sigmoid and $\odot$ is elementwise product.==

$$
\begin{aligned}
F_t &= \sigma(U_f H_{t-1} + W_f X_t + b_f) &&\text{forget gate: how much old cell to keep}\\
I_t &= \sigma(U_i H_{t-1} + W_i X_t + b_i) &&\text{input gate: how much new info to admit}\\
O_t &= \sigma(U_o H_{t-1} + W_o X_t + b_o) &&\text{output gate: how much cell to expose}\\
\tilde C_t &= \tanh(U_g H_{t-1} + W_g X_t + b_g) &&\text{candidate memory}\\
C_t &= F_t \odot C_{t-1} + I_t \odot \tilde C_t\\
H_t &= O_t \odot \tanh(C_t),\qquad \hat Y_t = \phi_o(W_{hy}H_t + b_y)
\end{aligned}
$$

==Shapes (hidden size $d$, input size $V$): each gate is $[d\times1] = \sigma([d\times d][d\times1] + [d\times V][V\times1] + [d\times1])$; the output is $[V\times1] = [V\times d][d\times1] + [V\times1]$.==

![[Pasted image 20260914125559.png|470]]
*LSTM cell (Olah, "Understanding LSTM Networks"). ==The horizontal cell state $C_t$ is a highway that information flows along, gated only where the network writes or erases.==*

==For position the LSTM is the same as the RNN: $C_t$ depends on $C_{t-1}$ and $H_t$ on $H_{t-1}$, so order comes for free. It just preserves long-range information better.==

### 2.3 Ordering vs. absolute position

==The RNN gets **ordering** ("I arrived here after these tokens"), not **absolute position** ("I am token 37").== It *could* learn a counter, e.g. ==one dimension with $h_{t,j} = h_{t-1,j} + 1$ giving $0,1,2,\dots$, but nothing requires it.==

==**In RNNs/LSTMs, order is intrinsic; absolute position is only implicit.**==

---

## 3. The Transformer's Positional Blind Spot

### 3.1 Sequential computation vs. parallel computation: the RNN/Transformer trade-off

> "Did we just learn RNNs were better than Transformers, and spend two lectures solving what RNNs already solved?"

No. The RNN's free ordering has a price. ==$h_1 \to h_2 \to \dots \to h_T$ is strictly sequential ($h_{100}$ needs $h_1..h_{99}$), so training can't be parallelized, and RNNs forget distant context (LSTMs only partly fix this). A Transformer processes $x_1,\dots,x_T$ **in parallel**.==

| | RNN | Transformer |
|---|---|---|
| Computation | ==Sequential== | ==Parallel== |
| Order | ==Comes for free== | ==Disappears== |
| Cost | ==Poor parallelism, weak long-range memory== | ==**Must explicitly add position**== |

### 3.2 Self-attention and permutation equivariance

==Self-attention takes the stacked $X = [x_1; x_2; x_3]$ and computes==

$$Q = XW_Q,\ K = XW_K,\ V = XW_V,\qquad \text{Attention}(X) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

==Nothing says "$x_1$ came before $x_2$": permute the inputs and the outputs are permuted the same way (**permutation equivariance**==, [[#3.4 Permutation invariance vs. permutation equivariance|§3.4]]).

### 3.3 Why order becomes invisible in raw self-attention

=="dog" has the same embedding at position 1 or 3, so==

$$\text{score}(\text{dog}, \text{bites}) = (W_q e_{dog})\cdot(W_k e_{bites})$$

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

==$P$ is a **permutation matrix**, which just reorders rows:==

$$X = \begin{bmatrix}A\\B\\C\end{bmatrix},\quad P = \begin{bmatrix}0&0&1\\1&0&0\\0&1&0\end{bmatrix},\quad PX = \begin{bmatrix}C\\A\\B\end{bmatrix}$$

![[L01_slide18.png|520]]

*Equivariance: reorder the input and the output is reordered the same way. Invariance: reorder the input and one pooled output stays unchanged.*

==**Vanilla self-attention without position is permutation-equivariant**, not invariant.==

### 3.5 Why equivariance without position still breaks language understanding

==Let $S_1$ = "dog bites man" with $f(S_1) = [h_{dog}, h_{bites}, h_{man}]$. Since $S_2 = PS_1$, equivariance gives $f(S_2) = [h_{man}, h_{bites}, h_{dog}]$. So $h_{dog}$ is **exactly the same vector** in both sentences==, even though dog is the agent in one and the patient in the other. The only thing that changed was *where* the words sit, and attention can't see that.

It gets worse ==with a permutation-invariant pooling $g$ (sum/mean for classification): $g(f(S_1)) = g(f(S_2))$, so the two sentences are **indistinguishable**.== ==Equivariance is not the flaw. The flaw is that **a token's representation cannot depend on its position without an explicit mechanism**. The fix is to inject position by adding a positional encoding (PE) vector $PE_i$, of the same size as $x_i$, to each token's embedding $x_i$:==

$$x_i \to x_i + PE_i$$

==Then $x_{dog} + PE_1 \ne x_{dog} + PE_3$, so attention can learn "dog before bites" ≠ "dog after bites".==

==**Aside: a causal mask is not a positional encoding.**==

![[L01_slide24.png|520]]

*Unmasked: every token sees every token. Causal: a token sees only its prefix. ==The mask adds an earlier/later **asymmetry**, but never encodes a distance like "7 tokens apart". The mask restricts **which** tokens are seen; the encoding tells the model **where** each token sits.==*

---

## 4. Designing a Positional Encoding

Each attempt below fixes the previous one's failure.

### 4.1 Attempt 1 — raw position integers

$$e_i' = e_i + i$$

Here $e_i$ is the embedding vector of the token at position $i$, and the integer $i$ is added to every entry of it.

"Dog bites man" and "Man bites dog" now differ. Example with a shared embedding $e = [0.32, -0.71, 0.15, 0.58]$:

| Token (pos) | Position added | $e' = e + \text{pos}$ |
|---|---|---|
| This (0) | 0 | 0.32, −0.71, 0.15, 0.58 |
| quick (1) | 1 | 1.32, 0.29, 1.15, 1.58 |
| fox (100) | 100 | 100.32, 99.29, 100.15, 100.58 |
| dog (500) | 500 | 500.32, 499.29, 500.15, 500.58 |

![[L01_slide29.png|600]]

*Position 0 leaves the embedding intact. At position 500 every dimension becomes ≈ 500 (500.6, 499.6, ...), and the token's pattern of small ± values is buried.*

Three failures:
- ==**Scale:** embeddings live in about $[-1, 1]$==, so adding 500 ==buries the semantic content==. Early and late tokens end up in completely different numeric ranges purely because of where they sit.
- ==**No upper bound:**== ==a model trained on length 512 has only seen positions 0-511. At inference with 1024 tokens it meets values up to 1023==, an ==**out-of-distribution** problem==.
- ==**Inconsistent distance:**== ==1 → 2 is a 100% jump; 500 → 501 is 0.2%==, so =="the next token" has no consistent meaning==.

### 4.2 Attempt 2 — normalizing positions into the unit interval

$$PE(\text{pos}) = \frac{\text{pos}}{L-1}$$

Here $\text{pos}$ is the position index and $L$ is the sequence length.

==For $L = 512$: 0 → 0.0, 255 → 0.5, 511 → 1.0. Bounded, so scale is fixed.== Two new problems:
- ==**Spacing:**== ==$L = 10$ gives a gap of 0.11 between neighbours; $L = 1000$ gives 0.001==. "One token apart" means a 100× different distance depending on length.
- ==**Same position, different values:**== ==position 5 is $5/9 = 0.556$ at $L = 10$ but $5/999 = 0.005$ at $L = 1000$.== A model trained on short sequences learns "0.5 ≈ middle of a sentence", which is wrong when 0.5 means position 500.

Root cause: ==the scheme is **relative to sequence length**. It encodes "how far through am I", not a fixed position identity==, so there is no consistent identity and no consistent spacing.

### 4.3 Attempt 3 — binary encoding vectors

Both attempts used **one number** per position. Instead, ==use a **vector**==: ==the binary representation of the position==, with ==$\lceil\log_2 L\rceil$ bits== ==(9 bits for $L = 512$)==.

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

$$\text{period of bit } i = 2^{\,i+1}$$

| Bit | Flips every | Period | Role |
|---|---|---|---|
| ==0 (least significant bit, LSB)== | ==1== | ==2== | ==Finest grain== |
| 1 | 2 | 4 | |
| 2 | 4 | 8 | |
| 3 | 8 | 16 | |
| ⋮ | | | |
| ==8 (most significant bit, MSB)== | ==256== | ==512== | ==Coarsest grain== |

![[L01_slide42.png|550]]

*==Cycles per 512 positions: bit 0 = 256, bit 1 = 128, ..., bit 8 = 1. Each bit halves the frequency of the one before.==*

![[Pasted image 20260914125749.png]]
*The bits as stacked square waves. Low bits oscillate fast (odd/even, fine position); high bits oscillate slowly (which half of the sequence, coarse position).*

This is the key observation: ==binary is a **multi-frequency encoding**.== ==The lowest bit gives fine position, the highest bit gives coarse position.== This directly motivates sinusoidal encoding.

### 4.5 The discontinuity problem and the bridge to smooth encodings

==Positions 3 = [0,1,1] and 4 = [1,0,0] are adjacent, but every bit flips==, so they are far apart in vector space. Positions 2 = [0,1,0] and 3 = [0,1,1] differ in one bit. ==Adjacent positions have wildly inconsistent distances.== ==The cause is **carries**: when the lower bits are all 1, incrementing flips them all to 0 and flips the next bit.==

==Neural nets learn smooth functions best (nearby inputs → nearby outputs), so the model can't learn a smooth notion of "nearby positions".==

| Keep | Fix |
|---|---|
| ==Multi-frequency structure (fast bits = fine, slow bits = coarse)== | ==Discrete 0/1 jumps== |
| Vector representation | |

==**Fix:** keep the periods, replace the square waves with smooth **sine/cosine** waves.==

![[Pasted image 20260914125845.png]]
*"Keep the periods, remove the jumps": binary square waves at periods 8, 16, 32, the motivation for sinusoidal encoding.*

The source deck is Part 1 of Naveen Reddy's *Positional Encoding Explained: From Position to Binary Encoding*. Sinusoidal encoding comes in the [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|next lecture]].

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| RNN recurrence | ==$h_t = f(x_t, h_{t-1})$== | [[#2.1 Order as an implicit property of recurrence\|§2.1]] |
| Nested RNN computation | ==$h_t = f(x_t, f(x_{t-1}, \ldots f(x_1, h_0)))$== | [[#2.1 Order as an implicit property of recurrence\|§2.1]] |
| LSTM gates | ==$F_t, I_t, O_t = \sigma(U H_{t-1} + W X_t + b)$== | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| LSTM candidate | ==$\tilde C_t = \tanh(U_g H_{t-1} + W_g X_t + b_g)$== | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| LSTM cell / hidden | ==$C_t = F_t \odot C_{t-1} + I_t \odot \tilde C_t$; $H_t = O_t \odot \tanh(C_t)$== | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| LSTM output | ==$\hat Y_t = \phi_o(W_{hy}H_t + b_y)$== | [[#2.2 The LSTM's memory mechanism\|§2.2]] |
| Self-attention | ==$\operatorname{softmax}(QK^\top/\sqrt{d_k})V$, $Q = XW_Q$, $K = XW_K$, $V = XW_V$== | [[#3.2 Self-attention and permutation equivariance\|§3.2]], [[#3.3 Why order becomes invisible in raw self-attention\|§3.3]] |
| Equivariance / invariance | ==$f(PX) = Pf(X)$ / $f(PX) = f(X)$== | [[#3.4 Permutation invariance vs. permutation equivariance\|§3.4]], [[#3.5 Why equivariance without position still breaks language understanding\|§3.5]] |
| Position injection | ==$x_i \to x_i + PE_i$== | [[#3.5 Why equivariance without position still breaks language understanding\|§3.5]] |
| Attempt 1 | ==$e_i' = e_i + i$== | [[#4.1 Attempt 1 — raw position integers\|§4.1]] |
| Attempt 2 | ==$PE(\text{pos}) = \text{pos}/(L-1)$== | [[#4. Designing a Positional Encoding\|§4]] |
| Attempt 3 | ==$\lceil\log_2 L\rceil$ bits; period of bit $i$ = $2^{i+1}$== | [[#4.3 Attempt 3 — binary encoding vectors\|§4.3]], [[#4.4 The frequency structure hidden inside binary encoding\|§4.4]] |

---

## Summary

- **Why position matters ([[#1. Why Sequence Position Matters|§1]])**
  - A bag of words keeps which words occur but not where, so order must be represented somehow.
  - RNNs and LSTMs never needed explicit handling because they encode position implicitly through recurrence.
- **Position in recurrent networks ([[#2. Positional Information in Recurrent Architectures|§2]])**
  - The recurrence $h_t=f(x_t,h_{t-1})$ nests the whole history in order, so reordering the words changes $h_3$ and the same token at different positions gets different states ([[#2.1 Order as an implicit property of recurrence|§2.1]]).
  - The LSTM adds gates and a cell state $C_t$ that keeps long-range information better, but orders the same way ([[#2.2 The LSTM's memory mechanism|§2.2]]).
  - Recurrence gives ordering, not absolute position; a counter could be learned but nothing requires it ([[#2.3 Ordering vs. absolute position|§2.3]]).
- **The Transformer's positional blind spot ([[#3. The Transformer's Positional Blind Spot|§3]])**
  - The price of the RNN's free order is sequential computation and weak long-range memory; the Transformer is parallel but order disappears ([[#3.1 Sequential computation vs. parallel computation the RNN/Transformer trade-off|§3.1]]).
  - Self-attention is permutation-equivariant, $f(PX)=Pf(X)$ ([[#3.2 Self-attention and permutation equivariance|§3.2]]).
  - Embeddings are looked up by token identity, so "Dog bites man" and "Man bites dog" give the same attention matrices up to relabelling, and attention sees a set ([[#3.3 Why order becomes invisible in raw self-attention|§3.3]]).
  - Invariance, $f(PX)=f(X)$, is a different property from equivariance ([[#3.4 Permutation invariance vs. permutation equivariance|§3.4]]).
  - Equivariance makes $h_{dog}$ identical in both sentences, and invariant pooling makes the sentences indistinguishable; the fix is $x_i\to x_i+PE_i$, and a causal mask only restricts which tokens are seen ([[#3.5 Why equivariance without position still breaks language understanding|§3.5]]).
- **Designing a positional encoding ([[#4. Designing a Positional Encoding|§4]])**
  - Raw integers $e_i'=e_i+i$ fail on scale, have no upper bound, and give inconsistent distances ([[#4.1 Attempt 1 — raw position integers|§4.1]]).
  - Normalizing $\text{pos}/(L-1)$ bounds the values but makes the spacing and the value of a position depend on the length ([[#4. Designing a Positional Encoding|§4]]).
  - Binary vectors with $\lceil\log_2 L\rceil$ bits are bounded, unique and length-independent ([[#4.3 Attempt 3 — binary encoding vectors|§4.3]]).
  - Bit $i$ has period $2^{i+1}$, so binary is a multi-frequency encoding: low bits give fine position, high bits coarse position ([[#4.4 The frequency structure hidden inside binary encoding|§4.4]]).
  - Carries make adjacent positions far apart (3 and 4 differ in every bit); the fix is to keep the periods and use smooth sine and cosine waves ([[#4.5 The discontinuity problem and the bridge to smooth encodings|§4.5]]).
