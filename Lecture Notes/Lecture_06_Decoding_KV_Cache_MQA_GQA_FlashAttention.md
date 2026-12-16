---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[003-Attention-2.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_05_Attention_and_Multi_Head_Attention]] · [[Lecture_07_Residuals_and_Normalization]] → · Cheatsheet: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention_Cheatsheet]]
Concepts: [[KV Cache]], [[Multi-Query Attention]], [[Grouped-Query Attention]], [[FlashAttention]]
Merged into: [[Lectures_05-07_The_Transformer_Block]]
%% nav:end %%

> [!info] Study time: about 1 h 45 min
> Reading about 1 h 15 min and taking notes about 30 min. Estimated from the note's length (6,788 words) read at 100 words per minute (maths-heavy: 77 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# Decoding, Attention Cost, KV Cache, MQA/GQA and FlashAttention (CS5326, Lecture 6)

*Continues from [[Lecture_05_Attention_and_Multi_Head_Attention]], which built scaled dot-product and multi-head attention and sketched the decoder. This lecture finishes the decoder math, then asks what attention costs at generation time and covers the three standard fixes: ==KV (key-value) cache==, ==MQA (multi-query attention)==/GQA, and ==FlashAttention (an exact attention algorithm that avoids writing the full score matrix to GPU memory)==.*

## Topic Inventory

- 1. The Decoder Block, Formally
  - 1.1 A few extras from the original paper
  - 1.2 Masked multi-head self-attention
  - 1.3 Cross-attention
  - 1.4 Feed-forward network and output projection
- 2. Autoregressive Generation
  - 2.1 Probability of a continuation
  - 2.2 Next-token distribution and the causal mask
  - 2.3 Teacher forcing, prefill and decode
- 3. Time Complexity of Attention
  - 3.1 Notation and the matmul cost rule
  - 3.2 Cost of each stage
  - 3.3 Total cost, causal masking, cross-attention
  - 3.4 Cost of naive generation
- 4. KV Cache
  - 4.1 Why old K and V never change
  - 4.2 What to cache (and what not to)
  - 4.3 Worked example and cost reduction
  - 4.4 Memory cost
- 5. MQA and GQA
  - 5.1 Multi-Query Attention
  - 5.2 How heads still specialize
  - 5.3 Grouped-Query Attention
  - 5.4 Dimensions and savings
- 6. FlashAttention
  - 6.1 The real bottleneck: memory traffic
  - 6.2 Tiling
  - 6.3 Online softmax
  - 6.4 Worked tiled example
  - 6.5 What it saves and what it does not

---

## Concept Map

![[02 - Attachments/CS5326_L06_concept_map.svg|850]]

*The map reads as a chain of bottlenecks, first row left to right and second row right to left. The decoder block ([[#1. The Decoder Block, Formally|§1]]) is run one token at a time ([[#2. Autoregressive Generation|§2]]); counting its cost ([[#3. Time Complexity of Attention|§3]]) shows the naive loop is cubic, which the KV cache fixes ([[#4. KV Cache|§4]]); reading the cache then becomes the cost, which MQA and GQA shrink ([[#5. MQA and GQA|§5]]); the $n\times n$ matrix of training and prefill that remains is attacked by FlashAttention ([[#6. FlashAttention|§6]]).*

**The lecture in one walk-through.**

1. A decoder block has masked self-attention, cross-attention, and a feed-forward network, each wrapped in a residual connection and LayerNorm, and ends in a projection to the vocabulary with a row-wise softmax; the additive mask uses $-\infty$ so masked weights are exactly $0$ ([[#1. The Decoder Block, Formally|§1]]).
2. Generation is autoregressive: by the chain rule of probability, the probability of a $T$-token continuation after a $P$-token prompt is $\prod_{s=1}^{T} p(z_{P+s} \mid z_1,\dots,z_{P+s-1})$. Training is parallel with teacher forcing, whereas inference is sequential, with a prefill over the prompt followed by one decode step per generated token ([[#2. Autoregressive Generation|§2]]).
3. One full-sequence attention layer costs $O(nD^2 + n^2D)$ arithmetic operations (where $n$ is sequence length and $D = d_{\text{model}}$ is model width), and the causal mask does not remove the quadratic term; naive generation recomputes the whole prefix at every step and costs $O(T^2D^2 + T^3D)$ for fixed prompt length $P$ ([[#3. Time Complexity of Attention|§3]]).
4. Under a causal mask, earlier keys and values never change, so the KV cache stores them and each decode step projects only the new token, bringing the total generation cost to $O(TD^2 + T^2D)$; the price is a cache of $2thd = 2tD$ scalar values per layer per sequence (for $t$ cached tokens, $h$ heads, and head width $d = D/h$) that must be read at every step ([[#4. KV Cache|§4]]).
5. MQA (multi-query attention) shares one key and one value head among all $h$ query heads (cache $2td$ scalars per layer), and GQA (grouped-query attention) shares them within $h_{\text{kv}}$ groups (cache $2th_{\text{kv}}d$ scalars per layer); heads still specialize through their distinct queries, and GQA keeps most of MHA's (multi-head attention's) quality ([[#5. MQA and GQA|§5]]).
6. FlashAttention targets the HBM (high-bandwidth memory) traffic of the $n \times n$ score and weight matrices by tiling into on-chip SRAM and using an exact online softmax that tracks a per-query running maximum $m_i$, running denominator $\ell_i$, and running numerator vector $\vec u_i \in \mathbb{R}^d$, saving memory traffic without removing the $O(n^2D)$ arithmetic ([[#6. FlashAttention|§6]]).
7. The three techniques are complementary: GQA shrinks what is stored and read, the KV cache avoids recomputing past keys and values during decoding, and FlashAttention accelerates training and prefill ([[#4. KV Cache|§4]], [[#5. MQA and GQA|§5]], [[#6. FlashAttention|§6]]).

---

## 1. The Decoder Block, Formally

### 1.1 A few extras from the original paper

The original Transformer trained on a vocabulary of about **37,000 tokens** with long inputs and outputs, so it **normalized often**: after positional encodings and after each self-attention sub-layer. It also added a **feed-forward network** (hidden layer) inside every encoder and decoder block to give the model more parameters for complex data.

==A decoder block (repeated $L = 6$ times; written $N = 6$ in the original paper) has three sub-layers, each wrapped in [[Lecture_05_Attention_and_Multi_Head_Attention#4. Residual Connections and Layer Normalization|residual + LayerNorm]] (layer normalization).== Let ==$Y \in \mathbb{R}^{n_{\text{dec}} \times D}$ be the decoder input (shifted target token embeddings plus positional encodings, for $n_{\text{dec}}$ decoder positions) and $\operatorname{Enc} \in \mathbb{R}^{n_{\text{enc}} \times D}$ the final encoder output (for $n_{\text{enc}}$ source positions)==.

**Notation used throughout this note.** Every vector is a column: a token representation is $\vec x_i \in \mathbb{R}^D$ (a $D \times 1$ column), and per-head query, key, value, and output vectors are $\vec q_i, \vec k_i, \vec v_i, \vec o_i \in \mathbb{R}^d$. Following [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]], a sequence of $n$ tokens is stacked as rows into a matrix $X \in \mathbb{R}^{n \times D}$ whose row $i$ is $\vec x_i^\top$, so $Q = XW_Q$ has row $i$ equal to $\vec q_i^\top = \vec x_i^\top W_Q$ (equivalently $\vec q_i = W_Q^\top \vec x_i$) and a single unscaled score is $\vec q_i^\top \vec k_j \in \mathbb{R}$. To match the slides' notation table ([[#3.1 Notation and the matmul cost rule|§3.1]]), $D = d_{\text{model}}$ denotes the model width, $h$ the number of query heads, $h_{\text{kv}}$ the number of key/value heads (with $h_{\text{kv}}$ dividing $h$), $d = d_k = d_v = D/h$ the per-head width, $L$ the number of Transformer layers, and $|\mathcal{V}|$ the vocabulary size (avoiding bare $V$, which is the value matrix). Projection matrices are written $W_Q, W_K, W_V, W_O$ (matching [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]]; the slides write superscripts $W^Q, W^K, W^V, W^O$). All functions named in words use upright operators ($\operatorname{softmax}$, $\operatorname{LayerNorm}$, $\operatorname{FFN}$), and softmax applied to a matrix always acts row-wise.

### 1.2 Masked multi-head self-attention

==The math is the encoder's self-attention with an additive **mask** $M \in \{0, -\infty\}^{n_{\text{dec}} \times n_{\text{dec}}}$ added to the scores before softmax:==

$$
Q = YW_Q,\quad K = YW_K,\quad V = YW_V,\qquad \operatorname{MaskedAttn}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

where for one head $W_Q, W_K \in \mathbb{R}^{D \times d_k}$ and $W_V \in \mathbb{R}^{D \times d_v}$ (so $Q, K \in \mathbb{R}^{n_{\text{dec}} \times d_k}$, $V \in \mathbb{R}^{n_{\text{dec}} \times d_v}$, and $\operatorname{MaskedAttn}(Q,K,V) \in \mathbb{R}^{n_{\text{dec}} \times d_v}$). Concatenating all $h$ head outputs and projecting by $W_O \in \mathbb{R}^{h d_v \times D}$ yields $\operatorname{MaskedMultiHead}(Y) \in \mathbb{R}^{n_{\text{dec}} \times D}$, followed by the residual connection and row-wise LayerNorm:

$$
Y' = \operatorname{LayerNorm}\big(Y + \operatorname{MaskedMultiHead}(Y)\big) \in \mathbb{R}^{n_{\text{dec}} \times D}
$$

The encoder sees all tokens at once. The decoder generates one token at a time and cannot know future tokens, so ==position $i$ may only attend to positions $1,\dots,i$==. ==$M$ has $0$ on and below the diagonal and $-\infty$ above== (writing $n_{\text{dec}} = T$ for a length-$T$ target prefix, and using $\frac{1}{\sqrt{d_k}}(-\infty) = -\infty$):

$$
\frac{1}{\sqrt{d_k}}QK^\top + M =
\frac{1}{\sqrt{d_k}}\begin{bmatrix} \vec q_1^\top \vec k_1 & -\infty & \cdots & -\infty \\ \vec q_2^\top \vec k_1 & \vec q_2^\top \vec k_2 & \cdots & -\infty \\ \vdots & \vdots & \ddots & \vdots \\ \vec q_T^\top \vec k_1 & \vec q_T^\top \vec k_2 & \cdots & \vec q_T^\top \vec k_T \end{bmatrix} \in (\mathbb{R} \cup \{-\infty\})^{T \times T}
$$

![[02 - Attachments/L06_masked_self_attention.png|420]]

*Each token "looks" only at itself and earlier tokens; future tokens (red ✗) are masked before the softmax, then the gathered context updates the token's representation.*

This is the additive mask from [[Lecture_05_Attention_and_Multi_Head_Attention#7.7 The additive mask|Lecture 5 §7.7]], now applied inside the decoder.

**Why $-\infty$ gives exactly zero weight.** For a score vector $\vec s \in (\mathbb{R} \cup \{-\infty\})^T$ with at least one finite entry, $\operatorname{softmax}(\vec s)_j = e^{s_j} / \sum_{r=1}^{T} e^{s_r}$ (using the convention $e^{-\infty} = \lim_{u \to -\infty} e^u = 0$). ==A masked entry has numerator $e^{-\infty} = 0$==, while the denominator still contains the finite unmasked terms (at least the diagonal entry $j = i$), so it is a strictly positive finite number. ==The masked weight is $0$, and the remaining weights renormalize to sum to 1 among the allowed positions $1,\dots,i$.== ==Without the mask the model would "cheat" in training by reading the answer.==

### 1.3 Cross-attention (encoder-decoder attention)

==Queries come from the decoder; keys and values come from the encoder:==

$$
Q = Y'W_Q,\quad K_{\text{enc}} = \operatorname{Enc}\,W_K,\quad V_{\text{enc}} = \operatorname{Enc}\,W_V,\qquad \operatorname{CrossAttn}(Q, K_{\text{enc}}, V_{\text{enc}}) = \operatorname{softmax}\!\left(\frac{QK_{\text{enc}}^\top}{\sqrt{d_k}}\right)V_{\text{enc}}
$$

where $W_Q, W_K \in \mathbb{R}^{D \times d_k}$ and $W_V \in \mathbb{R}^{D \times d_v}$ (for one head), so $Q \in \mathbb{R}^{n_{\text{dec}} \times d_k}$, $K_{\text{enc}} \in \mathbb{R}^{n_{\text{enc}} \times d_k}$, $V_{\text{enc}} \in \mathbb{R}^{n_{\text{enc}} \times d_v}$, the score matrix $QK_{\text{enc}}^\top \in \mathbb{R}^{n_{\text{dec}} \times n_{\text{enc}}}$, and $\operatorname{CrossAttn}(Q, K_{\text{enc}}, V_{\text{enc}}) \in \mathbb{R}^{n_{\text{dec}} \times d_v}$. Combining all $h$ heads with $W_O \in \mathbb{R}^{h d_v \times D}$ gives $\operatorname{CrossMultiHead}(Y', \operatorname{Enc}) \in \mathbb{R}^{n_{\text{dec}} \times D}$, and the sub-layer output is

$$
Y'' = \operatorname{LayerNorm}\!\left(Y' + \operatorname{CrossMultiHead}(Y', \operatorname{Enc})\right) \in \mathbb{R}^{n_{\text{dec}} \times D}.
$$

*Notation made precise:* the slide writes the single-head output directly inside $\operatorname{LayerNorm}(Y' + \cdots)$; in the full multi-head block, all $h$ cross-attention heads are concatenated and projected by $W_O$ to width $D$ before adding $Y'$.

==No mask is needed: the whole source sentence is known.== This is how the decoder "reads" the input, e.g. when generating the Urdu word for "cat" (بلی), cross-attention focuses on "cat" in the encoder output. ==It aligns output with input.==

### 1.4 Feed-forward network and output projection

For each token vector $\vec y \in \mathbb{R}^D$ (entering as a row $\vec y^\top \in \mathbb{R}^{1 \times D}$), the position-wise feed-forward network $\operatorname{FFN} : \mathbb{R}^D \to \mathbb{R}^D$ is

$$
\operatorname{FFN}(\vec y)^\top = \max\!\left(\vec 0^\top,\ \vec y^\top W_1 + \vec b_1^\top\right)W_2 + \vec b_2^\top,\qquad Y''' = \operatorname{LayerNorm}\big(Y'' + \operatorname{FFN}(Y'')\big) \in \mathbb{R}^{n_{\text{dec}} \times D},
$$

with learned weights $W_1 \in \mathbb{R}^{D \times d_{\text{ff}}}$, $\vec b_1 \in \mathbb{R}^{d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times D}$, $\vec b_2 \in \mathbb{R}^D$, the elementwise maximum taken with the zero vector $\vec 0 \in \mathbb{R}^{d_{\text{ff}}}$, and $\operatorname{FFN}(Y'')$ applying $\operatorname{FFN}$ to every row of $Y''$.

==Same as the encoder FFN: extra non-linearity, applied to each position independently.== $Y'''$ feeds the next decoder block. ==After the last block (producing $Y_{\text{final}} \in \mathbb{R}^{n_{\text{dec}} \times D}$), project to vocabulary size $|\mathcal{V}|$ and apply row-wise softmax per position:==

$$
\operatorname{Logits} = Y_{\text{final}} W_{\text{vocab}} + \vec 1_{n_{\text{dec}}} \vec b_{\text{vocab}}^\top \in \mathbb{R}^{n_{\text{dec}} \times |\mathcal{V}|},\qquad \operatorname{Prob} = \operatorname{softmax}(\operatorname{Logits}) \in (0, 1)^{n_{\text{dec}} \times |\mathcal{V}|},
$$

where $W_{\text{vocab}} \in \mathbb{R}^{D \times |\mathcal{V}|}$, $\vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal{V}|}$ is broadcast to every row via $\vec 1_{n_{\text{dec}}} \in \mathbb{R}^{n_{\text{dec}}}$, and each row of $\operatorname{Prob}$ sums to $1$.

*Notation made precise:* the slide writes $m$ for decoder length and $P$ for the probability matrix; here decoder length is $n_{\text{dec}}$ (reserving $m$ for the running maximum in [[#6.3 Online softmax|§6.3]]) and the probability matrix is $\operatorname{Prob}$ (reserving $P$ for the prompt length in [[#2. Autoregressive Generation|§2]]–[[#4. KV Cache|§4]]).

==Training maximizes the probability of the correct next token with **cross-entropy**.== ==$W_{\text{vocab}}$ is usually **tied** to the (transposed) token-embedding matrix $E_{\text{tok}} \in \mathbb{R}^{|\mathcal{V}| \times D}$ (so $W_{\text{vocab}} = E_{\text{tok}}^\top$), allowing input and output to share one representation.==

---

## 2. Autoregressive Generation

We know how tokens exchange information. How does the model write tokens that don't exist yet?

### 2.1 Probability of a continuation

==An **autoregressive** model generates one token at a time==: given the prompt "The cat" it predicts "sat", then given "The cat sat" it predicts "on", and so on. (Assume each word is one token.) ==With $z_i \in \mathcal{V}$ the token at position $i$, prompt length $P \ge 1$, and $T \ge 1$ generated tokens, the chain rule of probability gives:==

$$
p(z_{P+1},\dots,z_{P+T}\mid z_1,\dots,z_P) = \prod_{s=1}^{T} p(z_{P+s}\mid z_1,\dots,z_{P+s-1})
$$

Probability of the continuation = probability of its first token × probability of the second given the first × ...

### 2.2 Next-token distribution and the causal mask

==For a prefix of length $t$, let $\vec r_t \in \mathbb{R}^{D}$ be the final-layer representation at the last position (entering as the row $\vec r_t^\top \in \mathbb{R}^{1 \times D}$).== Then

$$
\vec\lambda_t^\top = \vec r_t^\top W_{\text{vocab}} + \vec b_{\text{vocab}}^\top \in \mathbb{R}^{1 \times |\mathcal{V}|} \quad (\text{equivalently } \vec\lambda_t = W_{\text{vocab}}^\top \vec r_t + \vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal{V}|}),\qquad p(z_{t+1} = \cdot \mid z_1,\dots,z_t) = \operatorname{softmax}(\vec\lambda_t) \in (0, 1)^{|\mathcal{V}|}
$$

*Notation made precise:* the slides write $\ell_t$ for the logit vector and $r_t \in \mathbb{R}^{1 \times D}$ as a bare row; here the logits are $\vec\lambda_t \in \mathbb{R}^{|\mathcal{V}|}$ so $\ell$ stays reserved for FlashAttention's running softmax denominator in [[#6.3 Online softmax|§6.3]], and $\vec r_t \in \mathbb{R}^D$ is a column vector entering on the left as $\vec r_t^\top$.

==$\vec\lambda_t$ holds the **logits** (one score per vocabulary token); $W_{\text{vocab}} \in \mathbb{R}^{D \times |\mathcal{V}|}$ has one column per vocabulary token, and $\vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal{V}|}$ is an optional bias.== Pick a token (via $\arg\max_{w \in \mathcal{V}} p(z_{t+1} = w \mid z_1,\dots,z_t)$ or sampling), append it, and repeat.

==The causal mask $M \in \{0, -\infty\}^{n \times n}$ (for $i, j \in \{1, \dots, n\}$):==

$$
M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}
$$

| Query position | Key 1 | Key 2 | Key 3 | Key 4 |
|---|---|---|---|---|
| 1 | ✓ | | | |
| 2 | ✓ | ✓ | | |
| 3 | ✓ | ✓ | ✓ | |
| 4 | ✓ | ✓ | ✓ | ✓ |

### 2.3 Teacher forcing, prefill and decode

==**Training is parallel.**== The full target sequence is already known, so ==every position's prediction is computed in one forward pass; the mask hides what would be unavailable at generation time.== ==Using ground-truth previous tokens as input is **[[Lecture_05_Attention_and_Multi_Head_Attention#5. The Decoder|teacher forcing]]**.==

| Input position | Visible context | Target |
|---|---|---|
| "The" | The | cat |
| "cat" | The cat | sat |
| "sat" | The cat sat | on |

==**Inference is sequential**, because the next input depends on the prediction just made.== Two phases:

- ==**Prefill:** process the whole prompt at once (many query positions).== The last position gives the distribution for the first generated token.
- ==**Decode:** process each generated token as it arrives, one new query position per layer per step.==

The naive implementation reruns the whole growing prefix at each step (first "The cat", then "The cat sat", then "The cat sat on"), so "The" and "cat" pass through the same computations again and again. [[#3. Time Complexity of Attention|§3]] measures how bad that is.

---

## 3. Time Complexity of Attention

### 3.1 Notation and the matmul cost rule

| Symbol | Meaning |
|---|---|
| $n$ | ==tokens in the sequence being processed== |
| $D$ | ==model width ($D = d_{\text{model}}$)== |
| $h$ | ==number of query heads== |
| $d$ | ==head width, $d = D/h$== |
| $X \in \mathbb{R}^{n\times D}$ | ==input, one row $\vec x_i^\top$ per token== |
| $Q,K,V \in \mathbb{R}^{n\times d}$ | ==per-head queries, keys, values== |
| $S, A \in \mathbb{R}^{n\times n}$ | ==per-head scores (pre-softmax) and attention weights (post-softmax)== |
| $O \in \mathbb{R}^{n\times d}$, $Y \in \mathbb{R}^{n\times D}$ | ==one head's output and the combined multi-head output== |

Two kinds of cost: ==**projection cost** (making $Q,K,V$ and applying $W_O \in \mathbb{R}^{D \times D}$)== and ==**attention interaction cost** (computing query–key scores and mixing values)==. Analysis is ==per layer, per sequence (batch size $B = 1$), using dense matrix multiplication; multiply by $B \cdot L$ for batch size $B$ and $L$ layers==. ==Parallel hardware changes wall-clock time, not the arithmetic counted.==

==**Matmul rule:** for matrices $U \in \mathbb{R}^{a \times b}$ and $W \in \mathbb{R}^{b \times c}$, the product $C = UW \in \mathbb{R}^{a \times c}$ has $ac$ entries, each a length-$b$ dot product ($b$ multiplications and $b-1$ additions): total $ac(2b-1) \approx 2abc$ FLOPs (floating-point operations), or $O(abc)$== (written $A_{a\times b}B_{b\times c} = C_{a\times c}$ on the slide; renamed $U, W$ here so $A$ stays the attention-weight matrix). Example: ==$(3\times4)(4\times5)$ gives 15 entries × 7 FLOPs = 105 FLOPs==; for the slide's concrete matrices, $C_{11} = 1(1)+2(6)+3(11)+4(16) = 110$.

**Toy model used throughout:** $D = 8$, $h = 4$, $d = 2$, prompt "The cat" ($P = 2$), generating the three tokens "sat", "on", and "the" ($T = 3$). Each token vector is $\vec x_i \in \mathbb{R}^8$ (row $\vec x_i^\top \in \mathbb{R}^{1\times 8}$), and per head $\vec q_i, \vec k_i, \vec v_i, \vec o_i \in \mathbb{R}^2$ (rows in $\mathbb{R}^{1\times 2}$). The counts exclude the FFN and vocabulary projection.

### 3.2 Cost of each stage

==**Projections.** One head: $(n\times D)(D\times d) \Rightarrow O(nDd)$. Across $h$ heads, using $hd = D$: $O(nD^2)$.== Computing $Q$, $K$, and $V$ together costs $3$ times as much, which is still $O(nD^2)$ (dropping the constant factor $3$). ==The output projection $\operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O$ (with $\operatorname{Concat}(\cdots) \in \mathbb{R}^{n \times D}$ and $W_O \in \mathbb{R}^{D \times D}$) is $(n\times D)(D\times D) \Rightarrow O(nD^2)$.== Toy example: a query projection over $n = 3$ tokens requires $3 \times 8 \times 2 = 48$ multiplications per head ($192$ multiplications across all $4$ heads).

==**Scores.** $QK^\top$: $(n\times d)(d\times n) \Rightarrow O(n^2 d)$ per head==: $n$ queries × $n$ keys × $d$ features. ==Across heads: $O(n^2 D)$. Scaling by $1/\sqrt d$ adds only $O(n^2)$.==

==**Softmax.** $n$ rows of $n$ entries (max, exp, sum, divide): $O(n^2)$ per head, $O(hn^2)$ total, absorbed by $O(n^2D)$ since $d \ge 1$.==

==**Value mixing.** $AV$: $(n\times n)(n\times d) \Rightarrow O(n^2 d)$ per head, $O(n^2 D)$ total.== With the causal mask ($n = 3$) the first row of $A$ is $[1,0,0]$ (token 1 sees only itself), and for example entry $(3, 1)$ of $O = AV$ is $o_{31} = a_{31}v_{11} + a_{32}v_{21} + a_{33}v_{31}$.

### 3.3 Total cost, causal masking, cross-attention

| Operation | Cost (all heads) |
|---|---|
| Q/K/V projections | ==$O(nD^2)$== |
| Query-key scores | ==$O(n^2D)$== |
| Softmax | ==$O(hn^2)$== |
| Weighted value sums | ==$O(n^2D)$== |
| Output projection | ==$O(nD^2)$== |

$$
\boxed{O(\underbrace{nD^2}_{\text{transform each token's features}} + \underbrace{n^2D}_{\text{exchange info between tokens}})}
$$

=="Attention is quadratic" refers to the second term, but projections are real work and dominate when $D > n$ (the two terms cross at $n = D$).==

==**Causal masking does not remove the quadratic.** Allowed pairs: $\sum_{i=1}^{n} i = n(n+1)/2 \approx n^2/2$ (for large $n$), which is still $O(n^2)$. Skipping masked pairs saves a constant factor of $2$; computing the full matrix and then masking saves nothing.== ==Encoder self-attention and full-sequence causal decoder attention both cost $O(nD^2 + n^2D)$.==

==**Cross-attention.** For $t$ decoder query tokens and $E$ encoder key/value tokens (the $n_{\text{dec}}$ and $n_{\text{enc}}$ of [[#1.3 Cross-attention (encoder-decoder attention)|§1.3]]): per head $Q \in \mathbb{R}^{t\times d}$, $K,V \in \mathbb{R}^{E\times d}$, and the score matrix $QK^\top \in \mathbb{R}^{t\times E}$.==

| Operation | Dimensions (all heads stacked) | Cost |
|---|---|---|
| Decoder queries ($Y' W_Q$) | $(t\times D)(D\times D)$ | ==$O(tD^2)$== |
| Encoder keys ($\operatorname{Enc} W_K$) | $(E\times D)(D\times D)$ | ==$O(ED^2)$== |
| Encoder values ($\operatorname{Enc} W_V$) | $(E\times D)(D\times D)$ | ==$O(ED^2)$== |
| Concatenated output ($W_O$) | $(t\times D)(D\times D)$ | ==$O(tD^2)$== |
| $QK^\top$ and $AV$ (across $h$ heads, $hd=D$) | $(t\times d)(d\times E)$, $(t\times E)(E\times d)$ | ==$O(tED)$== |

$$
\text{Cross-attention: } O\big((t+E)D^2 + tED\big)
$$

==(Softmax is $O(htE)$, absorbed.)== ==Prefill over $P$ prompt tokens costs $O(PD^2 + P^2D)$.==

### 3.4 Cost of naive generation

The slides walk the toy model through each step without caching. At every step, all of $Q$, $K$, $V$ ($t\times 2$ per head), the $t\times t$ score matrix, all output rows, and the $t\times 8$ by $8\times8$ output projection are **recomputed**, although the earlier rows come out identical. E.g. processing "The cat sat": $X$ is $3\times8$, $S$ is $3\times3$, and only row 3 ($o_{31} = a_{31}v_{11}+a_{32}v_{21}+a_{33}v_{31}$) is new.

==One full-prefix evaluation at length $t$ costs $O(tD^2 + t^2D)$. Summing over generation:==

$$
C_{\text{no cache}} = O\!\left(\sum_{t=P}^{P+T-1}(tD^2 + t^2D)\right),\qquad \sum_{t=1}^{T} t = \frac{T(T+1)}{2} = O(T^2),\quad \sum_{t=1}^{T} t^2 = \frac{T(T+1)(2T+1)}{6} = O(T^3)
$$

$$
\text{Fixed } P:\quad \boxed{C_{\text{no cache}} = O(T^2D^2 + T^3D)}
$$

==The **cubic** term comes from recomputing a growing square matrix at every step.==

---

## 4. KV Cache

The naive loop recomputes things that never change. The KV cache stores them.

![[02 - Attachments/L06_kv_cache.png|700]]

*Left: without a cache, queries, keys, and values for all 5 tokens are recomputed to produce $\vec o_5$. Middle: prefill computes and stores $K, V$ once; each decode step computes only $\vec q_5, \vec k_5, \vec v_5$, attends over cached plus new keys and values, and appends $\vec k_5^\top, \vec v_5^\top$ to the cache. Right: caching trades memory for speed; the cache grows linearly with context length and must still be read at every step.*

### 4.1 Why old K and V never change

==In a causal Transformer, **appending a future token does not change any earlier token's representation**.== When "on" is appended, "The" still attends only to "The", "cat" to "The cat", "sat" to "The cat sat". ==Their allowed inputs are the same, so their outputs are the same.==

==This holds at every layer by induction==: at layer 1 the earlier tokens and positions are unchanged and see the same prefix, so their outputs are unchanged; layer 2 then receives the same inputs, and so on. ==(Assumes deterministic inference, fixed parameters, and the same position convention for existing tokens.)== So earlier keys and values are fixed: compute once, store, reuse. The same reuse happens at each attention layer.

### 4.2 What to cache (and what not to)

For one head at step $t$, with $\vec q_t \in \mathbb{R}^d$ (row $\vec q_t^\top \in \mathbb{R}^{1 \times d}$) and $K_{1:t}, V_{1:t} \in \mathbb{R}^{t \times d}$, the new output row $\vec o_t^\top \in \mathbb{R}^{1 \times d}$ needs only:

$$
\vec o_t^\top = \operatorname{softmax}\!\left(\frac{\vec q_t^\top K_{1:t}^\top}{\sqrt{d}}\right)V_{1:t}
$$

(checking shapes: $(1 \times d)(d \times t) = 1 \times t$ for the score row, then $(1 \times t)(t \times d) = 1 \times d$ for $\vec o_t^\top$).

- ==**Keys** decide which positions matter; **values** carry the information. Cache both.==
- ==**Old queries:** not cached. They were used to produce old outputs and do not appear in the new output.==
- ==**Old attention weights:** not cached. $\vec q_t^\top \vec k_j \ne \vec q_{t-1}^\top \vec k_j$ in general, so each new query computes its own scores.== The cache keeps reusable token information; each new token decides how to use it.

==**One decode step at one layer.** Starting from $K_{\text{cache}}, V_{\text{cache}} \in \mathbb{R}^{(t-1)\times d}$ and the new token $\vec x_t \in \mathbb{R}^D$:==

$$
\vec q_t^\top = \vec x_t^\top W_Q,\quad \vec k_t^\top = \vec x_t^\top W_K,\quad \vec v_t^\top = \vec x_t^\top W_V;\qquad K_{\text{cache}} \leftarrow \begin{bmatrix}K_{\text{cache}}\\ \vec k_t^\top\end{bmatrix} \in \mathbb{R}^{t\times d},\quad V_{\text{cache}} \leftarrow \begin{bmatrix}V_{\text{cache}}\\ \vec v_t^\top\end{bmatrix} \in \mathbb{R}^{t\times d};\qquad \vec o_t^\top = \operatorname{softmax}\!\left(\frac{\vec q_t^\top K_{\text{cache}}^\top}{\sqrt{d}}\right)V_{\text{cache}}
$$

Repeat per head, combine, continue through the layer. ==In ordinary **training** the KV cache is not used==: all K, V are computed in parallel and kept only as part of the forward pass for backprop. ==It is an **inference** optimization.==

### 4.3 Worked example and cost reduction

After prefilling "The cat", keep $K_{\text{cache}}, V_{\text{cache}} \in \mathbb{R}^{2\times2}$. To process "sat": project only $\vec x_3^\top$ ($(1\times 8)(8\times 2)$) into $\vec q_3^\top, \vec k_3^\top, \vec v_3^\top \in \mathbb{R}^{1\times 2}$; append $\vec k_3^\top, \vec v_3^\top$ to form $3 \times 2$ caches; compute one score row $[s_{31}, s_{32}, s_{33}] = \vec q_3^\top K_{\text{cache}}^\top / \sqrt{2}$ (==no mask needed, since all $3$ cached keys are at or before position $3$==); then compute one output row $\vec o_3^\top = \operatorname{softmax}(\cdot)\,V_{\text{cache}} \in \mathbb{R}^{1\times 2}$. ==This is **the same expression as without the cache**; the earlier rows simply are not recomputed.== The output projection shrinks too: at step $t = 4$, concatenate only the new token's 4 head outputs ($1\times 8$) and multiply by $W_O \in \mathbb{R}^{8\times 8}$ instead of multiplying a $4\times 8$ matrix by $W_O$.

| Per head | Without cache | With cache |
|---|---|---|
| Each Q/K/V projection | ==$(t\times D)(D\times d)$: $O(tDd)$== | ==$(1\times D)(D\times d)$: $O(Dd)$== |
| Scores | ==$(t\times d)(d\times t)$: $O(t^2d)$== | ==$(1\times d)(d\times t)$: $O(td)$== |
| Softmax | ==$O(t^2)$== | ==$O(t)$== |
| Value mixing | ==$(t\times t)(t\times d)$: $O(t^2d)$== | ==$(1\times t)(t\times d)$: $O(td)$== |
| **Total** | ==$O(tDd + t^2d)$== | ==$O(Dd + td)$== |

==Across all $h$ heads, including $W_O$: the per-step cost drops from $O(tD^2 + t^2D)$ without a cache to $O(D^2 + tD)$ with a cache.==

Toy count for generating sat, on, the (per head, dense scores including prefill):

| Prediction | Projected rows (no cache) | Projected rows (cache) | Score entries (no cache) | Score entries (cache) |
|---|---|---|---|---|
| sat | 2 | 2 | 4 | 4 |
| on | 3 | 1 | 9 | 3 |
| the | 4 | 1 | 16 | 4 |
| **Total** | ==**9**== | ==**4**== | ==**29**== | ==**11**== |

Skipping masked pairs gives $3 + 6 + 10 = 19$ score entries without a cache versus $3 + 3 + 4 = 10$ with a cache; the conclusion is the same.

$$
C_{\text{cache}} = O\!\left(PD^2 + P^2D + \sum_{t=P+1}^{P+T-1}(D^2 + tD)\right)\ \xrightarrow{\text{fixed } P}\ \boxed{O(TD^2 + T^2D)}
$$

==vs $O(T^2D^2 + T^3D)$ without.== The arithmetic saving is real; ==actual speedup also depends on hardware utilization and memory traffic.==

### 4.4 Memory cost

Toy example: $t = 4$ tokens, $h = 4$ heads, $d = 2$ features per head. Each token stores 4 key vectors and 4 value vectors of length 2:

$$
\underbrace{2}_{K,V} \times \underbrace{4}_{\text{tokens}} \times \underbrace{4}_{\text{heads}} \times \underbrace{2}_{\text{dims}} = 64 \text{ scalars per layer per sequence},\qquad \boxed{\text{MHA cache} = 2thd = 2tD \text{ scalars per layer per sequence}}
$$

Across $L$ layers, batch size $B$, and $b_{\text{elem}}$ bytes per scalar (for example $b_{\text{elem}} = 2\,\text{bytes}$ in FP16/BF16, or $16\,\text{bits}$), total MHA cache memory is $2 B L t h d\, b_{\text{elem}} = 2 B L t D\, b_{\text{elem}}$ bytes, or $2 L D\, b_{\text{elem}}$ bytes/token per sequence. ==We stopped recomputing, but every new query still has to **read** all these numbers.== Could the query heads share some of this memory?

---

## 5. MQA and GQA

### 5.1 Multi-Query Attention

In MHA each head $a \in \{1, \dots, h\}$ has its own $Q^{(a)} = XW_Q^{(a)}$, $K^{(a)} = XW_K^{(a)}$, $V^{(a)} = XW_V^{(a)}$ (with $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)} \in \mathbb{R}^{D \times d}$), so 32 heads means 32 sets of cached keys and values. ==Queries are not cached, so they add no storage. Decoding then suffers from a **large KV cache** and, often worse, **huge memory bandwidth**: every new token must fetch all cached K/V.==

==**MQA** asks why every query head needs its own K and V. Keep $h$ different queries, share one key and one value:==

$$
Q^{(1)}, Q^{(2)}, \dots, Q^{(h)} \in \mathbb{R}^{n \times d} \quad\text{but}\quad K^{(1)} = \dots = K^{(h)} = K \in \mathbb{R}^{n \times d},\quad V^{(1)} = \dots = V^{(h)} = V \in \mathbb{R}^{n \times d}
$$

==Per token: $h$ queries $\vec q_t^{(1)},\dots,\vec q_t^{(h)} \in \mathbb{R}^d$ but one $\vec k_t \in \mathbb{R}^d$ and one $\vec v_t \in \mathbb{R}^d$. Cache one K/V set instead of $h$: with 32 heads, the KV cache is 32× smaller.== ==The price: all heads see the same K/V representation, which can reduce quality.== ==The shared projections are **trained as part of the MQA architecture**. You do not get them by deleting three heads from a trained MHA model.==

In the toy model (position $t = 4$): four distinct matrices $W_Q^{(a)} \in \mathbb{R}^{8 \times 2}$ produce $\vec q_4^{(a)\top} = \vec x_4^\top W_Q^{(a)} \in \mathbb{R}^{1 \times 2}$ for $a = 1, \dots, 4$, whereas the key projection $W_K \in \mathbb{R}^{8 \times 2}$ and value projection $W_V \in \mathbb{R}^{8 \times 2}$ run **once**. Each head computes its own $1 \times 4$ score row $\vec s_4^{(a)\top} = \vec q_4^{(a)\top} K^\top / \sqrt{2}$ (entry $s_{4j}^{(a)} = \vec q_4^{(a)\top} \vec k_j / \sqrt{2}$ for $j = 1, \dots, 4$) against $K^\top \in \mathbb{R}^{2 \times 4}$ (the transpose of the **same** $4 \times 2$ shared key matrix $K$) and mixes the **same** $4 \times 2$ shared value matrix $V$. ==Queries, scores, weights and outputs carry a head index; shared keys and values do not.== Outputs are concatenated and projected with $W_O \in \mathbb{R}^{8 \times 8}$ as before.

### 5.2 How heads still specialize

MHA lets each head define its own "what am I looking for?" ($Q$), "what do I expose for matching?" ($K$), and "what do I contribute if selected?" ($V$). ==With shared K/V, can heads still specialize in syntax, semantics, coreference? **Yes, because the queries still differ.**==

The shared key for "bank" can hold many properties at once: $\vec k_{\text{bank}} = [\text{nounness}, \text{financial meaning}, \text{location}, \text{syntax}, \text{semantic role}, \dots]^\top \in \mathbb{R}^d$. A syntactic head's $\vec q^{(1)} \in \mathbb{R}^d$ aligns with the syntactic components, and a semantic head's $\vec q^{(2)} \in \mathbb{R}^d$ aligns with the semantic ones. ==Since $\vec q^{(1)} \ne \vec q^{(2)}$, $\vec q^{(1)\top} \vec k_j$ and $\vec q^{(2)\top} \vec k_j$ give different patterns==: head 1 links "bank" to a preceding adjective, head 2 links "bank" to "money", and head 3 links "bank" to "river".

==Outputs also differ: for a given query position, head $a \in \{1, \dots, h\}$ computes $\vec o^{(a)} = \sum_{j=1}^{t} a_j^{(a)} \vec v_j$ with weights $a_j^{(a)} = \operatorname{softmax}\!\left(\vec q^{(a)\top} K^\top / \sqrt{d}\right)_j$. Different queries give different weights, so different mixtures of the same values.== *Notation made precise:* the slide writes $\alpha_{ij} = \operatorname{softmax}(q^{(i)} k_j^\top)$ without the $1/\sqrt{d}$ factor and applying softmax to a single inner product; here the head index is $a$ (reserving $i$ for token position), the attention weight is $a_j^{(a)}$ (matching $A$ in [[#3.1 Notation and the matmul cost rule|§3.1]]), and softmax is taken over all keys $j = 1, \dots, t$. Two-key illustration with $K = I_2 \in \mathbb{R}^{2 \times 2}$, $\vec q^{(1)} = [1, 0]^\top$, and $\vec q^{(2)} = [0, 1]^\top$ (computing $\frac{1}{\sqrt{2}} \vec q^{(a)\top} K^\top$):

$$
\frac{1}{\sqrt{2}}[1\ \ 0]\begin{bmatrix}1&0\\0&1\end{bmatrix} = [1/\sqrt{2},\ 0],\qquad \frac{1}{\sqrt{2}}[0\ \ 1]\begin{bmatrix}1&0\\0&1\end{bmatrix} = [0,\ 1/\sqrt{2}]
$$

Same keys, opposite preferences. *Library analogy:* MHA gives each researcher a different question, a differently indexed library, and differently encoded books. MQA gives each researcher a different question but the same library and books; they still reach different conclusions because they pull different books.

**Limitation.** In MHA, a syntax head learns $W_K^{\text{syntax}}, W_V^{\text{syntax}} \in \mathbb{R}^{D \times d}$ and a semantic head learns $W_K^{\text{semantic}}, W_V^{\text{semantic}} \in \mathbb{R}^{D \times d}$, so the same word is literally represented differently per head. ==MQA keeps specialization only through $Q$ and attention patterns, and gives up **head-specific K/V subspaces**. The single K/V must be rich enough to serve every head.==

### 5.3 Grouped-Query Attention

==**GQA** is the compromise between MHA and MQA: let groups of query heads share one K/V pair. With 32 query heads: MHA $= 32Q, 32K, 32V$; MQA $= 32Q, 1K, 1V$; GQA might use $32Q, 8K, 8V$ (each K/V shared by 4 query heads):==

$$
\underbrace{Q^{(1)},Q^{(2)},Q^{(3)},Q^{(4)}}_{\text{group 1}} \to K^{(1)},V^{(1)},\qquad \underbrace{Q^{(5)},\dots,Q^{(8)}}_{\text{group 2}} \to K^{(2)},V^{(2)},\ \dots
$$

Related heads (syntax-oriented, semantic-oriented, lexical-oriented) can keep somewhat different K/V, while the cache still shrinks 4×. ==GQA often keeps most of MHA's quality with much of MQA's inference speed, which is why large LLMs (large language models) use it.==

- **MHA:** every head gets its own worldview. Best flexibility, biggest cache.
- **MQA:** every head asks its own question of one shared worldview. Smallest cache, least flexibility.
- **GQA:** groups of related heads share a worldview. Middle ground.

Toy GQA: $h_{\text{kv}} = 2$ (so $h / h_{\text{kv}} = 2$ query heads per group); query heads 1 and 2 use group 1, and query heads 3 and 4 use group 2. Each group $g \in \{1, 2\}$ computes its own $\vec k_4^{(g)\top} = \vec x_4^\top W_K^{(g)}$ and $\vec v_4^{(g)\top} = \vec x_4^\top W_V^{(g)}$ using $W_K^{(g)}, W_V^{(g)} \in \mathbb{R}^{8\times 2}$, giving caches $K^{(1)}, K^{(2)}, V^{(1)}, V^{(2)} \in \mathbb{R}^{4\times 2}$. Heads 1 and 2 score against $K^{(1)}$ and mix $V^{(1)}$; heads 3 and 4 use $K^{(2)}$ and $V^{(2)}$. We still get four 2-dimensional head outputs $\vec o_4^{(a)} \in \mathbb{R}^2$, concatenated into $\mathbb{R}^8$ and projected by $W_O \in \mathbb{R}^{8 \times 8}$ as before.

![[02 - Attachments/L06_mha_mqa_gqa.png|700]]

*MHA: each query head $\vec q^{(a)}$ has its own $\vec k^{(a)}, \vec v^{(a)}$. MQA: all 8 query heads share one $\vec k$ and $\vec v$. GQA ($h = 8$, $h_{\text{kv}} = 2$): heads 1–4 share $\vec k^{(1)}, \vec v^{(1)}$, and heads 5–8 share $\vec k^{(2)}, \vec v^{(2)}$. Per-head width $d = D/h$ is the same in all three.*

### 5.4 Dimensions and savings

==The **head size does not change**; only the number of K/V heads does. With $D = 4096$, $h = 32$: $d = 128$.==

| | $Q$ (per token) | $K$ (per token) | $V$ (per token) | Example ($D = 4096$, $h = 32$, $d = 128$) |
|---|---|---|---|---|
| MHA | ==$h\times d$== | ==$h\times d$== | ==$h\times d$== | ==$K: 32\times 128$== |
| GQA | ==$h\times d$== | ==$h_{\text{kv}}\times d$== | ==$h_{\text{kv}}\times d$== | ==$K: 8\times 128$== |
| MQA | ==$h\times d$== | ==$1\times d$== | ==$1\times d$== | ==$K: 1\times 128$== |

==So in MQA the shared K/V per token have dimension $d$, **not** $D$: per token the projected sizes are $Q: D$ ($= hd$), $K: d$, and $V: d$.==

**Q: If MQA's value is only 128-dimensional, how does the output get back to $D = 4096$?** ==All 32 query heads attend to the same $V \in \mathbb{R}^{t \times 128}$ with different weights, so each head $a \in \{1, \dots, 32\}$ produces its own $\vec o^{(a)} \in \mathbb{R}^{128}$. Concatenating gives $\vec o^{(1)} \parallel \dots \parallel \vec o^{(32)} \in \mathbb{R}^{4096}$ (since $32 \times 128 = 4096$). MQA shrinks what is **stored** as K/V, not the number or width of head outputs.==

==**Cache size** (scalars per layer per sequence):==

$$
\text{MHA: } 2thd = 2tD \qquad \text{GQA: } 2th_{\text{kv}}d \qquad \text{MQA: } 2td
$$

For batch size $B$, $L$ layers, and $b_{\text{elem}}$ bytes per scalar, GQA stores $2 B L t h_{\text{kv}} d\, b_{\text{elem}}$ bytes ($2 L h_{\text{kv}} d\, b_{\text{elem}}$ bytes/token per sequence), reducing KV cache storage and decode-time KV read bandwidth by the factor $h / h_{\text{kv}}$ relative to MHA (with MHA at $h_{\text{kv}} = h$ and MQA at $h_{\text{kv}} = 1$). ==Toy ($t=4, h=4, d=2$): MHA uses 64 scalars, GQA ($h_{\text{kv}}=2$) uses 32 scalars, and MQA uses 16 scalars per layer.==

**Exact per-new-token work** (one K head: $(1\times8)(8\times2) = 16$ mults):

| Quantity | MHA | MQA | GQA |
|---|---|---|---|
| Query heads | 4 | 4 | 4 |
| KV heads | 4 | 1 | 2 |
| Cached K/V numbers | ==64== | ==16== | ==32== |
| Q-projection mults | 64 | 64 | 64 |
| K-projection mults | ==64== | ==16== | ==32== |
| V-projection mults | ==64== | ==16== | ==32== |
| Output-projection mults | 64 | 64 | 64 |
| **Total projection** | ==**256**== | ==**160**== | ==**192**== |
| Score mults | ==32== | ==32== | ==32== |
| Value-mixing mults | ==32== | ==32== | ==32== |

==Projection multiplications per new token equal $\underbrace{D^2}_{Q} + \underbrace{Dh_{\text{kv}}d}_{K} + \underbrace{Dh_{\text{kv}}d}_{V} + \underbrace{D^2}_{W_O}$ (roughly twice this in FLOPs including additions).== ==Scores still need $h \times t \times d = tD$ multiplications (and value mixing needs another $tD$ multiplications), since every query head still attends. All three keep the asymptotic bound $O(D^2 + tD)$.== ==K/V sharing changes **constants, memory and flexibility**: it cuts K/V projection work, cache storage, and cache traffic (if the kernel exploits sharing). It does not remove per-query-head computation.==

---

## 6. FlashAttention

KV cache and MQA/GQA shrink what decoding stores and recomputes. The remaining cost is the full $n\times n$ attention in training and prefill.

### 6.1 The real bottleneck: memory traffic

==For $n$ tokens, $Q,K,V \in \mathbb{R}^{n\times d}$ but $S, A \in \mathbb{R}^{n\times n}$.== The first instinct, "attention is slow because $n^2$ arithmetic is expensive", is true but incomplete. ==**On GPUs (graphics processing units), moving these huge matrices through memory can matter as much as the arithmetic.**==

==The GPU memory hierarchy runs from registers, to L1/shared SRAM (static random-access memory, the small fast on-chip memory), to L2 cache, and finally to HBM (high-bandwidth memory, the GPU's large main memory). Moving down this hierarchy, capacity grows and access gets slower.== Analogy: an ==**SM** (Streaming Multiprocessor, one compute block of an NVIDIA GPU)== is a worker station, **SRAM** is a tiny desk beside it, **HBM** is a huge warehouse.

- ==**VRAM** (video RAM, i.e. GPU memory) is the GPU's main off-chip memory.== ==**HBM** (High Bandwidth Memory) is one kind of VRAM ($\text{HBM} \subset \text{VRAM}$)==; some GPUs use ==GDDR6/6X (graphics DDR memory: cheaper, with lower bandwidth than HBM)== instead (H100: HBM; RTX 4090: GDDR6X).
- ==**SRAM** = Static RAM.== On NVIDIA GPUs it is the ==unified per-SM pool that implements L1 cache and programmer-controlled shared memory==. L2 is on-chip too, but much larger and shared by the whole GPU.

| GPU | Main memory | L1/shared SRAM per SM | Max shared per SM | L2 |
|---|---|---|---|---|
| A100 | 80 GB HBM2e | 192 KB | 164 KB | 40 MB |
| H100 SXM | 80 GB HBM3 | 256 KB | 228 KB | 50 MB |
| H200 | 141 GB HBM3e | ~256 KB | 228 KB | 50 MB |
| B200 | 180 GB HBM3e | 256 KB | 228 KB | 126 MB |
| RTX 4090 | 24 GB GDDR6X | 128 KB | configurable | 72 MB |

==H100: using binary units ($1\,\text{GiB} = 1024^2\,\text{KiB}$), $80\,\text{GiB} / 256\,\text{KiB} = 80\times 1024\times 1024/256 = 327{,}680\times$ more capacity in HBM than in one SM's SRAM (or $312{,}500\times$ in decimal GB/KB), while SRAM is far faster and sits directly beside the arithmetic units.== ==A full $n\times n$ matrix cannot fit in SRAM, so FlashAttention loads small tiles from HBM into SRAM, computes the tile scores $Q_{\text{tile}}K_{\text{tile}}^\top / \sqrt{d}$, applies online softmax to update the output tile $O_{\text{tile}}$, and moves to the next tile.==

==**Standard attention** computes $QK^\top$, writes the huge $n \times n$ score matrix $S$ to HBM, reads $S$ back to compute the softmax, writes the huge $n \times n$ weight matrix $A$ to HBM, and reads $A$ again to multiply by $V$.== Huge intermediates keep moving between warehouse and workers.

![[02 - Attachments/L06_flashattention.png|700]]

*Left: standard attention writes and reads the $n\times n$ score and softmax matrices in HBM. Right: FlashAttention streams $Q$, $K$, and $V$ tiles into SRAM, computes partial scores, updates a running maximum and sum (online softmax), accumulates the output, and never materializes the $n\times n$ matrix. It produces the same exact result with far less HBM traffic, while still performing $O(n^2 d)$ arithmetic per head.*

### 6.2 Tiling

==**Never materialize the complete $n\times n$ matrix in HBM.** Split $Q \in \mathbb{R}^{n \times d}$ into row blocks $Q_i \in \mathbb{R}^{B_r \times d}$ and $K, V \in \mathbb{R}^{n \times d}$ into row blocks $K_j, V_j \in \mathbb{R}^{B_c \times d}$ small enough for SRAM (chosen so that $Q_i, K_j, V_j$, the score tile, and the running output block fit inside the on-chip SRAM capacity $C_{\text{SRAM}}$), compute the scaled tile $S_{ij} = Q_i K_j^\top / \sqrt{d} \in \mathbb{R}^{B_r \times B_c}$, use it at once to update the softmax statistics and output block, and then discard $S_{ij}$:==

$$
\text{compute all} \to \text{store all} \to \text{reload all} \quad\Longrightarrow\quad \text{load tile} \to \text{compute} \to \text{consume} \to \text{discard}
$$

This is what ==**IO (input/output, i.e. memory reads and writes)-aware attention**== means.

### 6.3 Online softmax

Fix one query position $i \in \{1, \dots, n\}$ with scaled scores $s_{ij} = \vec q_i^\top \vec k_j / \sqrt{d} \in \mathbb{R}$ and value vectors $\vec v_j \in \mathbb{R}^d$ for $j = 1, \dots, n$. ==**The obstacle:** each attention weight $a_{ij} = e^{s_{ij}} / \sum_{r=1}^{n} e^{s_{ir}}$ needs every score in row $i$.== How can block 1 be finalized before later key blocks are seen?

==**The fix:** the denominator $Z_i = \sum_{r=1}^{n} e^{s_{ir}} > 0$ does not depend on the summation index $j$, so pull it out:==

$$
\vec o_i = \sum_{j=1}^{n} \frac{e^{s_{ij}}}{\sum_{r=1}^{n} e^{s_{ir}}}\vec v_j = \frac{1}{Z_i}\sum_{j=1}^{n} e^{s_{ij}}\vec v_j = \frac{\vec{\mathcal{A}}_i}{Z_i} \in \mathbb{R}^d,\qquad \vec{\mathcal{A}}_i = \sum_{j=1}^{n} e^{s_{ij}}\vec v_j \in \mathbb{R}^d,\quad Z_i = \sum_{r=1}^{n} e^{s_{ir}} > 0
$$

*Notation made precise:* the slides drop the query index $i$, sum over $i$ for keys, and write capital $O$ for the output vector; here $i$ always indexes the query and $j$ indexes the key/value, so $\vec o_i, \vec{\mathcal{A}}_i \in \mathbb{R}^d$ are vectors (and scalars when $d = 1$) while $Z_i \in \mathbb{R}_{>0}$ is a scalar.

==Both numerator and denominator are **sums**, and sums split across disjoint key blocks: $\vec{\mathcal{A}}_i = \vec{\mathcal{A}}_{i,1} + \vec{\mathcal{A}}_{i,2}$ and $Z_i = Z_{i,1} + Z_{i,2}$, so==

$$
\boxed{\vec o_i = \frac{\vec{\mathcal{A}}_{i,1} + \vec{\mathcal{A}}_{i,2}}{Z_{i,1} + Z_{i,2}}}
$$

which is exactly the all-at-once result. ==**Softmax probabilities are not accumulated; the unnormalized numerator and denominator are.** That is why online softmax is exact, not approximate.==

Mental model. Wrong: "compute a partial softmax, apply it to $V$, and hope to fix it later." Right: keep a running weighted average plus enough information (how much unnormalized mass supports it) to renormalize when new scores arrive: ==$\vec o_{\text{merged}} = w_{\text{old}}\,\vec o_{\text{old}} + w_{\text{block}}\,\vec o_{\text{block}}$ with $w_{\text{old}} = \frac{Z_{\text{old}}}{Z_{\text{old}} + Z_{\text{block}}}$, $w_{\text{block}} = \frac{Z_{\text{block}}}{Z_{\text{old}} + Z_{\text{block}}}$, so $w_{\text{old}} + w_{\text{block}} = 1$== (since $\frac{\vec{\mathcal{A}}_{\text{old}} + \vec{\mathcal{A}}_{\text{block}}}{Z_{\text{old}} + Z_{\text{block}}} = \frac{Z_{\text{old}}}{Z_{\text{old}} + Z_{\text{block}}}\frac{\vec{\mathcal{A}}_{\text{old}}}{Z_{\text{old}}} + \frac{Z_{\text{block}}}{Z_{\text{old}} + Z_{\text{block}}}\frac{\vec{\mathcal{A}}_{\text{block}}}{Z_{\text{block}}}$). *Notation made precise:* the slide writes $\alpha, \beta$ for these convex weights; here they are $w_{\text{old}}, w_{\text{block}}$ so $\beta_{\text{old}}, \beta_{\text{new}}$ below stand uniquely for the max-rescaling factors. Old contributions are reweighted exactly without storing old scores.

**Concrete scalar example ($d = 1$).** ==Scores $[2, 1, 4, 3]$, scalar values $[10, 20, 30, 40]$.== Block 1 $= [2, 1]$: local softmax $[0.7311, 0.2689]$. FlashAttention does **not** say token 1 gets 73.1% of the final attention. ==It keeps $Z_1 = e^2 + e^1$ and $\mathcal{A}_1 = 10e^2 + 20e^1$, i.e. the block's unnormalized attention **mass** and numerator, not just its internal proportions. Block 2 $= [4, 3]$: $Z_2 = e^4 + e^3$, $\mathcal{A}_2 = 30e^4 + 40e^3$.== Then

$$
o = \frac{10e^2 + 20e^1 + 30e^4 + 40e^3}{e^2 + e^1 + e^4 + e^3} \approx 30.31
$$

which is the ordinary full softmax output. What happened to 73.1% and 26.9%? The full softmax is $[0.0871, 0.0321, 0.6439, 0.2369]$. Inside block 1, $0.0871/(0.0871+0.0321) \approx 0.731$ and $0.0321/0.1192 \approx 0.269$: the ratio $e^2/e^1 = e$ was right all along. What was unknown was the **block's share** of total mass, $0.0871 + 0.0321 = 11.92\%$, so the final weights are $11.92\% \times 73.1\% \approx 8.71\%$ and $11.92\% \times 26.9\% \approx 3.21\%$. Because $\sum_{j} e^{s_j} v_j$ is accumulated instead of committed probabilities, the values get rescaled into exactly the right proportions.

==**Numerical stability.** Large $e^{s_{ij}}$ can overflow floating-point range, so stable softmax uses $a_{ij} = e^{s_{ij} - m_i} / \sum_{r=1}^{n} e^{s_{ir} - m_i}$ with $m_i = \max_{1 \le r \le n} s_{ir}$ (equal to plain softmax because multiplying numerator and denominator by $e^{-m_i} > 0$ cancels).== FlashAttention tracks $m_i$ online. ==If a later block raises the maximum from $m_{\text{old}}$ to $m'$, old accumulators are rescaled by $e^{m_{\text{old}} - m'} \le 1$; no old scores are revisited. **Blockwise $\vec{\mathcal{A}}_i, Z_i$ accumulation gives exactness; the running maximum gives numerical safety.**==

==Per query $i$, over the set $\mathcal{J} \subseteq \{1, \dots, n\}$ of key positions seen so far, maintain a scalar maximum $m_i \in \mathbb{R}$, scalar denominator $\ell_i \in \mathbb{R}_{>0}$, and accumulator vector $\vec u_i \in \mathbb{R}^d$ (component $c \in \{1, \dots, d\}$):==

$$
m_i = \max_{j \in \mathcal{J}} s_{ij},\qquad \ell_i = \sum_{j \in \mathcal{J}} e^{s_{ij} - m_i},\qquad \vec u_i = \sum_{j \in \mathcal{J}} e^{s_{ij} - m_i}\vec v_j \quad \left(\text{entry } u_{ic} = \sum_{j \in \mathcal{J}} e^{s_{ij} - m_i}v_{jc}\right)
$$

==Merging an old block $(m_{\text{old}}, \ell_{\text{old}}, \vec u_{\text{old}})$ and a new block $(m_{\text{new}}, \ell_{\text{new}}, \vec u_{\text{new}})$ for query $i$: let $m' = \max(m_{\text{old}}, m_{\text{new}})$, $\beta_{\text{old}} = e^{m_{\text{old}} - m'} \in (0, 1]$, and $\beta_{\text{new}} = e^{m_{\text{new}} - m'} \in (0, 1]$, then==

$$
\ell' = \beta_{\text{old}}\ell_{\text{old}} + \beta_{\text{new}}\ell_{\text{new}},\qquad \vec u' = \beta_{\text{old}}\vec u_{\text{old}} + \beta_{\text{new}}\vec u_{\text{new}} \quad (u_c' = \beta_{\text{old}}u_{\text{old},c} + \beta_{\text{new}}u_{\text{new},c}),\qquad \vec o_i = \frac{\vec u_i}{\ell_i} \quad \left(o_{ic} = \frac{u_{ic}}{\ell_i}\right)
$$

==The rescale works because $e^{s_{ij} - m_{\text{old}}} \cdot e^{m_{\text{old}} - m'} = e^{s_{ij} - m'}$ (and likewise for $m_{\text{new}}$): both blocks are shifted to the same maximum $m'$, with every exponent $\le 0$. Only $m_i$, $\ell_i$, and $\vec u_i$ are kept per query, never individual attention weights.==

### 6.4 Worked tiled example

Back to prefill/training: all four positions of "The cat sat on" together, one head, $d = 2$. With $\tfrac{1}{\sqrt2}QK^\top$ and

$$
Q = \sqrt{2}\begin{bmatrix}1&0\\0&1\\1&1\\1&0\end{bmatrix} \in \mathbb{R}^{4\times 2},\quad K = \begin{bmatrix}1&0\\2&1\\3&0\\4&1\end{bmatrix} \in \mathbb{R}^{4\times 2},\quad V = \begin{bmatrix}1&0\\0&1\\1&1\\2&1\end{bmatrix} \in \mathbb{R}^{4\times 2}
\quad\Rightarrow\quad S_{\text{masked}} = \frac{1}{\sqrt{2}}QK^\top + M = \begin{bmatrix}1&-\infty&-\infty&-\infty\\0&1&-\infty&-\infty\\1&3&3&-\infty\\1&2&3&4\end{bmatrix}
$$

> [!note] Reconstructed $Q$
> The $Q$ entries were not legible in the text extraction; this $Q$ is back-solved from the slide's score matrix and reproduces it exactly.

Goal: produce the same $4\times 2$ output without storing the $4\times 4$ matrices $S$ or $A$ (in general $n\times n$ per head). Use $2\times 2$ tiles ($B_r = B_c = 2$).

**Tile (queries 1–2, keys 1–2).** The scaled score tile is $\begin{bmatrix}1&2\\0&1\end{bmatrix}$, and applying the causal mask yields $\begin{bmatrix}1&-\infty\\0&1\end{bmatrix}$. The row maxima are $m_1 = 1$ and $m_2 = 1$; shifting by each row maximum and exponentiating produces the unnormalized weights $\begin{bmatrix}1&0\\e^{-1}&1\end{bmatrix}$. Multiplying by $V_{1:2} = I_2$ gives accumulator rows $\vec u_1^\top = [1, 0]$ and $\vec u_2^\top = [e^{-1}, 1]$, with denominators $\ell_1 = 1$ and $\ell_2 = 1 + e^{-1}$. ==The tile (queries 1–2, keys 3–4) is fully masked and **skipped**.== Dividing by $\ell_1$ and $\ell_2$ yields the finished output rows $\vec o_1^\top = [1, 0]$ and $\vec o_2^\top = [e^{-1}, 1]/(1+e^{-1}) \approx [0.2689, 0.7311]$.

**Tile (queries 3–4, keys 1–2).** The score tile is $\begin{bmatrix}1&3\\1&2\end{bmatrix}$, and all entries are causally allowed. The row maxima are $m_3 = 3$ and $m_4 = 2$; shifting and exponentiating yields $\begin{bmatrix}e^{-2}&1\\e^{-1}&1\end{bmatrix}$, and multiplying by $V_{1:2} = I_2$ gives the same matrix as the accumulator rows $\vec u_3^\top, \vec u_4^\top$:

| Query $i$ | $m_i$ | $\ell_i$ | $u_{i1}$ | $u_{i2}$ |
|---|---|---|---|---|
| 3 | 3 | $1 + e^{-2}$ | $e^{-2}$ | 1 |
| 4 | 2 | $1 + e^{-1}$ | $e^{-1}$ | 1 |

These two queries are incomplete because they can still attend to keys 3 and 4; keep their $(m_i, \ell_i, \vec u_i)$ state and discard the score tile.

**Tile (queries 3–4, keys 3–4).** The score tile is $\begin{bmatrix}3&5\\3&4\end{bmatrix}$, and masking position $(3, 4)$ gives $\begin{bmatrix}3&-\infty\\3&4\end{bmatrix}$. The new block maxima are $m_{\text{new},3} = 3$ and $m_{\text{new},4} = 4$; shifting and exponentiating gives $\begin{bmatrix}1&0\\e^{-1}&1\end{bmatrix}$; multiplying by $V_{3:4} = \begin{bmatrix}1&1\\2&1\end{bmatrix}$ yields new accumulator rows $\vec u_{\text{new},3}^\top = [1, 1]$ and $\vec u_{\text{new},4}^\top = [e^{-1}+2, e^{-1}+1]$, with $\ell_{\text{new},3} = 1$ and $\ell_{\text{new},4} = e^{-1} + 1$.

==**Merge query 3.** The maximum stays $m_3' = 3$, so $\beta_{\text{old}} = \beta_{\text{new}} = 1$: $\ell_3' = 2 + e^{-2}$, $\vec u_3'^\top = [1 + e^{-2},\ 2]$, and $\vec o_3^\top = [1+e^{-2},\ 2]/(2+e^{-2}) \approx [0.5317, 0.9366]$.==

==**Merge query 4.** The maximum rises from $2$ to $m_4' = 4$, so $\beta_{\text{old}} = e^{-2}$ and $\beta_{\text{new}} = 1$. Rescaling the old accumulator gives $e^{-2}[e^{-1}, 1] = [e^{-3}, e^{-2}]$. Adding the new block gives $\vec u_4'^\top = [e^{-3} + e^{-1} + 2,\ e^{-2} + e^{-1} + 1]$ and $\ell_4' = e^{-3} + e^{-2} + e^{-1} + 1$:==

$$
\vec o_4^\top = \left[\frac{e^{-3}+e^{-1}+2}{e^{-3}+e^{-2}+e^{-1}+1},\ \frac{e^{-2}+e^{-1}+1}{e^{-3}+e^{-2}+e^{-1}+1}\right] \approx [1.5568,\ 0.9679]
$$

**Check against ordinary attention:**

$$
A \approx \begin{bmatrix}1&0&0&0\\0.2689&0.7311&0&0\\0.0634&0.4683&0.4683&0\\0.0321&0.0871&0.2369&0.6439\end{bmatrix},\qquad AV \approx \begin{bmatrix}1&0\\0.2689&0.7311\\0.5317&0.9366\\1.5568&0.9679\end{bmatrix}
$$

Matches up to rounding, without ever storing $S$ or $A$.

### 6.5 What it saves and what it does not

In practice score tiles live in fast on-chip memory. ==The kernel (1) loads $Q_i, K_j, V_j$ blocks, (2) computes a score tile, (3) scales and masks, (4) updates per-query $m_i$, $\ell_i$, and $\vec u_i$, (5) discards the tile, and (6) writes finished outputs to HBM.== In training, backprop through softmax needs the attention weights $A$. Storing them would bring back the $n\times n$ matrix FlashAttention avoided, so ==the kernel keeps only the per-row $m_i$ and $\ell_i$ ($O(n)$ scalars per head) and **recomputes the needed tiles in the backward pass**==. ==It does extra arithmetic but far less memory traffic, which is the better trade on a GPU.==

==**Saves:** the $n\times n$ matrix is never materialized in HBM, giving much lower intermediate memory ($O(n)$ instead of $O(n^2)$ per head), far less HBM traffic, better SRAM use, and higher **arithmetic intensity** (FLOPs performed per byte moved)==, so attention is much faster in practice. *(Expanding on this: standard attention performs $\Theta(n^2 + nd)$ HBM scalar accesses per head, whereas tiled FlashAttention with SRAM capacity $C_{\text{SRAM}}$ scalars performs $\Theta(n^2 d^2 / C_{\text{SRAM}})$ HBM accesses per head when $B_r, B_c = \Theta(C_{\text{SRAM}} / d)$.)*

==**Does not solve:** attention arithmetic is still $O(n^2D)$ ($O(n^2d)$ per head).== Every query still meets every allowed key. ==FlashAttention fixes the **implementation (memory) bottleneck, not the quadratic scaling**.==

| Property | Materialized attention | FlashAttention |
|---|---|---|
| Q/K/V and output storage | ==Linear in $n$== | ==Linear in $n$== |
| Full score/weight matrices in GPU main memory | ==$O(hn^2)$ entries== | ==Not materialized== |
| Temporary scores | Potentially full matrices | ==Small tiles== |
| Result | Standard | ==Same, up to floating-point differences== |

==**Where it helps most:** training and prefill, where many queries attend to many keys. Cached single-token decoding already has only one score row ($\vec q_t^\top$ against $K_{1:t}, V_{1:t}$) per head, so there is no large $n\times n$ matrix to avoid. That step is dominated by *reading the KV cache*, which is exactly the traffic MQA/GQA shrink.==

**How the pieces fit:**

| Technique | What it attacks |
|---|---|
| KV cache | ==Keeps earlier K/V rows; only one new query/output row per step== |
| MQA | ==All query heads share one K/V pair, so less to store and read== |
| GQA | ==Query heads share K/V within groups== |
| FlashAttention | ==Score tiles update running outputs; no full attention matrix== |

==They are complementary==: a model can define K/V sharing with GQA, keep K/V in a cache during generation, and run many-query attention with FlashAttention. ==To attack the remaining $O(n^2)$ itself you have to cut the number of interactions: sliding-window/local attention, sparse attention, or different long-sequence architectures.==

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Masked attention | ==$\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$, $M_{ij} = 0$ if $j \le i$, else $-\infty$== ($Q,K \in \mathbb{R}^{n_{\text{dec}}\times d_k}$, $V \in \mathbb{R}^{n_{\text{dec}}\times d_v}$) | [[#1.2 Masked multi-head self-attention\|§1.2]], [[#2.2 Next-token distribution and the causal mask\|§2.2]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.7 The additive mask\|L5 §7.7]] |
| Decoder sub-layers | ==$Y' = \operatorname{LayerNorm}(Y + \operatorname{MaskedMultiHead}(Y))$; $Y'' = \operatorname{LayerNorm}(Y' + \operatorname{CrossMultiHead}(Y', \operatorname{Enc}))$; $Y''' = \operatorname{LayerNorm}(Y'' + \operatorname{FFN}(Y''))$== | [[#1.2 Masked multi-head self-attention\|§1.2]], [[#1.3 Cross-attention (encoder-decoder attention)\|§1.3]], [[#1.4 Feed-forward network and output projection\|§1.4]] |
| FFN | ==$\operatorname{FFN}(\vec y)^\top = \max(\vec 0^\top, \vec y^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top$== ($W_1 \in \mathbb{R}^{D\times d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}}\times D}$) | [[#1.4 Feed-forward network and output projection\|§1.4]] |
| Output projection | ==$\operatorname{Prob} = \operatorname{softmax}(Y_{\text{final}}W_{\text{vocab}} + \vec 1_{n_{\text{dec}}}\vec b_{\text{vocab}}^\top)$==; next-token logits $\vec\lambda_t^\top = \vec r_t^\top W_{\text{vocab}} + \vec b_{\text{vocab}}^\top$ | [[#1.4 Feed-forward network and output projection\|§1.4]], [[#2.2 Next-token distribution and the causal mask\|§2.2]] |
| Autoregressive factorization | ==$p(z_{P+1:P+T}\mid z_{1:P}) = \prod_{s=1}^T p(z_{P+s}\mid z_{1:P+s-1})$== | [[#2.1 Probability of a continuation\|§2.1]] |
| Matmul cost | ==$(a\times b)(b\times c)$: $ac(2b-1)$ FLOPs $= O(abc)$== | [[#3.1 Notation and the matmul cost rule\|§3.1]] |
| Attention layer cost | ==$O(nD^2 + n^2D)$== ($D = d_{\text{model}}$) | [[#3.2 Cost of each stage\|§3.2]], [[#3.3 Total cost, causal masking, cross-attention\|§3.3]] |
| Cross-attention cost | ==$O((t+E)D^2 + tED)$== | [[#3.3 Total cost, causal masking, cross-attention\|§3.3]] |
| Causal pairs | ==$\sum_{i=1}^{n} i = n(n+1)/2$== | [[#3.3 Total cost, causal masking, cross-attention\|§3.3]] |
| Generation, no cache | ==$O\big(\sum_{t=P}^{P+T-1}(tD^2 + t^2D)\big) = O(T^2D^2 + T^3D)$== (fixed $P$) | [[#3.4 Cost of naive generation\|§3.4]] |
| Generation, KV cache | ==$O\big(PD^2 + P^2D + \sum_{t=P+1}^{P+T-1}(D^2 + tD)\big) = O(TD^2 + T^2D)$== (fixed $P$) | [[#4.3 Worked example and cost reduction\|§4.3]] |
| Per-step cost | ==$O(tD^2 + t^2D) \to O(D^2 + tD)$== | [[#4.3 Worked example and cost reduction\|§4.3]] |
| Cached decode step | ==$\vec o_t^\top = \operatorname{softmax}(\vec q_t^\top K_{1:t}^\top/\sqrt{d})\,V_{1:t}$== ($\vec q_t, \vec o_t \in \mathbb{R}^d$, $K_{1:t}, V_{1:t} \in \mathbb{R}^{t\times d}$) | [[#4.2 What to cache (and what not to)\|§4.2]] |
| KV cache size (per layer, per seq) | ==MHA $2thd = 2tD$; GQA $2th_{\text{kv}}d$; MQA $2td$== scalars ($\times B L\, b_{\text{elem}}$ for total bytes) | [[#4.4 Memory cost\|§4.4]], [[#5.4 Dimensions and savings\|§5.4]] |
| Projection mults per new token | ==$D^2 + 2Dh_{\text{kv}}d + D^2$== | [[#5.4 Dimensions and savings\|§5.4]] |
| Head width | ==$d = D/h$ (unchanged in MQA/GQA)== | [[#5.1 Multi-Query Attention\|§5.1]], [[#5.3 Grouped-Query Attention\|§5.3]], [[#5.4 Dimensions and savings\|§5.4]] |
| Softmax as ratio of sums | ==$\vec o_i = \vec{\mathcal{A}}_i / Z_i$, $\vec{\mathcal{A}}_i = \sum_{j=1}^n e^{s_{ij}}\vec v_j$, $Z_i = \sum_{r=1}^n e^{s_{ir}}$== | [[#6.3 Online softmax\|§6.3]] |
| Block merge | ==$\vec o_i = (\vec{\mathcal{A}}_{i,1} + \vec{\mathcal{A}}_{i,2})/(Z_{i,1} + Z_{i,2})$== | [[#6.3 Online softmax\|§6.3]] |
| Stable softmax | ==$a_{ij} = e^{s_{ij} - m_i}/\sum_{r=1}^n e^{s_{ir} - m_i}$, $m_i = \max_{1\le r\le n} s_{ir}$== | [[#6.3 Online softmax\|§6.3]] |
| Online rescale | ==$m' = \max(m_{\text{old}}, m_{\text{new}})$, $\beta_{\text{old}} = e^{m_{\text{old}} - m'}$, $\beta_{\text{new}} = e^{m_{\text{new}} - m'}$, $\ell' = \beta_{\text{old}}\ell_{\text{old}} + \beta_{\text{new}}\ell_{\text{new}}$, $\vec u' = \beta_{\text{old}}\vec u_{\text{old}} + \beta_{\text{new}}\vec u_{\text{new}}$== | [[#6.3 Online softmax\|§6.3]] |
| Arithmetic intensity | ==FLOPs performed / bytes moved== | [[#6.1 The real bottleneck memory traffic\|§6.1]], [[#6.5 What it saves and what it does not\|§6.5]] |

---

## Summary

- **The decoder block ([[#1. The Decoder Block, Formally|§1]])**
  - Three sub-layers, each wrapped in residual and LayerNorm: masked self-attention, cross-attention, and a feed-forward network, then a projection to the vocabulary with softmax, trained with cross-entropy ([[#1.2 Masked multi-head self-attention|§1.2]], [[#1.3 Cross-attention (encoder-decoder attention)|§1.3]], [[#1.4 Feed-forward network and output projection|§1.4]]).
  - The mask has $0$ on and below the diagonal and $-\infty$ above, so masked weights are exactly $0$ and the rest renormalize; cross-attention takes $Q$ from the decoder and $K,V$ from the encoder with no mask.
- **Autoregressive generation ([[#2. Autoregressive Generation|§2]])**
  - By the chain rule the probability of a continuation is a product of next-token probabilities ([[#2.1 Probability of a continuation|§2.1]], [[#2.2 Next-token distribution and the causal mask|§2.2]]).
  - Training is parallel with teacher forcing; inference is sequential, with a prefill over the prompt and then one decode step per token ([[#2.3 Teacher forcing, prefill and decode|§2.3]]).
- **Time complexity ([[#3. Time Complexity of Attention|§3]])**
  - One layer costs $O(nD^2+n^2D)$: projections for the first term, scores and value mixing for the second; the terms cross at $n=D$ ([[#3.1 Notation and the matmul cost rule|§3.1]], [[#3.2 Cost of each stage|§3.2]]).
  - The causal mask keeps $n(n+1)/2$ pairs and does not remove the quadratic; cross-attention costs $O((t+E)D^2+tED)$ ([[#3.3 Total cost, causal masking, cross-attention|§3.3]]).
  - Naive generation recomputes the whole prefix each step and costs $O(T^2D^2+T^3D)$ ([[#3.4 Cost of naive generation|§3.4]]).
- **KV cache ([[#4. KV Cache|§4]])**
  - Under a causal mask earlier keys and values never change, by induction over layers, so they are computed once and stored ([[#4.1 Why old K and V never change|§4.1]]).
  - Cache keys and values, never old queries or attention weights; it is an inference optimization ([[#4.2 What to cache (and what not to)|§4.2]]).
  - Generation drops to $O(TD^2+T^2D)$; the toy example goes from 9 to 4 projected rows and from 29 to 11 score entries ([[#4.3 Worked example and cost reduction|§4.3]]).
  - The cost is memory: $2thd=2tD$ scalars per layer per sequence ($2 B L t D\, b_{\text{elem}}$ bytes across batch size $B$ and $L$ layers), which every new query must read ([[#4.4 Memory cost|§4.4]]).
- **MQA and GQA ([[#5. MQA and GQA|§5]])**
  - MQA keeps $h$ query heads but shares one key and value (cache $2td$); the shared projections are trained that way, not obtained by deleting heads ([[#5.1 Multi-Query Attention|§5.1]]).
  - Heads still specialize through different queries, but lose head-specific K/V subspaces ([[#5.2 How heads still specialize|§5.2]]).
  - GQA shares one K/V pair per group of query heads (cache $2th_{\text{kv}}d$ scalars per layer per sequence), keeping most of MHA's quality ([[#5.3 Grouped-Query Attention|§5.3]]).
  - Head width $d=D/h$ is unchanged; concatenated outputs still have width $D$, and the bound stays $O(D^2+tD)$ ([[#5.4 Dimensions and savings|§5.4]]).
- **FlashAttention ([[#6. FlashAttention|§6]])**
  - The bottleneck is moving the $n\times n$ matrices between HBM and SRAM, not only arithmetic ([[#6.1 The real bottleneck memory traffic|§6.1]]).
  - Tiling loads a tile, computes, consumes and discards, never materializing the full matrix ([[#6.2 Tiling|§6.2]]).
  - Online softmax keeps a running max, sum and accumulator, accumulating numerator and denominator rather than probabilities, so it is exact ([[#6.3 Online softmax|§6.3]], [[#6.4 Worked tiled example|§6.4]]).
  - It saves memory and HBM traffic, not the $O(n^2D)$ arithmetic, and helps most in training and prefill; it is complementary to the KV cache and GQA ([[#6.5 What it saves and what it does not|§6.5]]).
