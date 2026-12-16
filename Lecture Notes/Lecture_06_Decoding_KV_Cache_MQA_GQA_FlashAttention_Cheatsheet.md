---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[003-Attention-2.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention]] · ← [[Lecture_05_Attention_and_Multi_Head_Attention_Cheatsheet]] · → [[Lecture_07_Residuals_and_Normalization_Cheatsheet]]
Merged into: [[Lectures_05-07_The_Transformer_Block_Cheatsheet]]
%% nav:end %%

# Lecture 6 — Decoding, Attention Cost, KV Cache, MQA/GQA and FlashAttention (Cheatsheet)

*Final-exam review sheet for [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention|Lecture 6]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. The Decoder Block, Formally (1.1 extras from the original paper, 1.2 masked multi-head self-attention, 1.3 cross-attention, 1.4 feed-forward network and output projection)
- 2. Autoregressive Generation (2.1 probability of a continuation, 2.2 next-token distribution and causal mask, 2.3 teacher forcing, prefill and decode)
- 3. Time Complexity of Attention (3.1 notation and matmul rule, 3.2 cost of each stage, 3.3 total cost, causal masking, cross-attention, 3.4 cost of naive generation)
- 4. KV Cache (4.1 why old K and V never change, 4.2 what to cache, 4.3 worked example and cost reduction, 4.4 memory cost)
- 5. MQA and GQA (5.1 multi-query attention, 5.2 how heads still specialize, 5.3 grouped-query attention, 5.4 dimensions and savings)
- 6. FlashAttention (6.1 memory traffic, 6.2 tiling, 6.3 online softmax, 6.4 worked tiled example, 6.5 what it saves and what it does not)

## Concept Map

![[CS5326_L06_concept_map.svg|850]]

*A chain of bottlenecks: decoder block, one token at a time, cubic naive cost, KV cache, cache reads shrunk by MQA and GQA, and the remaining $n\times n$ matrix attacked by FlashAttention.*

---

## 1. The Decoder Block, Formally
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1. The Decoder Block, Formally|§1]]*

### 1.1 A few extras from the original paper
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.1 A few extras from the original paper|§1.1]]*

- Original Transformer: vocabulary of about $37{,}000$ tokens; normalized often; feed-forward network (FFN) inside every encoder and decoder block for more parameters.
- A decoder block (repeated $L = 6$ times; $N = 6$ in the paper) has three sub-layers, each wrapped in residual plus LayerNorm (layer normalization).
- $Y \in \mathbb{R}^{n_{\text{dec}} \times D}$ decoder input (shifted target embeddings plus positional encodings); $\operatorname{Enc} \in \mathbb{R}^{n_{\text{enc}} \times D}$ final encoder output.
- Symbols: $D = d_{\text{model}}$, $h$ query heads, $h_{\text{kv}}$ key/value heads (divides $h$), $d = d_k = d_v = D/h$, $L$ layers, $|\mathcal{V}|$ vocabulary size.

### 1.2 Masked multi-head self-attention
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.2 Masked multi-head self-attention|§1.2]]*

$$Q = YW_Q,\ K = YW_K,\ V = YW_V,\qquad \operatorname{MaskedAttn}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V,\qquad Y' = \operatorname{LayerNorm}\big(Y + \operatorname{MaskedMultiHead}(Y)\big)$$

- $M \in \{0,-\infty\}^{n_{\text{dec}}\times n_{\text{dec}}}$ added to scores before softmax; $W_Q, W_K \in \mathbb{R}^{D\times d_k}$, $W_V \in \mathbb{R}^{D\times d_v}$, $W_O \in \mathbb{R}^{hd_v\times D}$; $Y' \in \mathbb{R}^{n_{\text{dec}}\times D}$.
- Position $i$ may only attend to positions $1,\dots,i$; $M$ has $0$ on and below the diagonal and $-\infty$ above.

$$\operatorname{softmax}(\vec s)_j = \frac{e^{s_j}}{\sum_{r=1}^T e^{s_r}},\quad e^{-\infty} = 0\ \Rightarrow\ \text{masked weight} = 0,\ \text{denominator} \ge e^{s_i} > 0$$

- The remaining weights renormalize to sum to 1 among positions $1,\dots,i$; without the mask the model would cheat in training by reading the answer.

### 1.3 Cross-attention (encoder-decoder attention)
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.3 Cross-attention (encoder-decoder attention)|§1.3]]*

$$Q = Y'W_Q,\ K_{\text{enc}} = \operatorname{Enc}W_K,\ V_{\text{enc}} = \operatorname{Enc}W_V,\qquad Y'' = \operatorname{LayerNorm}\big(Y' + \operatorname{CrossMultiHead}(Y',\operatorname{Enc})\big)$$

- Queries from the decoder, keys and values from the encoder; score matrix $QK_{\text{enc}}^\top \in \mathbb{R}^{n_{\text{dec}}\times n_{\text{enc}}}$; output $\in \mathbb{R}^{n_{\text{dec}}\times D}$.
- No mask is needed (the whole source is known); it aligns output with input (Urdu word for "cat" attends to "cat").

### 1.4 Feed-forward network and output projection
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.4 Feed-forward network and output projection|§1.4]]*

$$\operatorname{FFN}(\vec y)^\top = \max(\vec 0^\top,\ \vec y^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top,\qquad Y''' = \operatorname{LayerNorm}\big(Y'' + \operatorname{FFN}(Y'')\big)$$

$$\operatorname{Logits} = Y_{\text{final}}W_{\text{vocab}} + \vec 1_{n_{\text{dec}}}\vec b_{\text{vocab}}^\top \in \mathbb{R}^{n_{\text{dec}}\times|\mathcal{V}|},\qquad \operatorname{Prob} = \operatorname{softmax}(\operatorname{Logits})$$

- $\vec y \in \mathbb{R}^D$, $W_1 \in \mathbb{R}^{D\times d_{\text{ff}}}$, $\vec b_1 \in \mathbb{R}^{d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}}\times D}$, $\vec b_2 \in \mathbb{R}^D$; FFN is position-wise (each token independently).
- $W_{\text{vocab}} \in \mathbb{R}^{D\times|\mathcal{V}|}$, $\vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal{V}|}$; each row of $\operatorname{Prob}$ sums to $1$.
- Training maximizes the probability of the correct next token with cross-entropy.
- $W_{\text{vocab}}$ is usually tied to the transposed token-embedding matrix: $W_{\text{vocab}} = E_{\text{tok}}^\top$, $E_{\text{tok}} \in \mathbb{R}^{|\mathcal{V}|\times D}$.

---

## 2. Autoregressive Generation
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2. Autoregressive Generation|§2]]*

### 2.1 Probability of a continuation
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.1 Probability of a continuation|§2.1]]*

$$p(z_{P+1},\dots,z_{P+T}\mid z_1,\dots,z_P) = \prod_{s=1}^{T} p(z_{P+s}\mid z_1,\dots,z_{P+s-1})$$

- $z_i \in \mathcal{V}$ token at position $i$, prompt length $P \ge 1$, $T \ge 1$ generated tokens (chain rule of probability).

### 2.2 Next-token distribution and the causal mask
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.2 Next-token distribution and the causal mask|§2.2]]*

$$\vec\lambda_t^\top = \vec r_t^\top W_{\text{vocab}} + \vec b_{\text{vocab}}^\top,\qquad p(z_{t+1} = \cdot\mid z_1,\dots,z_t) = \operatorname{softmax}(\vec\lambda_t) \in (0,1)^{|\mathcal{V}|},\qquad M_{ij} = \begin{cases}0 & j \le i\\ -\infty & j > i\end{cases}$$

- $\vec r_t \in \mathbb{R}^D$ final-layer representation at the last position of a length-$t$ prefix; $\vec\lambda_t \in \mathbb{R}^{|\mathcal{V}|}$ logits (one score per vocabulary token).
- Pick a token by $\arg\max_{w\in\mathcal{V}} p(z_{t+1} = w\mid z_1,\dots,z_t)$ or by sampling, append, repeat.

### 2.3 Teacher forcing, prefill and decode
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.3 Teacher forcing, prefill and decode|§2.3]]*

- Common error: training is not sequential like generation; it is parallel, because the full target is known and every position is predicted in one forward pass, with the mask hiding what would be unavailable (feeding ground-truth previous tokens as input is teacher forcing).
- Common error: inference cannot be parallel too; it is sequential, because the next input depends on the prediction just made.

- Prefill: process the whole prompt at once (many query positions); last position gives the first generated token's distribution.
- Decode: one new query position per layer per step.
- Naive implementation reruns the whole growing prefix each step.

---

## 3. Time Complexity of Attention
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3. Time Complexity of Attention|§3]]*

### 3.1 Notation and the matmul cost rule
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.1 Notation and the matmul cost rule|§3.1]]*

- $n$ tokens processed; $D = d_{\text{model}}$; $h$ query heads; $d = D/h$; $X \in \mathbb{R}^{n\times D}$; $Q,K,V \in \mathbb{R}^{n\times d}$; $S, A \in \mathbb{R}^{n\times n}$ scores and weights; $O \in \mathbb{R}^{n\times d}$, $Y \in \mathbb{R}^{n\times D}$.
- Two costs: projection cost ($Q,K,V$ and $W_O \in \mathbb{R}^{D\times D}$) and attention interaction cost (scores and value mixing).
- Per layer, per sequence ($B = 1$), dense matmul; multiply by $B\cdot L$ for batch size $B$ and $L$ layers; parallel hardware changes wall-clock time, not the counted arithmetic.

$$U \in \mathbb{R}^{a\times b},\ W \in \mathbb{R}^{b\times c}:\quad UW \in \mathbb{R}^{a\times c}\ \text{costs}\ ac(2b-1) \approx 2abc\ \text{FLOPs (floating-point operations)} = O(abc)$$

- Example: $(3\times4)(4\times5)$ gives 15 entries times 7 FLOPs $= 105$ FLOPs; slide matrix $C_{11} = 1(1)+2(6)+3(11)+4(16) = 110$.
- Toy model: $D = 8$, $h = 4$, $d = 2$, prompt "The cat" ($P = 2$), generate "sat", "on", "the" ($T = 3$); counts exclude FFN and vocabulary projection.

### 3.2 Cost of each stage
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.2 Cost of each stage|§3.2]]*

- Projections: one head $(n\times D)(D\times d) \Rightarrow O(nDd)$; across heads ($hd = D$) $O(nD^2)$; $Q,K,V$ together are $3\times$ that, still $O(nD^2)$; output projection $(n\times D)(D\times D) \Rightarrow O(nD^2)$.
- Example: query projection over $n = 3$ tokens is $3\times8\times2 = 48$ multiplications per head ($192$ across 4 heads).
- Scores $QK^\top$: $(n\times d)(d\times n) \Rightarrow O(n^2d)$ per head, $O(n^2D)$ across heads; scaling adds only $O(n^2)$.
- Softmax: $O(n^2)$ per head, $O(hn^2)$ total, absorbed by $O(n^2D)$ since $d \ge 1$.
- Value mixing $AV$: $(n\times n)(n\times d) \Rightarrow O(n^2d)$ per head, $O(n^2D)$ total.
- Causal mask with $n = 3$: first row of $A$ is $[1,0,0]$; $o_{31} = a_{31}v_{11}+a_{32}v_{21}+a_{33}v_{31}$.
- The causal mask still costs $O(n^2)$, because the allowed pairs number $\sum_{i=1}^n i = n(n+1)/2 \approx n^2/2$, a constant factor $2$ at best.
- Computing the full matrix and then masking saves nothing, because all pairs are computed anyway.

### 3.3 Total cost, causal masking, cross-attention
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.3 Total cost, causal masking, cross-attention|§3.3]]*

| Operation | Cost (all heads) |
|---|---|
| Q/K/V projections | $O(nD^2)$ |
| Query-key scores | $O(n^2D)$ |
| Softmax | $O(hn^2)$ |
| Weighted value sums | $O(n^2D)$ |
| Output projection | $O(nD^2)$ |

$$\text{Layer cost} = O(nD^2 + n^2D),\qquad \text{Cross-attention} = O\big((t+E)D^2 + tED\big),\qquad \text{Prefill over } P \text{ tokens} = O(PD^2 + P^2D)$$

- $nD^2$ transforms each token's features; $n^2D$ exchanges information between tokens; $t$ decoder query tokens, $E$ encoder key/value tokens.
- For $D > n$ the projections dominate, because $nD^2 > n^2D$; the two terms cross at $n = D$.
- Encoder self-attention and a full-sequence causal decoder both cost $O(nD^2 + n^2D)$, because they perform the same operations.
- Cross-attention parts: queries $O(tD^2)$, keys $O(ED^2)$, values $O(ED^2)$, output $O(tD^2)$, $QK^\top$ and $AV$ $O(tED)$; softmax $O(htE)$ is absorbed.

### 3.4 Cost of naive generation
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.4 Cost of naive generation|§3.4]]*

$$C_{\text{no cache}} = O\!\left(\sum_{t=P}^{P+T-1}(tD^2 + t^2D)\right),\quad \sum_{t=1}^T t = \tfrac{T(T+1)}{2} = O(T^2),\quad \sum_{t=1}^T t^2 = \tfrac{T(T+1)(2T+1)}{6} = O(T^3)\ \Rightarrow\ O(T^2D^2 + T^3D)\ (\text{fixed } P)$$

- One full-prefix evaluation at length $t$ costs $O(tD^2 + t^2D)$; the cubic term comes from recomputing a growing square matrix every step.
- Example: processing "The cat sat" recomputes $X$ ($3\times8$) and $S$ ($3\times3$); only row 3 is new.

---

## 4. KV Cache
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4. KV Cache|§4]]*

### 4.1 Why old K and V never change
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.1 Why old K and V never change|§4.1]]*

- In a causal Transformer, appending a future token does not change any earlier token's representation: their allowed inputs are the same, so their outputs are the same.
- Holds at every layer by induction (layer 1 unchanged, so layer 2 receives the same inputs, and so on).
- Assumes deterministic inference, fixed parameters, and the same position convention for existing tokens.

### 4.2 What to cache (and what not to)
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.2 What to cache (and what not to)|§4.2]]*

$$\vec o_t^\top = \operatorname{softmax}\!\left(\frac{\vec q_t^\top K_{1:t}^\top}{\sqrt d}\right)V_{1:t},\qquad (1\times d)(d\times t) = 1\times t,\ (1\times t)(t\times d) = 1\times d$$

- $\vec q_t, \vec o_t \in \mathbb{R}^d$, $K_{1:t}, V_{1:t} \in \mathbb{R}^{t\times d}$.

| Item | Cache? | Why |
|---|---|---|
| Keys | yes | decide which positions matter |
| Values | yes | carry the information |
| Old queries | no | used for old outputs only, not in the new output |
| Old attention weights | no | $\vec q_t^\top\vec k_j \ne \vec q_{t-1}^\top\vec k_j$ in general |

One decode step at one layer, from $K_{\text{cache}}, V_{\text{cache}} \in \mathbb{R}^{(t-1)\times d}$ and new $\vec x_t \in \mathbb{R}^D$:

$$\vec q_t^\top = \vec x_t^\top W_Q,\ \vec k_t^\top = \vec x_t^\top W_K,\ \vec v_t^\top = \vec x_t^\top W_V;\quad \text{append } \vec k_t^\top, \vec v_t^\top \text{ to the caches}\ (\in\mathbb{R}^{t\times d});\quad \vec o_t^\top = \operatorname{softmax}\!\big(\vec q_t^\top K_{\text{cache}}^\top/\sqrt d\big)V_{\text{cache}}$$

- The KV cache is an inference optimization; in ordinary training it is not used (all K, V computed in parallel).

### 4.3 Worked example and cost reduction
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.3 Worked example and cost reduction|§4.3]]*

- Example: after prefilling "The cat", caches are $2\times2$; processing "sat" projects only $\vec x_3^\top$ ($(1\times8)(8\times2)$), forms $3\times2$ caches, one score row $[s_{31},s_{32},s_{33}] = \vec q_3^\top K_{\text{cache}}^\top/\sqrt2$, no mask needed, one output row $\in \mathbb{R}^{1\times2}$.
- Same expression as without the cache; earlier rows are simply not recomputed.
- Output projection at $t = 4$: concatenate only the new token's 4 head outputs ($1\times8$) times $W_O \in \mathbb{R}^{8\times8}$.

| Per head | Without cache | With cache |
|---|---|---|
| Each Q/K/V projection | $O(tDd)$ | $O(Dd)$ |
| Scores | $O(t^2d)$ | $O(td)$ |
| Softmax | $O(t^2)$ | $O(t)$ |
| Value mixing | $O(t^2d)$ | $O(td)$ |
| Total | $O(tDd + t^2d)$ | $O(Dd + td)$ |

- All heads including $W_O$: per-step cost $O(tD^2 + t^2D) \to O(D^2 + tD)$.

| Toy count (sat, on, the) | Projected rows no cache | with cache | Score entries no cache | with cache |
|---|---|---|---|---|
| sat | 2 | 2 | 4 | 4 |
| on | 3 | 1 | 9 | 3 |
| the | 4 | 1 | 16 | 4 |
| Total | 9 | 4 | 29 | 11 |

- Skipping masked pairs: $3+6+10 = 19$ score entries without cache versus $3+3+4 = 10$ with.

$$C_{\text{cache}} = O\!\left(PD^2 + P^2D + \sum_{t=P+1}^{P+T-1}(D^2 + tD)\right) \to O(TD^2 + T^2D)\ (\text{fixed } P)\quad\text{vs}\quad O(T^2D^2 + T^3D)\ \text{without}$$

- The arithmetic saving is real; actual speedup also depends on hardware utilization and memory traffic.

### 4.4 Memory cost
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.4 Memory cost|§4.4]]*

$$\text{MHA cache} = 2thd = 2tD\ \text{scalars per layer per sequence},\qquad \text{total bytes} = 2BLtD\,b_{\text{elem}}$$

- Example: $t = 4$, $h = 4$, $d = 2$: $2\times4\times4\times2 = 64$ scalars per layer per sequence.
- $b_{\text{elem}}$ bytes per scalar (2 bytes in FP16/BF16, i.e. 16 bits); $2LD\,b_{\text{elem}}$ bytes per token per sequence.
- We stopped recomputing, but every new query still has to read all these numbers.

---

## 5. MQA and GQA
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5. MQA and GQA|§5]]*

### 5.1 Multi-Query Attention
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5.1 Multi-Query Attention|§5.1]]*

- MHA (multi-head attention): each head $a \in \{1,\dots,h\}$ has its own $Q^{(a)}, K^{(a)}, V^{(a)}$, so 32 heads means 32 cached K/V sets; queries are not cached.
- Decoding suffers a large KV cache and, often worse, huge memory bandwidth (every new token fetches all cached K/V).
- MQA (multi-query attention) keeps $h$ queries, shares one key and value:

$$Q^{(1)},\dots,Q^{(h)} \in \mathbb{R}^{n\times d},\qquad K^{(1)} = \dots = K^{(h)} = K \in \mathbb{R}^{n\times d},\qquad V^{(1)} = \dots = V^{(h)} = V \in \mathbb{R}^{n\times d}$$

- With 32 heads the KV cache is $32\times$ smaller; price is that all heads see the same K/V, which can reduce quality.
- Shared projections are trained as part of the MQA architecture; you do not get them by deleting heads from a trained MHA model.
- Toy $t = 4$: four distinct $W_Q^{(a)} \in \mathbb{R}^{8\times2}$; $W_K, W_V \in \mathbb{R}^{8\times2}$ run once; each head scores $\vec s_4^{(a)\top} = \vec q_4^{(a)\top}K^\top/\sqrt2$ against the same $4\times2$ $K$ and mixes the same $V$; queries, scores, weights and outputs carry a head index, shared K and V do not; $W_O \in \mathbb{R}^{8\times8}$.

### 5.2 How heads still specialize
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5.2 How heads still specialize|§5.2]]*

$$\vec o^{(a)} = \sum_{j=1}^t a_j^{(a)}\vec v_j,\qquad a_j^{(a)} = \operatorname{softmax}\!\big(\vec q^{(a)\top}K^\top/\sqrt d\big)_j$$

- Common error: with shared K/V, heads can still specialize, because the queries still differ: $\vec q^{(1)} \ne \vec q^{(2)}$ give different scores $\vec q^{(a)\top}\vec k_j$ and different weights $a_j^{(a)}$, hence different mixtures of the same values.
- Common error: MQA does not lose nothing; it gives up head-specific K/V subspaces, so specialization happens only through $Q$ and attention patterns and the single K/V must be rich enough for every head.
- Example: $K = I_2$, $\vec q^{(1)} = [1,0]^\top$, $\vec q^{(2)} = [0,1]^\top$: scaled scores $[1/\sqrt2, 0]$ and $[0, 1/\sqrt2]$, same keys, opposite preferences.
- Analogy: MHA gives each researcher a different question and a different library; MQA gives different questions, same library.

### 5.3 Grouped-Query Attention
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5.3 Grouped-Query Attention|§5.3]]*

- GQA (grouped-query attention) is the compromise: groups of query heads share one K/V pair.
- With 32 query heads: MHA $= 32Q,32K,32V$; MQA $= 32Q,1K,1V$; GQA might be $32Q,8K,8V$ (each K/V shared by 4 query heads, cache shrinks $4\times$).
- GQA often keeps most of MHA's quality with much of MQA's inference speed, which is why large language models use it.
- MHA best flexibility and biggest cache; MQA smallest cache and least flexibility; GQA middle ground.
- Toy GQA: $h_{\text{kv}} = 2$; heads 1, 2 use group 1, heads 3, 4 use group 2; each group has $W_K^{(g)}, W_V^{(g)} \in \mathbb{R}^{8\times2}$, caches $\in \mathbb{R}^{4\times2}$; still four 2-dimensional head outputs concatenated to $\mathbb{R}^8$, projected by $W_O \in \mathbb{R}^{8\times8}$.

### 5.4 Dimensions and savings
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5.4 Dimensions and savings|§5.4]]*

| | $Q$ per token | $K$ per token | $V$ per token | Example ($D = 4096$, $h = 32$, $d = 128$) |
|---|---|---|---|---|
| MHA | $h\times d$ | $h\times d$ | $h\times d$ | $K$: $32\times128$ |
| GQA | $h\times d$ | $h_{\text{kv}}\times d$ | $h_{\text{kv}}\times d$ | $K$: $8\times128$ |
| MQA | $h\times d$ | $1\times d$ | $1\times d$ | $K$: $1\times128$ |

- Head size $d$ does not change, only the number of K/V heads; in MQA the shared K/V per token have dimension $d$, not $D$ (per token $Q: D = hd$, $K: d$, $V: d$).
- Output returns to $D$: all 32 heads attend to the same $V \in \mathbb{R}^{t\times128}$ with different weights, each gives $\vec o^{(a)} \in \mathbb{R}^{128}$, concatenation gives $\mathbb{R}^{4096}$ ($32\times128$); MQA shrinks what is stored, not the number or width of head outputs.

$$\text{Cache scalars per layer per sequence: MHA } 2thd = 2tD,\quad \text{GQA } 2th_{\text{kv}}d,\quad \text{MQA } 2td$$

- GQA bytes $2BLth_{\text{kv}}d\,b_{\text{elem}}$ ($2Lh_{\text{kv}}d\,b_{\text{elem}}$ per token per sequence); saving factor $h/h_{\text{kv}}$ over MHA (MHA is $h_{\text{kv}} = h$, MQA is $h_{\text{kv}} = 1$).
- Example: toy $t=4$, $h=4$, $d=2$: MHA 64, GQA ($h_{\text{kv}}=2$) 32, MQA 16 scalars per layer.

| Per new token (toy) | MHA | MQA | GQA |
|---|---|---|---|
| Query / KV heads | 4 / 4 | 4 / 1 | 4 / 2 |
| Cached K/V numbers | 64 | 16 | 32 |
| Q-projection mults | 64 | 64 | 64 |
| K-projection mults | 64 | 16 | 32 |
| V-projection mults | 64 | 16 | 32 |
| Output-projection mults | 64 | 64 | 64 |
| Total projection | 256 | 160 | 192 |
| Score mults | 32 | 32 | 32 |
| Value-mixing mults | 32 | 32 | 32 |

$$\text{Projection mults per new token} = \underbrace{D^2}_{Q} + \underbrace{Dh_{\text{kv}}d}_{K} + \underbrace{Dh_{\text{kv}}d}_{V} + \underbrace{D^2}_{W_O}\ (\text{roughly twice in FLOPs})$$

- Scores still need $h\times t\times d = tD$ multiplications and value mixing another $tD$, since every query head attends; all three keep $O(D^2 + tD)$.
- K/V sharing changes constants, memory and flexibility (K/V projection work, cache storage, cache traffic if the kernel exploits sharing); it does not remove per-query-head computation.

---

## 6. FlashAttention
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6. FlashAttention|§6]]*

### 6.1 The real bottleneck memory traffic
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.1 The real bottleneck memory traffic|§6.1]]*

- $Q,K,V \in \mathbb{R}^{n\times d}$ but $S, A \in \mathbb{R}^{n\times n}$; on GPUs (graphics processing units) moving these matrices through memory can matter as much as the arithmetic.
- Memory hierarchy: registers, L1/shared SRAM (static random-access memory, small fast on-chip), L2 cache, HBM (high-bandwidth memory, large main memory); moving down, capacity grows and access gets slower.
- SM (Streaming Multiprocessor, one compute block) is the worker station, SRAM the tiny desk, HBM the warehouse.
- VRAM (video RAM) is the GPU's main off-chip memory; HBM is one kind ($\text{HBM} \subset \text{VRAM}$); some GPUs use GDDR6/6X (graphics DDR memory: cheaper, lower bandwidth than HBM), e.g. H100 HBM, RTX 4090 GDDR6X.
- SRAM on NVIDIA GPUs is the unified per-SM pool implementing L1 cache and programmer-controlled shared memory; L2 is on-chip, much larger, shared by the whole GPU.

| GPU | Main memory | L1/shared SRAM per SM | L2 |
|---|---|---|---|
| A100 | 80 GB HBM2e | 192 KB | 40 MB |
| H100 SXM | 80 GB HBM3 | 256 KB | 50 MB |
| H200 | 141 GB HBM3e | about 256 KB | 50 MB |
| B200 | 180 GB HBM3e | 256 KB | 126 MB |
| RTX 4090 | 24 GB GDDR6X | 128 KB | 72 MB |

- Example: H100, $80\,\text{GiB}/256\,\text{KiB} = 80\times1024\times1024/256 = 327{,}680\times$ more capacity in HBM than one SM's SRAM ($312{,}500\times$ in decimal GB/KB); max shared per SM: A100 164 KB, H100/H200/B200 228 KB.
- Standard attention: compute $QK^\top$, write $S$ to HBM, read it back for softmax, write $A$ to HBM, read it again to multiply by $V$.
- FlashAttention: load small tiles into SRAM, compute $Q_{\text{tile}}K_{\text{tile}}^\top/\sqrt d$, online softmax updates the output tile, next tile; same exact result, still $O(n^2d)$ arithmetic per head.

### 6.2 Tiling
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.2 Tiling|§6.2]]*

$$Q_i \in \mathbb{R}^{B_r\times d},\quad K_j, V_j \in \mathbb{R}^{B_c\times d},\quad S_{ij} = Q_iK_j^\top/\sqrt d \in \mathbb{R}^{B_r\times B_c};\qquad \text{load tile} \to \text{compute} \to \text{consume} \to \text{discard}$$

- Never materialize the complete $n\times n$ matrix in HBM; blocks chosen so $Q_i, K_j, V_j$, the score tile and running output fit in SRAM capacity $C_{\text{SRAM}}$; this is IO (input/output)-aware attention.

### 6.3 Online softmax
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.3 Online softmax|§6.3]]*

- Obstacle: $a_{ij} = e^{s_{ij}}/\sum_r e^{s_{ir}}$ needs every score in row $i$. Fix: $Z_i$ does not depend on $j$, pull it out.

$$\vec o_i = \frac{\vec{\mathcal{A}}_i}{Z_i},\quad \vec{\mathcal{A}}_i = \sum_{j=1}^n e^{s_{ij}}\vec v_j \in \mathbb{R}^d,\quad Z_i = \sum_{r=1}^n e^{s_{ir}} > 0,\qquad \vec o_i = \frac{\vec{\mathcal{A}}_{i,1} + \vec{\mathcal{A}}_{i,2}}{Z_{i,1} + Z_{i,2}}$$

- $s_{ij} = \vec q_i^\top\vec k_j/\sqrt d$; sums split across disjoint key blocks, so the merge equals the all-at-once result.
- Softmax probabilities are not accumulated, the unnormalized numerator and denominator are; that is why it is exact, not approximate (same result up to floating-point differences).

$$\vec o_{\text{merged}} = w_{\text{old}}\vec o_{\text{old}} + w_{\text{block}}\vec o_{\text{block}},\qquad w_{\text{old}} = \frac{Z_{\text{old}}}{Z_{\text{old}}+Z_{\text{block}}},\ w_{\text{block}} = \frac{Z_{\text{block}}}{Z_{\text{old}}+Z_{\text{block}}},\ w_{\text{old}}+w_{\text{block}} = 1$$

- Example ($d = 1$): scores $[2,1,4,3]$, values $[10,20,30,40]$; block 1 $[2,1]$ local softmax $[0.7311, 0.2689]$ is not the final weight; keep $Z_1 = e^2+e^1$, $\mathcal{A}_1 = 10e^2+20e^1$; block 2: $Z_2 = e^4+e^3$, $\mathcal{A}_2 = 30e^4+40e^3$.
- Example: $o = (10e^2+20e^1+30e^4+40e^3)/(e^2+e^1+e^4+e^3) \approx 30.31$; full softmax $[0.0871, 0.0321, 0.6439, 0.2369]$; block 1's share of mass is $11.92\%$, and $11.92\% \times 73.1\% \approx 8.71\%$, $11.92\%\times26.9\% \approx 3.21\%$.

Numerical stability:

$$a_{ij} = \frac{e^{s_{ij} - m_i}}{\sum_{r=1}^n e^{s_{ir} - m_i}},\quad m_i = \max_{1\le r\le n}s_{ir}\ (\text{multiplying top and bottom by } e^{-m_i} > 0 \text{ cancels})$$

- If a later block raises the maximum from $m_{\text{old}}$ to $m'$, old accumulators are rescaled by $e^{m_{\text{old}} - m'} \le 1$; no old scores revisited.
- Blockwise $\vec{\mathcal{A}}_i, Z_i$ accumulation gives exactness; the running maximum gives numerical safety.

$$m_i = \max_{j\in\mathcal{J}}s_{ij},\quad \ell_i = \sum_{j\in\mathcal{J}}e^{s_{ij}-m_i},\quad \vec u_i = \sum_{j\in\mathcal{J}}e^{s_{ij}-m_i}\vec v_j,\quad \vec o_i = \vec u_i/\ell_i$$

$$m' = \max(m_{\text{old}}, m_{\text{new}}),\ \beta_{\text{old}} = e^{m_{\text{old}}-m'},\ \beta_{\text{new}} = e^{m_{\text{new}}-m'}\ (\in(0,1]),\quad \ell' = \beta_{\text{old}}\ell_{\text{old}} + \beta_{\text{new}}\ell_{\text{new}},\quad \vec u' = \beta_{\text{old}}\vec u_{\text{old}} + \beta_{\text{new}}\vec u_{\text{new}}$$

- $\mathcal{J} \subseteq \{1,\dots,n\}$ key positions seen so far; $m_i \in \mathbb{R}$, $\ell_i \in \mathbb{R}_{>0}$, $\vec u_i \in \mathbb{R}^d$; works because $e^{s-m_{\text{old}}}e^{m_{\text{old}}-m'} = e^{s-m'}$; only $m_i, \ell_i, \vec u_i$ kept per query, never individual weights.

### 6.4 Worked tiled example
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.4 Worked tiled example|§6.4]]*

- Setup: four positions, one head, $d = 2$, $2\times2$ tiles; masked scaled scores

$$S_{\text{masked}} = \begin{bmatrix}1&-\infty&-\infty&-\infty\\0&1&-\infty&-\infty\\1&3&3&-\infty\\1&2&3&4\end{bmatrix},\qquad V = \begin{bmatrix}1&0\\0&1\\1&1\\2&1\end{bmatrix}$$

- Queries 1-2, keys 1-2: tile $\begin{bmatrix}1&-\infty\\0&1\end{bmatrix}$, $m_1 = m_2 = 1$, $\ell_1 = 1$, $\ell_2 = 1+e^{-1}$; $\vec o_1^\top = [1,0]$, $\vec o_2^\top \approx [0.2689, 0.7311]$; tile (queries 1-2, keys 3-4) is fully masked and skipped.
- Queries 3-4, keys 1-2: tile $\begin{bmatrix}1&3\\1&2\end{bmatrix}$; $m_3 = 3$, $\ell_3 = 1+e^{-2}$, $\vec u_3 = [e^{-2},1]$; $m_4 = 2$, $\ell_4 = 1+e^{-1}$, $\vec u_4 = [e^{-1},1]$; incomplete, keep state.
- Queries 3-4, keys 3-4: tile $\begin{bmatrix}3&-\infty\\3&4\end{bmatrix}$ after masking; new $\vec u_{\text{new},3} = [1,1]$, $\ell_{\text{new},3} = 1$; $\vec u_{\text{new},4} = [e^{-1}+2, e^{-1}+1]$, $\ell_{\text{new},4} = e^{-1}+1$.
- Merge query 3: max stays $3$, $\beta_{\text{old}} = \beta_{\text{new}} = 1$, $\ell_3' = 2+e^{-2}$, $\vec o_3^\top \approx [0.5317, 0.9366]$.
- Merge query 4: max rises $2 \to 4$, $\beta_{\text{old}} = e^{-2}$, $\beta_{\text{new}} = 1$, $\ell_4' = e^{-3}+e^{-2}+e^{-1}+1$, $\vec o_4^\top \approx [1.5568, 0.9679]$.
- Matches ordinary $AV \approx [[1,0],[0.2689,0.7311],[0.5317,0.9366],[1.5568,0.9679]]$ without storing $S$ or $A$.

### 6.5 What it saves and what it does not
*Full notes: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.5 What it saves and what it does not|§6.5]]*

- Kernel: (1) load $Q_i, K_j, V_j$, (2) compute score tile, (3) scale and mask, (4) update $m_i, \ell_i, \vec u_i$, (5) discard tile, (6) write finished outputs to HBM.
- Backward pass: keeps only per-row $m_i$ and $\ell_i$ ($O(n)$ scalars per head) and recomputes the needed tiles; extra arithmetic but far less memory traffic, the better trade on a GPU.
- Common error: FlashAttention does not remove the quadratic cost; it fixes the implementation (memory) bottleneck, not the scaling, because arithmetic is still $O(n^2D)$ ($O(n^2d)$ per head) and every query still meets every allowed key.
- Common error: it does not speed up cached single-token decoding most; it helps most in training and prefill, because cached decode has one score row per head and no large $n\times n$ matrix, and is dominated by reading the KV cache, which MQA/GQA shrink.

- Saves: $n\times n$ matrix never in HBM, intermediate memory $O(n)$ instead of $O(n^2)$ per head, less HBM traffic, better SRAM use, higher arithmetic intensity (FLOPs performed per byte moved).

| Property | Materialized attention | FlashAttention |
|---|---|---|
| Q/K/V and output storage | linear in $n$ | linear in $n$ |
| Full score/weight matrices in GPU main memory | $O(hn^2)$ entries | not materialized |
| Temporary scores | potentially full matrices | small tiles |
| Result | standard | same, up to floating-point differences |

| Technique | What it attacks |
|---|---|
| KV cache | keeps earlier K/V rows; only one new query/output row per step |
| MQA | all query heads share one K/V pair, less to store and read |
| GQA | query heads share K/V within groups |
| FlashAttention | score tiles update running outputs; no full attention matrix |

- They are complementary; attacking the remaining $O(n^2)$ needs fewer interactions: sliding-window/local attention, sparse attention, or different long-sequence architectures.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Masked attention | $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$, $M_{ij} = 0$ if $j \le i$ else $-\infty$ | [[#1.2 Masked multi-head self-attention\|§1.2]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.2 Masked multi-head self-attention\|full §1.2]] |
| Decoder sub-layers | $Y' = \operatorname{LayerNorm}(Y + \operatorname{MaskedMultiHead}(Y))$; $Y'' = \operatorname{LayerNorm}(Y' + \operatorname{CrossMultiHead}(Y',\operatorname{Enc}))$; $Y''' = \operatorname{LayerNorm}(Y'' + \operatorname{FFN}(Y''))$ | [[#1.3 Cross-attention (encoder-decoder attention)\|§1.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.3 Cross-attention (encoder-decoder attention)\|full §1.3]] |
| FFN | $\max(\vec 0^\top, \vec y^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top$ | [[#1.4 Feed-forward network and output projection\|§1.4]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#1.4 Feed-forward network and output projection\|full §1.4]] |
| Output projection | $\operatorname{Prob} = \operatorname{softmax}(Y_{\text{final}}W_{\text{vocab}} + \vec 1\vec b_{\text{vocab}}^\top)$; $\vec\lambda_t^\top = \vec r_t^\top W_{\text{vocab}} + \vec b_{\text{vocab}}^\top$ | [[#2.2 Next-token distribution and the causal mask\|§2.2]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.2 Next-token distribution and the causal mask\|full §2.2]] |
| Autoregressive factorization | $\prod_{s=1}^T p(z_{P+s}\mid z_{1:P+s-1})$ | [[#2.1 Probability of a continuation\|§2.1]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.1 Probability of a continuation\|full §2.1]] |
| Matmul cost | $(a\times b)(b\times c)$: $ac(2b-1)$ FLOPs $= O(abc)$ | [[#3.1 Notation and the matmul cost rule\|§3.1]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.1 Notation and the matmul cost rule\|full §3.1]] |
| Attention layer cost | $O(nD^2 + n^2D)$ | [[#3.3 Total cost, causal masking, cross-attention\|§3.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.3 Total cost, causal masking, cross-attention\|full §3.3]] |
| Cross-attention cost | $O((t+E)D^2 + tED)$ | [[#3.3 Total cost, causal masking, cross-attention\|§3.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.3 Total cost, causal masking, cross-attention\|full §3.3]] |
| Causal pairs | $\sum_{i=1}^n i = n(n+1)/2$ | [[#3.3 Total cost, causal masking, cross-attention\|§3.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.3 Total cost, causal masking, cross-attention\|full §3.3]] |
| Generation, no cache | $O(\sum_{t=P}^{P+T-1}(tD^2 + t^2D)) = O(T^2D^2 + T^3D)$ | [[#3.4 Cost of naive generation\|§3.4]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#3.4 Cost of naive generation\|full §3.4]] |
| Generation, KV cache | $O(PD^2 + P^2D + \sum_{t=P+1}^{P+T-1}(D^2 + tD)) = O(TD^2 + T^2D)$ | [[#4.3 Worked example and cost reduction\|§4.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.3 Worked example and cost reduction\|full §4.3]] |
| Per-step cost | $O(tD^2 + t^2D) \to O(D^2 + tD)$ | [[#4.3 Worked example and cost reduction\|§4.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.3 Worked example and cost reduction\|full §4.3]] |
| Cached decode step | $\vec o_t^\top = \operatorname{softmax}(\vec q_t^\top K_{1:t}^\top/\sqrt d)V_{1:t}$ | [[#4.2 What to cache (and what not to)\|§4.2]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4.2 What to cache (and what not to)\|full §4.2]] |
| KV cache size (per layer, per sequence) | MHA $2thd = 2tD$; GQA $2th_{\text{kv}}d$; MQA $2td$ scalars ($\times BL\,b_{\text{elem}}$ for bytes) | [[#4.4 Memory cost\|§4.4]], [[#5.4 Dimensions and savings\|§5.4]] |
| Projection mults per new token | $D^2 + 2Dh_{\text{kv}}d + D^2$ | [[#5.4 Dimensions and savings\|§5.4]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5.4 Dimensions and savings\|full §5.4]] |
| Head width | $d = D/h$ (unchanged in MQA/GQA) | [[#5.4 Dimensions and savings\|§5.4]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#5.1 Multi-Query Attention\|full §5.1]] |
| Softmax as ratio of sums | $\vec o_i = \vec{\mathcal{A}}_i/Z_i$ | [[#6.3 Online softmax\|§6.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.3 Online softmax\|full §6.3]] |
| Block merge | $(\vec{\mathcal{A}}_{i,1}+\vec{\mathcal{A}}_{i,2})/(Z_{i,1}+Z_{i,2})$ | [[#6.3 Online softmax\|§6.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.3 Online softmax\|full §6.3]] |
| Stable softmax | $e^{s_{ij}-m_i}/\sum_r e^{s_{ir}-m_i}$, $m_i = \max_{1\le r\le n}s_{ir}$ | [[#6.3 Online softmax\|§6.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.3 Online softmax\|full §6.3]] |
| Online rescale | $m' = \max(m_{\text{old}},m_{\text{new}})$, $\beta = e^{m-m'}$, $\ell' = \beta_{\text{old}}\ell_{\text{old}}+\beta_{\text{new}}\ell_{\text{new}}$, $\vec u' = \beta_{\text{old}}\vec u_{\text{old}}+\beta_{\text{new}}\vec u_{\text{new}}$ | [[#6.3 Online softmax\|§6.3]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.3 Online softmax\|full §6.3]] |
| Arithmetic intensity | FLOPs performed / bytes moved | [[#6.1 The real bottleneck memory traffic\|§6.1]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#6.5 What it saves and what it does not\|full §6.5]] |

---

## Summary

- **The decoder block ([[#1. The Decoder Block, Formally|§1]])**
  - Three sub-layers each with residual and LayerNorm: masked self-attention, cross-attention, FFN; then projection to the vocabulary, softmax, cross-entropy; $W_{\text{vocab}}$ usually tied to $E_{\text{tok}}^\top$.
  - Mask: $0$ on and below the diagonal, $-\infty$ above; masked weights exactly $0$, rest renormalize; cross-attention has $Q$ from decoder, $K,V$ from encoder, no mask.
- **Autoregressive generation ([[#2. Autoregressive Generation|§2]])**
  - Chain rule: continuation probability is a product of next-token probabilities.
  - Training parallel with teacher forcing; inference sequential: prefill over the prompt, then one decode step per token.
- **Time complexity ([[#3. Time Complexity of Attention|§3]])**
  - Matmul $(a\times b)(b\times c)$ costs $ac(2b-1) \approx 2abc$; example $(3\times4)(4\times5) = 105$ FLOPs.
  - Layer cost $O(nD^2 + n^2D)$, terms cross at $n = D$; causal mask keeps $n(n+1)/2$ pairs, still quadratic; cross-attention $O((t+E)D^2 + tED)$.
  - Naive generation $O(T^2D^2 + T^3D)$, cubic from recomputing a growing square matrix.
- **KV cache ([[#4. KV Cache|§4]])**
  - Old K and V never change under a causal mask (induction over layers); cache K and V, never old queries or weights; inference only.
  - Generation $O(TD^2 + T^2D)$; toy example 9 to 4 projected rows and 29 to 11 score entries.
  - Memory $2thd = 2tD$ scalars per layer per sequence, $2BLtD\,b_{\text{elem}}$ bytes; every new query must read it.
- **MQA and GQA ([[#5. MQA and GQA|§5]])**
  - MQA: $h$ queries, one K and V, cache $2td$ ($32\times$ smaller at 32 heads); trained that way, not by deleting heads.
  - Heads still specialize through different queries but lose head-specific K/V subspaces.
  - GQA: $h_{\text{kv}}$ groups, cache $2th_{\text{kv}}d$, factor $h/h_{\text{kv}}$ saving; toy 64, 32, 16 scalars; projection mults 256, 192, 160 (MHA, GQA, MQA).
  - Head width $d = D/h$ unchanged; outputs still concatenate to $D$; bound stays $O(D^2 + tD)$.
- **FlashAttention ([[#6. FlashAttention|§6]])**
  - Bottleneck is HBM traffic of the $n\times n$ matrices; tiling into SRAM, never materializing the full matrix.
  - Online softmax accumulates unnormalized numerator and denominator ($m_i,\ell_i,\vec u_i$), exact; running max rescales old state by $e^{m_{\text{old}}-m'}$.
  - Saves memory and traffic ($O(n)$ vs $O(n^2)$), not the $O(n^2D)$ arithmetic; helps most in training and prefill; complementary to KV cache and GQA.
