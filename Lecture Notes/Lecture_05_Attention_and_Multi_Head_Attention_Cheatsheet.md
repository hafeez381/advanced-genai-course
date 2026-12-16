---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[003-Attention-1.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention]] · ← [[Lecture_04_Long_Context_Extension_Cheatsheet]] · → [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention_Cheatsheet]]
Merged into: [[Lectures_05-07_The_Transformer_Block_Cheatsheet]]
%% nav:end %%

# Lecture 5 — Attention and Multi-Head Attention (Cheatsheet)

*Final-exam review sheet for [[Lecture_05_Attention_and_Multi_Head_Attention|Lecture 5]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. Revision Why Self-Attention Exists
- 2. Building the Encoder Picture Query, Key, Value
- 3. Multi-Head Attention The First Pass
- 4. Residual Connections and Layer Normalization
- 5. The Decoder
- 6. Attention Intuition
- 7. Scaled Dot-Product Attention, Derived (7.1 Notation, 7.2 project then compare, 7.3 scale by $\sqrt d$, 7.4 large scores, 7.5 retrieve and full formula, 7.6 numerical example, 7.7 additive mask)
- 8. From One Head to Many, Formally (8.1 single-head limitation, 8.2 polysemy and homonymy, 8.3 per-head equations, 8.4 concatenation and output projection)
- 9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)
- 10. Multi-Head Attention in $d_k$, $d_v$ Notation
- 11. Residual Connections, Revisited

## Concept Map

![[CS5326_L05_concept_map.svg|850]]

*The left column is the picture-by-picture tour ([[#1. Revision Why Self-Attention Exists|§1]] to [[#5. The Decoder|§5]]); the right column re-derives it from intuition ([[#6. Attention Intuition|§6]]) through scaled dot-product attention ([[#7. Scaled Dot-Product Attention, Derived|§7]]), multiple heads ([[#8. From One Head to Many, Formally|§8]]) and residuals revisited ([[#11. Residual Connections, Revisited|§11]]).*

---

## 1. Revision Why Self-Attention Exists
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#1. Revision Why Self-Attention Exists|§1]]*

- Self-attention lets the model look at other positions for a better encoding of a word (the antecedent's content is mixed into the vector of "it").
- Direct one-hop link between every pair of tokens, all positions computed at once; price is $n^2$ comparisons ($n$ = number of tokens).
- An RNN (recurrent neural network) needs 49 sequential updates to carry token 1 to token 50.
- The $n^2$ cost is what MQA (multi-query attention), GQA (grouped-query attention) and FlashAttention (an exact attention algorithm that avoids writing the full score matrix to GPU memory) reduce.
- Four-step recipe to re-encode a word:
  1. Dot product with every word, including itself.
  2. Softmax, so the weights sum to 1.
  3. Scale each word's vector by its weight.
  4. Sum, giving the new identity of the word.
- Each word's computation depends only on the input embeddings, never on another word's output, so all $n$ computations are one matrix multiply; that parallelism is why Transformers displaced RNNs.

---

## 2. Building the Encoder Picture Query, Key, Value
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#2. Building the Encoder Picture Query, Key, Value|§2]]*

| Vector | Role |
|---|---|
| **Query** | what this token is looking for |
| **Key** | how this token advertises itself to be found |
| **Value** | what this token delivers once chosen |

$$\vec q_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_Q,\qquad \vec k_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_K,\qquad \vec v_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_V$$

- $\vec h_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ positionally encoded token vector, $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, so $\vec q, \vec k \in \mathbb{R}^{d_k}$, $\vec v \in \mathbb{R}^{d_v}$.
- Column form: $\vec q_{\text{pos}} = W_Q^\top \vec h_{\text{pos}}$ and so on.
- Within one head of one layer the same $W_Q, W_K, W_V$ are used at every position; different heads and layers have their own, so parameters do not grow with $n$.
- A word's query is also matched with its own key (self-similarity).
- Common error: $W_Q = W_K$ is not fine; scores become symmetric, $S_{ij} = S_{ji}$, because $\vec h_i^\top W_Q W_Q^\top \vec h_j = \vec h_j^\top W_Q W_Q^\top \vec h_i$, but "it" needs "chicken" more than the reverse.
- Common error: $W_V = I_{d_{\text{model}}}$ is not fine; attention could then only return mixtures of the raw embeddings, because there is no learned content projection.
- Steps: scaled dot product of each query with all keys gives scores; softmax (preserves order) gives weights summing to 1; weighted sum of values is the output $\vec o_i \in \mathbb{R}^{d_v}$.

$$\vec o_i = \sum_{j=0}^{n-1} \operatorname{Sim}(\vec q_i, \vec k_j)\,\vec v_j,\qquad \operatorname{Sim}(\vec q_i,\vec k_j) = \operatorname{softmax}_j\!\big(\vec q_i^\top \vec k_j/\sqrt{d_k}\big)$$

---

## 3. Multi-Head Attention The First Pass
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#3. Multi-Head Attention The First Pass|§3]]*

- One set of Q/K/V matrices is an attention head; the original paper used $h = 8$ heads.
- Example: $d_{\text{model}} = 512$, $h = 8$, $d_k = d_v = 512/8 = 64$ per head.
- Trade-off (why not full-width heads: [[#8.3 Per-head equations and narrow heads|§8.3]]): 2 heads of 256 give richer heads but fewer patterns; 16 heads of 32 give more patterns, less capacity each; $8 \times 64$ was found empirically (Vaswani et al.).
- A single softmax must compromise between readings of an ambiguous sentence; several heads can hold them at once.
- Each head has its own learned $W_Q, W_K, W_V$; specializations (syntactic, local, semantic) may emerge in training, they are not designed.
- Concatenate and project: $Z_0,\dots,Z_7 \in \mathbb{R}^{n\times 64}$ concatenated to $\mathbb{R}^{n\times 512}$, times $W_O \in \mathbb{R}^{512\times 512}$, gives $Z \in \mathbb{R}^{n\times 512}$.
- Encoders other than #0 skip the embedding and start from the output of the encoder below.
- Why $W_O$: learned combination instead of naive concatenation; dimension preservation (512 in, 512 out, enabling residuals and stacking); cross-head interaction.

---

## 4. Residual Connections and Layer Normalization
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#4. Residual Connections and Layer Normalization|§4]]*

$$\text{Output} = \operatorname{LayerNorm}\big(X + \operatorname{MultiHeadAttention}(X)\big) \in \mathbb{R}^{n \times d_{\text{model}}}$$

- $X \in \mathbb{R}^{n\times d_{\text{model}}}$; LayerNorm is applied independently to each row.
- Attention output is a weighted average that dilutes the token's own positional signal; the skip connection adds $\vec h_{\text{pos}}$ back (without residuals, position would be averaged away layer by layer).
- The residual prevents vanishing gradients in deep (6+ layer) nets and lets each layer learn a delta (what to add), not a full transform.
- LayerNorm normalizes each token to zero mean and unit variance, stabilizes training, allows higher learning rates, and is applied per token, not per batch (statistics do not depend on the batch or other sequences' lengths).

$$\operatorname{LayerNorm}(\vec x) = \vec\gamma\odot\frac{\vec x - \mu\vec 1}{\sqrt{\sigma^2+\epsilon}} + \vec\beta,\qquad \mu = \frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}} x_r,\qquad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}} (x_r - \mu)^2$$

- $\vec x \in \mathbb{R}^{d_{\text{model}}}$ one token; $\mu, \sigma^2 \in \mathbb{R}$ computed across the $d_{\text{model}}$ features for each token; $\vec 1 \in \mathbb{R}^{d_{\text{model}}}$ all-ones.
- $\vec\gamma, \vec\beta \in \mathbb{R}^{d_{\text{model}}}$ learned elementwise scale and shift ($\odot$ elementwise product) that let the layer undo the normalization; $\epsilon > 0$ prevents division by zero.
- Encoded input carries word information (embeddings), positional information (positional encodings) and contextual information (self-attention).

---

## 5. The Decoder
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#5. The Decoder|§5]]*

- A decoder has its own self-attention Q/K/V matrices plus a separate set for encoder-decoder attention.
- Masked self-attention is one-directional (auto-regressive): only previous states and the current one exist at time $t$.
- Used in decoder training with teacher forcing (gold future is in the tensor but must be hidden) and in both training and inference of decoder-only models like GPT (Generative Pre-trained Transformer).
- Without the mask, training would copy the answer and inference would fail.
- Common error: training and inference are not both sequential; inference is strictly sequential, because column $t+1$ needs column $t$'s token (hence KV caching), whereas training with teacher forcing is one pass, since the mask alone stops column 1 reading column 3.
- Common error: teacher forcing does not match inference; they differ (exposure bias), because teacher forcing trains on gold prefixes while inference conditions on the model's own outputs.
- Encoder-decoder attention: $Q$ from the decoder, $K$ and $V$ from the encoder; encoder $K$, $V$ computed once and reused each step; no causal mask (every target position sees the whole source).

$$\vec o_{D,0} = \sum_{j=0}^{2} \operatorname{Sim}(\vec q_{D,0}, \vec k_{E,j})\vec v_{E,j} \in \mathbb{R}^{d_v}$$

- Example: at the very first step, decoder self-attention has a single term, $\operatorname{Sim}(\vec q_{D,0},\vec k_{D,0})\vec v_{D,0} = \vec v_{D,0}$ since the lone weight is $1$.

---

## 6. Attention Intuition
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#6. Attention Intuition|§6]]*

- Library: compare the query to every key, then normalize, then blend values (a little of every book, more from the best matches).
- The soft blend is differentiable; a hard argmax has zero gradient almost everywhere.
- Keys are for being found; values are for being used (relevance and contribution differ).

---

## 7. Scaled Dot-Product Attention, Derived
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7. Scaled Dot-Product Attention, Derived|§7]]*

### 7.1 Notation
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.1 Notation|§7.1]]*

| Symbol | Meaning |
|---|---|
| $n$ | number of tokens |
| $d_{\text{model}}$ | model width (written $D$ on the slides) |
| $h$ | number of query heads |
| $d$ | shared head width $d = d_k = d_v = d_{\text{model}}/h$ |
| $X \in \mathbb{R}^{n\times d_{\text{model}}}$ | input, row $i$ is $\vec x_i^\top$ |
| $Q, K, V \in \mathbb{R}^{n\times d}$ | query, key, value matrices of one head |
| $S, A \in \mathbb{R}^{n\times n}$ | scores before, weights after row-wise softmax |
| $O \in \mathbb{R}^{n\times d}$, $Y \in \mathbb{R}^{n\times d_{\text{model}}}$ | one head's output, combined multi-head output |

### 7.2 Steps 1-2 project, then compare
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.2 Steps 1-2 project, then compare|§7.2]]*

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V \in \mathbb{R}^{n\times d},\qquad \vec q_i^\top \vec k_j = \sum_{r=1}^d q_{ir}k_{jr} \in \mathbb{R},\qquad QK^\top \in \mathbb{R}^{n\times n}$$

- $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}}\times d}$; $(n\times d)(d\times n) = n\times n$.
- $Q$ and $K$ must share a width (for the dot product); $V$ can differ.
- Score is a learned compatibility, not semantic similarity (a pronoun can seek a noun); entry $(i,j)$: how relevant is token $j$ to what token $i$ seeks.

### 7.3 Step 3 scale by $\sqrt d$
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.3 Step 3 scale by $\sqrt d$|§7.3]]*

$$S = \frac{QK^\top}{\sqrt d} \in \mathbb{R}^{n\times n}$$

Variance argument: coordinates $q_{ir}, k_{jr}$ mutually independent, mean $0$, variance $1$.

$$\operatorname{Var}(q_{ir}k_{jr}) = \mathbb{E}[q_{ir}^2]\mathbb{E}[k_{jr}^2] - 0 = 1,\qquad \operatorname{Var}(\vec q_i^\top \vec k_j) = \sum_{r=1}^d 1 = d$$

$$\operatorname{Var}\!\left(\frac{\vec q_i^\top \vec k_j}{\sqrt d}\right) = \frac{d}{(\sqrt d)^2} = 1$$

- Independence gives $\mathbb{E}[q_{ir}k_{jr}] = 0$; variances of independent terms add; dividing by $c \ne 0$ divides the variance by $c^2$.
- Dividing by $d$ instead overcorrects: the variance is $d/d^2 = 1/d$, so the softmax is nearly uniform and attention degenerates into averaging.
- With no scaling the standard deviation is $\sqrt d$ and the softmax saturates, because fluctuations grow like $\sqrt d$ even though $d$ terms are added.

- The assumptions are an approximation, mostly at initialization; $\sqrt d$ is a sensible fixed correction, not a guarantee of unit variance throughout training (YaRN, Yet another RoPE extensioN, adds a second multiplier).

### 7.4 The trouble with large scores
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.4 The trouble with large scores|§7.4]]*

$$A_{ij} = \frac{e^{S_{ij}}}{\sum_{r=1}^n e^{S_{ir}}},\qquad \frac{\partial A_{ij}}{\partial S_{ij}} = A_{ij}(1-A_{ij}),\qquad \frac{\partial A_{ir}}{\partial S_{ij}} = -A_{ir}A_{ij}\ (r \ne j)$$

- Example: $\operatorname{softmax}([1,2,3]) \approx [0.090, 0.245, 0.665]$; $\operatorname{softmax}([8,16,24]) \approx [1.1\times 10^{-7}, 3.35\times 10^{-4}, 0.999665]$.
- Ranking unchanged but nearly a hard selection, and learning stalls.
- Example: gradient $\approx 0.223$ at $A_{ij} \approx 0.665$ versus $\approx 3.35\times 10^{-4}$ at $A_{ij} \approx 0.999665$, about $664\times$ less.
- Scaling keeps head width alone from pushing softmax into the saturated regime (the original Transformer paper's motivation).

### 7.5 Step 4 retrieve, and the full formula
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.5 Step 4 retrieve, and the full formula|§7.5]]*

$$\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j \in \mathbb{R}^d,\qquad O = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V \in \mathbb{R}^{n\times d}$$

- Softmax operates separately on each row (one query's distribution over the $n$ keys).
- Inside out: compare ($QK^\top$), scale ($\div\sqrt d$), normalize (row softmax), retrieve (times $V$).

### 7.6 Numerical example
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.6 Numerical example|§7.6]]*

- Example: $\vec q = (\sqrt 2, 0)^\top \in \mathbb{R}^2$, keys $\vec k_1 = (1,0)^\top$, $\vec k_2 = (0,1)^\top$, $\vec k_3 = (1,1)^\top$, $d = 2$: unscaled dots $(\sqrt 2, 0, \sqrt 2)$, scaled scores $\vec s = (1, 0, 1)^\top$.
- Example: $\vec a = (e,1,e)/(2e+1) \approx (0.422, 0.155, 0.422)$.
- Example: values $\vec v_1 = (2,0)^\top$, $\vec v_2 = (0,2)^\top$, $\vec v_3 = (2,2)^\top$ give $\vec o \approx 0.422(2,0)+0.155(0,2)+0.422(2,2) \approx (1.689, 1.155)^\top$.
- The zero-score token still gets about $15.5\%$: a score of zero is not an instruction to ignore a token ($e^0 = 1$); excluding needs $-\infty$.

### 7.7 The additive mask
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#7.7 The additive mask|§7.7]]*

$$S = \frac{QK^\top}{\sqrt d} + M,\qquad M_{ij} = \begin{cases}0 & \text{query } i \text{ may attend to key } j\\ -\infty & \text{otherwise}\end{cases},\qquad M \in \{0,-\infty\}^{n\times n}$$

- Assumes at least one allowed key per row; $e^{-\infty} = 0$; excludes padding and future tokens.
- Causal mask: $M_{ij} = -\infty$ for $j > i$, $0$ for $j \le i$.
- In code $-\infty$ is a large negative number such as $-10^9$ to avoid NaN (not a number) on fully masked rows.
- Common error: zeroing masked weights after the softmax is wrong; add the mask before the softmax, because the remaining weights then renormalize to 1 automatically, whereas zeroing after leaves rows summing to less than 1.

---

## 8. From One Head to Many, Formally
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#8. From One Head to Many, Formally|§8]]*

### 8.1 The single-head limitation
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#8.1 The single-head limitation|§8.1]]*

- One head gives one distribution per query, and that distribution mixes every coordinate of the values: $\vec o_i = \sum_j A_{ij}\vec v_j$ uses one scalar $A_{ij}$ for all $d$ coordinates of $\vec v_j$.
- Widening the head does not relax this; only adding softmaxes does.
- Heads are possible learned behaviours, not predetermined job descriptions; a head may or may not learn a sense distinction.

### 8.2 Polysemy and homonymy
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#8.2 Polysemy and homonymy|§8.2]]*

| | Polysemy | Homonymy |
|---|---|---|
| Meaning | one word, related senses | different words, same form, unrelated |
| Examples | paper (material, newspaper, article), mouth, head | bank (money, river), bat (animal, sports), sole |

### 8.3 Per-head equations and narrow heads
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#8.3 Per-head equations and narrow heads|§8.3]]*

$$Q^{(a)} = XW_Q^{(a)},\ K^{(a)} = XW_K^{(a)},\ V^{(a)} = XW_V^{(a)} \in \mathbb{R}^{n\times d},\qquad O^{(a)} = \operatorname{softmax}\!\left(\frac{Q^{(a)}(K^{(a)})^\top}{\sqrt d} + M\right)V^{(a)} \in \mathbb{R}^{n\times d}$$

- $a \in \{1,\dots,h\}$ head index (not an exponent); $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d}$.
- Each head has its own softmax; the mask $M$ is shared across heads.
- Every head sees the full 512-dimensional input and learns its own projection to 64; it is not a fixed slice of the input (the reshape in code happens after a dense projection).
- Eight full-width heads would give combined width $8\times 512 = 4096$, so set $hd = d_{\text{model}}$.
- Common error: full-width heads ($d_k = d_v = 512$ each) are not cheaper or equal; they cost $8\times$ more, because $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)}$ become $512\times 512$, the $n^2 d_k$ score cost grows $8\times$ and $W_O$ becomes $4096\times 512$, whereas eight narrow heads cost the same as one wide head.
- Common error: narrow heads are not more expressive and narrowness does not cause specialization; a 64-wide head is a rank-64 special case of a 512-wide one, since $W_Q^{(a)}(W_K^{(a)})^\top \in \mathbb{R}^{512\times 512}$ has $\operatorname{rank} \le 64$, and heads differ because of initialization and training and are partly redundant (Voita et al. 2019; Michel et al. 2019).
- Common error: full-width heads were not shown to be worse, they were never tested; Vaswani Table 3 row A varied $h \in \{1,4,8,16,32\}$ at fixed total width, where 8 heads beat 1 head by about $0.9$ BLEU (Bilingual Evaluation Understudy) and slightly beat 16 and 32, and row B shows $d_k < 64$ hurts.
- Common error: $h d_k = d_{\text{model}}$ is not required, only a convention; $W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ maps back for any $h$, $d_k \ne d_v$ is allowed, and Bhojanapalli et al. 2020 widen $d_k$ and gain at long lengths.
- Two heads keep $\vec o^{(1)} \approx \vec v^{(1)}_{\text{cat}}$ and $\vec o^{(2)} \approx \vec v^{(2)}_{\text{mat}}$ separate, whereas one head returns $0.5\vec v_{\text{cat}} + 0.5\vec v_{\text{mat}}$ (lossy average, cannot recover what came from where).

### 8.4 Concatenation and the output projection
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#8.4 Concatenation and the output projection|§8.4]]*

$$Y = \operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O = \sum_{a=1}^h O^{(a)}W_O^{(a)} \in \mathbb{R}^{n\times d_{\text{model}}},\qquad W_O \in \mathbb{R}^{hd\times d_{\text{model}}},\ W_O^{(a)} \in \mathbb{R}^{d\times d_{\text{model}}}$$

- Concatenation gives $\mathbb{R}^{n\times hd}$ ($= \mathbb{R}^{n\times d_{\text{model}}}$ when $hd = d_{\text{model}}$); it preserves the separate answers, averaging would merge them.
- Concatenate-then-project equals project-each-head-then-sum (block matrix multiplication); heads only meet as a sum; $W_O$ restores width $d_{\text{model}}$ for the residual.

| Stage ($d_{\text{model}} = 512$, $h = 8$, $d = 64$) | Shape |
|---|---|
| Input $X$ | $n\times 512$ |
| $Q^{(a)}, K^{(a)}$ or $V^{(a)}$ for one head | $n\times 64$ |
| Attention weights $A^{(a)}$ for one head | $n\times n$ (the only quadratic entry) |
| Output $O^{(a)}$ of one head | $n\times 64$ |
| Concatenated $O_{\text{concat}}$ | $n\times 512$ |
| Final $Y$ | $n\times 512$ |

---

## 9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]]*

$$\vec k_{\text{pos}}^\top = \vec x_{\text{pos}}^\top W_K \in \mathbb{R}^{1\times d_k},\quad \vec q_{\text{pos}}^\top = \vec x_{\text{pos}}^\top W_Q \in \mathbb{R}^{1\times d_k},\quad \vec v_{\text{pos}}^\top = \vec x_{\text{pos}}^\top W_V \in \mathbb{R}^{1\times d_v}$$

$$H = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \in \mathbb{R}^{n\times d_v},\qquad \vec h_i = \sum_{j=1}^n s_{i,j}\,\vec v_j \in \mathbb{R}^{d_v},\qquad \sum_{j=1}^n s_{\text{pos},j} = 1$$

- $Q, K \in \mathbb{R}^{n\times d_k}$, $V \in \mathbb{R}^{n\times d_v}$, $s_{i,j}$ post-softmax weight (called $A_{ij}$ in [[#7. Scaled Dot-Product Attention, Derived|§7]]); a query must be compared with all keys.
- Matching query and key widths ($d_q = d_k$) is required; often $d_k = d_v$ for simplicity.
- Attention itself has no learnable parameters (weighted averages of rows of $V$); all learning is in $W_Q, W_K, W_V, W_O$; that is also why it works for any $n$.
- Source inconsistency: slide text says "divide by the dimensionality of the key vector" but the formula uses $\sqrt{d_k}$ (dividing by $d_k$ overcorrects).

---

## 10. Multi-Head Attention in $d_k$, $d_v$ Notation
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]]*

$$\operatorname{MultiHead}(X_Q, X_K, X_V) = \operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)W_O \in \mathbb{R}^{n_q\times d_{\text{model}}},\quad \operatorname{head}_a = \operatorname{Attention}\big(X_Q W_Q^{(a)}, X_K W_K^{(a)}, X_V W_V^{(a)}\big) \in \mathbb{R}^{n_q\times d_v}$$

- $X_Q \in \mathbb{R}^{n_q\times d_{\text{model}}}$, $X_K, X_V \in \mathbb{R}^{n_k\times d_{\text{model}}}$; $W_Q^{(a)}, W_K^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_V^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_v}$, $W_O \in \mathbb{R}^{hd_v\times d_{\text{model}}}$.
- Shapes: $\operatorname{head}_a \in \mathbb{R}^{n\times d_v}$; concatenation $\mathbb{R}^{n\times hd_v}$; output $\mathbb{R}^{n\times d_{\text{model}}}$.
- $d_k$ is contracted away inside $(X_QW_Q^{(a)})(X_KW_K^{(a)})^\top \in \mathbb{R}^{n\times n}$ and never appears in the output, which is why it can differ from $d_v$.

| Use | $X_Q$ from | $X_K, X_V$ from | Mask |
|---|---|---|---|
| Encoder self-attention | encoder | encoder | padding only (bidirectional) |
| Decoder masked self-attention | decoder | decoder | causal + padding |
| Encoder-decoder attention | decoder | encoder | source padding |

- All three are the same function $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$; only sources and mask differ. GPT-style models use only row 2.

---

## 11. Residual Connections, Revisited
*Full notes: [[Lecture_05_Attention_and_Multi_Head_Attention#11. Residual Connections, Revisited|§11]]*

$$\text{Output} = \operatorname{LayerNorm}\big(\vec x + \operatorname{Sublayer}(\vec x)\big),\qquad \vec x,\ \operatorname{Sublayer}(\vec x) \in \mathbb{R}^{d_{\text{model}}}$$

- Every sub-layer (MHA and FFN, feed-forward network) is wrapped this way; it appears twice per encoder layer and three times per decoder layer.
- This is post-norm; most models since about 2020 use pre-norm, $\vec x + \operatorname{Sublayer}(\operatorname{LayerNorm}(\vec x))$, which trains more stably at depth.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Projections | $Q = XW_Q$, $K = XW_K$, $V = XW_V$; $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}}\times d}$ | [[#2. Building the Encoder Picture Query, Key, Value\|§2]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.2 Steps 1-2 project, then compare\|full §7.2]] |
| Score | $\vec q_i^\top\vec k_j = \sum_{r=1}^d q_{ir}k_{jr}$; $QK^\top \in \mathbb{R}^{n\times n}$ | [[#7.2 Steps 1-2 project, then compare\|§7.2]], [[Lecture_05_Attention_and_Multi_Head_Attention#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)\|full §9]] |
| Scaled scores | $S = QK^\top/\sqrt d$ | [[#7.3 Step 3 scale by $\sqrt d$\|§7.3]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.3 Step 3 scale by $\sqrt d$\|full §7.3]] |
| Variance | $\operatorname{Var}(\vec q_i^\top\vec k_j) = d$; after scaling $1$ (independent, mean 0, variance 1) | [[#7.3 Step 3 scale by $\sqrt d$\|§7.3]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.3 Step 3 scale by $\sqrt d$\|full §7.3]] |
| Softmax and derivative | $A_{ij} = e^{S_{ij}}/\sum_{r=1}^n e^{S_{ir}}$; $\partial A_{ij}/\partial S_{ij} = A_{ij}(1-A_{ij})$ | [[#7.4 The trouble with large scores\|§7.4]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.4 The trouble with large scores\|full §7.4]] |
| Attention | $O = \operatorname{softmax}(QK^\top/\sqrt d)V$; $\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j$ | [[#7.5 Step 4 retrieve, and the full formula\|§7.5]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.5 Step 4 retrieve, and the full formula\|full §7.5]] |
| Mask | $S = QK^\top/\sqrt d + M$; causal $M_{ij} = -\infty$ for $j > i$, else $0$ | [[#7.7 The additive mask\|§7.7]], [[Lecture_05_Attention_and_Multi_Head_Attention#7.7 The additive mask\|full §7.7]] |
| Per head | $O^{(a)} = \operatorname{softmax}(Q^{(a)}(K^{(a)})^\top/\sqrt d + M)V^{(a)} \in \mathbb{R}^{n\times d}$ | [[#8.3 Per-head equations and narrow heads\|§8.3]], [[Lecture_05_Attention_and_Multi_Head_Attention#8.3 Per-head equations and narrow heads\|full §8.3]] |
| MHA | $\operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O = \sum_{a=1}^h O^{(a)}W_O^{(a)} \in \mathbb{R}^{n\times d_{\text{model}}}$ | [[#8.4 Concatenation and the output projection\|§8.4]], [[Lecture_05_Attention_and_Multi_Head_Attention#8.4 Concatenation and the output projection\|full §8.4]] |
| $d_k, d_v$ form | $\operatorname{head}_a = \operatorname{Attention}(X_QW_Q^{(a)}, X_KW_K^{(a)}, X_VW_V^{(a)}) \in \mathbb{R}^{n_q\times d_v}$; $W_O \in \mathbb{R}^{hd_v\times d_{\text{model}}}$ | [[#10. Multi-Head Attention in $d_k$, $d_v$ Notation\|§10]], [[Lecture_05_Attention_and_Multi_Head_Attention#10. Multi-Head Attention in $d_k$, $d_v$ Notation\|full §10]] |
| Split | $d = d_{\text{model}}/h$ ($512/8 = 64$) | [[#3. Multi-Head Attention The First Pass\|§3]], [[Lecture_05_Attention_and_Multi_Head_Attention#8.3 Per-head equations and narrow heads\|full §8.3]] |
| Residual and LayerNorm | $\operatorname{LayerNorm}(\vec x + \operatorname{Sublayer}(\vec x))$ | [[#4. Residual Connections and Layer Normalization\|§4]], [[#11. Residual Connections, Revisited\|§11]] |
| LayerNorm | $\vec\gamma\odot(\vec x-\mu\vec 1)/\sqrt{\sigma^2+\epsilon} + \vec\beta$, per token | [[#4. Residual Connections and Layer Normalization\|§4]], [[Lecture_05_Attention_and_Multi_Head_Attention#4. Residual Connections and Layer Normalization\|full §4]] |
| Cost per layer ($hd = d_{\text{model}}$, no biases) | parameters $4d_{\text{model}}^2$; attention weights $hn^2$; $QK^\top$ FLOPs (floating-point operations) $2hn^2 d_k$ | [[#3. Multi-Head Attention The First Pass\|§3]], [[Lecture_05_Attention_and_Multi_Head_Attention#8.4 Concatenation and the output projection\|full §8.4]] |

---

## Summary

- **Why self-attention ([[#1. Revision Why Self-Attention Exists|§1]], [[#6. Attention Intuition|§6]])**
  - Direct one-hop link between every pair, all positions in parallel, at the price of $n^2$ comparisons.
  - Recipe: compare, normalize, blend; the soft blend is differentiable where a hard argmax is not.
  - Keys are for being found, values for being used; $W_Q = W_K$ makes scores symmetric, $W_V = I$ returns only raw-embedding mixtures.
- **Query, key, value and scaled dot-product attention ([[#2. Building the Encoder Picture Query, Key, Value|§2]], [[#7. Scaled Dot-Product Attention, Derived|§7]])**
  - $O = \operatorname{softmax}(QK^\top/\sqrt d + M)V$, same $W_Q, W_K, W_V$ at every position of a head; the only quadratic tensor is the $n\times n$ score matrix.
  - Divide by $\sqrt d$: variance $d \to 1$; by $d$ it overcorrects to $1/d$ and a near-uniform softmax; an approximation, not a training-long guarantee.
  - Large scores saturate softmax; gradient $A_{ij}(1-A_{ij})$ falls about $664\times$ ($0.223$ vs $3.35\times 10^{-4}$).
  - Score zero still gets weight ($e^0 = 1$); the $-\infty$ mask goes before softmax so rows renormalize; causal mask $-\infty$ for $j > i$.
  - Example: query $(\sqrt 2, 0)$ with the three keys gives weights $(0.422, 0.155, 0.422)$ and output $(1.689, 1.155)$.
- **Multi-head attention ([[#3. Multi-Head Attention The First Pass|§3]], [[#8. From One Head to Many, Formally|§8]], [[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]])**
  - One head: one scalar $A_{ij}$ for every coordinate of $\vec v_j$; several heads with their own projections and softmaxes keep answers separate.
  - $d_{\text{model}} = 512$, $h = 8$, $d = 64$; heads see the full input; roles may emerge, they are not designed.
  - Concatenate then $W_O$ equals project each head then sum; $W_O$ mixes heads and restores width $d_{\text{model}}$.
  - Full-width heads cost $8\times$ more and are more expressive but untested; $hd_k = d_{\text{model}}$ is a convention; 8 heads beat 1 by about $0.9$ BLEU.
  - The three MHA uses (encoder, masked decoder, encoder-decoder) differ only in sources and mask.
- **Notation ([[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]])**
  - Attention has no learnable parameters; all learning is in $W_Q, W_K, W_V, W_O$; $d_k \ne d_v$ allowed.
- **Residuals and normalization ([[#4. Residual Connections and Layer Normalization|§4]], [[#11. Residual Connections, Revisited|§11]])**
  - $\operatorname{LayerNorm}(\vec x + \operatorname{Sublayer}(\vec x))$ per token over features with learned $\vec\gamma, \vec\beta$; post-norm here, pre-norm in most models since about 2020.
- **The decoder ([[#5. The Decoder|§5]])**
  - Masked self-attention is one-directional; teacher forcing trains in one pass but causes exposure bias; inference is sequential.
  - Encoder-decoder attention: $Q$ from decoder, $K, V$ from encoder, no causal mask.
