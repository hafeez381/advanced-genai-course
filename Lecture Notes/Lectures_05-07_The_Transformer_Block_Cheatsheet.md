---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[003-Attention-1.pdf]]'
- '[[003-Attention-2.pdf]]'
- '[[004-Residuals and Norms.pdf]]'
- '[[004-residuals-and-normalization.html]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lectures_05-07_The_Transformer_Block]] · ← [[Lecture_04_Long_Context_Extension_Cheatsheet]] · → [[Lecture_08_Activations_Cheatsheet]]
%% nav:end %%

# Lectures 5–7 — The Transformer Block (Cheatsheet)

*Final-exam review sheet for [[Lectures_05-07_The_Transformer_Block|Lectures 5–7]], in the same order as the full note: attention, the residual-and-norm wrapper, the decoder, then the cost of generation. Formulas, distinctions and claims to correct only; explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. Why Self-Attention (1.1 a need for context, 1.2 compare, normalize, blend)
- 2. Queries, Keys and Values (2.1 notation, 2.2 three learned roles)
- 3. Scaled Dot-Product Attention (3.1 compare, 3.2 scale by √d, 3.3 large scores, 3.4 the full formula, 3.5 numerical example, 3.6 the additive mask)
- 4. Multi-Head Attention (4.1 why one head is not enough, 4.2 one head per question, 4.3 concatenate then project, 4.4 why eight narrow heads, 4.5 the general form)
- 5. Residual Connections (5.1 Add and Norm, 5.2 keep the draft, 5.3 scalar gradients, 5.4 vectors and deep stacks)
- 6. Layer Normalization (6.1 why normalize, 6.2 LayerNorm, 6.3 learned scale and offset, 6.4 why not BatchNorm)
- 7. The Encoder Block (7.1 FFN, 7.2 post-norm with dropout, 7.3 stacking)
- 8. Where to Put the Norm (8.1 post-norm's problem, 8.2 warm-up, 8.3 output norm, 8.4 pre-norm, 8.5 peri-norm, 8.6 summary)
- 9. How to Compute the Norm, and Deeper Stacks (9.1 RMSNorm, 9.2 Llama's block, 9.3 DeepNorm)
- 10. The Decoder (10.1 masked self-attention, 10.2 cross-attention, 10.3 output projection, 10.4 three uses)
- 11. Autoregressive Generation (11.1 continuation probability, 11.2 next-token distribution, 11.3 parallel training, sequential inference)
- 12. The Cost of Attention (12.1 counting rule, 12.2 each stage, 12.3 total and cross-attention, 12.4 naive generation)
- 13. KV Cache (13.1 why old K, V never change, 13.2 what to cache, 13.3 worked example, 13.4 memory)
- 14. MQA and GQA (14.1 MQA, 14.2 specialization, 14.3 GQA, 14.4 dimensions and savings)
- 15. FlashAttention (15.1 memory traffic, 15.2 tiling, 15.3 online softmax, 15.4 tiled example, 15.5 what it saves)

## Concept Map

![[CS5326_L05-07_concept_map.svg|850]]

*Attention ([[#1. Why Self-Attention|§1]]–[[#4. Multi-Head Attention|§4]]) is wrapped by the residual and LayerNorm ([[#5. Residual Connections|§5]]–[[#7. The Encoder Block|§7]]); the wrapper's placement and computation are improved for depth ([[#8. Where to Put the Norm|§8]]–[[#9. How to Compute the Norm, and Deeper Stacks|§9]]); the decoder generates text ([[#10. The Decoder|§10]]–[[#11. Autoregressive Generation|§11]]); and the cost of generating is cut by the KV cache, MQA/GQA and FlashAttention ([[#12. The Cost of Attention|§12]]–[[#15. FlashAttention|§15]]).*

---

## 1. Why Self-Attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#1. Why Self-Attention|§1]]*

### 1.1 A need for context
*Full notes: [[Lectures_05-07_The_Transformer_Block#1.1 A need for context|§1.1]]*

- Self-attention lets a token look at other positions for clues that give a better encoding of it ("it" in "The chicken didn't cross the street because it was too tired"; a Winograd schema: "tired" → "wide" flips the answer).
- RNN (recurrent neural network): token 1 reaches token 50 through 49 sequential updates; self-attention gives a direct one-hop link between every pair, all positions at once, at the price of $n^2$ comparisons.
- "it" needs "cat" (long-range coreference) while "on" needs "sat"–"mat" (local syntax): two relation types in one sentence, the motivation for several heads.

### 1.2 Compare, normalize, blend
*Full notes: [[Lectures_05-07_The_Transformer_Block#1.2 Compare, normalize, blend|§1.2]]*

- Library: key = spine label, value = contents, query = question; take a little of every book, more from the best matches.
- Four steps to re-encode a word: dot product with every word including itself; softmax so weights sum to 1; scale each word's vector by its weight; sum.
- The soft blend is differentiable; a hard argmax has zero gradient almost everywhere.
- Each word's computation depends only on the input embeddings, never on another word's output, so all $n$ computations are one matrix multiply (why Transformers displaced RNNs).

---

## 2. Queries, Keys and Values
*Full notes: [[Lectures_05-07_The_Transformer_Block#2. Queries, Keys and Values|§2]]*

### 2.1 Notation
*Full notes: [[Lectures_05-07_The_Transformer_Block#2.1 Notation|§2.1]]*

- $X \in \mathbb{R}^{n\times d_{\text{model}}}$, row $i$ is $\vec x_i^\top$; $h$ heads indexed $a$; $d_k$ query/key width, $d_v$ value width; $d = d_k = d_v = d_{\text{model}}/h$ in the usual case ($d$ is never the model width).
- $W_Q^{(a)}, W_K^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_V^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_v}$, $W_O \in \mathbb{R}^{hd_v\times d_{\text{model}}}$; $S, A \in \mathbb{R}^{n\times n}$ are scores before and weights after the row-wise softmax.
- $L$ layers, $B$ batch size, $\mathcal L$ loss; big-O is $\mathcal O(\cdot)$ so $O$ stays the head output.

### 2.2 Three learned roles
*Full notes: [[Lectures_05-07_The_Transformer_Block#2.2 Three learned roles|§2.2]]*

$$\vec q_i^\top = \vec x_i^\top W_Q,\quad \vec k_i^\top = \vec x_i^\top W_K,\quad \vec v_i^\top = \vec x_i^\top W_V;\qquad Q = XW_Q,\ K = XW_K,\ V = XW_V$$

- $\vec x_i$ = token embedding + positional encoding $\vec p_i$ (knows what and where, not yet who to match); the matching is learned.

| Vector | Analogy | Role |
|---|---|---|
| Query | the search typed | what this token is looking for |
| Key | titles and keywords | how it advertises itself to be found |
| Value | the page returned | what it delivers once chosen |

- Same $W_Q, W_K, W_V$ at every position within one head of one layer, so parameters do not grow with $n$; different heads and layers have their own.
- A query is also matched with its own key; $Q$ and $K$ must share a width, $V$ can differ.
- Keys are for being found, values for being used (search for an animate noun, mix in the content of "chicken").
- Common error: one projection for queries and keys is not enough; $W_Q = W_K$ makes scores symmetric, $S_{ij} = \vec x_i^\top W_QW_Q^\top\vec x_j = S_{ji}$, but "it" needs "chicken" more than the reverse.
- $W_V = I_{d_{\text{model}}}$ would only return mixtures of raw embeddings.

---

## 3. Scaled Dot-Product Attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#3. Scaled Dot-Product Attention|§3]]*

### 3.1 Compare
*Full notes: [[Lectures_05-07_The_Transformer_Block#3.1 Compare|§3.1]]*

$$\vec q_i^\top\vec k_j = \sum_{r=1}^d q_{ir}k_{jr},\qquad QK^\top \in \mathbb{R}^{n\times n}\ \ \big((n\times d)(d\times n)\big)$$

- Common error: the score is a learned compatibility, not semantic similarity; a pronoun can seek a noun.
- A query must be compared with all keys.

### 3.2 Scale by the square root of the head width
*Full notes: [[Lectures_05-07_The_Transformer_Block#3.2 Scale by the square root of the head width|§3.2]]*

Assume all entries $q_{ir}, k_{jr}$ are independent with mean $0$ and variance $1$. Then

$$\begin{aligned}
\operatorname{Var}(q_{ir}k_{jr}) &= \mathbb{E}[q_{ir}^2k_{jr}^2] - \big(\mathbb{E}[q_{ir}k_{jr}]\big)^2 && \text{(} \operatorname{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 \text{)}\\
&= \mathbb{E}[q_{ir}^2]\,\mathbb{E}[k_{jr}^2] - \big(\mathbb{E}[q_{ir}]\,\mathbb{E}[k_{jr}]\big)^2 && \text{(independence)}\\
&= 1\cdot 1 - 0 = 1 && \text{(} \mathbb{E}[X^2] = \operatorname{Var}(X) + (\mathbb{E}[X])^2 = 1 \text{, and } \mathbb{E}[X] = 0 \text{)}\\[4pt]
\operatorname{Var}(\vec q_i^\top\vec k_j) &= \operatorname{Var}\Big(\textstyle\sum_{r=1}^d q_{ir}k_{jr}\Big) = \sum_{r=1}^d \operatorname{Var}(q_{ir}k_{jr}) = d && \text{(terms for different } r \text{ are independent, so variances add)}\\[4pt]
\operatorname{Var}\!\big(\vec q_i^\top\vec k_j/\sqrt d\big) &= \operatorname{Var}(\vec q_i^\top\vec k_j)/(\sqrt d)^2 = d/d = 1 && (\operatorname{Var}(Z/c) = \operatorname{Var}(Z)/c^2 \text{, with } c = \sqrt d)
\end{aligned}$$

- A wider head should not become more confident just because it has more coordinates.
- Common error: dividing by $d$ overcorrects; variance becomes $1/d$, scores bunch, softmax goes nearly uniform, attention degenerates into averaging (fluctuations grow like $\sqrt d$, not $d$).
- The assumptions hold mostly at initialization; $\sqrt d$ is a fixed correction, not a guarantee of unit variance through training (why YaRN adds a temperature, [[Lecture_04_Long_Context_Extension_Cheatsheet|Lecture 4]]).
- The Weng slide says "divide by the dimensionality of the key vector" but the formula uses $\sqrt{d_k}$; the formula is right.

### 3.3 The trouble with large scores
*Full notes: [[Lectures_05-07_The_Transformer_Block#3.3 The trouble with large scores|§3.3]]*

$$A_{ij} = \frac{e^{S_{ij}}}{\sum_{r=1}^n e^{S_{ir}}},\qquad \frac{\partial A_{ij}}{\partial S_{ij}} = A_{ij}(1-A_{ij}),\qquad \frac{\partial A_{ir}}{\partial S_{ij}} = -A_{ir}A_{ij}\ (r\ne j)$$

- $\operatorname{softmax}([1,2,3]) \approx [0.090, 0.245, 0.665]$; $\operatorname{softmax}([8,16,24]) \approx [1.1\times10^{-7}, 3.35\times10^{-4}, 0.999665]$.
- Softmax preserves order; large scores make it a nearly hard selection.
- Gradient $\approx 0.223$ at $A = 0.665$ vs $\approx 3.35\times10^{-4}$ at $A = 0.999665$: about $664\times$ less (the saturated regime, the original paper's reason for $\sqrt d$).

### 3.4 Retrieve, and the full formula
*Full notes: [[Lectures_05-07_The_Transformer_Block#3.4 Retrieve, and the full formula|§3.4]]*

$$O = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V \in \mathbb{R}^{n\times d},\qquad \vec o_i = \sum_{j=1}^n A_{ij}\vec v_j$$

- Softmax acts on each row separately (one query's distribution over the $n$ keys).
- Order: compare ($QK^\top$), scale ($/\sqrt d$), normalize (row softmax), retrieve ($\times V$).
- Attention itself has no learnable parameters; all learning is in $W_Q, W_K, W_V, W_O$, which is also why it works for any $n$.

### 3.5 A numerical example
*Full notes: [[Lectures_05-07_The_Transformer_Block#3.5 A numerical example|§3.5]]*

- $\vec q = (\sqrt2, 0)^\top$; keys $(1,0)^\top, (0,1)^\top, (1,1)^\top$; scaled scores $(1, 0, 1)$; weights $(e, 1, e)/(2e+1) \approx (0.422, 0.155, 0.422)$.
- Values $(2,0)^\top, (0,2)^\top, (2,2)^\top$ give $\vec o \approx (1.689, 1.155)^\top$.
- Common error: a score of zero does not mean "ignore"; $e^0 = 1$, so the token still gets $15.5\%$; exclusion needs $-\infty$.

### 3.6 The additive mask
*Full notes: [[Lectures_05-07_The_Transformer_Block#3.6 The additive mask|§3.6]]*

$$O = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d} + M\right)V,\qquad M_{ij} = \begin{cases}0 & \text{allowed}\\ -\infty & \text{otherwise}\end{cases},\qquad \text{causal: } M_{ij} = -\infty \text{ for } j > i$$

- $M \in \{0, -\infty\}^{n\times n}$, at least one allowed key per row; $e^{-\infty} = 0$, so a masked weight is exactly $0$ and the denominator stays positive.
- Common error: masking after softmax (zeroing) leaves rows summing to less than 1; adding $-\infty$ before softmax renormalizes the rest automatically.
- Two uses: padding mask (pad tokens) and causal mask (position $i$ sees $1,\dots,i$, a lower-triangular pattern).
- In code $-\infty$ is a large negative number such as $-10^9$, avoiding NaN on fully masked rows.

---

## 4. Multi-Head Attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#4. Multi-Head Attention|§4]]*

### 4.1 Why one head is not enough
*Full notes: [[Lectures_05-07_The_Transformer_Block#4.1 Why one head is not enough|§4.1]]*

- One head gives one distribution per query, and one scalar $A_{ij}$ multiplies all $d$ coordinates of $\vec v_j$.
- Common error: widening the head does not relax this coupling; only adding softmaxes (heads) does.
- Several readings at once: "left" (direction vs past tense); "Time flies like an arrow"; "Old men and women"; "I shot an elephant in my pajamas"; dangling modifiers ("Locked in a vault…", "Plunging a thousand feet…").
- A single softmax must compromise between readings; several heads hold them simultaneously.

| | Polysemy | Homonymy |
|---|---|---|
| Meaning | one word, related senses | different words, same form, unrelated |
| Examples | paper (material / newspaper / article), mouth (person / river), head (body / leader / top) | bank (money / river), bat (animal / sports), sole (only / fish / shoe) |
| Origin / dictionary | usually one; one headword | usually different; separate headwords |
| Quick test | metaphor or extension | pure coincidence |

### 4.2 One head per question
*Full notes: [[Lectures_05-07_The_Transformer_Block#4.2 One head per question|§4.2]]*

$$O^{(a)} = \operatorname{softmax}\!\left(\frac{Q^{(a)}(K^{(a)})^\top}{\sqrt d} + M\right)V^{(a)} \in \mathbb{R}^{n\times d},\qquad Q^{(a)} = XW_Q^{(a)},\ K^{(a)} = XW_K^{(a)},\ V^{(a)} = XW_V^{(a)}$$

- Purpose: different feature groups gather information with different attention patterns; heads work independently.
- One set of $W_Q, W_K, W_V$ is an attention head; each head has its own projections and its own softmax; the mask is shared.
- Common error: a head is not a fixed slice of the input; every head sees the full $d_{\text{model}}$ input and learns its own projection (the reshape in code happens after a dense projection).
- Head roles (syntactic, positional, semantic) may emerge in training; they are not designed.
- One head might return $0.5\vec v_{\text{cat}} + 0.5\vec v_{\text{mat}}$ (lossy); two heads keep the retrievals separate.

### 4.3 Concatenate, then project
*Full notes: [[Lectures_05-07_The_Transformer_Block#4.3 Concatenate, then project|§4.3]]*

$$\operatorname{MHA}(X) = \begin{bmatrix}O^{(1)} & \cdots & O^{(h)}\end{bmatrix}W_O = \sum_{a=1}^h O^{(a)}W_O^{(a)} \in \mathbb{R}^{n\times d_{\text{model}}}\qquad\text{(block matrix multiplication)}$$

- $W_O^{(a)} \in \mathbb{R}^{d\times d_{\text{model}}}$ are the vertical blocks of $W_O$; heads meet only as a sum.
- Concatenation keeps answers separate; averaging would merge them.
- Why $W_O$: learned combination, dimension preservation (enables residuals and stacking), cross-head interaction.
- Encoders other than the first skip the embedding and start from the encoder below.
- Shapes ($512, 8, 64$): $X$ is $n\times512$; each $Q^{(a)}, K^{(a)}, V^{(a)}, O^{(a)}$ is $n\times64$; $A^{(a)}$ is $n\times n$ (the only quadratic one); concatenation and output are $n\times512$.

### 4.4 Why eight narrow heads
*Full notes: [[Lectures_05-07_The_Transformer_Block#4.4 Why eight narrow heads|§4.4]]*

- $d_{\text{model}} = 512$, $h = 8$, $d = 64$ (found empirically); fewer heads are richer but catch fewer patterns, more heads catch more patterns with less capacity each.
- Full-width heads ($d = 512$) cost $8\times$ more ($W_O$ becomes $4096\times512$).
- Common error: narrow heads are not more expressive; a 64-wide head is a rank-64 special case of a 512-wide one, and narrowness does not cause specialization (initialization and training do; heads are partly redundant).
- Vaswani Table 3: 8 heads beat 1 by about 0.9 BLEU (Bilingual Evaluation Understudy) and slightly beat 16 and 32; full-width heads were never tested; $d_k < 64$ hurts.
- $hd_k = d_{\text{model}}$ is a convention, not a rule; $d_k \ne d_v$ is allowed (Bhojanapalli et al. widen $d_k$).
- Per layer, no biases: $4d_{\text{model}}^2$ parameters, $hn^2$ weights, $2hn^2d$ score FLOPs.

### 4.5 The general form
*Full notes: [[Lectures_05-07_The_Transformer_Block#4.5 The general form|§4.5]]*

$$\operatorname{MultiHead}(X_Q, X_K, X_V) = \operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)W_O,\qquad \operatorname{head}_a = \operatorname{Attention}(X_QW_Q^{(a)}, X_KW_K^{(a)}, X_VW_V^{(a)}) \in \mathbb{R}^{n_q\times d_v}$$

- $X_Q \in \mathbb{R}^{n_q\times d_{\text{model}}}$, $X_K, X_V \in \mathbb{R}^{n_k\times d_{\text{model}}}$; output $n_q\times d_{\text{model}}$.
- $d_k$ is contracted away inside the $n_q\times n_k$ scores and never reaches the output, which is why it can differ from $d_v$.

---

## 5. Residual Connections
*Full notes: [[Lectures_05-07_The_Transformer_Block#5. Residual Connections|§5]]*

### 5.1 Add and Norm in the 2017 Transformer
*Full notes: [[Lectures_05-07_The_Transformer_Block#5.1 Add and Norm in the 2017 Transformer|§5.1]]*

- Every attention and FFN (feed-forward network) sub-layer is followed by "Add & Norm": Add = residual, Norm = LayerNorm.
- Three problems: magnitudes drift (normalize), attention's weighted average dilutes the token's own position (the skip adds it back), vanishing gradients (the identity path carries them).
- Without residuals, position would be averaged away layer by layer.

### 5.2 Keep the draft, add edits
*Full notes: [[Lectures_05-07_The_Transformer_Block#5.2 Keep the draft, add edits|§5.2]]*

$$\vec y = \vec x + F(\vec x),\qquad F : \mathbb{R}^{d_{\text{model}}}\to\mathbb{R}^{d_{\text{model}}}\ \text{(He et al., 2016, ResNets)}$$

| Desired behaviour | Without a residual | With a residual |
|---|---|---|
| Preserve the input | learn $F(\vec x) = \vec x$ | learn $F(\vec x) = \vec 0$ |
| Small adjustment $\Delta(\vec x)$ | learn $\vec x + \Delta(\vec x)$ | learn $\Delta(\vec x)$ |

- The running sum through the stack is the residual stream; $\vec x$ is this sub-layer's input, not necessarily the model's.
- A zero update is easier to learn than an identity through nonlinearities; updates can still be large or negative.
- Common error: the residual does not guarantee information survives (an update can cancel parts of $\vec x$) and skips no computation ($F(\vec x)$ is still evaluated).
- Its main benefit is trainability, a backward-pass story.

### 5.3 Gradients through a scalar residual block
*Full notes: [[Lectures_05-07_The_Transformer_Block#5.3 Gradients through a scalar residual block|§5.3]]*

$$\text{no residual: } \frac{\partial\mathcal L}{\partial x} = \frac{\partial\mathcal L}{\partial y}F'(x);\qquad \text{residual: } \frac{dy}{dx} = 1 + F'(x),\quad \frac{d\mathcal L}{dx} = \underbrace{\frac{d\mathcal L}{dy}}_{\text{direct}} + \underbrace{\frac{d\mathcal L}{dy}F'(x)}_{\text{learned}}$$

- Small $\lvert F'\rvert$ repeated over many layers is the vanishing gradient problem; the 1 gives a unit change along the direct branch.
- Example: $F(x) = 0.1x$, $x = 2$, $y = 2.2$, $y^* = 3$, $\mathcal L = \tfrac12(y-y^*)^2$: $d\mathcal L/dy = -0.8$, $dy/dx = 1.1$, $d\mathcal L/dx = -0.8 - 0.08 = -0.88$.
- Example: incoming 2, $F' = 0.01$: $0.02$ through $F$ alone, $2.02$ with the residual.

### 5.4 Vectors and deep stacks
*Full notes: [[Lectures_05-07_The_Transformer_Block#5.4 Vectors and deep stacks|§5.4]]*

$$\frac{\partial\vec y}{\partial\vec x} = I_{d_{\text{model}}} + J_F,\qquad \nabla_{\vec x}\mathcal L = (I + J_F)^\top\vec\delta = \vec\delta + J_F^\top\vec\delta$$

- $J_F \in \mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}$ is the Jacobian, $(J_F)_{ij} = \partial F_i/\partial x_j$; $\vec\delta = \nabla_{\vec y}\mathcal L$ (the slides write $\vec g$).
- The extra 1 is only on the diagonal (the shortcut links each coordinate to itself); the transpose appears because backprop sums over output coordinates.
- $L$ blocks: $\nabla_{\vec x^{(0)}}\mathcal L = (I + J_{F_1}^\top)\cdots(I + J_{F_L}^\top)\nabla_{\vec x^{(L)}}\mathcal L$.
- Common error: residuals do not guarantee against all gradient problems; the contributions add and can cancel or grow.
- Anything placed on the shortcut sits in the gradient's direct route (why norm placement matters, [[#8. Where to Put the Norm|§8]]).

---

## 6. Layer Normalization
*Full notes: [[Lectures_05-07_The_Transformer_Block#6. Layer Normalization|§6]]*

### 6.1 Why normalize
*Full notes: [[Lectures_05-07_The_Transformer_Block#6.1 Why normalize|§6.1]]*

- Repeated adds make feature magnitudes drift; normalization gives each sub-layer consistently scaled inputs, stabilizes training and allows higher learning rates.
- Common error: normalization does not guarantee every activation or gradient stays small.
- Without residuals and normalization you cannot stack 12, 24 or 96 layers.
- How to compute and where to place a norm are independent choices (Llama: RMSNorm + pre-norm).

### 6.2 LayerNorm, step by step
*Full notes: [[Lectures_05-07_The_Transformer_Block#6.2 LayerNorm, step by step|§6.2]]*

$$\mu = \frac{1}{d_{\text{model}}}\sum_{j} x_j,\qquad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{j}(x_j - \mu)^2,\qquad \hat{\vec x} = \frac{\vec x - \mu\vec 1}{\sqrt{\sigma^2 + \varepsilon}}$$

- LayerNorm (Ba, Kiros & Hinton, 2016) works across the $d_{\text{model}}$ features of one token, each row of $X$ separately; $\varepsilon > 0$ avoids division by almost zero.
- Example: $[1,2,3]^\top$: $\mu = 2$, $\sigma^2 = 2/3$, $\sigma \approx 0.816$, $\hat{\vec x} \approx [-1.225, 0, 1.225]^\top$.
- Mean 0, variance 1 exactly when $\varepsilon = 0$; with $\varepsilon > 0$ the variance is $\sigma^2/(\sigma^2+\varepsilon) < 1$.

### 6.3 Learned scale and offset
*Full notes: [[Lectures_05-07_The_Transformer_Block#6.3 Learned scale and offset|§6.3]]*

$$\operatorname{LN}(\vec x) = \vec\gamma\odot\frac{\vec x - \mu\vec 1}{\sqrt{\sigma^2+\varepsilon}} + \vec\beta,\qquad \vec\gamma, \vec\beta \in \mathbb{R}^{d_{\text{model}}}$$

- $\gamma_j$ scale (gain), $\beta_j$ offset (bias); $\mu, \sigma^2$ recomputed per token, $\vec\gamma, \vec\beta$ shared across all tokens of that module.
- Common error: the output need not have mean 0 or variance 1 (the network can undo the normalization), and it is not made Gaussian.
- For shape (batch, sequence, $d_{\text{model}}$) it normalizes the last dimension only; it never mixes tokens or examples.

### 6.4 Why not BatchNorm
*Full notes: [[Lectures_05-07_The_Transformer_Block#6.4 Why not BatchNorm|§6.4]]*

$$\operatorname{BN}(X)_{bj} = \gamma_j\frac{X_{bj} - \mu_j}{\sqrt{\sigma_j^2 + \varepsilon}} + \beta_j,\qquad \mu_j = \frac{1}{B}\sum_{r=1}^B X_{rj}$$

| | LayerNorm | BatchNorm (Ioffe & Szegedy, 2015) |
|---|---|---|
| Normalizes | each row (one example's features) | each column (one feature across the batch) |
| Statistics | per token, same in training and inference | current batch in training, stored running estimates at inference |
| Fit for Transformers | yes | no: depends on batch composition; noisy with small batches, padding, one-token decoding |

---

## 7. The Encoder Block
*Full notes: [[Lectures_05-07_The_Transformer_Block#7. The Encoder Block|§7]]*

### 7.1 The feed-forward network
*Full notes: [[Lectures_05-07_The_Transformer_Block#7.1 The feed-forward network|§7.1]]*

$$\operatorname{FFN}(\vec x)^\top = \max(\vec 0^\top, \vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top,\qquad W_1 \in \mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}},\ W_2 \in \mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}$$

- Adds non-linearity and parameters, applied to each position independently: attention mixes tokens, the FFN transforms each token's features.

### 7.2 The post-norm block, with dropout
*Full notes: [[Lectures_05-07_The_Transformer_Block#7.2 The post-norm block, with dropout|§7.2]]*

$$\vec y = \operatorname{LN}\big(\vec x + \operatorname{Dropout}(F(\vec x))\big);\qquad X' = \operatorname{LN}_1(X + \operatorname{MHA}(X)),\quad X'' = \operatorname{LN}_2(X' + \operatorname{FFN}(X'))$$

- Post-norm: normalize after the residual addition; the two LayerNorms have separate parameters.
- The pattern appears twice per encoder layer and three times per decoder layer.
- The original model (about 37,000-token vocabulary) normalized often: after positional encodings and after each sub-layer.

$$\operatorname{Dropout}(\vec f)_i = \frac{\xi_i f_i}{1 - p_{\text{drop}}},\qquad \xi_i \stackrel{\text{i.i.d.}}{\sim}\operatorname{Bernoulli}(1 - p_{\text{drop}}),\qquad \mathbb{E}[\operatorname{Dropout}(\vec f)_i \mid f_i] = f_i$$

- Dropout zeroes random activations in training (a fresh choice each time) so the network cannot over-depend on feature combinations.
- Example: $[2,4,6,8]$ with $p_{\text{drop}} = 0.5$ can give $[4,0,12,0]$ (inverted dropout doubles survivors).
- Dropout is off at inference with no extra scaling, because the scaling was done in training; base Transformer $p_{\text{drop}} = 0.1$, applied before the addition.

### 7.3 Stacking the encoder
*Full notes: [[Lectures_05-07_The_Transformer_Block#7.3 Stacking the encoder|§7.3]]*

- $L = 6$ blocks ($N = 6$ in the paper); later blocks start from the block below.
- After the encoder each token carries word (embedding), positional (encoding) and contextual (self-attention) information, trained in parallel.

---

## 8. Where to Put the Norm
*Full notes: [[Lectures_05-07_The_Transformer_Block#8. Where to Put the Norm|§8]]*

### 8.1 The problem with post-norm
*Full notes: [[Lectures_05-07_The_Transformer_Block#8.1 The problem with post-norm|§8.1]]*

$$\vec z = \vec x + F(\vec x),\ \ \vec y = \operatorname{LN}(\vec z):\qquad \vec\delta_{\text{LN}} = J_{\operatorname{LN}}^\top\vec\delta,\qquad \nabla_{\vec x}\mathcal L = \vec\delta_{\text{LN}} + J_F^\top\vec\delta_{\text{LN}}$$

- The direct branch bypasses $F$ but still passes through LayerNorm, so the direct gradient is $\vec\delta_{\text{LN}}$, not $\vec\delta$.
- Repeated normalization Jacobians change gradient size and direction: no clean identity path, more sensitivity to initialization and learning rate.
- Xiong et al. (2020): large expected parameter gradients near the output at initialization for post-norm, hence warm-up.
- Common error: post-norm does not always fail; it worked in the original Transformer and BERT (Bidirectional Encoder Representations from Transformers).

### 8.2 Learning-rate warm-up
*Full notes: [[Lectures_05-07_The_Transformer_Block#8.2 Learning-rate warm-up|§8.2]]*

$$\eta_\nu = \eta_{\text{peak}}\frac{\nu}{T_{\text{warm}}},\qquad \nu \in \{1,\dots,T_{\text{warm}}\}$$

- $\eta_{\text{peak}} = 0.001$, $T_{\text{warm}} = 1000$: steps 100, 500, 1000 give 0.0001, 0.0005, 0.001.
- 2017: linear for 4,000 steps, then inverse square root ($\eta \propto 1/\sqrt\nu$).
- Common error: warm-up is not a pause; training and updates happen throughout.
- Common error: normalizing forward activations does not keep backward gradients small.
- $w = 1$ with gradient 100: $\eta = 0.01$ sends $w$ to 0, $\eta = 0.0001$ to 0.99; warm-up keeps early updates small.
- Pre-norm has better-behaved initial gradients (Xiong et al. trained it without warm-up), but warm-up remains useful.

### 8.3 Output norm
*Full notes: [[Lectures_05-07_The_Transformer_Block#8.3 Output norm|§8.3]]*

$$\vec y = \vec x + \operatorname{Norm}(F(\vec x)),\qquad \nabla_{\vec x}\mathcal L = \vec\delta + J_H^\top\vec\delta\ \ (H = \operatorname{Norm}\circ F)$$

- Normalizes the update and keeps the shortcut clean.
- Problem 1: $F$'s input is not normalized and normalized updates still add up: $\vec x^{(L)} = \vec x^{(0)} + L\vec u$, so the stream norm grows linearly with depth.
- Problem 2: $X \mapsto cX$ gives $QK^\top \mapsto c^2QK^\top$ ($c = 10$ gives $100$), pushing softmax toward a hardmax.
- Common error: normalizing the attention output afterwards cannot undo which values were selected.
- Fixes: Swin Transformer V2's scaled cosine attention, $\vec q_i^\top\vec k_j/(\lVert\vec q_i\rVert_2\lVert\vec k_j\rVert_2\tau)$ (scale cancels); OLMo 2's QK-norm (normalize $\vec q_i, \vec k_j$ before the dot product), which worked best together with the reordered norm.

### 8.4 Pre-norm
*Full notes: [[Lectures_05-07_The_Transformer_Block#8.4 Pre-norm|§8.4]]*

$$\vec y = \vec x + F(\operatorname{Norm}(\vec x))$$

- Clean shortcut, and $F$ gets a controlled-scale input even as the stream grows; favourable initial gradients; GPT-2/GPT-3/Llama default and most models since about 2020.
- Pre-norm stacks add one final norm after the last block.
- Problem: the update is not normalized; $F$'s weights can still produce a large output that enters the stream.

| Design | Normalizes | Leaves unnormalized |
|---|---|---|
| Output norm | $F$'s update | $F$'s input |
| Pre-norm | $F$'s input | $F$'s update |

- Common error: pre-norm is a different allocation of scale control, not an automatic improvement over output norm.

### 8.5 Peri-norm
*Full notes: [[Lectures_05-07_The_Transformer_Block#8.5 Peri-norm|§8.5]]*

$$\vec y = \vec x + \operatorname{Norm}_{\text{out}}\big(F(\operatorname{Norm}_{\text{in}}(\vec x))\big)$$

- Input control, update control and a clean shortcut; the two norms have separate parameters (Peri-LN, Kim et al., 2025).
- Costs extra norm work; does not force the stream to constant magnitude; keeps a final norm after the stack. NormFormer is related.

### 8.6 Placement summary
*Full notes: [[Lectures_05-07_The_Transformer_Block#8.6 Placement summary|§8.6]]*

| Placement | Equation | Clean shortcut | Normalizes input | Normalizes update |
|---|---|---|---|---|
| Post-norm | $\operatorname{Norm}(\vec x + F(\vec x))$ | no | yes (previous block) | yes (with $\vec x$) |
| Output norm | $\vec x + \operatorname{Norm}(F(\vec x))$ | yes | no | yes |
| Pre-norm | $\vec x + F(\operatorname{Norm}(\vec x))$ | yes | yes | no |
| Peri-LN | $\vec x + \operatorname{Norm}_{\text{out}}(F(\operatorname{Norm}_{\text{in}}(\vec x)))$ | yes | yes | yes |

---

## 9. How to Compute the Norm, and Deeper Stacks
*Full notes: [[Lectures_05-07_The_Transformer_Block#9. How to Compute the Norm, and Deeper Stacks|§9]]*

### 9.1 RMSNorm
*Full notes: [[Lectures_05-07_The_Transformer_Block#9.1 RMSNorm|§9.1]]*

$$\operatorname{RMS}(\vec x) = \sqrt{\frac{1}{d_{\text{model}}}\sum_j x_j^2},\qquad \operatorname{RMSNorm}(\vec x)_j = \gamma_j\frac{x_j}{\sqrt{\frac{1}{d_{\text{model}}}\sum_r x_r^2 + \varepsilon}}$$

- RMSNorm (Zhang & Sennrich, 2019): magnitude control only, learned $\vec\gamma$, no $\vec\beta$.
- $[1,2,3]^\top$: $\operatorname{RMS} = \sqrt{14/3} \approx 2.160$, giving $\approx [0.463, 0.926, 1.389]^\top$; RMS 1, mean not 0.

$$\sigma^2 = \tfrac{1}{d_{\text{model}}}\textstyle\sum_j x_j^2 - \mu^2\ \Rightarrow\ \operatorname{RMS}(\vec x)^2 = \sigma^2 + \mu^2\ \Rightarrow\ \operatorname{RMS} = \sigma \iff \mu = 0$$

- Common error: RMSNorm is not LayerNorm with the mean subtraction deleted; the denominator also differs (RMS about zero vs standard deviation about the mean).
- Strength: simpler (no mean, no $\vec\beta$). Limitation: loses offset invariance, since $\operatorname{RMS}(\vec x + c\vec 1)^2 = \operatorname{RMS}(\vec x)^2 + 2c\mu + c^2$; $[1,2,3]$ and $[11,12,13]$ share a LayerNorm output but give RMSNorm outputs $\approx[0.463, 0.926, 1.389]$ and $\approx[0.915, 0.998, 1.081]$.
- Both cost $\mathcal O(d_{\text{model}})$ per token.

### 9.2 Llama's pre-RMSNorm block
*Full notes: [[Lectures_05-07_The_Transformer_Block#9.2 Llama's pre-RMSNorm block|§9.2]]*

$$X' = X + \operatorname{MHA}(\operatorname{RMSNorm}_1(X)),\qquad X'' = X' + \operatorname{FFN}(\operatorname{RMSNorm}_2(X'))$$

- Llama 3 reference implementation: same sub-layers as 2017, norm moved inside the branch, LayerNorm replaced by RMSNorm.

### 9.3 DeepNorm
*Full notes: [[Lectures_05-07_The_Transformer_Block#9.3 DeepNorm|§9.3]]*

$$\vec y = \operatorname{LN}\big(\alpha\vec x + F(\vec x; W)\big),\qquad W_{\text{initial}} = \beta_{\text{init}}W_{\text{standard}},\qquad \alpha > 1,\ \beta_{\text{init}} \in (0,1)$$

- DeepNorm (Wang et al., DeepNet): modifies post-norm so Transformers train to 1,000 layers.
- $\alpha$ strengthens the shortcut; $\beta_{\text{init}}$ shrinks the initial FFN matrices and $W_V, W_O$, not $W_Q, W_K$.
- Encoder-only: $\alpha = (2L)^{1/4}$, $\beta_{\text{init}} = (8L)^{-1/4}$ (from the paper, not the slides); $\beta_{\text{init}} = 0.2$ turns an initial weight $0.5$ into $0.1$.
- Common error: $\beta_{\text{init}}$ is applied once at initialization, not learned and not reapplied each forward pass.
- Common error: increasing $\alpha$ does not just scale the output, because LayerNorm follows the addition; it changes the balance between branches.
- Unlike pre-norm it keeps the norm on the direct route, retaining post-norm's typically better final quality; the initialization recipe is essential.

---

## 10. The Decoder
*Full notes: [[Lectures_05-07_The_Transformer_Block#10. The Decoder|§10]]*

- Own self-attention $W_Q, W_K, W_V$ plus a separate set for encoder-decoder attention; three sub-layers, each with residual and LayerNorm.
- $Y_0 \in \mathbb{R}^{n_{\text{dec}}\times d_{\text{model}}}$ shifted target embeddings + positions; $X_{\text{enc}} \in \mathbb{R}^{n_{\text{enc}}\times d_{\text{model}}}$ final encoder output.

### 10.1 Masked self-attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#10.1 Masked self-attention|§10.1]]*

$$Y_1 = \operatorname{LN}\big(Y_0 + \operatorname{MaskedMHA}(Y_0)\big),\qquad \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d} + M\right)V,\ \ M = 0 \text{ on and below the diagonal}, -\infty \text{ above}$$

- One-directional (auto-regressive): position $i$ sees $1,\dots,i$.
- Needed in decoder training with teacher forcing (gold previous tokens as input, so the gold future is in the tensor) and in both training and inference of decoder-only models like GPT.
- Without the mask, training would copy the answer and inference would fail.
- Exposure bias: training conditions on gold prefixes, inference on the model's own outputs.

### 10.2 Cross-attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#10.2 Cross-attention|§10.2]]*

$$Q = Y_1W_Q,\ K_{\text{enc}} = X_{\text{enc}}W_K,\ V_{\text{enc}} = X_{\text{enc}}W_V;\qquad Y_2 = \operatorname{LN}\big(Y_1 + \operatorname{CrossMHA}(Y_1, X_{\text{enc}})\big)$$

- $Q$ from the decoder, $K, V$ from the encoder; scores are $n_{\text{dec}}\times n_{\text{enc}}$.
- Common error: cross-attention has no causal mask; the whole source is known.
- The encoder's $K, V$ are computed once and reused at every step; cross-attention aligns output with input (the Urdu "cat" attends to "cat").
- At the first step, decoder self-attention has one term with weight 1, so its output is $\vec v_{D,0}$.

### 10.3 The output projection
*Full notes: [[Lectures_05-07_The_Transformer_Block#10.3 The output projection|§10.3]]*

$$Y_3 = \operatorname{LN}(Y_2 + \operatorname{FFN}(Y_2));\qquad \operatorname{Prob} = \operatorname{softmax}\big(Y_{\text{final}}W_{\text{vocab}} + \vec 1\vec b_{\text{vocab}}^\top\big) \in (0,1)^{n_{\text{dec}}\times|\mathcal V|}$$

- $W_{\text{vocab}} \in \mathbb{R}^{d_{\text{model}}\times|\mathcal V|}$, one column per vocabulary token; each row of $\operatorname{Prob}$ sums to 1.
- Trained with cross-entropy on the correct next token.
- Weight tying: $W_{\text{vocab}} = E_{\text{tok}}^\top$, so input and output share one representation.

### 10.4 One attention function, three uses
*Full notes: [[Lectures_05-07_The_Transformer_Block#10.4 One attention function, three uses|§10.4]]*

| Use | $X_Q$ from | $X_K, X_V$ from | Mask |
|---|---|---|---|
| Encoder self-attention | encoder | encoder | padding only (bidirectional) |
| Decoder masked self-attention | decoder | decoder | causal + padding |
| Encoder-decoder attention | decoder | encoder | source padding |

- All three are $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$; only sources and mask differ. GPT-style models use only row 2.

---

## 11. Autoregressive Generation
*Full notes: [[Lectures_05-07_The_Transformer_Block#11. Autoregressive Generation|§11]]*

### 11.1 Probability of a continuation
*Full notes: [[Lectures_05-07_The_Transformer_Block#11.1 Probability of a continuation|§11.1]]*

$$p(z_{P+1},\dots,z_{P+T}\mid z_1,\dots,z_P) = \prod_{r=1}^T p(z_{P+r}\mid z_1,\dots,z_{P+r-1})\qquad\text{(chain rule of probability)}$$

- $z_i \in \mathcal V$ tokens, $P \ge 1$ prompt length, $T \ge 1$ generated tokens; autoregressive = one token at a time.

### 11.2 The next-token distribution
*Full notes: [[Lectures_05-07_The_Transformer_Block#11.2 The next-token distribution|§11.2]]*

$$\vec\lambda_t = W_{\text{vocab}}^\top\vec r_t + \vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal V|},\qquad p(z_{t+1} = \cdot\mid z_{1:t}) = \operatorname{softmax}(\vec\lambda_t)$$

- $\vec r_t \in \mathbb{R}^{d_{\text{model}}}$ final-layer representation at the last position; $\vec\lambda_t$ logits (slides: $\ell_t$).
- Pick by $\arg\max$ or sampling, append, repeat.

### 11.3 Parallel training, sequential inference
*Full notes: [[Lectures_05-07_The_Transformer_Block#11.3 Parallel training, sequential inference|§11.3]]*

- Training is parallel: the target is known, every position is predicted in one forward pass, and the mask hides the future (teacher forcing: "The" → cat, "The cat" → sat, "The cat sat" → on).
- Inference is sequential: column $t+1$ needs column $t$'s token; in training, only the mask stops column 1 from reading column 3.
- Prefill: the whole prompt at once (many query positions). Decode: one new query position per layer per step.
- The naive loop reruns the whole growing prefix every step.

---

## 12. The Cost of Attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#12. The Cost of Attention|§12]]*

### 12.1 The counting rule and a toy model
*Full notes: [[Lectures_05-07_The_Transformer_Block#12.1 The counting rule and a toy model|§12.1]]*

$$(n_1\times n_2)(n_2\times n_3):\ n_1n_3(2n_2 - 1) \approx 2n_1n_2n_3 \text{ FLOPs} = \mathcal O(n_1n_2n_3)$$

- Example: $(3\times4)(4\times5)$ is 15 entries × 7 FLOPs = 105 FLOPs.
- Projection cost (making $Q, K, V$, applying $W_O$) vs interaction cost (scores and value mixing).
- Per layer, per sequence; multiply by $B\cdot L$. Common error: parallel hardware changes wall-clock time, not the arithmetic counted.
- Toy: $d_{\text{model}} = 8$, $h = 4$, $d = 2$, prompt "The cat" ($P = 2$), generate "sat on the" ($T = 3$); FFN and vocabulary projection excluded.

### 12.2 Cost of each stage
*Full notes: [[Lectures_05-07_The_Transformer_Block#12.2 Cost of each stage|§12.2]]*

| Operation | Per head | All heads ($hd = d_{\text{model}}$) |
|---|---|---|
| Q/K/V projections | $(n\times d_{\text{model}})(d_{\text{model}}\times d)$: $\mathcal O(nd_{\text{model}}d)$ | $\mathcal O(nd_{\text{model}}^2)$ |
| Scores $QK^\top$ | $(n\times d)(d\times n)$: $\mathcal O(n^2d)$ | $\mathcal O(n^2d_{\text{model}})$ |
| Softmax | $\mathcal O(n^2)$ | $\mathcal O(hn^2)$, absorbed |
| Value mixing $AV$ | $(n\times n)(n\times d)$: $\mathcal O(n^2d)$ | $\mathcal O(n^2d_{\text{model}})$ |
| Output projection | | $\mathcal O(nd_{\text{model}}^2)$ |

- Scaling by $1/\sqrt d$ adds only $\mathcal O(n^2)$. Toy: a query projection over 3 tokens is $3\times8\times2 = 48$ multiplications per head.

### 12.3 Total cost, causal masking and cross-attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#12.3 Total cost, causal masking and cross-attention|§12.3]]*

$$\mathcal O(\underbrace{nd_{\text{model}}^2}_{\text{per-token features}} + \underbrace{n^2d_{\text{model}}}_{\text{token exchange}}),\qquad \text{cross: } \mathcal O\big((t + n_{\text{enc}})d_{\text{model}}^2 + t\,n_{\text{enc}}\,d_{\text{model}}\big)$$

- "Quadratic" is the second term; projections dominate when $d_{\text{model}} > n$ (crossover at $n = d_{\text{model}}$).
- Common error: the causal mask does not remove the quadratic; $n(n+1)/2$ pairs is still $\mathcal O(n^2)$; skipping masked pairs saves a factor 2, masking a full matrix saves nothing.
- Encoder self-attention and causal decoder attention both cost $\mathcal O(nd_{\text{model}}^2 + n^2d_{\text{model}})$; prefill costs $\mathcal O(Pd_{\text{model}}^2 + P^2d_{\text{model}})$.

### 12.4 Naive generation is cubic
*Full notes: [[Lectures_05-07_The_Transformer_Block#12.4 Naive generation is cubic|§12.4]]*

$$\begin{aligned}C_{\text{no cache}} &= \mathcal O\Big(\textstyle\sum_{t=P}^{P+T-1}(td_{\text{model}}^2 + t^2d_{\text{model}})\Big) && \text{(one full-prefix pass per step)}\\ &= \mathcal O(T^2d_{\text{model}}^2 + T^3d_{\text{model}}) && \big(\textstyle\sum t = \mathcal O(T^2),\ \sum t^2 = T(T+1)(2T+1)/6 = \mathcal O(T^3),\ \text{fixed } P\big)\end{aligned}$$

- Every step recomputes $Q, K, V$, the $t\times t$ scores and all outputs, though earlier rows come out identical; the cubic term comes from recomputing a growing square matrix.

---

## 13. KV Cache
*Full notes: [[Lectures_05-07_The_Transformer_Block#13. KV Cache|§13]]*

### 13.1 Why old keys and values never change
*Full notes: [[Lectures_05-07_The_Transformer_Block#13.1 Why old keys and values never change|§13.1]]*

- In a causal Transformer, appending a token does not change any earlier token's representation: same allowed inputs, same outputs.
- Holds at every layer by induction (layer 1 unchanged, so layer 2's inputs are unchanged, and so on); assumes deterministic inference, fixed parameters, same position convention.

### 13.2 What to cache
*Full notes: [[Lectures_05-07_The_Transformer_Block#13.2 What to cache|§13.2]]*

$$\vec o_t^\top = \operatorname{softmax}\!\left(\frac{\vec q_t^\top K_{1:t}^\top}{\sqrt d}\right)V_{1:t},\qquad K_{\text{cache}} \leftarrow \begin{bmatrix}K_{\text{cache}}\\ \vec k_t^\top\end{bmatrix},\ V_{\text{cache}} \leftarrow \begin{bmatrix}V_{\text{cache}}\\ \vec v_t^\top\end{bmatrix}$$

- Cache keys (which positions matter) and values (the information).
- Common error: old queries are not cached; they produced old outputs and do not appear in the new one.
- Common error: old attention weights are not cached; $\vec q_t^\top\vec k_j \ne \vec q_{t-1}^\top\vec k_j$, so each new query scores afresh.
- Common error: the KV cache is not used in ordinary training (all $K, V$ computed in parallel); it is an inference optimization.

### 13.3 Worked example and savings
*Full notes: [[Lectures_05-07_The_Transformer_Block#13.3 Worked example and savings|§13.3]]*

- "sat" after prefilling "The cat": project only $\vec x_3$, append to $3\times2$ caches, one score row (no mask needed: all cached keys are at or before position 3), one output row; the same expression as without a cache.
- Per head: projection $\mathcal O(td_{\text{model}}d) \to \mathcal O(d_{\text{model}}d)$; scores and mixing $\mathcal O(t^2d) \to \mathcal O(td)$; softmax $\mathcal O(t^2) \to \mathcal O(t)$.
- Per step, all heads: $\mathcal O(td_{\text{model}}^2 + t^2d_{\text{model}}) \to \mathcal O(d_{\text{model}}^2 + td_{\text{model}})$.
- Toy totals: projected rows 9 → 4, score entries 29 → 11 (19 → 10 if masked pairs are skipped).

$$C_{\text{cache}} = \mathcal O\Big(Pd_{\text{model}}^2 + P^2d_{\text{model}} + \textstyle\sum_{t=P+1}^{P+T-1}(d_{\text{model}}^2 + td_{\text{model}})\Big) = \mathcal O(Td_{\text{model}}^2 + T^2d_{\text{model}})\ \text{(fixed } P)$$

- Real speedup also depends on hardware utilization and memory traffic.

### 13.4 Memory cost
*Full notes: [[Lectures_05-07_The_Transformer_Block#13.4 Memory cost|§13.4]]*

$$\text{MHA cache} = 2thd = 2t\,d_{\text{model}}\ \text{scalars per layer per sequence};\qquad \text{total bytes} = 2BLt\,d_{\text{model}}\,b_{\text{elem}}$$

- Toy: $2\times4\times4\times2 = 64$ scalars; $b_{\text{elem}} = 2$ bytes in FP16/BF16.
- Every new query must still read the whole cache.

---

## 14. MQA and GQA
*Full notes: [[Lectures_05-07_The_Transformer_Block#14. MQA and GQA|§14]]*

### 14.1 Multi-query attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#14.1 Multi-query attention|§14.1]]*

$$Q^{(1)},\dots,Q^{(h)} \in \mathbb{R}^{n\times d}\quad\text{but}\quad K^{(a)} = K,\ V^{(a)} = V \in \mathbb{R}^{n\times d}\ \text{for all } a$$

- MHA decoding suffers from a large cache and huge memory bandwidth (every token fetches all cached $K, V$); queries are not cached and add no storage.
- MQA (multi-query attention): $h$ queries, one key and one value; 32 heads give a 32× smaller cache; quality can drop.
- Common error: MQA is not obtained by deleting heads from a trained MHA model; the shared projections are trained as part of the architecture.
- Queries, scores, weights and outputs carry a head index; shared keys and values do not.

### 14.2 How heads still specialize
*Full notes: [[Lectures_05-07_The_Transformer_Block#14.2 How heads still specialize|§14.2]]*

$$\vec o^{(a)} = \sum_{j=1}^t A^{(a)}_j\vec v_j,\qquad A^{(a)}_j = \operatorname{softmax}\big(\vec q^{(a)\top}K^\top/\sqrt d\big)_j$$

- Heads still specialize because the queries differ: different weights give different mixtures of the same values.
- $K = I_2$, $\vec q^{(1)} = [1,0]^\top$, $\vec q^{(2)} = [0,1]^\top$: score rows $[1/\sqrt2, 0]$ and $[0, 1/\sqrt2]$, same keys, opposite preferences.
- Lost: head-specific $K/V$ subspaces; the single $K/V$ must serve every head.

### 14.3 Grouped-query attention
*Full notes: [[Lectures_05-07_The_Transformer_Block#14.3 Grouped-query attention|§14.3]]*

- GQA (grouped-query attention): groups of query heads share one $K/V$ pair; $h_{\text{kv}}$ groups, $h_{\text{kv}}$ divides $h$, $h/h_{\text{kv}}$ heads per group.
- 32 query heads: MHA $32Q, 32K, 32V$; MQA $32Q, 1K, 1V$; GQA e.g. $32Q, 8K, 8V$ (cache 4× smaller).
- Keeps most of MHA's quality with much of MQA's speed, which is why large LLMs (large language models) use it.

| | Worldview | Cache |
|---|---|---|
| MHA | each head its own | biggest |
| GQA | shared within groups | middle |
| MQA | one shared by all | smallest |

### 14.4 Dimensions and savings
*Full notes: [[Lectures_05-07_The_Transformer_Block#14.4 Dimensions and savings|§14.4]]*

$$\text{cache per layer per sequence:}\quad \text{MHA } 2thd = 2t\,d_{\text{model}},\qquad \text{GQA } 2th_{\text{kv}}d,\qquad \text{MQA } 2td$$

- Head width $d = d_{\text{model}}/h$ is unchanged; only the number of $K/V$ heads changes ($d_{\text{model}} = 4096$, $h = 32$, $d = 128$; $K$ per token is $32\times128$, $8\times128$ or $1\times128$).
- Common error: MQA's 128-dimensional $V$ does not shrink the output; 32 heads each produce a 128-vector, concatenated back to 4096.
- GQA cuts storage and read bandwidth by $h/h_{\text{kv}}$; toy cache 64 / 32 / 16 scalars (MHA / GQA / MQA).
- Toy per-new-token work (one $K$ head: $(1\times8)(8\times2) = 16$ mults):

| Quantity | MHA | MQA | GQA |
|---|---|---|---|
| Query heads / KV heads | 4 / 4 | 4 / 1 | 4 / 2 |
| Cached $K$/$V$ numbers | 64 | 16 | 32 |
| Q / K / V / output projection mults | 64 / 64 / 64 / 64 | 64 / 16 / 16 / 64 | 64 / 32 / 32 / 64 |
| Total projection mults | 256 | 160 | 192 |
| Score / value-mixing mults | 32 / 32 | 32 / 32 | 32 / 32 |


$$\text{projection mults per new token} = \underbrace{d_{\text{model}}^2}_{Q} + \underbrace{2d_{\text{model}}h_{\text{kv}}d}_{K,\,V} + \underbrace{d_{\text{model}}^2}_{W_O}$$

- Scores still need $htd = td_{\text{model}}$ multiplications; all three keep $\mathcal O(d_{\text{model}}^2 + td_{\text{model}})$.
- Common error: sharing changes constants, memory and flexibility, not per-query-head computation.

---

## 15. FlashAttention
*Full notes: [[Lectures_05-07_The_Transformer_Block#15. FlashAttention|§15]]*

### 15.1 Memory traffic is the bottleneck
*Full notes: [[Lectures_05-07_The_Transformer_Block#15.1 Memory traffic is the bottleneck|§15.1]]*

- FlashAttention: an exact attention algorithm that avoids writing the full $n\times n$ score matrix to GPU memory.
- $Q, K, V$ are $n\times d$ but $S, A$ are $n\times n$; on GPUs moving them through memory matters as much as the arithmetic.
- Hierarchy: registers → L1/shared SRAM (static RAM, small fast on-chip, per SM) → L2 (on-chip, shared) → HBM (high-bandwidth memory, large main memory); slower and larger going down.
- SM = Streaming Multiprocessor (worker station); SRAM = desk; HBM = warehouse.
- VRAM (video RAM) is the GPU's off-chip memory; HBM ⊂ VRAM; GDDR6/6X is cheaper with lower bandwidth (H100: HBM; RTX 4090: GDDR6X).
- On NVIDIA GPUs, SRAM is the unified per-SM pool implementing L1 cache and programmer-controlled shared memory; L2 is on-chip but much larger and shared by the whole GPU.

| GPU | Main memory | L1/shared SRAM per SM | Max shared per SM | L2 |
|---|---|---|---|---|
| A100 | 80 GB HBM2e | 192 KB | 164 KB | 40 MB |
| H100 SXM | 80 GB HBM3 | 256 KB | 228 KB | 50 MB |
| H200 | 141 GB HBM3e | ~256 KB | 228 KB | 50 MB |
| B200 | 180 GB HBM3e | 256 KB | 228 KB | 126 MB |
| RTX 4090 | 24 GB GDDR6X | 128 KB | configurable | 72 MB |

- H100: $80\,\text{GiB}/256\,\text{KiB} = 327{,}680\times$ more capacity in HBM than in one SM's SRAM ($312{,}500\times$ in decimal units), but SRAM is far faster; a full $n\times n$ matrix cannot fit in SRAM.
- Standard attention writes $S$ to HBM, reads it for softmax, writes $A$, reads $A$ again for $AV$.

### 15.2 Tiling
*Full notes: [[Lectures_05-07_The_Transformer_Block#15.2 Tiling|§15.2]]*

$$S_{ij} = Q_iK_j^\top/\sqrt d \in \mathbb{R}^{B_r\times B_c};\qquad \text{compute all} \to \text{store all} \to \text{reload all}\ \Longrightarrow\ \text{load tile} \to \text{compute} \to \text{consume} \to \text{discard}$$

- Never materialize the full $n\times n$ matrix in HBM; blocks $Q_i \in \mathbb{R}^{B_r\times d}$, $K_j, V_j \in \mathbb{R}^{B_c\times d}$ sized to fit SRAM.
- IO-aware attention (IO = memory reads and writes).

### 15.3 Online softmax
*Full notes: [[Lectures_05-07_The_Transformer_Block#15.3 Online softmax|§15.3]]*

- **Obstacle:** [[#15.2 Tiling|tiling]] only gives each step some of a row's scores, but each softmax weight needs every score in its row. Fix: accumulate the unnormalized numerator and denominator over key blocks, and divide at the end.

$$\begin{aligned}\vec o_i &= \frac{\sum_j e^{s_{ij}}\vec v_j}{\sum_r e^{s_{ir}}} = \frac{\vec{\mathcal A}_i}{Z_i} && (Z_i \text{ does not depend on } j)\\ &= \frac{\vec{\mathcal A}_{i,1} + \vec{\mathcal A}_{i,2}}{Z_{i,1} + Z_{i,2}} && \text{(sums split over disjoint key blocks)}\end{aligned}$$

- Common error: online softmax is not approximate and does not accumulate probabilities; it accumulates numerator and denominator, so it is exact.
- Merged average: $\vec o = w_{\text{old}}\vec o_{\text{old}} + w_{\text{block}}\vec o_{\text{block}}$, $w = Z_{\text{part}}/(Z_{\text{old}} + Z_{\text{block}})$, weights sum to 1 (slides: $\alpha, \beta$).
- Example: scores $[2,1,4,3]$, values $[10,20,30,40]$; block 1 keeps $Z_1 = e^2 + e$, $\mathcal A_1 = 10e^2 + 20e$; block 2 keeps $Z_2 = e^4 + e^3$, $\mathcal A_2 = 30e^4 + 40e^3$; $o \approx 30.31$; full softmax $[0.0871, 0.0321, 0.6439, 0.2369]$. Block 1's local $73.1\%/26.9\%$ split was right; its unknown share of total mass was $11.92\%$, giving $8.71\%$ and $3.21\%$.

**Numerical safety.** The exact version above can overflow, so each block works relative to its running max. For query $i$, let $\mathcal J$ be the set of key indices processed so far. The **running state** kept for query $i$ is the triple $(m_i, \tilde Z_i, \tilde{\vec{\mathcal A}}_i)$:

$$m_i = \max_{j\in\mathcal J}s_{ij},\qquad \tilde Z_i = \sum_{j\in\mathcal J}e^{s_{ij}-m_i},\qquad \tilde{\vec{\mathcal A}}_i = \sum_{j\in\mathcal J}e^{s_{ij}-m_i}\,\vec v_j$$

When a new key block arrives, the current running state becomes the **old** state, $(m_i^{\text{old}}, \tilde Z_i^{\text{old}}, \tilde{\vec{\mathcal A}}_i^{\text{old}}) = (m_i, \tilde Z_i, \tilde{\vec{\mathcal A}}_i)$, and the same triple computed from the new block alone is $(m_i^{\text{new}}, \tilde Z_i^{\text{new}}, \tilde{\vec{\mathcal A}}_i^{\text{new}})$, each taken relative to the block's own max. Merge the two by moving both to the larger max:

$$m_i' = \max\big(m_i^{\text{old}},\ m_i^{\text{new}}\big),\qquad \rho^{\text{old}} = e^{m_i^{\text{old}} - m_i'},\qquad \rho^{\text{new}} = e^{m_i^{\text{new}} - m_i'}$$

$$\tilde Z_i' = \rho^{\text{old}}\tilde Z_i^{\text{old}} + \rho^{\text{new}}\tilde Z_i^{\text{new}},\qquad \tilde{\vec{\mathcal A}}_i' = \rho^{\text{old}}\tilde{\vec{\mathcal A}}_i^{\text{old}} + \rho^{\text{new}}\tilde{\vec{\mathcal A}}_i^{\text{new}}$$

The primed values become the running state $(m_i, \tilde Z_i, \tilde{\vec{\mathcal A}}_i)$ again, and after the last block, $\vec o_i = \tilde{\vec{\mathcal A}}_i/\tilde Z_i$.

- Stable softmax subtracts the row max (cancels between numerator and denominator); if a new block raises the max, the old accumulators are rescaled by $\rho^{\text{old}} = e^{m_i^{\text{old}} - m_i'} \le 1$, no old scores revisited, because $e^{s - m_i^{\text{old}}}e^{m_i^{\text{old}} - m_i'} = e^{s - m_i'}$.
- Exactness comes from accumulating sums; numerical safety from the running max. Only the running state is kept per query: $m_i$, $\tilde Z_i$ (the paper's $\ell_i$) and $\tilde{\vec{\mathcal A}}_i$.

### 15.4 A worked tiled example
*Full notes: [[Lectures_05-07_The_Transformer_Block#15.4 A worked tiled example|§15.4]]*

- "The cat sat on", $d = 2$, $2\times2$ tiles, causal scores rows $[1], [0,1], [1,3,3], [1,2,3,4]$ ($Q$ back-solved from the slide's scores).
- Queries 1–2: finished from keys 1–2; the tile (queries 1–2, keys 3–4) is fully masked and skipped; $\vec o_2 \approx [0.2689, 0.7311]$.
- Query 3: max stays 3, $\rho = 1$, $\vec o_3 \approx [0.5317, 0.9366]$.
- Query 4: max rises 2 → 4, old state rescaled by $e^{-2}$, $\vec o_4 \approx [1.5568, 0.9679]$; matches $AV$ without storing $S$ or $A$:

$$A \approx \begin{bmatrix}1&0&0&0\\0.2689&0.7311&0&0\\0.0634&0.4683&0.4683&0\\0.0321&0.0871&0.2369&0.6439\end{bmatrix},\qquad AV \approx \begin{bmatrix}1&0\\0.2689&0.7311\\0.5317&0.9366\\1.5568&0.9679\end{bmatrix}$$

### 15.5 What it saves, and how the pieces fit
*Full notes: [[Lectures_05-07_The_Transformer_Block#15.5 What it saves, and how the pieces fit|§15.5]]*

- Kernel: load blocks, compute a score tile, scale and mask, update $m_i, \tilde Z_i, \tilde{\vec{\mathcal A}}_i$, discard, write finished outputs.
- Backward: keeps only $m_i, \tilde Z_i$ ($\mathcal O(n)$ per head) and recomputes tiles; more arithmetic, far less memory traffic.
- Saves: no $n\times n$ in HBM, $\mathcal O(n)$ instead of $\mathcal O(n^2)$ intermediate memory, less traffic, higher arithmetic intensity (FLOPs per byte moved).
- Common error: FlashAttention does not remove the quadratic; arithmetic stays $\mathcal O(n^2d_{\text{model}})$; it fixes the memory bottleneck, not the scaling.
- Result is the same as standard attention up to floating-point differences.
- Helps most in training and prefill; cached decoding has one score row per head and is bound by reading the KV cache, which MQA/GQA shrink.

| Technique | Attacks |
|---|---|
| KV cache | recomputing earlier $K, V$; one new query row per step |
| MQA / GQA | cache size and read traffic, by sharing $K, V$ |
| FlashAttention | HBM traffic of the full $n\times n$ matrix |

- They are complementary; cutting the $\mathcal O(n^2)$ itself needs fewer interactions (sliding-window/local, sparse, or other long-sequence architectures).

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Projections | $Q = XW_Q$, $K = XW_K$, $V = XW_V$ | [[#2.2 Three learned roles\|§2.2]], [[Lectures_05-07_The_Transformer_Block#2.2 Three learned roles\|full §2.2]] |
| Score variance | $\operatorname{Var}(\vec q^\top\vec k) = d$; $\operatorname{Var}(\vec q^\top\vec k/\sqrt d) = 1$ | [[#3.2 Scale by the square root of the head width\|§3.2]], [[Lectures_05-07_The_Transformer_Block#3.2 Scale by the square root of the head width\|full §3.2]] |
| Softmax derivative | $\partial A_{ij}/\partial S_{ij} = A_{ij}(1-A_{ij})$ | [[#3.3 The trouble with large scores\|§3.3]], [[Lectures_05-07_The_Transformer_Block#3.3 The trouble with large scores\|full §3.3]] |
| Attention | $O = \operatorname{softmax}(QK^\top/\sqrt d + M)V$ | [[#3.6 The additive mask\|§3.6]], [[Lectures_05-07_The_Transformer_Block#3.4 Retrieve, and the full formula\|full §3.4]] |
| Causal mask | $M_{ij} = -\infty$ for $j > i$, else $0$ | [[#3.6 The additive mask\|§3.6]], [[Lectures_05-07_The_Transformer_Block#3.6 The additive mask\|full §3.6]] |
| MHA | $\operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O = \sum_a O^{(a)}W_O^{(a)}$ | [[#4.3 Concatenate, then project\|§4.3]], [[Lectures_05-07_The_Transformer_Block#4.3 Concatenate, then project\|full §4.3]] |
| Head width, cost | $d = d_{\text{model}}/h$; $4d_{\text{model}}^2$ params; $2hn^2d$ score FLOPs | [[#4.4 Why eight narrow heads\|§4.4]], [[Lectures_05-07_The_Transformer_Block#4.4 Why eight narrow heads\|full §4.4]] |
| Residual | $\vec y = \vec x + F(\vec x)$; $\nabla_{\vec x}\mathcal L = \vec\delta + J_F^\top\vec\delta$ | [[#5.4 Vectors and deep stacks\|§5.4]], [[Lectures_05-07_The_Transformer_Block#5.3 Gradients through a scalar residual block\|full §5.3]] |
| LayerNorm | $\vec\gamma\odot(\vec x - \mu\vec 1)/\sqrt{\sigma^2+\varepsilon} + \vec\beta$ | [[#6.3 Learned scale and offset\|§6.3]], [[Lectures_05-07_The_Transformer_Block#6.2 LayerNorm, step by step\|full §6.2]] |
| BatchNorm | $\gamma_j(X_{bj} - \mu_j)/\sqrt{\sigma_j^2+\varepsilon} + \beta_j$ | [[#6.4 Why not BatchNorm\|§6.4]], [[Lectures_05-07_The_Transformer_Block#6.4 Why not BatchNorm\|full §6.4]] |
| FFN | $\max(\vec 0^\top, \vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top$ | [[#7.1 The feed-forward network\|§7.1]], [[Lectures_05-07_The_Transformer_Block#7.1 The feed-forward network\|full §7.1]] |
| Post-norm, dropout | $\operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$; $\xi_if_i/(1-p_{\text{drop}})$ | [[#7.2 The post-norm block, with dropout\|§7.2]], [[Lectures_05-07_The_Transformer_Block#7.2 The post-norm block, with dropout\|full §7.2]] |
| Post-norm gradient | $\vec\delta_{\text{LN}} = J_{\operatorname{LN}}^\top\vec\delta$, $\nabla_{\vec x}\mathcal L = \vec\delta_{\text{LN}} + J_F^\top\vec\delta_{\text{LN}}$ | [[#8.1 The problem with post-norm\|§8.1]], [[Lectures_05-07_The_Transformer_Block#8.1 The problem with post-norm\|full §8.1]] |
| Warm-up | $\eta_\nu = \eta_{\text{peak}}\nu/T_{\text{warm}}$ | [[#8.2 Learning-rate warm-up\|§8.2]], [[Lectures_05-07_The_Transformer_Block#8.2 Learning-rate warm-up\|full §8.2]] |
| Output norm | $\vec x + \operatorname{Norm}(F(\vec x))$; $\vec x^{(L)} = \vec x^{(0)} + L\vec u$; $QK^\top \mapsto c^2QK^\top$ | [[#8.3 Output norm\|§8.3]], [[Lectures_05-07_The_Transformer_Block#8.3 Output norm\|full §8.3]] |
| Pre-norm | $\vec x + F(\operatorname{Norm}(\vec x))$ | [[#8.4 Pre-norm\|§8.4]], [[Lectures_05-07_The_Transformer_Block#8.4 Pre-norm\|full §8.4]] |
| Peri-norm | $\vec x + \operatorname{Norm}_{\text{out}}(F(\operatorname{Norm}_{\text{in}}(\vec x)))$ | [[#8.5 Peri-norm\|§8.5]], [[Lectures_05-07_The_Transformer_Block#8.5 Peri-norm\|full §8.5]] |
| RMSNorm | $\gamma_jx_j/\sqrt{\frac{1}{d_{\text{model}}}\sum_r x_r^2 + \varepsilon}$; $\operatorname{RMS}^2 = \sigma^2 + \mu^2$ | [[#9.1 RMSNorm\|§9.1]], [[Lectures_05-07_The_Transformer_Block#9.1 RMSNorm\|full §9.1]] |
| Llama block | $X' = X + \operatorname{MHA}(\operatorname{RMSNorm}_1(X))$, $X'' = X' + \operatorname{FFN}(\operatorname{RMSNorm}_2(X'))$ | [[#9.2 Llama's pre-RMSNorm block\|§9.2]], [[Lectures_05-07_The_Transformer_Block#9.2 Llama's pre-RMSNorm block\|full §9.2]] |
| DeepNorm | $\operatorname{LN}(\alpha\vec x + F(\vec x; W))$, $W_{\text{initial}} = \beta_{\text{init}}W_{\text{standard}}$ | [[#9.3 DeepNorm\|§9.3]], [[Lectures_05-07_The_Transformer_Block#9.3 DeepNorm\|full §9.3]] |
| Decoder sub-layers | $Y_1 = \operatorname{LN}(Y_0 + \operatorname{MaskedMHA}(Y_0))$, $Y_2 = \operatorname{LN}(Y_1 + \operatorname{CrossMHA}(Y_1, X_{\text{enc}}))$, $Y_3 = \operatorname{LN}(Y_2 + \operatorname{FFN}(Y_2))$ | [[#10.1 Masked self-attention\|§10.1]], [[Lectures_05-07_The_Transformer_Block#10.2 Cross-attention\|full §10.2]] |
| Output projection | $\operatorname{softmax}(Y_{\text{final}}W_{\text{vocab}} + \vec 1\vec b_{\text{vocab}}^\top)$; $W_{\text{vocab}} = E_{\text{tok}}^\top$ | [[#10.3 The output projection\|§10.3]], [[Lectures_05-07_The_Transformer_Block#10.3 The output projection\|full §10.3]] |
| Continuation | $\prod_{r=1}^T p(z_{P+r}\mid z_{1:P+r-1})$ | [[#11.1 Probability of a continuation\|§11.1]], [[Lectures_05-07_The_Transformer_Block#11.1 Probability of a continuation\|full §11.1]] |
| Logits | $\vec\lambda_t = W_{\text{vocab}}^\top\vec r_t + \vec b_{\text{vocab}}$ | [[#11.2 The next-token distribution\|§11.2]], [[Lectures_05-07_The_Transformer_Block#11.2 The next-token distribution\|full §11.2]] |
| Matmul cost | $n_1n_3(2n_2-1)$ FLOPs | [[#12.1 The counting rule and a toy model\|§12.1]], [[Lectures_05-07_The_Transformer_Block#12.1 The counting rule and a toy model\|full §12.1]] |
| Layer cost | $\mathcal O(nd_{\text{model}}^2 + n^2d_{\text{model}})$; causal pairs $n(n+1)/2$ | [[#12.3 Total cost, causal masking and cross-attention\|§12.3]], [[Lectures_05-07_The_Transformer_Block#12.3 Total cost, causal masking and cross-attention\|full §12.3]] |
| Cross-attention cost | $\mathcal O((t + n_{\text{enc}})d_{\text{model}}^2 + tn_{\text{enc}}d_{\text{model}})$ | [[#12.3 Total cost, causal masking and cross-attention\|§12.3]], [[Lectures_05-07_The_Transformer_Block#12.3 Total cost, causal masking and cross-attention\|full §12.3]] |
| Generation cost | no cache $\mathcal O(T^2d_{\text{model}}^2 + T^3d_{\text{model}})$; cache $\mathcal O(Td_{\text{model}}^2 + T^2d_{\text{model}})$ | [[#13.3 Worked example and savings\|§13.3]], [[Lectures_05-07_The_Transformer_Block#12.4 Naive generation is cubic\|full §12.4]] |
| Cached decode step | $\vec o_t^\top = \operatorname{softmax}(\vec q_t^\top K_{1:t}^\top/\sqrt d)V_{1:t}$ | [[#13.2 What to cache\|§13.2]], [[Lectures_05-07_The_Transformer_Block#13.2 What to cache\|full §13.2]] |
| KV cache size | MHA $2td_{\text{model}}$, GQA $2th_{\text{kv}}d$, MQA $2td$ | [[#14.4 Dimensions and savings\|§14.4]], [[Lectures_05-07_The_Transformer_Block#13.4 Memory cost\|full §13.4]] |
| Projection mults | $d_{\text{model}}^2 + 2d_{\text{model}}h_{\text{kv}}d + d_{\text{model}}^2$ | [[#14.4 Dimensions and savings\|§14.4]], [[Lectures_05-07_The_Transformer_Block#14.4 Dimensions and savings\|full §14.4]] |
| Online softmax | $\vec o_i = (\vec{\mathcal A}_{i,1} + \vec{\mathcal A}_{i,2})/(Z_{i,1} + Z_{i,2})$; rescale by $\rho = e^{m - m'}$ | [[#15.3 Online softmax\|§15.3]], [[Lectures_05-07_The_Transformer_Block#15.3 Online softmax\|full §15.3]] |
| Arithmetic intensity | FLOPs / bytes moved | [[#15.5 What it saves, and how the pieces fit\|§15.5]], [[Lectures_05-07_The_Transformer_Block#15.5 What it saves, and how the pieces fit\|full §15.5]] |

---

## Summary

- **Attention ([[#1. Why Self-Attention|§1]]–[[#3. Scaled Dot-Product Attention|§3]])**
  - One-hop links between all pairs, computed in parallel, $n^2$ cost; compare, normalize, blend.
  - $Q, K, V$ from shared projections; keys to be found, values to be used; $W_Q = W_K$ would make scores symmetric.
  - $\operatorname{softmax}(QK^\top/\sqrt d + M)V$; $\sqrt d$ brings variance to 1 ($d$ overcorrects); large scores saturate softmax ($664\times$ smaller gradient).
  - A zero score still gets weight; $-\infty$ before softmax excludes exactly and renormalizes. Attention has no parameters of its own.
- **Multi-head attention ([[#4. Multi-Head Attention|§4]])**
  - One head = one distribution and one $A_{ij}$ per value vector; heads ask separate questions with their own projections and softmax.
  - Concatenate then $W_O$ = project then sum; $8\times64$ is a budget choice; narrow heads are rank-limited special cases; $d_k$ can differ from $d_v$.
- **The wrapper ([[#5. Residual Connections|§5]]–[[#7. The Encoder Block|§7]])**
  - Residual $\vec x + F(\vec x)$: learn an update, keep position, direct gradient $\vec\delta + J_F^\top\vec\delta$; no guarantee, no skipped compute.
  - LayerNorm per token across features, learned $\vec\gamma, \vec\beta$; BatchNorm per feature across the batch, unfit for Transformers.
  - 2017 block: post-norm $\operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$ around MHA and a per-token ReLU FFN; dropout $0.1$, off at inference.
- **Placement and computation of the norm ([[#8. Where to Put the Norm|§8]], [[#9. How to Compute the Norm, and Deeper Stacks|§9]])**
  - Post-norm: norm on the shortcut, gradient $J_{\operatorname{LN}}^\top\vec\delta$, needs warm-up.
  - Output norm: stream grows linearly, $QK^\top$ scales by $c^2$, needs cosine attention or QK-norm. Pre-norm: default, update unnormalized. Peri-norm: both sides.
  - RMSNorm: $\operatorname{RMS}^2 = \sigma^2 + \mu^2$, no mean, no $\vec\beta$, loses offset invariance; Llama = pre-RMSNorm.
  - DeepNorm: $\operatorname{LN}(\alpha\vec x + F)$ with $\beta_{\text{init}}$-scaled initial weights, 1,000 layers, post-norm quality.
- **Decoder and generation ([[#10. The Decoder|§10]], [[#11. Autoregressive Generation|§11]])**
  - Masked self-attention (teacher forcing, exposure bias), cross-attention ($Q$ decoder, $K, V$ encoder, no mask), vocabulary softmax with tied weights and cross-entropy.
  - Three uses of one attention function; GPT uses only the masked one.
  - Chain rule; parallel training; sequential inference = prefill + decode.
- **Cost and the three fixes ([[#12. The Cost of Attention|§12]]–[[#15. FlashAttention|§15]])**
  - Layer $\mathcal O(nd_{\text{model}}^2 + n^2d_{\text{model}})$; the mask keeps the quadratic; naive generation $\mathcal O(T^2d_{\text{model}}^2 + T^3d_{\text{model}})$.
  - KV cache: old $K, V$ never change; cache keys and values only; generation $\mathcal O(Td_{\text{model}}^2 + T^2d_{\text{model}})$; memory $2td_{\text{model}}$ per layer, read every step; inference only.
  - MQA/GQA share $K, V$ across query heads (cache $2td$, $2th_{\text{kv}}d$); same head and output width; heads specialize through queries.
  - FlashAttention: tiles through SRAM with exact online softmax; saves memory traffic, not arithmetic; best for training and prefill.
