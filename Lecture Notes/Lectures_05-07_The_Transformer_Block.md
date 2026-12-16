---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[003-Attention-1.pdf]]'
- '[[003-Attention-2.pdf]]'
- '[[004-Residuals and Norms.pdf]]'
- '[[004-residuals-and-normalization.html]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_04_Long_Context_Extension]] · [[Lecture_08_Activations]] → · Cheatsheet: [[Lectures_05-07_The_Transformer_Block_Cheatsheet]]
Merges: [[Lecture_05_Attention_and_Multi_Head_Attention]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention]], [[Lecture_07_Residuals_and_Normalization]]
Concepts: [[Self-Attention]], [[Multi-Head Attention]], [[Scaled Dot-Product Attention]], [[Residual Connection]], [[LayerNorm]], [[RMSNorm]], [[Pre-norm]], [[DeepNorm]], [[KV Cache]], [[Multi-Query Attention]], [[Grouped-Query Attention]], [[FlashAttention]]
%% nav:end %%

> [!info] Study time: about 3 h 30 min
> Reading about 2 h 10 min and taking notes about 1 h 20 min. Estimated from the note's length (13,007 words) read at 100 words per minute (maths-heavy: 90 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# The Transformer Block: Attention, Residuals, Normalization and Fast Decoding (CS5326, Lectures 5–7)

*Lectures [[Lecture_01_Position_and_Ordering|1]]–[[Lecture_04_Long_Context_Extension|4]] were about position, one input to attention. Lectures 5, 6 and 7 open the Transformer block itself, and this note tells their material as one story: what attention computes and why ([[#1. Why Self-Attention|§1]]–[[#4. Multi-Head Attention|§4]]), the residual and normalization wrapper that lets blocks stack ([[#5. Residual Connections|§5]]–[[#9. How to Compute the Norm, and Deeper Stacks|§9]]), the decoder and how it generates text ([[#10. The Decoder|§10]]–[[#11. Autoregressive Generation|§11]]), and what generation costs and how the KV cache, MQA/GQA and FlashAttention cut that cost ([[#12. The Cost of Attention|§12]]–[[#15. FlashAttention|§15]]). The three original notes stay in the vault because other notes link to them; this note replaces them for study.*

## Topic Inventory

- 1. Why Self-Attention
  - 1.1 A need for context
  - 1.2 Compare, normalize, blend
- 2. Queries, Keys and Values
  - 2.1 Notation
  - 2.2 Three learned roles
- 3. Scaled Dot-Product Attention
  - 3.1 Compare
  - 3.2 Scale by the square root of the head width
  - 3.3 The trouble with large scores
  - 3.4 Retrieve, and the full formula
  - 3.5 A numerical example
  - 3.6 The additive mask
- 4. Multi-Head Attention
  - 4.1 Why one head is not enough
  - 4.2 One head per question
  - 4.3 Concatenate, then project
  - 4.4 Why eight narrow heads
  - 4.5 The general form
- 5. Residual Connections
  - 5.1 Add and Norm in the 2017 Transformer
  - 5.2 Keep the draft, add edits
  - 5.3 Gradients through a scalar residual block
  - 5.4 Vectors and deep stacks
- 6. Layer Normalization
  - 6.1 Why normalize
  - 6.2 LayerNorm, step by step
  - 6.3 Learned scale and offset
  - 6.4 Why not BatchNorm
- 7. The Encoder Block
  - 7.1 The feed-forward network
  - 7.2 The post-norm block, with dropout
  - 7.3 Stacking the encoder
- 8. Where to Put the Norm
  - 8.1 The problem with post-norm
  - 8.2 Learning-rate warm-up
  - 8.3 Output norm
  - 8.4 Pre-norm
  - 8.5 Peri-norm
  - 8.6 Placement summary
- 9. How to Compute the Norm, and Deeper Stacks
  - 9.1 RMSNorm
  - 9.2 Llama's pre-RMSNorm block
  - 9.3 DeepNorm
- 10. The Decoder
  - 10.1 Masked self-attention
  - 10.2 Cross-attention
  - 10.3 The output projection
  - 10.4 One attention function, three uses
- 11. Autoregressive Generation
  - 11.1 Probability of a continuation
  - 11.2 The next-token distribution
  - 11.3 Parallel training, sequential inference
- 12. The Cost of Attention
  - 12.1 The counting rule and a toy model
  - 12.2 Cost of each stage
  - 12.3 Total cost, causal masking and cross-attention
  - 12.4 Naive generation is cubic
- 13. KV Cache
  - 13.1 Why old keys and values never change
  - 13.2 What to cache
  - 13.3 Worked example and savings
  - 13.4 Memory cost
- 14. MQA and GQA
  - 14.1 Multi-query attention
  - 14.2 How heads still specialize
  - 14.3 Grouped-query attention
  - 14.4 Dimensions and savings
- 15. FlashAttention
  - 15.1 Memory traffic is the bottleneck
  - 15.2 Tiling
  - 15.3 Online softmax
  - 15.4 A worked tiled example
  - 15.5 What it saves, and how the pieces fit

---

## Concept Map

![[02 - Attachments/CS5326_L05-07_concept_map.svg|850]]

*The block is built in four stages, top to bottom. Attention ([[#1. Why Self-Attention|§1]]–[[#4. Multi-Head Attention|§4]]) is wrapped in a residual connection and a norm ([[#5. Residual Connections|§5]]–[[#7. The Encoder Block|§7]]); the wrapper's placement and computation are then improved for deep stacks ([[#8. Where to Put the Norm|§8]]–[[#9. How to Compute the Norm, and Deeper Stacks|§9]]); the decoder turns the block into a generator ([[#10. The Decoder|§10]]–[[#11. Autoregressive Generation|§11]]); and the cost of generating is cut three ways ([[#12. The Cost of Attention|§12]]–[[#15. FlashAttention|§15]]).*

**The three lectures in one walk-through.**

1. Self-attention gives every pair of tokens a direct one-hop link, at the price of $n^2$ comparisons: each token compares itself with every token, normalizes the scores with a softmax, and blends the tokens' contents ([[#1. Why Self-Attention|§1]]).
2. The comparison is learned: every token gets a query, a key and a value from the same embedding through matrices $W_Q, W_K, W_V$ shared across positions ([[#2. Queries, Keys and Values|§2]]).
3. Scaled dot-product attention is $O = \operatorname{softmax}(QK^\top/\sqrt d + M)V$: dividing by $\sqrt d$ keeps score variance at $1$ so softmax does not saturate, and the additive mask $M$ removes padding and future tokens ([[#3. Scaled Dot-Product Attention|§3]]).
4. One softmax gives one distribution per query, so $h$ heads with their own projections ask separate questions; their outputs are concatenated and mixed by $W_O$ ([[#4. Multi-Head Attention|§4]]).
5. Each sub-layer is wrapped in a residual connection $\vec y = \vec x + F(\vec x)$, which carries the representation and its position forward and gives gradients a direct route ($\nabla_{\vec x}\mathcal L = \vec\delta + J_F^\top\vec\delta$) ([[#5. Residual Connections|§5]]), and in LayerNorm, which standardizes each token across its features ([[#6. Layer Normalization|§6]]).
6. The 2017 encoder block is post-norm, $\operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$, around attention and a feed-forward network, stacked six times ([[#7. The Encoder Block|§7]]).
7. Post-norm puts LayerNorm on the shortcut, so it needs learning-rate warm-up; output norm, pre-norm and peri-norm keep the shortcut clean and differ in what they normalize ([[#8. Where to Put the Norm|§8]]); RMSNorm drops the mean, Llama pairs it with pre-norm, and DeepNorm makes post-norm train at 1,000 layers ([[#9. How to Compute the Norm, and Deeper Stacks|§9]]).
8. The decoder adds masked self-attention and cross-attention ($Q$ from the decoder, $K, V$ from the encoder), then projects to the vocabulary ([[#10. The Decoder|§10]]); it generates one token at a time by the chain rule, with parallel training and sequential inference ([[#11. Autoregressive Generation|§11]]).
9. One attention layer costs $\mathcal O(n d_{\text{model}}^2 + n^2 d_{\text{model}})$, so naive generation is cubic in the number of generated tokens ([[#12. The Cost of Attention|§12]]); the KV cache stores past keys and values and makes it quadratic ([[#13. KV Cache|§13]]); MQA and GQA shrink that cache by sharing keys and values across query heads ([[#14. MQA and GQA|§14]]); FlashAttention tiles the $n\times n$ computation through on-chip memory with an exact online softmax ([[#15. FlashAttention|§15]]).

---

## 1. Why Self-Attention

### 1.1 A need for context

"The chicken didn't cross the street because *it* was too tired." Does *it* mean the chicken or the street? Grammar allows both; only world knowledge decides. Humans do this effortlessly; machines don't. ==**Self-attention** lets a Transformer look at other positions for clues that give **a better encoding of a word**==: the antecedent's content gets mixed into the vector at the position of "it". *(This is a Winograd schema: change "tired" to "wide" and the answer flips while the syntax stays the same.)* The same sentence type recurs throughout: in "The cat sat on the mat because it was tired", understanding "**it**" needs "cat" (long-range coreference), while understanding "**on**" needs the relation between "sat" and "mat" (local syntax), two kinds of relation in one sentence, which is the motivation for multiple heads in [[#4. Multi-Head Attention|§4]].

**What it replaces.** RNNs (recurrent neural networks) carry context in a hidden state, so token 1 reaches token 50 only through 49 sequential updates. ==Self-attention gives a **direct one-hop link** between every pair and computes all positions at once. The price is $n^2$ comparisons== for $n$ tokens, which the KV cache, ==MQA (multi-query attention)==, ==GQA (grouped-query attention)== and ==FlashAttention (an exact attention algorithm that avoids writing the full score matrix to GPU memory)== of [[#13. KV Cache|§13]]–[[#15. FlashAttention|§15]] exist to manage.

### 1.2 Compare, normalize, blend

**The library.** Every book has a label on its spine (a **key**) and contents (a **value**); a reader has a question (a **query**). She compares her question to every label and, **instead of picking one book, takes a little of every book, more from the best matches, and blends them.** ==Three steps: **compare**, **normalize**, **blend**. The soft blend is what makes this differentiable: a hard argmax has zero gradient almost everywhere.==

On "the pizza came out of the room and smelled good", re-encoding "the" takes four steps:
1. ==Dot product of "the" with every word, **including itself**.==
2. ==Softmax, so the weights sum to 1.==
3. ==Scale each word's vector by its weight.==
4. ==Sum, giving the new identity of "the".==

![[02 - Attachments/L05_slide5.png|600]]

*Arcs from every word converge on the target "the", including a self-loop. The slides repeat this for every word: **"for all of the words, in parallel"**.*

==Each word's computation depends only on the input embeddings, never on another word's output. So all $n$ computations are one matrix multiply==, and that parallelism is why Transformers displaced RNNs.

---

## 2. Queries, Keys and Values

[[#1.2 Compare, normalize, blend|§1.2]] said each token gathers information through dot products, but not dot products between *what*. Using the raw embedding on both sides would force one fixed notion of similarity, so each token is given three learned roles.

### 2.1 Notation

Every vector is a column with an over-arrow. A sequence of $n$ tokens is stacked as rows into $X \in \mathbb{R}^{n \times d_{\text{model}}}$ whose row $i$ is $\vec x_i^\top$ (as in [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]]), where $d_{\text{model}}$ is the model width.

| Symbol | Meaning |
|---|---|
| $n$ | number of tokens in the sequence being processed |
| $d_{\text{model}}$ | model width (the width of every token vector between sub-layers) |
| $h$ | number of query heads, indexed $a \in \{1, \dots, h\}$ |
| $d_k$, $d_v$ | per-head query/key width and value width |
| $d$ | ==shared head width when $d = d_k = d_v = d_{\text{model}}/h$== (the usual case; $d$ never means model width) |
| $W_Q^{(a)}, W_K^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_V^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_v}$ | head $a$'s learned projections (superscript $(a)$ is a head index, not a power; dropped when there is one head) |
| $Q, K \in \mathbb{R}^{n\times d_k}$, $V \in \mathbb{R}^{n\times d_v}$ | one head's queries, keys and values, rows $\vec q_i^\top, \vec k_i^\top, \vec v_i^\top$ |
| $S, A \in \mathbb{R}^{n\times n}$ | ==scores **before** and weights **after** the row-wise softmax== |
| $O^{(a)} \in \mathbb{R}^{n\times d_v}$ | head $a$'s output |
| $W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ | output projection |
| $L$, $B$ | number of layers, batch size |
| $\mathcal L$ | scalar training loss |

Big-O cost is written $\mathcal O(\cdot)$ so that $O$ stays the head output. *Notation made precise:* the three decks use different conventions, unified here. Lecture 5 writes superscripts $W^Q, W^K, W^V, W^O$ and row vectors without transposes, then $D$ for model width and $d = D/h$, then Lilian Weng's $d$ for model width with $d_k, d_v$ for heads; Lecture 6 writes $D$ for model width; Lecture 7 writes $d$ for model width and $L$ for both the loss and the depth. Every later rename is noted where it happens.

### 2.2 Three learned roles

Starting point: a one-hot token over `{do, eat, not, <\s>}` passes through an embedding lookup, adds its positional encoding $\vec p_i \in \mathbb{R}^{d_{\text{model}}}$ ([[Lecture_02_Sinusoidal_Positional_Encoding#3.3 The encoding in the embedding pipeline|Lecture 2 §3.3]]), and yields the positionally encoded token vector $\vec x_i \in \mathbb{R}^{d_{\text{model}}}$ (written $h_{\text{pos}}$ on the slides). A token now knows **what** it is and **where** it is, but can't yet find the tokens it needs ("I'm looking for a match!"). The matching function is **learned** ("I wonder if we could learn it!!!").

| Vector | Search-engine analogy | Role |
|---|---|---|
| **Query** | the search you type | ==what this token is looking for== ("here's what I'm interested in") |
| **Key** | the titles and keywords of a page or video | ==how this token advertises itself to be found== ("this is what I have") |
| **Value** | the page or video returned | ==what this token delivers once chosen== ("if you find me interesting, here's what I'll communicate") |

$$\vec q_i^\top = \vec x_i^\top W_Q,\qquad \vec k_i^\top = \vec x_i^\top W_K,\qquad \vec v_i^\top = \vec x_i^\top W_V \qquad(\text{equivalently } \vec q_i = W_Q^\top \vec x_i \in \mathbb{R}^{d_k}, \text{ etc.})$$

and in batch form ==$Q = XW_Q$, $K = XW_K$, $V = XW_V$==. A projection is a collection of learned weighted sums; interpretations such as "looking for the entity being discussed" are illustrative, since nobody assigns meanings to coordinates.

- ==**Within one head of one layer, the same $W_Q, W_K, W_V$ are used at every position.** Different heads and layers have their own. So the parameter count doesn't grow with $n$.==
- ==A word's query is also matched with **its own key** (self-similarity).==
- ==**$Q$ and $K$ must share a width** (for the dot product); $V$ can differ.==
- ==**Why separate keys from values?** What makes a token **relevant** and what it **contributes** differ. **Keys are for being found; values are for being used.**== To resolve *it*, you search for an animate noun, but what you mix in is the content of "chicken".
- **Why three projections of the same $X$?** The raw vector is general-purpose, so each token gets one outfit for asking, one for being asked, one for answering. ==If $W_Q = W_K$, scores would be symmetric, $S_{ij} = S_{ji}$ (since $\vec x_i^\top W_Q W_Q^\top \vec x_j = \vec x_j^\top W_Q W_Q^\top \vec x_i$), which is wrong: *it* needs *chicken* more than the reverse. If $W_V = I_{d_{\text{model}}}$, attention could only return mixtures of the raw embeddings.==

---

## 3. Scaled Dot-Product Attention

The roles are defined; this section turns compare, normalize, blend into one formula and checks each step. Throughout, one head with shared width $d = d_k = d_v$; [[#4.5 The general form|§4.5]] relaxes this.

### 3.1 Compare

$$\vec q_i^\top \vec k_j = \sum_{r=1}^d q_{ir}k_{jr} \in \mathbb{R},\qquad QK^\top \in \mathbb{R}^{n\times n} \quad\big((n\times d)(d\times n) = n\times n\big)$$

$$QK^\top = \begin{bmatrix}\vec q_1^\top\vec k_1 & \cdots & \vec q_1^\top\vec k_n\\ \vdots & \ddots & \vdots\\ \vec q_n^\top\vec k_1 & \cdots & \vec q_n^\top\vec k_n\end{bmatrix}$$

This sums feature-wise agreements. ==It is a **learned compatibility score, not semantic similarity**: a pronoun can seek a noun.== Entry $(i,j)$ answers "how relevant is token $j$ to what token $i$ is seeking?" A query must be compared with **all** keys ("imagine Google searching only one webpage").

### 3.2 Scale by the square root of the head width

$$S = \frac{QK^\top}{\sqrt d} \in \mathbb{R}^{n\times n}$$

A dot product adds $d$ terms, so its magnitude grows with $d$ even when no feature is more informative. A wider head shouldn't become more confident just because it has more coordinates.

==**Variance argument.** Assume the coordinates $q_{i1}, \dots, q_{id}, k_{j1}, \dots, k_{jd}$ are mutually independent with mean $0$ and variance $1$. By independence each product has $\mathbb{E}[q_{ir}k_{jr}] = \mathbb{E}[q_{ir}]\mathbb{E}[k_{jr}] = 0$ and $\operatorname{Var}(q_{ir}k_{jr}) = \mathbb{E}[q_{ir}^2]\mathbb{E}[k_{jr}^2] - 0 = 1$. Summing $d$ independent terms adds their variances:==

$$\operatorname{Var}(\vec q_i^\top \vec k_j) = \sum_{r=1}^d \operatorname{Var}(q_{ir}k_{jr}) = d\ \ (\text{standard deviation } \sqrt d),\qquad \boxed{\operatorname{Var}\!\left(\frac{\vec q_i^\top \vec k_j}{\sqrt d}\right) = \frac{d}{(\sqrt d)^2} = 1}$$

==(Dividing a random variable by a scalar $c \ne 0$ divides its variance by $c^2$.)==

- ==**Why $\sqrt d$ and not $d$:** fluctuations grow like $\sqrt d$ even though $d$ terms are added. Dividing by $d$ **overcorrects**: variance becomes $d/d^2 = 1/d$, scores become similar, softmax goes nearly uniform, and attention degenerates into averaging.==
- The assumptions are an **approximation**, mostly relevant at initialization: training correlates features and changes variances, and $Q$ and $K$ come from the same $X$. So ==$\sqrt d$ is a sensible fixed correction, **not a guarantee of unit variance throughout training**.== (That gap is why [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature|YaRN's attention temperature]] in Lecture 4 added a second multiplier.)
- ==Lilian Weng's slide says "divide by the dimensionality of the key vector", but its formula uses $\sqrt{d_k}$; the formula is right.==

### 3.3 The trouble with large scores

Row $i$ of $S$ becomes a probability distribution over the $n$ keys:

$$A_{ij} = \frac{e^{S_{ij}}}{\sum_{r=1}^n e^{S_{ir}}},\qquad i, j \in \{1, \dots, n\}$$

$$\operatorname{softmax}([1,2,3]) \approx [0.090, 0.245, 0.665],\qquad \operatorname{softmax}([8,16,24]) \approx [1.1\times 10^{-7},\, 3.35\times 10^{-4},\, 0.999665]$$

==Softmax **preserves order**: the ranking is unchanged, but large scores turn the result into a nearly hard selection. Learning also stalls:==

$$\frac{\partial A_{ij}}{\partial S_{ij}} = A_{ij}(1-A_{ij})\qquad \left(\text{and } \frac{\partial A_{ir}}{\partial S_{ij}} = -A_{ir}A_{ij} \text{ for } r \ne j\right)$$

==This is small near 0 or 1: $\approx 0.223$ at $A_{ij} \approx 0.665$ versus $\approx 3.35\times 10^{-4}$ at $A_{ij} \approx 0.999665$, about $664\times$ less gradient. Scaling keeps head width alone from pushing softmax into this **saturated regime**.== This was the original Transformer paper's motivation for the $\sqrt d$.

### 3.4 Retrieve, and the full formula

$$\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j \in \mathbb{R}^d \qquad (\text{row } i \text{ of } O = AV \in \mathbb{R}^{n\times d})$$

$$\boxed{O = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V \in \mathbb{R}^{n\times d}}$$

==**Softmax operates separately on each row**== (each row is one query's distribution over the $n$ keys). Read it from the inside out: ==first **compare** ($QK^\top$), then **scale** (divide by $\sqrt d$), then **normalize** (row-wise softmax), and finally **retrieve** (multiply by $V$).== The result is one $d$-sized "smoothie" of values per token.

For position 0 of a 3-token sequence (omitting $1/\sqrt d$), $\operatorname{softmax}(\vec q_0^\top \vec k_0, \vec q_0^\top \vec k_1, \vec q_0^\top \vec k_2)$ gives three weights, and $\vec o_0$ is the weighted sum of $\vec v_0, \vec v_1, \vec v_2$ (the slide writes $SA_{00}$); positions 1 and 2 use the same weights $W_Q, W_K, W_V$ with $\vec q_1$ and $\vec q_2$.

==**Attention itself has no learnable parameters.**== It is weighted averages of the rows of $V$, one per query, made only of matrix operations. ==All learning lives in $W_Q, W_K, W_V, W_O$. That is also why it works for any $n$.==

### 3.5 A numerical example

==One query $\vec q = (\sqrt 2, 0)^\top \in \mathbb{R}^2$ and three keys $\vec k_1 = (1,0)^\top$, $\vec k_2 = (0,1)^\top$, $\vec k_3 = (1,1)^\top$ ($d = 2$). The unscaled dot products are $(\sqrt 2, 0, \sqrt 2)^\top$, so the scaled scores are $\vec s = (1, 0, 1)^\top$.==

$$\vec a = \operatorname{softmax}(\vec s) = \frac{(e, 1, e)^\top}{2e+1} \approx (0.422, 0.155, 0.422)^\top$$

==With values $\vec v_1 = (2,0)^\top$, $\vec v_2 = (0,2)^\top$, $\vec v_3 = (2,2)^\top$: $\vec o \approx 0.422(2,0)^\top + 0.155(0,2)^\top + 0.422(2,2)^\top \approx \boxed{(1.689, 1.155)^\top}$.==

==The zero-score token still gets $\approx 15.5\%$. **A score of zero is not an instruction to ignore a token** ($e^0 = 1$). Excluding a token requires $-\infty$.==

### 3.6 The additive mask

With a mask $M \in \{0, -\infty\}^{n\times n}$ (at least one allowed key per row),

$$S = \frac{QK^\top}{\sqrt d} + M,\qquad M_{ij} = \begin{cases}0 & \text{if query } i \text{ may attend to key } j\\ -\infty & \text{otherwise}\end{cases}$$

**Why $-\infty$ gives exactly zero weight.** With the convention $e^{-\infty} = \lim_{u\to-\infty} e^u = 0$, ==a masked entry has numerator $0$==, while the denominator still contains the finite allowed terms, so it is strictly positive. ==The masked weight is $0$, and adding the mask **before** softmax means the remaining weights **automatically renormalize to 1**; zeroing after softmax would leave rows summing to less than 1.== In code, $-\infty$ is a large negative number such as $-10^9$, to avoid NaN (not a number) on fully masked rows.

The mask serves two purposes:
- **Padding mask:** excludes the padding tokens added to make sequences in a batch the same length.
- ==**Causal mask:** $M_{ij} = -\infty$ for $j > i$ and $0$ for $j \le i$==, so position $i$ attends only to positions $1, \dots, i$. It is used by the decoder ([[#10.1 Masked self-attention|§10.1]]):

| Query position | Key 1 | Key 2 | Key 3 | Key 4 |
|---|---|---|---|---|
| 1 | ✓ | | | |
| 2 | ✓ | ✓ | | |
| 3 | ✓ | ✓ | ✓ | |
| 4 | ✓ | ✓ | ✓ | ✓ |

$$\boxed{O = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d} + M\right)V}$$

---

## 4. Multi-Head Attention

### 4.1 Why one head is not enough

==A single head gives **one distribution per query**, and that same distribution mixes **every coordinate** of the values.== ==$\vec o_i = \sum_{j} A_{ij}\vec v_j$ uses one scalar $A_{ij}$ for all $d$ coordinates of $\vec v_j$. Widening the head doesn't relax this; only adding softmaxes does.== But a token may need several things at once: an entity, a location, a syntactic relation.

> "Let the token ask several different questions, and keep the answers separate until we combine them."

One sentence can also need several incompatible readings at once:

![[02 - Attachments/L05_slide23.png|600]]

*"Do we have to turn left from here or have we left the street behind?" Head 1 and head 2 focus on different occurrences of "left" (a direction vs a past-tense verb).*

Ambiguous sentences ("Ready to go crazy?"):
- **Time flies like an arrow.** Noun + verb, or "time flies" (insects) that like arrows, or an imperative.
- **Old men and women.** Does "old" scope over men only, or over both?
- **I shot an elephant in my pajamas.** Who is wearing the pajamas?
- **Locked in a vault for fifty years, the owner decided to sell the jewels.** A dangling modifier: the jewels were locked, not the owner.
- **Plunging a thousand feet into the gorge, we saw Yosemite falls.** Same structure: the falls plunge, not "we".

==A single softmax distribution must compromise between the readings; several heads can hold them simultaneously.== Words with several senses make the same demand:

| | Polysemy | Homonymy |
|---|---|---|
| Meaning | ==one word, **related** senses== | ==different words, same form, **unrelated**== |
| Examples | ==paper (material / newspaper / article), mouth (person / river), head (body / leader / top)== | ==bank (money / river), bat (animal / sports), sole (only / fish / shoe; some items debatable)== |
| Origin | usually one | usually different |
| Dictionary | one headword, several senses | separate (often numbered) headwords |
| Quick test | explainable by metaphor or extension | feels like pure coincidence |

A single embedding must serve every sense, so context has to disambiguate, and attention is how it does ("bank" attends to "river" or "deposit").

### 4.2 One head per question

==One set of $W_Q, W_K, W_V$ is an **attention head**.== **Multi-head attention** (MHA) runs $h$ heads in parallel, ==each with its **own learned $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)}$**, which is why heads attend to different things==:

$$Q^{(a)} = XW_Q^{(a)},\quad K^{(a)} = XW_K^{(a)},\quad V^{(a)} = XW_V^{(a)} \in \mathbb{R}^{n\times d},\qquad O^{(a)} = \operatorname{softmax}\!\left(\frac{Q^{(a)}(K^{(a)})^\top}{\sqrt d} + M\right)V^{(a)} \in \mathbb{R}^{n\times d}$$

==**Each head has its own softmax.** The mask $M$ is shared across heads.== ==Every head sees the **full $d_{\text{model}}$-dimensional input** and learns its own projection to $d$ dimensions; it is **not a fixed slice** of the input (the reshape in code happens *after* a dense projection).==

![[02 - Attachments/L05_slide24.png|600]]

*Example roles: head A syntactic (subject-verb: "The cats … are"), head B positional/local ("New York"), head C semantic ("doctor … hospital"). ==These specializations **may emerge in training; they are not designed**==, so for a polysemous word a head may or may not learn the distinction.*

![[02 - Attachments/L05_slide81.png|500]]

*Lena Voita: "I saw cat on mat" enters multi-head attention, where **heads work independently**.*

==One head might retrieve $0.5\vec v_{\text{cat}} + 0.5\vec v_{\text{mat}}$, while two heads keep $\vec o^{(1)} \approx \vec v^{(1)}_{\text{cat}}$ and $\vec o^{(2)} \approx \vec v^{(2)}_{\text{mat}}$ separate.== The average is lossy (you can't recover which part came from where); separate retrievals aren't. ==**Different feature groups gather information with different attention patterns.**==

### 4.3 Concatenate, then project

$$O_{\text{concat}} = \begin{bmatrix}O^{(1)} & \cdots & O^{(h)}\end{bmatrix} \in \mathbb{R}^{n\times hd},\qquad \boxed{\operatorname{MHA}(X) = O_{\text{concat}}W_O \in \mathbb{R}^{n\times d_{\text{model}}}}$$

==**Concatenation preserves the separate answers**; averaging would merge them.== Partitioning $W_O$ vertically into blocks $W_O^{(a)} \in \mathbb{R}^{d\times d_{\text{model}}}$ gives an equivalent sum:

$$\operatorname{MHA}(X) = \begin{bmatrix}O^{(1)} & \cdots & O^{(h)}\end{bmatrix}\begin{bmatrix}W_O^{(1)}\\ \vdots\\ W_O^{(h)}\end{bmatrix} = \sum_{a=1}^h O^{(a)}W_O^{(a)}$$

=="Concatenate, then project" equals "project each head into model space, then sum" (block matrix multiplication).== The second view shows heads only meet as a sum.

![[02 - Attachments/L05_slide25.png|650]]

*Illustrated Transformer: (1) input sentence, (2) embed, (3) split into 8 heads by multiplying $X$ with each head's weight matrices, (4) attention per head, (5) concatenate $Z_0, \dots, Z_7$ (the figure's name for $O^{(1)}, \dots, O^{(8)}$) and multiply by $W_O$. ==**Encoders other than #0 skip the embedding and start from the output of the encoder below.**==*

![[02 - Attachments/L05_slide26.png|600]]

*==Why $W_O$: (1) a **learned combination** instead of naive concatenation; (2) **dimension preservation**, since output width equals input width $d_{\text{model}}$, enabling residuals ([[#5. Residual Connections|§5]]) and stacking; (3) **cross-head interaction**, since the dense projection mixes information across heads.==*

| Stage | Shape ($d_{\text{model}} = 512$, $h = 8$, $d = 64$) |
|---|---|
| Input $X$ | ==$n\times 512$== |
| $Q^{(a)}$, $K^{(a)}$ or $V^{(a)}$ for one head | ==$n\times 64$== |
| Attention weights $A^{(a)}$ for one head | ==$n\times n$ (the only quadratic entry)== |
| Output $O^{(a)}$ of one head | ==$n\times 64$== |
| Concatenated $O_{\text{concat}}$ | ==$n\times 512$== |
| $\operatorname{MHA}(X)$ | ==$n\times 512$== |

### 4.4 Why eight narrow heads

![[02 - Attachments/L05_slide22.png|600]]

*==$d_{\text{model}} = 512$, $h = 8$ heads, $d = 512/8 = 64$ each; the original paper used **8 heads**. **A trade-off:** fewer heads (e.g. 2 of width 256) give richer per-head representations but fewer patterns; more heads (e.g. 16 of width 32) capture more patterns with less capacity per head. $8 \times 64$ was found **empirically**== (Vaswani et al.).*

Setting $hd = d_{\text{model}}$ spreads a fixed budget across several retrievals. Suppose instead each head projected to $d = 512$:
- ==**It costs $8\times$ more:** per head, $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)}$ become $512\times 512$, the $n^2 d$ score cost grows $8\times$, and $W_O$ becomes $4096\times 512$. Eight narrow heads cost the same as one wide head.==
- ==**It is more expressive, not less.** A 64-wide head is a **rank-64 special case** of a 512-wide one (the product $W_Q^{(a)}(W_K^{(a)})^\top \in \mathbb{R}^{512\times 512}$ has rank at most 64). **Narrowness doesn't cause specialization**: heads differ because of initialization and training, and are partly redundant even at 64 dimensions== (Voita et al. 2019; Michel et al. 2019).
- **So it's a budget decision.** Vaswani Table 3 row A varied $h \in \{1,4,8,16,32\}$ at fixed total width: ==8 heads beat 1 head by **$\approx 0.9$ BLEU** (Bilingual Evaluation Understudy, an n-gram overlap score for machine translation) and slightly beat 16 and 32. **Full-width heads were never tested.** Row B shows $d_k < 64$ hurts.==
- ==**$h d_k = d_{\text{model}}$ is a convention, not a rule.** $W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ maps $h\,d_v$ dimensions back to $d_{\text{model}}$ for any $h$, and $d_k \ne d_v$ is allowed.== Bhojanapalli et al. 2020 widen $d_k$ and gain at long lengths.

With biases omitted and $hd = d_{\text{model}}$, one MHA layer has $4d_{\text{model}}^2$ parameters ($W_Q, W_K, W_V$ across heads and $W_O$), $hn^2$ attention weights, and $2hn^2 d$ FLOPs for the scores $QK^\top$.

### 4.5 The general form

So far queries, keys and values came from the same $X$. In general they come from inputs $X_Q \in \mathbb{R}^{n_q \times d_{\text{model}}}$ and $X_K, X_V \in \mathbb{R}^{n_k \times d_{\text{model}}}$, with widths $d_k$ and $d_v$ (the slide writes $(Q,K,V)$ for these inputs and indexes heads by $i$; here heads are $a$ so $i$ stays a token index):

$$\operatorname{MultiHead}(X_Q, X_K, X_V) = \operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)W_O \in \mathbb{R}^{n_q\times d_{\text{model}}},\qquad \operatorname{head}_a = \operatorname{Attention}\big(X_Q W_Q^{(a)},\, X_K W_K^{(a)},\, X_V W_V^{(a)}\big) \in \mathbb{R}^{n_q\times d_v}$$

- $\operatorname{head}_a$ has the row count of $X_Q W_Q^{(a)}$ ($n_q$) and the column count of $X_V W_V^{(a)}$ ($d_v$); concatenating gives $n_q\times h d_v$, and $W_O$ maps it to $n_q\times d_{\text{model}}$: $n_q$ queries in, $n_q$ responses out.
- ==$d_k$ is contracted away inside $(X_Q W_Q^{(a)})(X_K W_K^{(a)})^\top \in \mathbb{R}^{n_q\times n_k}$ and never appears in the output, which is why it can differ from $d_v$.==

Self-attention is the case $X_Q = X_K = X_V = X$; the decoder's cross-attention ([[#10.2 Cross-attention|§10.2]]) is the case where they differ.

---

## 5. Residual Connections

Multi-head attention now produces an $n\times d_{\text{model}}$ output, the same width as its input. That equal width is what allows the next step: adding the input back. This section and the next cover the two pieces that wrap every sub-layer of the Transformer, the residual connection ("Add") and the normalization ("Norm").

### 5.1 Add and Norm in the 2017 Transformer

![[02 - Attachments/L07_transformer_2017.png|550]]

*The original encoder–decoder Transformer (Vaswani et al., 2017; annotated figure from Lena Voita's NLP (natural language processing) course). Every attention and feed-forward sub-layer is followed by an "Add & Norm" box: "Add" is the residual connection, "Norm" is LayerNorm.*

![[02 - Attachments/L05_slide28.png|650]]

*The margin complaints name three separate problems. "We are big, fat numbers now… Normalize us!" means magnitudes drift ([[#6. Layer Normalization|§6]]). "Hey! Remind me what my position was!" means ==attention output is a weighted average that dilutes the token's own positional signal, and the skip connection adds the positionally encoded vector back.== "Also, deal with the vanishing gradients" means the identity path carries gradients ([[#5.3 Gradients through a scalar residual block|§5.3]]).*

The middle point is why residuals belong in a positional-encoding course: ==without residuals, position would be averaged away layer by layer.==

### 5.2 Keep the draft, add edits

Think of each layer as revising a representation $\vec x \in \mathbb{R}^{d_{\text{model}}}$ that earlier layers have already built. Without a residual connection, $\vec y = F(\vec x)$, and everything passed onward must come through the sub-layer $F : \mathbb{R}^{d_{\text{model}}} \to \mathbb{R}^{d_{\text{model}}}$ (attention or a feed-forward network), which must both preserve the useful existing information and make the needed changes. With a ==**residual connection** (He et al., 2016, introduced in ResNets, residual convolutional networks for image recognition)==,

$$\boxed{\vec y = \vec x + F(\vec x)}$$

==the existing representation is supplied automatically and the layer can concentrate on producing an **update**.== Keep the current draft and add edits. Here $\vec x$ is the input to this sub-layer, not necessarily the model's original input. ==The running sum carried through the stack is called the **residual stream**.==

![[02 - Attachments/L07_residual_connection.png|380]]

*A residual connection adds a block's input to its output; the red path is the shortcut (skip connection).*

| Desired behaviour | Without a residual | With a residual |
|---|---|---|
| Preserve the input | ==Learn $F(\vec x) = \vec x$== | ==Learn $F(\vec x) = \vec 0$== |
| Make a small adjustment $\Delta(\vec x)$ | ==Learn $F(\vec x) = \vec x + \Delta(\vec x)$== | ==Learn $F(\vec x) = \Delta(\vec x)$== |

==Producing a small or zero update is easier than reproducing the input through several nonlinear transformations== (setting weights near zero is trivial; learning an exact identity through ReLUs and projections is not). So extra layers get a convenient starting point: preserve what is there, then learn useful changes. ==The updates can still be large or negative; residuals do not restrict layers to small corrections.==

**At inference** the next layer receives $\vec x + F(\vec x)$, the existing representation plus a learned update. For example, the representation of "bank" may already carry word information, and attention can add information from "river" elsewhere in the sentence. Two caveats: ==it does not *guarantee* information survives (an update can overwrite or cancel parts of $\vec x$), and it skips no computation ($F(\vec x)$ is still evaluated).== ==Its main benefit is making a deep architecture trainable, which is a backward-pass story.==

### 5.3 Gradients through a scalar residual block

Take the scalar case $x, y \in \mathbb{R}$ with a differentiable $F : \mathbb{R} \to \mathbb{R}$, and let $\partial\mathcal L/\partial y$ be the sensitivity of the loss to this block's output, arriving from later layers in backpropagation.

==**Without a residual**, $y = F(x)$ and the chain rule gives $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}F'(x)$.== ==If $|F'(x)|$ is small the gradient shrinks, and repeated shrinking over many layers makes early layers learn extremely slowly (the **vanishing gradient** problem).==

==**With a residual**, a small change in $x$ affects $y$ through both occurrences of $x$: directly and through $F(x)$.== Differentiating the sum term by term and applying the chain rule $\frac{d\mathcal{L}}{dx} = \frac{d\mathcal{L}}{dy}\frac{dy}{dx}$,

$$\frac{dy}{dx} = 1 + F'(x),\qquad \boxed{\frac{d\mathcal{L}}{dx} = \underbrace{\frac{d\mathcal{L}}{dy}}_{\text{direct branch}} + \underbrace{\frac{d\mathcal{L}}{dy}F'(x)}_{\text{learned branch}}}$$

==The 1 means a unit change in the input produces a unit change along the direct branch, so the earlier layer receives a direct gradient contribution even when the route through $F$ contributes very little.==

**Numerical example.** ==Let $F(x) = 0.1x$ and $x = 2$, so $y = 2.2$. With target $y^* = 3$ (written $t$ on the slide) and loss $\mathcal{L} = \tfrac{1}{2}(y - y^*)^2$:==

$$\frac{d\mathcal{L}}{dy} = y - y^* = -0.8,\qquad \frac{dy}{dx} = 1.1,\qquad \frac{d\mathcal{L}}{dx} = \underbrace{-0.8}_{\text{direct}} + \underbrace{(-0.8)(0.1)}_{\text{learned}} = -0.88$$

==Even though the learned branch multiplies the gradient by $0.1$, the direct branch passes $-0.8$ onward intact.== Likewise, if the incoming gradient is 2 and $F'(x) = 0.01$, the earlier layer gets $2 \times 0.01 = 0.02$ through $F$ alone but $2 + 0.02 = 2.02$ with the residual.

### 5.4 Vectors and deep stacks

For $\vec x \in \mathbb{R}^{d_{\text{model}}}$ the derivative becomes the ==**Jacobian**, the matrix of partial derivatives with entry $(i,j) = \partial y_i/\partial x_j$==. The direct branch $\vec x \mapsto \vec x$ has Jacobian ==$I_{d_{\text{model}}}$==, the vector version of the scalar 1 (changing $x_1$ changes the copied $x_1$ by the same amount and leaves the copied $x_2$ alone). With the learned branch's Jacobian $J_F \in \mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}$, $(J_F)_{ij} = \partial F_i/\partial x_j$:

$$\frac{\partial \vec{y}}{\partial \vec{x}} = I_{d_{\text{model}}} + J_F \qquad\Big(\text{for } d_{\text{model}} = 2:\ \begin{bmatrix} 1 + \frac{\partial F_1}{\partial x_1} & \frac{\partial F_1}{\partial x_2} \\ \frac{\partial F_2}{\partial x_1} & 1 + \frac{\partial F_2}{\partial x_2} \end{bmatrix}\Big)$$

==The extra $1$ appears only on the diagonal, because the shortcut connects each input coordinate only to the matching output coordinate.==

**Backpropagating.** Let the incoming gradient be ==$\vec\delta = \nabla_{\vec y}\mathcal L \in \mathbb{R}^{d_{\text{model}}}$== (written $\vec g$ on the slides; renamed because $g$ indexes GQA groups in [[#14.3 Grouped-query attention|§14.3]]). For one coordinate the chain rule sums over both outputs, $\frac{\partial \mathcal{L}}{\partial x_1} = \frac{\partial \mathcal{L}}{\partial y_1} + \frac{\partial \mathcal{L}}{\partial y_1}\frac{\partial F_1}{\partial x_1} + \frac{\partial \mathcal{L}}{\partial y_2}\frac{\partial F_2}{\partial x_1}$; collecting all coordinates,

$$\nabla_{\vec{x}} \mathcal{L} = (I_{d_{\text{model}}} + J_F)^\top \vec\delta = \boxed{\underbrace{\vec\delta}_{\text{direct}} + \underbrace{J_F^\top \vec\delta}_{\text{through } F}}$$

==The transpose appears because, for each input coordinate, backpropagation sums over output coordinates (a column of the Jacobian).==

**Deep stacks.** For $L$ blocks $\vec x^{(\ell)} = \vec x^{(\ell-1)} + F_\ell(\vec x^{(\ell-1)})$, $\ell = 1, \dots, L$, the chain rule gives $\nabla_{\vec x^{(0)}}\mathcal{L} = (I + J_{F_1}^\top)\cdots(I + J_{F_L}^\top)\nabla_{\vec x^{(L)}}\mathcal{L}$, which expands into the pure-shortcut term $\nabla_{\vec x^{(L)}}\mathcal{L}$ plus all learned-branch path products. ==In the scalar case without residuals the product $\prod_{\ell=1}^{L} F_\ell'$ shrinks exponentially if every $|F_\ell'| \le c < 1$; with residuals, $\prod_{\ell=1}^{L}(1 + F_\ell')$ expands into $2^L$ path products that include the pure-shortcut path with factor 1.== *(Expanding on the slides.)* ==The total can still shrink or grow, since the contributions are added and can cancel; residuals supply a direct contribution, not a guarantee against all gradient problems.==

- **Forward:** carry the existing representation onward and add a learned update.
- **Backward:** give the learning signal a direct route to earlier layers.

That direct route is exactly why the *placement* of normalization matters ([[#8. Where to Put the Norm|§8]]): ==anything placed on the shortcut sits in that route.== *(The Lecture 7 deck's page numbers jump from 16 to 20; slides 17–19 are not in the PDF. The companion page [[004-residuals-and-normalization.html|Residuals & Normalization — interactive guide]] covers the same material interactively.)*

---

## 6. Layer Normalization

The residual stream adds update after update, which raises the first margin complaint of [[#5.1 Add and Norm in the 2017 Transformer|§5.1]]: the numbers drift.

### 6.1 Why normalize

As many layers transform and add representations, feature magnitudes can change considerably, so each sub-layer must work on inputs whose scale keeps shifting during training. ==Normalization gives each sub-layer consistently scaled inputs. This helps optimization (it stabilizes training and allows higher learning rates), but does not guarantee every activation or gradient stays small.== ==Without residuals and normalization together, you can't stack 12, 24 or 96 layers.==

==Normalization design splits into two independent questions that do not compete: **how** to compute a norm (LayerNorm here, RMSNorm in [[#9.1 RMSNorm|§9.1]]) and **where** to apply it (placement, [[#8. Where to Put the Norm|§8]]).== ==Any computation can be combined with any placement; Llama, for example, combines RMSNorm with pre-norm placement.==

### 6.2 LayerNorm, step by step

==**LayerNorm** (Ba, Kiros & Hinton, 2016) works **across the $d_{\text{model}}$ features of one token** $\vec x \in \mathbb{R}^{d_{\text{model}}}$==, applied independently to each row of $X$:

$$\mu = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}} x_j, \qquad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}} (x_j - \mu)^2, \qquad \hat{\vec x} = \frac{\vec x - \mu\vec 1}{\sqrt{\sigma^2 + \varepsilon}} \in \mathbb{R}^{d_{\text{model}}}$$

where $\vec 1 \in \mathbb{R}^{d_{\text{model}}}$ is the all-ones vector and $\varepsilon > 0$ is a small stability constant (so a near-constant token does not cause division by almost zero). ==Example ($d_{\text{model}} = 3$): $\vec x = [1, 2, 3]^\top$ has $\mu = 2$, $\vec x - \mu\vec 1 = [-1, 0, 1]^\top$, $\sigma^2 = 2/3$, $\sigma \approx 0.816$, so (ignoring $\varepsilon$) $\hat{\vec x} \approx [-1.225,\; 0,\; 1.225]^\top$.==

==The result has mean zero and variance one (exact when $\varepsilon = 0$ and $\sigma^2 > 0$; with $\varepsilon > 0$ the variance is $\sigma^2/(\sigma^2 + \varepsilon) < 1$).==

### 6.3 Learned scale and offset

$$\boxed{\operatorname{LN}(\vec x) = \vec\gamma \odot \frac{\vec x - \mu\vec 1}{\sqrt{\sigma^2 + \varepsilon}} + \vec\beta}\qquad\Big(\operatorname{LN}(\vec x)_j = \gamma_j \frac{x_j - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta_j\Big)$$

- ==$\gamma_j$ is feature $j$'s learned **scale** (gain) and $\beta_j$ its learned **offset** (bias), with $\vec\gamma, \vec\beta \in \mathbb{R}^{d_{\text{model}}}$ and $\odot$ the elementwise product.==
- ==$\mu$ and $\sigma^2$ are computed afresh for each token; the same $\vec\gamma, \vec\beta$ are shared across all tokens passing through that LayerNorm module.==
- ==After the learned scale and offset the output need not have mean 0 or variance 1 (the network can undo the normalization if that helps), and normalization does not make values Gaussian.==
- ==For an input of shape (batch size, sequence length, $d_{\text{model}}$), Transformer LayerNorm normalizes along the last dimension only; it never mixes statistics between tokens or examples.==

### 6.4 Why not BatchNorm

Stack a batch of $B = 3$ examples with $d_{\text{model}} = 3$ features as $X = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix} \in \mathbb{R}^{B\times d_{\text{model}}}$. ==LayerNorm normalizes each **row** (one example's features). **BatchNorm** (Ioffe & Szegedy, 2015) normalizes each **column** (one feature across the batch)==, asking "how large is this feature for this example compared with the same feature across the batch?":

$$\operatorname{BN}(X)_{bj} = \gamma_j\frac{X_{bj} - \mu_j}{\sqrt{\sigma_j^2 + \varepsilon}} + \beta_j, \qquad \mu_j = \frac{1}{B}\sum_{r=1}^{B} X_{rj}, \qquad \sigma_j^2 = \frac{1}{B}\sum_{r=1}^{B} (X_{rj} - \mu_j)^2$$

for example $b \in \{1,\dots,B\}$ and feature $j$ (written $\operatorname{BN}(X)_{bj}$ because the output depends on the whole column). ==During training BatchNorm uses the current batch's statistics and keeps running estimates; at inference it uses the stored estimates.==

==Why LayerNorm suits Transformers: each token is normalized **per token, not per batch**, independently of the other examples in its batch, and the same computation is used in training and inference. BatchNorm makes outputs depend on batch composition and gives noisy statistics when few values are available (small batches, variable-length padded sequences, and one-token-at-a-time decoding).==

---

## 7. The Encoder Block

Attention, the residual and LayerNorm are now defined. One more sub-layer completes the original encoder block.

### 7.1 The feed-forward network

The original Transformer added a **feed-forward network** (FFN, a small two-layer network applied to each token separately) inside every encoder and decoder block, to give the model more parameters for complex data. For a token vector $\vec x \in \mathbb{R}^{d_{\text{model}}}$,

$$\operatorname{FFN}(\vec x)^\top = \max\!\left(\vec 0^\top,\ \vec x^\top W_1 + \vec b_1^\top\right)W_2 + \vec b_2^\top$$

with $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, $\vec b_1 \in \mathbb{R}^{d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, $\vec b_2 \in \mathbb{R}^{d_{\text{model}}}$, and the maximum taken elementwise with $\vec 0 \in \mathbb{R}^{d_{\text{ff}}}$ (a ReLU). ==It adds non-linearity, applied to each position independently: attention mixes information across tokens, the FFN transforms each token's features.== [[Lecture_08_Activations|Lecture 8]] and [[Lecture_09_FFNs_Dense_and_MoE|Lecture 9]] open this sub-layer further.

### 7.2 The post-norm block, with dropout

==Every sub-layer (MHA **and** FFN) is wrapped in the same pattern==, **post-norm** (normalization after the residual addition):

$$\boxed{\vec y = \operatorname{LN}\big(\vec x + \operatorname{Dropout}(F(\vec x))\big)}$$

so one encoder block is

$$X' = \operatorname{LN}_1\big(X + \operatorname{MHA}(X)\big),\qquad X'' = \operatorname{LN}_2\big(X' + \operatorname{FFN}(X')\big) \in \mathbb{R}^{n\times d_{\text{model}}}$$

where ==the two LayerNorms have their own learned parameters==, $\operatorname{LN}$ and $\operatorname{FFN}$ act row by row, and MHA couples the rows. ==The pattern appears twice per encoder layer and three times per decoder layer== ([[#10. The Decoder|§10]]). The original model trained on a vocabulary of about 37,000 tokens with long inputs and outputs, so it **normalized often**: after the positional encodings and after each sub-layer.

==**Dropout** lets the network learn with some information temporarily unavailable: during training it randomly sets some activations to zero, with a fresh random choice each time it is applied.== If the network can always rely on particular features working together, it may over-depend on those combinations; randomly removing some pushes it to develop alternatives that generalize better. For drop probability $p_{\text{drop}} \in [0, 1)$ and input $\vec f = F(\vec x) \in \mathbb{R}^{d_{\text{model}}}$ (the slides write $p$; renamed because $p(\cdot)$ is a probability in [[#11. Autoregressive Generation|§11]]):

$$\operatorname{Dropout}(\vec f)_i = \frac{\xi_i f_i}{1 - p_{\text{drop}}}, \qquad \xi_i \stackrel{\text{i.i.d.}}{\sim} \operatorname{Bernoulli}(1 - p_{\text{drop}})$$

so $\xi_i = 0$ with probability $p_{\text{drop}}$ and $\mathbb{E}[\operatorname{Dropout}(\vec f)_i \mid f_i] = (1-p_{\text{drop}})\frac{f_i}{1-p_{\text{drop}}} = f_i$. ==With $\vec f = [2, 4, 6, 8]^\top$ and $p_{\text{drop}} = 0.5$, one possible result under **inverted dropout** is $[4, 0, 12, 0]^\top$: the survivors are doubled to preserve each coordinate's expectation.== ==At inference dropout is switched off and every activation is used without extra scaling (that is why the scaling is done at training time).== ==The base Transformer used $p_{\text{drop}} = 0.1$==, applied to each sub-layer's output before the addition. ([[Lecture_08_Activations#5.4 SELU and self-normalization|Lecture 8 §5.4]] writes the same scaling with the keep probability $1 - p_{\text{drop}}$.)

### 7.3 Stacking the encoder

The encoder stacks $L = 6$ such blocks (written $N = 6$ in the original paper); ==encoders other than the first skip the embedding and start from the output of the encoder below.==

![[02 - Attachments/L05_slide29.png|600]]

*==The **residual ($+X$)** prevents vanishing gradients in deep (6+ layer) nets and lets each layer learn a **delta** (what to add), not a full transform. **LayerNorm** normalizes each token to zero mean and unit variance, stabilizes training and allows higher learning rates.==*

![[02 - Attachments/L05_slide31.png|550]]

*"Who am I?": after the encoder, each token's vector carries **word information** (embeddings: words to numbers), **positional information** (positional encodings: order), and **contextual information** (self-attention: relationships). **And we can train in parallel.***

---

## 8. Where to Put the Norm

The 2017 block put LayerNorm *after* the residual addition. [[#5.4 Vectors and deep stacks|§5.4]] showed that the shortcut is the gradient's direct route, so a norm on the shortcut matters. This section follows the placements that grew out of that observation.

![[02 - Attachments/L07_norm_placements.png|600]]

*The four placements covered below. Blue is the shortcut, yellow the learned branch $F$, pink the normalization $N$. Post-norm puts $N$ on the shortcut after the sum; the other three keep the shortcut clean and differ in whether $N$ sits before $F$, after it, or both.*

### 8.1 The problem with post-norm

==In post-norm, $\vec y = \operatorname{LN}(\vec x + F(\vec x))$, the block has two steps, $\vec z = \vec x + F(\vec x)$ and $\vec y = \operatorname{LN}(\vec z)$: the direct branch bypasses $F$ but still goes through LayerNorm.== Backpropagation passes the incoming $\vec\delta$ through LayerNorm first, then through the residual addition:

$$\vec\delta_{\text{LN}} = J_{\operatorname{LN}}^\top \vec\delta, \qquad \nabla_{\vec x} \mathcal{L} = \vec\delta_{\text{LN}} + J_F^\top \vec\delta_{\text{LN}}$$

where $J_{\operatorname{LN}}, J_F \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ are the Jacobians of $\operatorname{LN}$ (at $\vec z$) and $F$ (at $\vec x$); the slide writes $\vec q$ for $\vec\delta_{\text{LN}}$, renamed because $\vec q$ is a query. ==So the direct contribution reaching $\vec x$ is $\vec\delta_{\text{LN}}$, already transformed by LayerNorm, not the untouched $\vec\delta$.==

- ==Across many blocks these normalization Jacobians repeatedly change gradient magnitudes and directions; there is no clean identity path from the loss to early layers.==
- ==Post-norm is therefore more sensitive to initialization and learning-rate choices.==
- ==Xiong et al. (2020, "On Layer Normalization in the Transformer Architecture") found large expected parameter gradients near the output at initialization for post-norm, which helps explain its reliance on learning-rate warm-up.==

This is not a claim that post-norm always fails: it worked in the original Transformer and in BERT (Bidirectional Encoder Representations from Transformers, an encoder-only language model).

### 8.2 Learning-rate warm-up

The **learning rate** $\eta > 0$ sets the size of each update, $\vec\theta_{\text{new}} = \vec\theta_{\text{old}} - \eta\nabla_{\vec\theta} \mathcal{L}$ for parameters $\vec\theta$. ==**Warm-up** starts $\eta$ small and increases it gradually. A linear warm-up over $T_{\text{warm}}$ steps is==

$$\eta_\nu = \eta_{\text{peak}}\frac{\nu}{T_{\text{warm}}}, \qquad \nu \in \{1, \dots, T_{\text{warm}}\}$$

(the slides write step $t$ and length $T$; renamed because $t$ and $T$ count tokens in [[#11. Autoregressive Generation|§11]]). With $\eta_{\text{peak}} = 0.001$ and $T_{\text{warm}} = 1000$, steps 100, 500 and 1000 have learning rates 0.0001, 0.0005 and 0.001. ==The original Transformer increased its learning rate linearly for 4,000 steps, then decreased it with an **inverse-square-root schedule** ($\eta \propto 1/\sqrt{\nu}$).== ==Training and weight updates happen throughout warm-up; it is not a pause.==

**Why post-norm needed it.** The slide's claim, "large expected parameter gradients near the output at initialization", unpacks as follows. A **parameter gradient** $\partial \mathcal{L}/\partial w$ says how sensitive the loss is to scalar weight $w$; "near the output" means the later layers; "expected" means averaged over random initializations, under the paper's assumptions. ==Crucially, **normalizing forward-pass activations does not guarantee well-scaled backward-pass gradients.**== Large gradients cause large updates, $w_{\text{new}} = w_{\text{old}} - \eta\,\partial \mathcal{L}/\partial w$. With $w = 1$ and gradient 100, $\eta = 0.01$ moves $w$ to $0$ (wiping it out), while $\eta = 0.0001$ moves it to $0.99$. ==Warm-up limits such early jumps by keeping updates small even when gradients are large. Pre-norm ([[#8.4 Pre-norm|§8.4]]) gives better-behaved gradients at initialization in that analysis, reducing the instability warm-up was patching (Xiong et al. trained pre-norm Transformers without warm-up); pre-norm often reduces this sensitivity, but warm-up remains useful.==

### 8.3 Output norm

Can we normalize the update while leaving the shortcut untouched? ==**Output norm** normalizes the update, then adds it:==

$$\vec y = \vec x + \operatorname{Norm}\big(F(\vec x)\big)$$

==Two attractive properties: the update is normalized before entering the residual stream, and the direct route through $\vec x$ bypasses both $F$ and the normalization.== Writing $H(\vec x) = \operatorname{Norm}(F(\vec x))$, the block is $\vec y = \vec x + H(\vec x)$, so by [[#5.4 Vectors and deep stacks|§5.4]] $\nabla_{\vec x} \mathcal{L} = \vec\delta + J_H^\top \vec\delta$ and the direct contribution is preserved.

**Its problems are inside $F$.** ==The accumulated $\vec x$ is not normalized before entering $F$, and normalizing each update does not keep their sum at a fixed magnitude.== Adding the same normalized vector $\vec u$ across $L$ layers gives

$$\vec x^{(L)} = \vec x^{(0)} + L\vec u,$$

so ==each update is controlled, yet the stream norm $\lVert\vec x^{(L)}\rVert_2$ grows linearly with depth $L$==. ==This matters especially for attention: with $Q = XW_Q$ and $K = XW_K$ (no biases), scaling $X \mapsto cX$ ($c > 0$) gives $(cQ)(cK)^\top = c^2 QK^\top$, so for $c = 10$ the scores scale by $100$ and softmax moves close to a **hardmax** (all weight on the largest score, [[#3.3 The trouble with large scores|§3.3]]). Normalizing the attention *output* afterwards cannot undo a change in *which* values attention selected.== Successful output-norm designs therefore also control the scores:

- ==**Swin Transformer V2** (a vision Transformer that attends within shifted windows) uses **scaled cosine attention**: scores $\frac{\vec q_i^\top \vec k_j}{\lVert\vec q_i\rVert_2 \lVert\vec k_j\rVert_2} / \tau$, the cosine similarity divided by a learned temperature $\tau > 0$, so positive input scaling cancels.==
- ==**OLMo 2** (a fully open language model from the Allen Institute for AI) uses **QK-norm** (normalize $\vec q_i$ and $\vec k_j$ before their dot product)==, and reports that the reordered norm and QK-norm worked better together than either alone.

### 8.4 Pre-norm

What if we normalize the representation before $F$ uses it? ==**Pre-norm**:==

$$\boxed{\vec y = \vec x + F\big(\operatorname{Norm}(\vec x)\big)}$$

Take a normalized copy of $\vec x$, compute an update from it, and add the update to the *original* $\vec x$. ==This keeps the clean residual gradient route, and $F$ receives a controlled-scale input even as the residual stream grows.== For attention this reduces sensitivity to the stream's overall scale, though learned projections can still amplify queries and keys. ==Pre-norm has favourable gradients at initialization and often makes deep Transformers easier to train; it is the GPT-2/GPT-3/Llama default== (GPT: Generative Pre-trained Transformer; Llama: Meta's open language models), and ==most models since about 2020 use it==. ==*(Pre-norm stacks also add one final normalization after the last block, before the output head.)*==

==**Its problem:** moving normalization to the input gives up explicit normalization of the update. Even with a well-scaled input, $F$'s learned weights can produce a large output, which goes straight into the residual stream.==

| Design | What it directly normalizes | What remains unnormalized locally |
|---|---|---|
| Output norm | ==$F$'s update== | ==$F$'s input== |
| Pre-norm | ==$F$'s input== | ==$F$'s update== |

Pre-norm is a different allocation of scale control, not an automatic improvement over output norm in every architecture.

### 8.5 Peri-norm

Can we normalize both the input and the update while keeping the shortcut? ==**Peri-norm** ("peri" = around) normalizes both sides of $F$:==

$$\vec y = \vec x + \operatorname{Norm}_{\text{out}}\Big(F\big(\operatorname{Norm}_{\text{in}}(\vec x)\big)\Big)$$

==This combines input-scale control, update-scale control and a direct residual route; the two norm modules have separate parameters.== The Peri-LN (peripheral LayerNorm) paper (Kim et al., 2025) reports improved activation and gradient behaviour in its experiments. ==Limitations: extra normalization work, and it still does not force the accumulated stream to a constant magnitude or guarantee stability under every recipe. A final normalization after the full stack remains part of the Peri-LN design.== *(Related: NormFormer, a Transformer variant on the reading list, also adds extra norms inside pre-norm blocks.)*

### 8.6 Placement summary

| Placement | Sub-layer equation | Shortcut clean? | Normalizes $F$'s input | Normalizes the update |
|---|---|---|---|---|
| Post-norm | ==$\vec y = \operatorname{Norm}(\vec x + F(\vec x))$== | ==No== | ==Yes (via previous block's output)== | ==Yes (with $\vec x$)== |
| Output norm | ==$\vec y = \vec x + \operatorname{Norm}(F(\vec x))$== | ==Yes== | ==No== | ==Yes== |
| Pre-norm | ==$\vec y = \vec x + F(\operatorname{Norm}(\vec x))$== | ==Yes== | ==Yes== | ==No== |
| Peri-LN | ==$\vec y = \vec x + \operatorname{Norm}_{\text{out}}(F(\operatorname{Norm}_{\text{in}}(\vec x)))$== | ==Yes== | ==Yes== | ==Yes== |

*(The last three columns summarize [[#8.1 The problem with post-norm|§8.1]]–[[#8.5 Peri-norm|§8.5]].)*

---

## 9. How to Compute the Norm, and Deeper Stacks

Placement was the "where" question of [[#6.1 Why normalize|§6.1]]. The "how" question has a cheaper answer than LayerNorm, and a last design keeps post-norm but makes it work at great depth.

### 9.1 RMSNorm

LayerNorm does two things before its learned parameters: it removes the mean and it controls magnitude using the standard deviation. ==**RMSNorm** (Zhang & Sennrich, 2019) asks whether controlling magnitude alone is enough. It divides by the **root mean square**:==

$$\operatorname{RMS}(\vec x) = \sqrt{\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}} x_j^2},\qquad \boxed{\operatorname{RMSNorm}(\vec x)_j = \gamma_j \frac{x_j}{\sqrt{\frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}} x_r^2 + \varepsilon}}}$$

==with learned scale $\vec\gamma$ and no offset $\vec\beta$ in the standard form.== ==For $\vec x = [1, 2, 3]^\top$, ignoring $\varepsilon$, $\operatorname{RMS}(\vec x) = \sqrt{14/3} \approx 2.160$, so before scaling $\vec x/\operatorname{RMS}(\vec x) \approx [0.463, 0.926, 1.389]^\top$. Its RMS is one (exact when $\varepsilon = 0$ and $\vec x \ne \vec 0$), but its mean is not zero.==

- ==Both numerator and denominator differ from LayerNorm: RMSNorm is **not** LayerNorm with the mean subtraction deleted from the numerator, because the RMS about zero is not the standard deviation about the mean (they coincide if and only if the mean is zero).== *Proof:* expanding $\sigma^2 = \frac{1}{d_{\text{model}}}\sum_j x_j^2 - \mu^2$ gives $\operatorname{RMS}(\vec x)^2 = \sigma^2 + \mu^2$, so $\operatorname{RMS}(\vec x) = \sigma$ iff $\mu = 0$.
- ==**Strength:** simpler computation (no mean, no $\vec\beta$) while keeping scale normalization.==
- ==**Limitation:** loses LayerNorm's invariance to a common offset. Adding the same constant $c$ to every feature leaves LayerNorm's standardized result unchanged (since $\mu \mapsto \mu + c$ leaves $x_j - \mu$ and $\sigma^2$ unchanged), whereas it changes RMSNorm's (since $\operatorname{RMS}(\vec x + c\vec 1)^2 = \operatorname{RMS}(\vec x)^2 + 2c\mu + c^2$).== For example, $[1,2,3]^\top$ and $[11,12,13]^\top$ give the same LayerNorm output $\approx [-1.225, 0, 1.225]^\top$ but RMSNorm outputs $\approx [0.463, 0.926, 1.389]^\top$ and $\approx [0.915, 0.998, 1.081]^\top$. Whether that matters depends on the model and task.
- ==Both cost $\mathcal O(d_{\text{model}})$ per token==; real speed gains depend on implementation and hardware.

### 9.2 Llama's pre-RMSNorm block

Combining the cheaper computation with the cleaner placement gives ==**pre-RMSNorm**, used in Llama 3's reference implementation==:

$$X' = X + \operatorname{MHA}\big(\operatorname{RMSNorm}_1(X)\big), \qquad X'' = X' + \operatorname{FFN}\big(\operatorname{RMSNorm}_2(X')\big)$$

with the norms and FFN applied row by row and MHA coupling the rows. Compare it with the 2017 post-norm block of [[#7.2 The post-norm block, with dropout|§7.2]]: same sub-layers, norm moved inside the branch, LayerNorm replaced by RMSNorm.

### 9.3 DeepNorm

==**DeepNorm** (Wang et al., DeepNet, 2022/2024; DeepNet trains Transformers up to 1,000 layers with it) makes each layer's contribution manageable as depth increases. It modifies post-norm:==

$$\text{post-norm: } \vec y = \operatorname{LN}\big(\vec x + F(\vec x)\big) \qquad\longrightarrow\qquad \text{DeepNorm: } \boxed{\vec y = \operatorname{LN}\big(\alpha \vec x + F(\vec x; W)\big), \quad W_{\text{initial}} = \beta_{\text{init}} W_{\text{standard}}}$$

(the slides and paper write $\beta$; renamed $\beta_{\text{init}}$ so $\vec\beta$ stays LayerNorm's offset). Two coordinated changes:

1. ==**$\alpha > 1$** scales the direct branch by a fixed, architecture-dependent factor, strengthening the existing representation before addition.==
2. ==**$\beta_{\text{init}} \in (0, 1)$** initializes selected weight matrices inside $F$ at a smaller scale: both FFN matrices and attention's value and output projections ($W_V, W_O$), but not the query and key projections ($W_Q, W_K$).==

The constants are chosen together according to depth *(e.g. ==for an encoder-only model with $L$ layers, the paper uses $\alpha = (2L)^{1/4}$ and $\beta_{\text{init}} = (8L)^{-1/4}$==; outside the slides)*. With $\beta_{\text{init}} = 0.2$, an initial weight of $0.5$ becomes $0.1$; ==the scaling happens once at initialization and the weights then learn normally; $\beta_{\text{init}}$ is neither learned nor reapplied at every forward pass.==

When hundreds of layers contribute changes, DeepNorm controls how strongly each one can alter the overall computation: $\alpha$ gives more weight to what the network already carries, and $\beta_{\text{init}}$ keeps its initial modifications restrained. ==Because LayerNorm follows the addition, increasing $\alpha$ does not just multiply the output by $\alpha$; it changes the balance between branches.== The initialization recipe is essential (DeepNorm is more than inserting a multiplier), and ==unlike pre-norm it keeps normalization on the direct route, retaining post-norm's typically better final quality==.

---

## 10. The Decoder

The encoder (with whichever wrapper [[#8. Where to Put the Norm|§8]]–[[#9. How to Compute the Norm, and Deeper Stacks|§9]] chose) produces contextual representations of the input. Generating an output needs two things it lacks: a way to stop a position seeing tokens not generated yet, and a way to read the encoder's output. ==A decoder block has its **own self-attention** $W_Q, W_K, W_V$ plus a **separate set for encoder-decoder attention**==, and three sub-layers, each wrapped in residual and LayerNorm (written below in the 2017 post-norm form). Let ==$Y_0 \in \mathbb{R}^{n_{\text{dec}} \times d_{\text{model}}}$ be the decoder input (shifted target token embeddings plus positional encodings, $n_{\text{dec}}$ positions) and $X_{\text{enc}} \in \mathbb{R}^{n_{\text{enc}} \times d_{\text{model}}}$ the final encoder output ($n_{\text{enc}}$ source positions)==.

### 10.1 Masked self-attention

==Decoder self-attention is **one-directional**: only previous states and the current one exist at time $t$ (auto-regressive).== ==The math is the encoder's self-attention with the causal mask of [[#3.6 The additive mask|§3.6]] added to the scores before softmax:==

$$Q = Y_0W_Q,\ K = Y_0W_K,\ V = Y_0W_V,\qquad \frac{QK^\top}{\sqrt{d}} + M = \frac{1}{\sqrt d}\begin{bmatrix} \vec q_1^\top \vec k_1 & -\infty & \cdots & -\infty \\ \vec q_2^\top \vec k_1 & \vec q_2^\top \vec k_2 & \cdots & -\infty \\ \vdots & \vdots & \ddots & \vdots \\ \vec q_{n_{\text{dec}}}^\top \vec k_1 & \vec q_{n_{\text{dec}}}^\top \vec k_2 & \cdots & \vec q_{n_{\text{dec}}}^\top \vec k_{n_{\text{dec}}} \end{bmatrix}$$

(using $\frac{1}{\sqrt d}(-\infty) = -\infty$). ==$M$ has $0$ on and below the diagonal and $-\infty$ above, so position $i$ attends only to positions $1,\dots,i$.== Combining heads with $W_O$ and wrapping,

$$Y_1 = \operatorname{LN}\big(Y_0 + \operatorname{MaskedMHA}(Y_0)\big) \in \mathbb{R}^{n_{\text{dec}} \times d_{\text{model}}}$$

![[02 - Attachments/L06_masked_self_attention.png|420]]

*Each token "looks" only at itself and earlier tokens; future tokens (red ✗) are masked before the softmax, then the gathered context updates the token's representation.*

The mask is needed in two settings:
- ==**Decoder training** with **teacher forcing**, where the gold (ground-truth) previous tokens are fed as input, so the gold future is in the tensor but must be hidden.==
- ==Both training and inference of **decoder-only models like GPT**.==

==Without the mask, training would just copy the answer and inference would fail.== ==Teacher forcing trains on gold prefixes, but inference conditions on the model's own outputs. That mismatch is **exposure bias**.==

### 10.2 Cross-attention

==Queries come from the decoder; keys and values come from the encoder:==

$$Q = Y_1W_Q,\quad K_{\text{enc}} = X_{\text{enc}}W_K,\quad V_{\text{enc}} = X_{\text{enc}}W_V,\qquad \operatorname{softmax}\!\left(\frac{QK_{\text{enc}}^\top}{\sqrt{d}}\right)V_{\text{enc}} \in \mathbb{R}^{n_{\text{dec}} \times d}$$

with score matrix $QK_{\text{enc}}^\top \in \mathbb{R}^{n_{\text{dec}} \times n_{\text{enc}}}$. All $h$ heads are concatenated and projected by $W_O$ before the residual:

$$Y_2 = \operatorname{LN}\big(Y_1 + \operatorname{CrossMHA}(Y_1, X_{\text{enc}})\big) \in \mathbb{R}^{n_{\text{dec}} \times d_{\text{model}}}$$

- ==No mask is needed: the whole source sentence is known; every target position may see the whole source.==
- ==The encoder's $K$ and $V$ are computed once and reused at every decoding step.==
- ==It aligns output with input==: when generating the Urdu word for "cat" (بلی), cross-attention focuses on "cat" in the encoder output.
- For decoder position 0 over 3 encoder positions, the weights are $\operatorname{softmax}(\vec q_{D,0}^\top \vec k_{E,j}/\sqrt d)_{j=0,1,2}$ and the output is $\sum_{j=0}^{2} A_{0j}\vec v_{E,j}$ (the slide writes $EDA_{0j}$). At the very first step, decoder self-attention has a single term with weight 1, so its output is just $\vec v_{D,0}$.

### 10.3 The output projection

The third sub-layer is the FFN of [[#7.1 The feed-forward network|§7.1]], $Y_3 = \operatorname{LN}(Y_2 + \operatorname{FFN}(Y_2))$, and $Y_3$ feeds the next decoder block ($L = 6$ in the original). ==After the last block, producing $Y_{\text{final}} \in \mathbb{R}^{n_{\text{dec}} \times d_{\text{model}}}$, project to the vocabulary $\mathcal V$ and apply a row-wise softmax per position:==

$$\operatorname{Logits} = Y_{\text{final}} W_{\text{vocab}} + \vec 1\, \vec b_{\text{vocab}}^\top \in \mathbb{R}^{n_{\text{dec}} \times |\mathcal{V}|},\qquad \operatorname{Prob} = \operatorname{softmax}(\operatorname{Logits})$$

where $W_{\text{vocab}} \in \mathbb{R}^{d_{\text{model}} \times |\mathcal{V}|}$ has one column per vocabulary token, $\vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal{V}|}$ is broadcast to every row by the all-ones $\vec 1 \in \mathbb{R}^{n_{\text{dec}}}$, and each row of $\operatorname{Prob}$ sums to 1 (the slide writes $m$ for decoder length and $P$ for the probability matrix; $P$ is the prompt length here).

- ==Training maximizes the probability of the correct next token with **cross-entropy**.==
- ==$W_{\text{vocab}}$ is usually **tied** to the transposed token-embedding matrix $E_{\text{tok}} \in \mathbb{R}^{|\mathcal{V}| \times d_{\text{model}}}$ ($W_{\text{vocab}} = E_{\text{tok}}^\top$), so input and output share one representation.==

![[02 - Attachments/L05_slide44.png|700]]

*Full picture (targets in Urdu: تم, کھاؤ, مت, `<\s>`). The encoder stays fixed; each decoder column runs masked self-attention, then encoder-decoder attention, then layer normalization, and finally a softmax over the target vocabulary to emit one word ("Ready for the first/second/third output word?").*

### 10.4 One attention function, three uses

The Transformer now uses multi-head attention ([[#4.5 The general form|§4.5]]) in three places:

| Use | $X_Q$ from | $X_K, X_V$ from | Mask |
|---|---|---|---|
| Encoder self-attention | ==encoder== | ==encoder== | ==padding only (bidirectional)== |
| Decoder masked self-attention | ==decoder== | ==decoder== | ==causal + padding== |
| Encoder-decoder attention | ==**decoder**== | ==**encoder**== | ==source padding== |

==All three are the **same function**, $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$; only the sources and the mask differ. GPT-style models use only row 2.==

---

## 11. Autoregressive Generation

We know how tokens exchange information. How does the model write tokens that don't exist yet?

### 11.1 Probability of a continuation

==An **autoregressive** model generates one token at a time==: given the prompt "The cat" it predicts "sat", then given "The cat sat" it predicts "on", and so on (assume each word is one token). ==With $z_i \in \mathcal{V}$ the token at position $i$, prompt length $P \ge 1$ and $T \ge 1$ generated tokens, the chain rule of probability gives==

$$p(z_{P+1},\dots,z_{P+T}\mid z_1,\dots,z_P) = \prod_{r=1}^{T} p(z_{P+r}\mid z_1,\dots,z_{P+r-1})$$

The probability of the continuation is the probability of its first token, times that of the second given the first, and so on.

### 11.2 The next-token distribution

==For a prefix of length $t$, let $\vec r_t \in \mathbb{R}^{d_{\text{model}}}$ be the final-layer representation at the last position.== Then

$$\vec\lambda_t = W_{\text{vocab}}^\top \vec r_t + \vec b_{\text{vocab}} \in \mathbb{R}^{|\mathcal{V}|},\qquad p(z_{t+1} = \cdot \mid z_1,\dots,z_t) = \operatorname{softmax}(\vec\lambda_t)$$

==$\vec\lambda_t$ holds the **logits** (one score per vocabulary token); $\vec b_{\text{vocab}}$ is an optional bias.== (The slides write $\ell_t$ for the logits.) Pick a token, by $\arg\max_{w \in \mathcal{V}} p(z_{t+1} = w \mid z_{1:t})$ or by sampling, append it, and repeat. The causal mask of [[#3.6 The additive mask|§3.6]] is what lets the same network produce every position's distribution without seeing later tokens.

### 11.3 Parallel training, sequential inference

==**Training is parallel.** The full target sequence is already known, so every position's prediction is computed in one forward pass; the mask hides what would be unavailable at generation time.== This is teacher forcing ([[#10.1 Masked self-attention|§10.1]]):

| Input position | Visible context | Target |
|---|---|---|
| "The" | The | cat |
| "cat" | The cat | sat |
| "sat" | The cat sat | on |

==**Inference is sequential**, because the next input depends on the prediction just made== (in [[#10.3 The output projection|§10.3]]'s figure, decoder column $t+1$ needs column $t$'s token). ==In training with teacher forcing, all columns are computed in one pass and the mask is the only thing stopping column 1 from reading column 3.== Inference has two phases:

- ==**Prefill:** process the whole prompt at once (many query positions).== The last position gives the distribution for the first generated token.
- ==**Decode:** process each generated token as it arrives, one new query position per layer per step.==

The naive implementation reruns the whole growing prefix at each step (first "The cat", then "The cat sat", then "The cat sat on"), so "The" and "cat" pass through the same computations again and again. [[#12. The Cost of Attention|§12]] measures how bad that is, which is why KV caching ([[#13. KV Cache|§13]]) matters.

---

## 12. The Cost of Attention

### 12.1 The counting rule and a toy model

Two kinds of cost: ==**projection cost** (making $Q,K,V$ and applying $W_O$)== and ==**attention interaction cost** (computing query–key scores and mixing values)==. ==Analysis is per layer, per sequence (batch size $B = 1$), using dense matrix multiplication; multiply by $B \cdot L$ for batch size $B$ and $L$ layers. Parallel hardware changes wall-clock time, not the arithmetic counted.==

==**Matmul rule:** for $U \in \mathbb{R}^{n_1 \times n_2}$ and $U' \in \mathbb{R}^{n_2 \times n_3}$, the product $UU' \in \mathbb{R}^{n_1 \times n_3}$ has $n_1n_3$ entries, each a length-$n_2$ dot product ($n_2$ multiplications and $n_2-1$ additions): total $n_1n_3(2n_2-1) \approx 2n_1n_2n_3$ FLOPs (floating-point operations), or $\mathcal O(n_1n_2n_3)$.== (The slide writes $A_{a\times b}B_{b\times c}$; renamed because $A$ is the attention matrix.) ==Example: $(3\times4)(4\times5)$ gives 15 entries × 7 FLOPs = 105 FLOPs==; for the slide's concrete matrices, $C_{11} = 1(1)+2(6)+3(11)+4(16) = 110$.

**Toy model used throughout:** $d_{\text{model}} = 8$, $h = 4$, $d = 2$, prompt "The cat" ($P = 2$), generating "sat", "on", "the" ($T = 3$). Each token vector is in $\mathbb{R}^8$, and per head $\vec q_i, \vec k_i, \vec v_i, \vec o_i \in \mathbb{R}^2$. The counts exclude the FFN and vocabulary projection.

### 12.2 Cost of each stage

- ==**Projections.** One head: $(n\times d_{\text{model}})(d_{\text{model}}\times d)$, $\mathcal O(n d_{\text{model}} d)$. Across $h$ heads, using $hd = d_{\text{model}}$: $\mathcal O(n d_{\text{model}}^2)$.== $Q$, $K$ and $V$ together cost 3 times as much, still $\mathcal O(n d_{\text{model}}^2)$. ==The output projection $(n\times d_{\text{model}})(d_{\text{model}}\times d_{\text{model}})$ is also $\mathcal O(n d_{\text{model}}^2)$.== Toy: a query projection over 3 tokens takes $3 \times 8 \times 2 = 48$ multiplications per head (192 across 4 heads).
- ==**Scores.** $QK^\top$: $(n\times d)(d\times n)$, $\mathcal O(n^2 d)$ per head== ($n$ queries × $n$ keys × $d$ features), ==$\mathcal O(n^2 d_{\text{model}})$ across heads. Scaling by $1/\sqrt d$ adds only $\mathcal O(n^2)$.==
- ==**Softmax.** $n$ rows of $n$ entries (max, exp, sum, divide): $\mathcal O(n^2)$ per head, $\mathcal O(hn^2)$ total, absorbed by $\mathcal O(n^2 d_{\text{model}})$ since $d \ge 1$.==
- ==**Value mixing.** $AV$: $(n\times n)(n\times d)$, $\mathcal O(n^2 d)$ per head, $\mathcal O(n^2 d_{\text{model}})$ total.== With the causal mask ($n = 3$) the first row of $A$ is $[1,0,0]$, and for example entry $(3, 1)$ of $AV$ is $a_{31}v_{11} + a_{32}v_{21} + a_{33}v_{31}$.

### 12.3 Total cost, causal masking and cross-attention

| Operation | Cost (all heads) |
|---|---|
| Q/K/V projections | ==$\mathcal O(n d_{\text{model}}^2)$== |
| Query-key scores | ==$\mathcal O(n^2 d_{\text{model}})$== |
| Softmax | ==$\mathcal O(hn^2)$== |
| Weighted value sums | ==$\mathcal O(n^2 d_{\text{model}})$== |
| Output projection | ==$\mathcal O(n d_{\text{model}}^2)$== |

$$\boxed{\mathcal O(\underbrace{n d_{\text{model}}^2}_{\text{transform each token's features}} + \underbrace{n^2 d_{\text{model}}}_{\text{exchange information between tokens}})}$$

=="Attention is quadratic" refers to the second term, but projections are real work and dominate when $d_{\text{model}} > n$ (the two terms cross at $n = d_{\text{model}}$).==

==**Causal masking does not remove the quadratic.** Allowed pairs number $\sum_{i=1}^{n} i = n(n+1)/2 \approx n^2/2$, still $\mathcal O(n^2)$. Skipping masked pairs saves a constant factor of 2; computing the full matrix and then masking saves nothing.== ==Encoder self-attention and full-sequence causal decoder attention both cost $\mathcal O(n d_{\text{model}}^2 + n^2 d_{\text{model}})$.==

==**Cross-attention.** For $t$ decoder queries and $n_{\text{enc}}$ encoder tokens, per head $Q \in \mathbb{R}^{t\times d}$, $K, V \in \mathbb{R}^{n_{\text{enc}}\times d}$, and the score matrix is $t\times n_{\text{enc}}$.== Decoder query projection and $W_O$ cost ==$\mathcal O(t d_{\text{model}}^2)$==, encoder key and value projections ==$\mathcal O(n_{\text{enc}} d_{\text{model}}^2)$==, and $QK^\top$ plus $AV$ across heads ==$\mathcal O(t\, n_{\text{enc}}\, d_{\text{model}})$== (softmax, $\mathcal O(h t n_{\text{enc}})$, is absorbed):

$$\text{Cross-attention: } \mathcal O\big((t+n_{\text{enc}})d_{\text{model}}^2 + t\,n_{\text{enc}}\,d_{\text{model}}\big)$$

==Prefill over $P$ prompt tokens costs $\mathcal O(P d_{\text{model}}^2 + P^2 d_{\text{model}})$.==

### 12.4 Naive generation is cubic

The slides walk the toy model through each step without caching. At every step, all of $Q$, $K$, $V$ ($t\times 2$ per head), the $t\times t$ score matrix, all output rows, and the output projection are **recomputed**, although the earlier rows come out identical. For "The cat sat", $X$ is $3\times8$, $S$ is $3\times3$, and only row 3 is new.

==One full-prefix evaluation at length $t$ costs $\mathcal O(t d_{\text{model}}^2 + t^2 d_{\text{model}})$. Summing over generation==, with $\sum_{t=1}^{T} t = T(T+1)/2 = \mathcal O(T^2)$ and $\sum_{t=1}^{T} t^2 = T(T+1)(2T+1)/6 = \mathcal O(T^3)$:

$$C_{\text{no cache}} = \mathcal O\!\left(\sum_{t=P}^{P+T-1}(t d_{\text{model}}^2 + t^2 d_{\text{model}})\right) \xrightarrow{\text{fixed } P} \boxed{\mathcal O(T^2 d_{\text{model}}^2 + T^3 d_{\text{model}})}$$

==The **cubic** term comes from recomputing a growing square matrix at every step.==

---

## 13. KV Cache

The naive loop recomputes things that never change. The KV (key-value) cache stores them.

![[02 - Attachments/L06_kv_cache.png|700]]

*Left: without a cache, queries, keys and values for all 5 tokens are recomputed to produce $\vec o_5$. Middle: prefill computes and stores $K, V$ once; each decode step computes only $\vec q_5, \vec k_5, \vec v_5$, attends over cached plus new keys and values, and appends $\vec k_5^\top, \vec v_5^\top$ to the cache. Right: caching trades memory for speed; the cache grows linearly with context length and must still be read at every step.*

### 13.1 Why old keys and values never change

==In a causal Transformer, **appending a future token does not change any earlier token's representation**.== When "on" is appended, "The" still attends only to "The", "cat" to "The cat", "sat" to "The cat sat". ==Their allowed inputs are the same, so their outputs are the same.== ==This holds at every layer by induction==: at layer 1 the earlier tokens see the same prefix, so their outputs are unchanged; layer 2 then receives the same inputs, and so on. ==(Assumes deterministic inference, fixed parameters, and the same position convention for existing tokens.)== So earlier keys and values are fixed: compute once, store, reuse, at every attention layer.

### 13.2 What to cache

For one head at step $t$, with $K_{1:t}, V_{1:t} \in \mathbb{R}^{t \times d}$, the new output row needs only

$$\vec o_t^\top = \operatorname{softmax}\!\left(\frac{\vec q_t^\top K_{1:t}^\top}{\sqrt{d}}\right)V_{1:t}\qquad\big((1 \times d)(d \times t) = 1 \times t,\ \text{then } (1 \times t)(t \times d) = 1 \times d\big)$$

- ==**Keys** decide which positions matter; **values** carry the information. Cache both.==
- ==**Old queries:** not cached. They produced old outputs and do not appear in the new output.==
- ==**Old attention weights:** not cached. $\vec q_t^\top \vec k_j \ne \vec q_{t-1}^\top \vec k_j$ in general, so each new query computes its own scores.== The cache keeps reusable token information; each new token decides how to use it.

==**One decode step at one layer.** From $K_{\text{cache}}, V_{\text{cache}} \in \mathbb{R}^{(t-1)\times d}$ and the new token $\vec x_t$:==

$$\vec q_t^\top = \vec x_t^\top W_Q,\ \vec k_t^\top = \vec x_t^\top W_K,\ \vec v_t^\top = \vec x_t^\top W_V;\qquad K_{\text{cache}} \leftarrow \begin{bmatrix}K_{\text{cache}}\\ \vec k_t^\top\end{bmatrix},\ V_{\text{cache}} \leftarrow \begin{bmatrix}V_{\text{cache}}\\ \vec v_t^\top\end{bmatrix};\qquad \vec o_t^\top = \operatorname{softmax}\!\left(\frac{\vec q_t^\top K_{\text{cache}}^\top}{\sqrt{d}}\right)V_{\text{cache}}$$

Repeat per head, combine, continue through the layer. ==In ordinary **training** the KV cache is not used: all $K$, $V$ are computed in parallel and kept only as part of the forward pass for backpropagation. It is an **inference** optimization.==

### 13.3 Worked example and savings

After prefilling "The cat", keep $K_{\text{cache}}, V_{\text{cache}} \in \mathbb{R}^{2\times2}$. To process "sat": project only $\vec x_3$ into $\vec q_3, \vec k_3, \vec v_3 \in \mathbb{R}^2$; append $\vec k_3^\top, \vec v_3^\top$ to form $3 \times 2$ caches; compute one score row $\vec q_3^\top K_{\text{cache}}^\top / \sqrt{2}$ (==no mask needed, since all 3 cached keys are at or before position 3==); then one output row. ==This is **the same expression as without the cache**; the earlier rows simply are not recomputed.== The output projection shrinks too: at step 4, only the new token's 4 head outputs ($1\times 8$) are multiplied by $W_O \in \mathbb{R}^{8\times 8}$, instead of a $4\times 8$ matrix.

| Per head | Without cache | With cache |
|---|---|---|
| Each Q/K/V projection | ==$\mathcal O(t d_{\text{model}} d)$== | ==$\mathcal O(d_{\text{model}} d)$== |
| Scores | ==$\mathcal O(t^2 d)$== | ==$\mathcal O(td)$== |
| Softmax | ==$\mathcal O(t^2)$== | ==$\mathcal O(t)$== |
| Value mixing | ==$\mathcal O(t^2 d)$== | ==$\mathcal O(td)$== |

==Across all $h$ heads, including $W_O$: the per-step cost drops from $\mathcal O(t d_{\text{model}}^2 + t^2 d_{\text{model}})$ to $\mathcal O(d_{\text{model}}^2 + t d_{\text{model}})$.==

Toy count for generating "sat", "on", "the" (per head, dense scores, including prefill):

| Prediction | Projected rows (no cache) | Projected rows (cache) | Score entries (no cache) | Score entries (cache) |
|---|---|---|---|---|
| sat | 2 | 2 | 4 | 4 |
| on | 3 | 1 | 9 | 3 |
| the | 4 | 1 | 16 | 4 |
| **Total** | ==**9**== | ==**4**== | ==**29**== | ==**11**== |

Skipping masked pairs gives $3 + 6 + 10 = 19$ score entries without a cache versus $3 + 3 + 4 = 10$ with one; the conclusion is the same.

$$C_{\text{cache}} = \mathcal O\!\left(P d_{\text{model}}^2 + P^2 d_{\text{model}} + \sum_{t=P+1}^{P+T-1}(d_{\text{model}}^2 + t d_{\text{model}})\right) \xrightarrow{\text{fixed } P} \boxed{\mathcal O(T d_{\text{model}}^2 + T^2 d_{\text{model}})}$$

==versus $\mathcal O(T^2 d_{\text{model}}^2 + T^3 d_{\text{model}})$ without. The arithmetic saving is real; actual speedup also depends on hardware utilization and memory traffic.==

### 13.4 Memory cost

Toy: $t = 4$ tokens, $h = 4$ heads, $d = 2$. Each token stores 4 key vectors and 4 value vectors of length 2:

$$\underbrace{2}_{K,V} \times \underbrace{4}_{\text{tokens}} \times \underbrace{4}_{\text{heads}} \times \underbrace{2}_{\text{dims}} = 64 \text{ scalars},\qquad \boxed{\text{MHA cache} = 2thd = 2t\,d_{\text{model}} \text{ scalars per layer per sequence}}$$

Across $L$ layers, batch size $B$ and $b_{\text{elem}}$ bytes per scalar (2 bytes in FP16/BF16), the total is $2BLt\,d_{\text{model}}\,b_{\text{elem}}$ bytes, or $2L\,d_{\text{model}}\,b_{\text{elem}}$ bytes per token per sequence. ==We stopped recomputing, but every new query still has to **read** all these numbers.== Could the query heads share some of this memory?

---

## 14. MQA and GQA

### 14.1 Multi-query attention

In MHA each head has its own $K^{(a)}, V^{(a)}$, so 32 heads means 32 sets of cached keys and values. ==Queries are not cached, so they add no storage. Decoding then suffers from a **large KV cache** and, often worse, **huge memory bandwidth**: every new token must fetch all cached $K$/$V$.==

==**MQA** (multi-query attention) asks why every query head needs its own $K$ and $V$. Keep $h$ different queries, share one key and one value:==

$$Q^{(1)}, \dots, Q^{(h)} \in \mathbb{R}^{n \times d} \quad\text{but}\quad K^{(1)} = \dots = K^{(h)} = K \in \mathbb{R}^{n \times d},\quad V^{(1)} = \dots = V^{(h)} = V \in \mathbb{R}^{n \times d}$$

- ==Per token: $h$ queries but one $\vec k_t$ and one $\vec v_t$. Cache one $K$/$V$ set instead of $h$: with 32 heads, the KV cache is 32× smaller.==
- ==The price: all heads see the same $K$/$V$ representation, which can reduce quality.==
- ==The shared projections are **trained as part of the MQA architecture**. You do not get them by deleting heads from a trained MHA model.==

Toy (position 4): four distinct $W_Q^{(a)} \in \mathbb{R}^{8 \times 2}$ produce $\vec q_4^{(a)}$, while $W_K, W_V \in \mathbb{R}^{8 \times 2}$ run **once**. Each head computes its own score row $\vec q_4^{(a)\top} K^\top / \sqrt{2}$ against the **same** $4 \times 2$ key matrix and mixes the **same** value matrix. ==Queries, scores, weights and outputs carry a head index; shared keys and values do not.== Outputs are concatenated and projected with $W_O$ as before.

### 14.2 How heads still specialize

MHA lets each head define its own "what am I looking for?" ($Q$), "what do I expose for matching?" ($K$) and "what do I contribute if selected?" ($V$). ==With shared $K$/$V$, can heads still specialize in syntax, semantics, coreference? **Yes, because the queries still differ.**==

The shared key for "bank" can hold many properties at once: $\vec k_{\text{bank}} = [\text{nounness}, \text{financial meaning}, \text{location}, \text{syntax}, \dots]^\top$. A syntactic head's query aligns with the syntactic components, a semantic head's with the semantic ones. ==Since $\vec q^{(1)} \ne \vec q^{(2)}$, the score rows $\vec q^{(1)\top} K^\top$ and $\vec q^{(2)\top} K^\top$ give different patterns==: head 1 links "bank" to a preceding adjective, head 2 to "money", head 3 to "river".

==Outputs also differ: head $a$ computes $\vec o^{(a)} = \sum_{j=1}^{t} A^{(a)}_{j}\vec v_j$ with weights $A^{(a)}_{j} = \operatorname{softmax}(\vec q^{(a)\top} K^\top / \sqrt{d})_j$. Different queries give different weights, so different mixtures of the same values.== (The slide writes $\alpha_{ij} = \operatorname{softmax}(q^{(i)} k_j^\top)$, without $1/\sqrt d$ and with $i$ as the head; here the head is $a$ and the softmax runs over all keys.) Two keys $K = I_2$ with $\vec q^{(1)} = [1, 0]^\top$ and $\vec q^{(2)} = [0, 1]^\top$ give scaled score rows $[1/\sqrt{2},\ 0]$ and $[0,\ 1/\sqrt{2}]$: same keys, opposite preferences. In the library picture of [[#1.2 Compare, normalize, blend|§1.2]], MHA gives each researcher a different question, a differently indexed library and differently encoded books; MQA gives each a different question but the same library, and they still reach different conclusions because they pull different books.

==**Limitation.** In MHA a syntax head learns its own $W_K, W_V$ and a semantic head its own, so the same word is represented differently per head. MQA keeps specialization only through $Q$ and attention patterns, and gives up **head-specific $K$/$V$ subspaces**. The single $K$/$V$ must be rich enough to serve every head.==

### 14.3 Grouped-query attention

==**GQA** (grouped-query attention) is the compromise: let groups of query heads share one $K$/$V$ pair. With 32 query heads: MHA $= 32Q, 32K, 32V$; MQA $= 32Q, 1K, 1V$; GQA might use $32Q, 8K, 8V$ (each $K$/$V$ shared by 4 query heads).== With $h_{\text{kv}}$ key/value heads ($h_{\text{kv}}$ divides $h$), group $g \in \{1, \dots, h_{\text{kv}}\}$ holds $h/h_{\text{kv}}$ query heads:

$$\underbrace{Q^{(1)},\dots,Q^{(4)}}_{\text{group 1}} \to K^{(1)},V^{(1)},\qquad \underbrace{Q^{(5)},\dots,Q^{(8)}}_{\text{group 2}} \to K^{(2)},V^{(2)},\ \dots$$

Related heads (syntax-oriented, semantic-oriented, lexical-oriented) can keep somewhat different $K$/$V$, while the cache still shrinks 4×. ==GQA often keeps most of MHA's quality with much of MQA's inference speed, which is why large LLMs (large language models) use it.==

- **MHA:** every head gets its own worldview. Best flexibility, biggest cache.
- **MQA:** every head asks its own question of one shared worldview. Smallest cache, least flexibility.
- **GQA:** groups of related heads share a worldview. Middle ground.

Toy GQA with $h_{\text{kv}} = 2$: query heads 1 and 2 use group 1, heads 3 and 4 use group 2. Each group computes its own $\vec k_4^{(g)}, \vec v_4^{(g)}$ with $W_K^{(g)}, W_V^{(g)} \in \mathbb{R}^{8\times 2}$, giving caches $K^{(1)}, K^{(2)}, V^{(1)}, V^{(2)} \in \mathbb{R}^{4\times 2}$. We still get four 2-dimensional head outputs, concatenated into $\mathbb{R}^8$ and projected by $W_O$.

![[02 - Attachments/L06_mha_mqa_gqa.png|700]]

*MHA: each query head $\vec q^{(a)}$ has its own $\vec k^{(a)}, \vec v^{(a)}$. MQA: all 8 query heads share one $\vec k$ and $\vec v$. GQA ($h = 8$, $h_{\text{kv}} = 2$): heads 1–4 share $\vec k^{(1)}, \vec v^{(1)}$, and heads 5–8 share $\vec k^{(2)}, \vec v^{(2)}$. Per-head width $d = d_{\text{model}}/h$ is the same in all three.*

### 14.4 Dimensions and savings

==The **head size does not change**; only the number of $K$/$V$ heads does. With $d_{\text{model}} = 4096$, $h = 32$: $d = 128$.==

| | $Q$ (per token) | $K$ (per token) | $V$ (per token) | Example ($d_{\text{model}} = 4096$, $h = 32$, $d = 128$) |
|---|---|---|---|---|
| MHA | ==$h\times d$== | ==$h\times d$== | ==$h\times d$== | ==$K: 32\times 128$== |
| GQA | ==$h\times d$== | ==$h_{\text{kv}}\times d$== | ==$h_{\text{kv}}\times d$== | ==$K: 8\times 128$== |
| MQA | ==$h\times d$== | ==$1\times d$== | ==$1\times d$== | ==$K: 1\times 128$== |

==So in MQA the shared $K$/$V$ per token have dimension $d$, **not** $d_{\text{model}}$.==

**Q: If MQA's value is only 128-dimensional, how does the output get back to 4096?** ==All 32 query heads attend to the same $V \in \mathbb{R}^{t \times 128}$ with different weights, so each produces its own $\vec o^{(a)} \in \mathbb{R}^{128}$, and concatenating gives $32 \times 128 = 4096$. MQA shrinks what is **stored** as $K$/$V$, not the number or width of head outputs.==

==**Cache size** (scalars per layer per sequence):==

$$\text{MHA: } 2thd = 2t\,d_{\text{model}} \qquad \text{GQA: } 2th_{\text{kv}}d \qquad \text{MQA: } 2td$$

GQA reduces KV cache storage and decode-time KV read bandwidth by the factor $h / h_{\text{kv}}$ relative to MHA (MHA is $h_{\text{kv}} = h$, MQA is $h_{\text{kv}} = 1$); in bytes it stores $2BLth_{\text{kv}}d\,b_{\text{elem}}$. ==Toy ($t=4, h=4, d=2$): MHA uses 64 scalars, GQA ($h_{\text{kv}}=2$) 32, and MQA 16 per layer.==

**Exact per-new-token work** in the toy model (one $K$ head: $(1\times8)(8\times2) = 16$ multiplications):

| Quantity | MHA | MQA | GQA |
|---|---|---|---|
| Query heads / KV heads | 4 / 4 | 4 / 1 | 4 / 2 |
| Cached $K$/$V$ numbers | ==64== | ==16== | ==32== |
| Q-projection mults | 64 | 64 | 64 |
| K-projection mults | ==64== | ==16== | ==32== |
| V-projection mults | ==64== | ==16== | ==32== |
| Output-projection mults | 64 | 64 | 64 |
| **Total projection** | ==**256**== | ==**160**== | ==**192**== |
| Score mults / value-mixing mults | ==32 / 32== | ==32 / 32== | ==32 / 32== |

==Projection multiplications per new token equal $\underbrace{d_{\text{model}}^2}_{Q} + \underbrace{d_{\text{model}} h_{\text{kv}} d}_{K} + \underbrace{d_{\text{model}} h_{\text{kv}} d}_{V} + \underbrace{d_{\text{model}}^2}_{W_O}$ (roughly twice this in FLOPs).== ==Scores still need $h \times t \times d = t\,d_{\text{model}}$ multiplications (and value mixing another $t\,d_{\text{model}}$), since every query head still attends. All three keep the bound $\mathcal O(d_{\text{model}}^2 + t\,d_{\text{model}})$.== ==Sharing changes **constants, memory and flexibility**: it cuts $K$/$V$ projection work, cache storage and cache traffic (if the kernel exploits sharing). It does not remove per-query-head computation.==

---

## 15. FlashAttention

The KV cache and MQA/GQA shrink what decoding stores and recomputes. The remaining cost is the full $n\times n$ attention in training and prefill.

### 15.1 Memory traffic is the bottleneck

==For $n$ tokens, $Q,K,V \in \mathbb{R}^{n\times d}$ but $S, A \in \mathbb{R}^{n\times n}$.== "Attention is slow because $n^2$ arithmetic is expensive" is true but incomplete: ==**on GPUs (graphics processing units), moving these huge matrices through memory can matter as much as the arithmetic.**==

==The GPU memory hierarchy runs from registers, to L1/shared SRAM (static random-access memory, the small fast on-chip memory), to L2 cache, to HBM (high-bandwidth memory, the GPU's large main memory). Moving down, capacity grows and access gets slower.== Analogy: an ==**SM** (Streaming Multiprocessor, one compute block of an NVIDIA GPU)== is a worker station, **SRAM** a tiny desk beside it, **HBM** a huge warehouse.

- ==**VRAM** (video RAM) is the GPU's main off-chip memory. **HBM** is one kind of VRAM ($\text{HBM} \subset \text{VRAM}$)==; some GPUs use ==GDDR6/6X (graphics DDR memory: cheaper, lower bandwidth than HBM)== instead (H100: HBM; RTX 4090: GDDR6X).
- ==On NVIDIA GPUs, SRAM is the unified per-SM pool that implements L1 cache and programmer-controlled shared memory.== L2 is on-chip too, but much larger and shared by the whole GPU.

| GPU | Main memory | L1/shared SRAM per SM | Max shared per SM | L2 |
|---|---|---|---|---|
| A100 | 80 GB HBM2e | 192 KB | 164 KB | 40 MB |
| H100 SXM | 80 GB HBM3 | 256 KB | 228 KB | 50 MB |
| H200 | 141 GB HBM3e | ~256 KB | 228 KB | 50 MB |
| B200 | 180 GB HBM3e | 256 KB | 228 KB | 126 MB |
| RTX 4090 | 24 GB GDDR6X | 128 KB | configurable | 72 MB |

==H100: $80\,\text{GiB} / 256\,\text{KiB} = 327{,}680\times$ more capacity in HBM than in one SM's SRAM (or $312{,}500\times$ in decimal units), while SRAM is far faster and sits beside the arithmetic units.== ==A full $n\times n$ matrix cannot fit in SRAM.==

==**Standard attention** computes $QK^\top$, writes the $n \times n$ score matrix $S$ to HBM, reads it back for the softmax, writes the $n \times n$ weight matrix $A$ to HBM, and reads $A$ again to multiply by $V$.== Huge intermediates keep moving between warehouse and workers.

![[02 - Attachments/L06_flashattention.png|700]]

*Left: standard attention writes and reads the $n\times n$ score and softmax matrices in HBM. Right: FlashAttention streams $Q$, $K$ and $V$ tiles into SRAM, computes partial scores, updates a running maximum and sum (online softmax), accumulates the output, and never materializes the $n\times n$ matrix. Same exact result, far less HBM traffic, still $\mathcal O(n^2 d)$ arithmetic per head.*

### 15.2 Tiling

==**Never materialize the complete $n\times n$ matrix in HBM.** Split $Q$ into row blocks $Q_i \in \mathbb{R}^{B_r \times d}$ and $K, V$ into row blocks $K_j, V_j \in \mathbb{R}^{B_c \times d}$ small enough that the blocks, the score tile and the running output fit in SRAM; compute the scaled tile $S_{ij} = Q_i K_j^\top / \sqrt{d} \in \mathbb{R}^{B_r \times B_c}$, use it at once to update the softmax statistics and output block, then discard it:==

$$\text{compute all} \to \text{store all} \to \text{reload all} \quad\Longrightarrow\quad \text{load tile} \to \text{compute} \to \text{consume} \to \text{discard}$$

This is what ==**IO-aware attention**== means (IO: input/output, the memory reads and writes).

### 15.3 Online softmax

Fix one query $i$ with scaled scores $s_{ij} = \vec q_i^\top \vec k_j / \sqrt{d}$. ==**The obstacle:** each weight $A_{ij} = e^{s_{ij}} / \sum_{r=1}^{n} e^{s_{ir}}$ needs every score in row $i$.== How can block 1 be finalized before later key blocks are seen?

==**The fix:** the denominator $Z_i = \sum_{r=1}^{n} e^{s_{ir}} > 0$ does not depend on $j$, so pull it out:==

$$\vec o_i = \sum_{j=1}^{n} \frac{e^{s_{ij}}}{Z_i}\vec v_j = \frac{\vec{\mathcal{A}}_i}{Z_i},\qquad \vec{\mathcal{A}}_i = \sum_{j=1}^{n} e^{s_{ij}}\vec v_j \in \mathbb{R}^d$$

==Both numerator and denominator are **sums**, and sums split across disjoint key blocks:==

$$\boxed{\vec o_i = \frac{\vec{\mathcal{A}}_{i,1} + \vec{\mathcal{A}}_{i,2}}{Z_{i,1} + Z_{i,2}}}$$

which is exactly the all-at-once result. ==**Softmax probabilities are not accumulated; the unnormalized numerator and denominator are.** That is why online softmax is exact, not approximate.== Equivalently, keep a running weighted average plus its unnormalized mass: ==$\vec o_{\text{merged}} = w_{\text{old}}\,\vec o_{\text{old}} + w_{\text{block}}\,\vec o_{\text{block}}$ with $w_{\text{old}} = \frac{Z_{\text{old}}}{Z_{\text{old}} + Z_{\text{block}}}$ and $w_{\text{block}} = \frac{Z_{\text{block}}}{Z_{\text{old}} + Z_{\text{block}}}$, so $w_{\text{old}} + w_{\text{block}} = 1$== (the slide writes $\alpha, \beta$). Wrong mental model: "compute a partial softmax, apply it to $V$, and hope to fix it later."

**Scalar example ($d = 1$).** ==Scores $[2, 1, 4, 3]$, values $[10, 20, 30, 40]$.== Block 1 $= [2, 1]$ has local softmax $[0.7311, 0.2689]$, but FlashAttention does **not** say token 1 gets 73.1% of the final attention. ==It keeps $Z_1 = e^2 + e^1$ and $\mathcal{A}_1 = 10e^2 + 20e^1$, the block's unnormalized **mass** and numerator. Block 2 $= [4, 3]$ gives $Z_2 = e^4 + e^3$ and $\mathcal{A}_2 = 30e^4 + 40e^3$.== Then

$$o = \frac{10e^2 + 20e^1 + 30e^4 + 40e^3}{e^2 + e^1 + e^4 + e^3} \approx 30.31,$$

the ordinary softmax output. The full softmax is $[0.0871, 0.0321, 0.6439, 0.2369]$: inside block 1 the ratio $0.0871/0.1192 \approx 0.731$ was right all along; what was unknown was the block's **share** of the total mass, $11.92\%$, so the final weights are $11.92\% \times 73.1\% \approx 8.71\%$ and $11.92\% \times 26.9\% \approx 3.21\%$.

==**Numerical stability.** Large $e^{s_{ij}}$ can overflow, so stable softmax uses $A_{ij} = e^{s_{ij} - m_i} / \sum_{r} e^{s_{ir} - m_i}$ with $m_i = \max_{r} s_{ir}$ (equal to plain softmax, since multiplying numerator and denominator by $e^{-m_i} > 0$ cancels).== FlashAttention tracks $m_i$ online. ==If a later block raises the maximum from $m_{\text{old}}$ to $m'$, old accumulators are rescaled by $e^{m_{\text{old}} - m'} \le 1$; no old scores are revisited. **Blockwise numerator and denominator accumulation gives exactness; the running maximum gives numerical safety.**==

==Per query $i$, over the set $\mathcal{J}$ of key positions seen so far, keep three things: the maximum $m_i$, the shifted denominator $\tilde Z_i$ and the shifted numerator $\tilde{\vec{\mathcal{A}}}_i \in \mathbb{R}^d$:==

$$m_i = \max_{j \in \mathcal{J}} s_{ij},\qquad \tilde Z_i = \sum_{j \in \mathcal{J}} e^{s_{ij} - m_i},\qquad \tilde{\vec{\mathcal{A}}}_i = \sum_{j \in \mathcal{J}} e^{s_{ij} - m_i}\vec v_j$$

(the FlashAttention paper writes $\ell_i$ for $\tilde Z_i$; the tilde marks "shifted by the running maximum"). ==To merge an old block $(m_{\text{old}}, \tilde Z_{\text{old}}, \tilde{\vec{\mathcal{A}}}_{\text{old}})$ with a new block, let $m' = \max(m_{\text{old}}, m_{\text{new}})$, $\rho_{\text{old}} = e^{m_{\text{old}} - m'}$ and $\rho_{\text{new}} = e^{m_{\text{new}} - m'}$, both in $(0, 1]$:==

$$\tilde Z' = \rho_{\text{old}}\tilde Z_{\text{old}} + \rho_{\text{new}}\tilde Z_{\text{new}},\qquad \tilde{\vec{\mathcal{A}}}' = \rho_{\text{old}}\tilde{\vec{\mathcal{A}}}_{\text{old}} + \rho_{\text{new}}\tilde{\vec{\mathcal{A}}}_{\text{new}},\qquad \vec o_i = \frac{\tilde{\vec{\mathcal{A}}}_i}{\tilde Z_i}$$

==The rescale works because $e^{s_{ij} - m_{\text{old}}} \cdot e^{m_{\text{old}} - m'} = e^{s_{ij} - m'}$: both blocks are shifted to the same maximum $m'$, with every exponent $\le 0$. Only $m_i$, $\tilde Z_i$ and $\tilde{\vec{\mathcal{A}}}_i$ are kept per query, never individual attention weights.==

### 15.4 A worked tiled example

Prefill (or training) on all four positions of "The cat sat on", one head, $d = 2$, causal mask:

$$Q = \sqrt{2}\begin{bmatrix}1&0\\0&1\\1&1\\1&0\end{bmatrix},\quad K = \begin{bmatrix}1&0\\2&1\\3&0\\4&1\end{bmatrix},\quad V = \begin{bmatrix}1&0\\0&1\\1&1\\2&1\end{bmatrix}\quad\Rightarrow\quad \frac{QK^\top}{\sqrt{2}} + M = \begin{bmatrix}1&-\infty&-\infty&-\infty\\0&1&-\infty&-\infty\\1&3&3&-\infty\\1&2&3&4\end{bmatrix}$$

> [!note] Reconstructed $Q$
> The $Q$ entries were not legible in the slide's text extraction; this $Q$ is back-solved from the slide's score matrix and reproduces it exactly.

Goal: the same $4\times 2$ output without storing the $4\times 4$ matrices $S$ or $A$. Use $2\times 2$ tiles ($B_r = B_c = 2$).

**Tile (queries 1–2, keys 1–2).** The masked tile is $\begin{bmatrix}1&-\infty\\0&1\end{bmatrix}$ with row maxima $m_1 = m_2 = 1$; shifting and exponentiating gives $\begin{bmatrix}1&0\\e^{-1}&1\end{bmatrix}$, and multiplying by $V_{1:2} = I_2$ gives $\tilde{\vec{\mathcal A}}_1^\top = [1, 0]$, $\tilde{\vec{\mathcal A}}_2^\top = [e^{-1}, 1]$, with $\tilde Z_1 = 1$ and $\tilde Z_2 = 1 + e^{-1}$. ==The tile (queries 1–2, keys 3–4) is fully masked and **skipped**.== So $\vec o_1^\top = [1, 0]$ and $\vec o_2^\top = [e^{-1}, 1]/(1+e^{-1}) \approx [0.2689, 0.7311]$ are finished.

**Tile (queries 3–4, keys 1–2).** The tile $\begin{bmatrix}1&3\\1&2\end{bmatrix}$ is fully allowed; row maxima $m_3 = 3$, $m_4 = 2$; shifting and exponentiating gives $\begin{bmatrix}e^{-2}&1\\e^{-1}&1\end{bmatrix}$, which times $V_{1:2} = I_2$ is the same matrix:

| Query $i$ | $m_i$ | $\tilde Z_i$ | $\tilde{\mathcal A}_{i1}$ | $\tilde{\mathcal A}_{i2}$ |
|---|---|---|---|---|
| 3 | 3 | $1 + e^{-2}$ | $e^{-2}$ | 1 |
| 4 | 2 | $1 + e^{-1}$ | $e^{-1}$ | 1 |

These two queries are incomplete (they can still attend to keys 3 and 4), so their state is kept and the tile discarded.

**Tile (queries 3–4, keys 3–4).** Masking position $(3,4)$ gives $\begin{bmatrix}3&-\infty\\3&4\end{bmatrix}$; block maxima 3 and 4; exponentiating gives $\begin{bmatrix}1&0\\e^{-1}&1\end{bmatrix}$; multiplying by $V_{3:4} = \begin{bmatrix}1&1\\2&1\end{bmatrix}$ gives new numerators $[1, 1]$ and $[e^{-1}+2,\ e^{-1}+1]$, with new denominators $1$ and $e^{-1} + 1$.

==**Merge query 3.** The maximum stays 3, so $\rho_{\text{old}} = \rho_{\text{new}} = 1$: $\tilde Z_3' = 2 + e^{-2}$, $\tilde{\vec{\mathcal A}}_3'^\top = [1 + e^{-2},\ 2]$, and $\vec o_3^\top \approx [0.5317, 0.9366]$.==

==**Merge query 4.** The maximum rises from 2 to 4, so $\rho_{\text{old}} = e^{-2}$ and $\rho_{\text{new}} = 1$. The old numerator becomes $e^{-2}[e^{-1}, 1] = [e^{-3}, e^{-2}]$, so $\tilde{\vec{\mathcal A}}_4'^\top = [e^{-3} + e^{-1} + 2,\ e^{-2} + e^{-1} + 1]$ and $\tilde Z_4' = e^{-3} + e^{-2} + e^{-1} + 1$:==

$$\vec o_4^\top = \left[\frac{e^{-3}+e^{-1}+2}{e^{-3}+e^{-2}+e^{-1}+1},\ \frac{e^{-2}+e^{-1}+1}{e^{-3}+e^{-2}+e^{-1}+1}\right] \approx [1.5568,\ 0.9679]$$

**Check against ordinary attention:**

$$A \approx \begin{bmatrix}1&0&0&0\\0.2689&0.7311&0&0\\0.0634&0.4683&0.4683&0\\0.0321&0.0871&0.2369&0.6439\end{bmatrix},\qquad AV \approx \begin{bmatrix}1&0\\0.2689&0.7311\\0.5317&0.9366\\1.5568&0.9679\end{bmatrix}$$

Matches up to rounding, without ever storing $S$ or $A$.

### 15.5 What it saves, and how the pieces fit

==The kernel (1) loads $Q_i, K_j, V_j$ blocks, (2) computes a score tile, (3) scales and masks, (4) updates each query's $m_i$, $\tilde Z_i$ and $\tilde{\vec{\mathcal A}}_i$, (5) discards the tile, and (6) writes finished outputs to HBM.== In training, backpropagation through softmax needs the weights $A$; storing them would bring back the $n\times n$ matrix, so ==the kernel keeps only the per-row $m_i$ and $\tilde Z_i$ ($\mathcal O(n)$ scalars per head) and **recomputes the needed tiles in the backward pass**. It does extra arithmetic but far less memory traffic, which is the better trade on a GPU.==

==**Saves:** the $n\times n$ matrix is never materialized in HBM, giving much lower intermediate memory ($\mathcal O(n)$ instead of $\mathcal O(n^2)$ per head), far less HBM traffic, better SRAM use, and higher **arithmetic intensity** (FLOPs performed per byte moved)==, so attention is much faster in practice. *(Expanding on this: standard attention performs $\Theta(n^2 + nd)$ HBM accesses per head, whereas FlashAttention with SRAM capacity $C_{\text{SRAM}}$ scalars performs $\Theta(n^2 d^2 / C_{\text{SRAM}})$ when $B_r, B_c = \Theta(C_{\text{SRAM}} / d)$.)*

==**Does not solve:** attention arithmetic is still $\mathcal O(n^2 d_{\text{model}})$ ($\mathcal O(n^2 d)$ per head).== Every query still meets every allowed key. ==FlashAttention fixes the **implementation (memory) bottleneck, not the quadratic scaling**.==

| Property | Materialized attention | FlashAttention |
|---|---|---|
| Q/K/V and output storage | ==Linear in $n$== | ==Linear in $n$== |
| Full score/weight matrices in GPU main memory | ==$\mathcal O(hn^2)$ entries== | ==Not materialized== |
| Temporary scores | Potentially full matrices | ==Small tiles== |
| Result | Standard | ==Same, up to floating-point differences== |

==**Where it helps most:** training and prefill, where many queries attend to many keys. Cached single-token decoding already has only one score row per head, so there is no large $n\times n$ matrix to avoid; that step is dominated by *reading the KV cache*, which is exactly the traffic MQA/GQA shrink.==

| Technique | What it attacks |
|---|---|
| KV cache ([[#13. KV Cache\|§13]]) | ==Keeps earlier $K$/$V$ rows; only one new query/output row per step== |
| MQA ([[#14.1 Multi-query attention\|§14.1]]) | ==All query heads share one $K$/$V$ pair, so less to store and read== |
| GQA ([[#14.3 Grouped-query attention\|§14.3]]) | ==Query heads share $K$/$V$ within groups== |
| FlashAttention | ==Score tiles update running outputs; no full attention matrix== |

==They are complementary==: a model can define $K$/$V$ sharing with GQA, keep $K$/$V$ in a cache during generation, and run many-query attention with FlashAttention. ==To attack the remaining $\mathcal O(n^2)$ itself you have to cut the number of interactions: sliding-window/local attention, sparse attention, or different long-sequence architectures.==

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Projections | ==$Q = XW_Q$, $K = XW_K$, $V = XW_V$; $W_Q, W_K \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_V \in \mathbb{R}^{d_{\text{model}}\times d_v}$== | [[#2.2 Three learned roles\|§2.2]], [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance\|L1 §3.2]] |
| Scores | ==$\vec q_i^\top\vec k_j = \sum_{r=1}^d q_{ir}k_{jr}$; $QK^\top \in \mathbb{R}^{n\times n}$== | [[#3.1 Compare\|§3.1]] |
| Score variance | ==$\operatorname{Var}(\vec q_i^\top\vec k_j) = d$; $\operatorname{Var}(\vec q_i^\top\vec k_j/\sqrt d) = 1$== (independent, mean 0, variance 1) | [[#3.2 Scale by the square root of the head width\|§3.2]], [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature\|L4 §6.3]] |
| Softmax and its derivative | ==$A_{ij} = e^{S_{ij}}/\sum_{r=1}^n e^{S_{ir}}$; $\partial A_{ij}/\partial S_{ij} = A_{ij}(1-A_{ij})$== | [[#3.3 The trouble with large scores\|§3.3]] |
| Scaled dot-product attention | ==$O = \operatorname{softmax}(QK^\top/\sqrt d + M)V$; $\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j$== | [[#3.4 Retrieve, and the full formula\|§3.4]], [[#3.6 The additive mask\|§3.6]] |
| Causal mask | ==$M_{ij} = 0$ for $j \le i$, $-\infty$ for $j > i$== | [[#3.6 The additive mask\|§3.6]], [[#10.1 Masked self-attention\|§10.1]] |
| Per head | ==$O^{(a)} = \operatorname{softmax}(Q^{(a)}(K^{(a)})^\top/\sqrt d + M)V^{(a)}$== | [[#4.2 One head per question\|§4.2]] |
| Multi-head attention | ==$\operatorname{MHA}(X) = \operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O = \sum_{a=1}^h O^{(a)}W_O^{(a)}$== | [[#4.3 Concatenate, then project\|§4.3]], [[#4.5 The general form\|§4.5]] |
| Head width and cost | ==$d = d_{\text{model}}/h$ ($512/8 = 64$); parameters $4d_{\text{model}}^2$, weights $hn^2$, score FLOPs $2hn^2d$== | [[#4.4 Why eight narrow heads\|§4.4]] |
| Residual block | ==$\vec y = \vec x + F(\vec x)$== | [[#5.2 Keep the draft, add edits\|§5.2]] |
| Residual gradient | ==$\frac{d\mathcal L}{dx} = \frac{d\mathcal L}{dy} + \frac{d\mathcal L}{dy}F'(x)$; $\nabla_{\vec x}\mathcal L = \vec\delta + J_F^\top\vec\delta$== | [[#5.3 Gradients through a scalar residual block\|§5.3]], [[#5.4 Vectors and deep stacks\|§5.4]] |
| LayerNorm | ==$\operatorname{LN}(\vec x) = \vec\gamma\odot(\vec x - \mu\vec 1)/\sqrt{\sigma^2+\varepsilon} + \vec\beta$, statistics over the $d_{\text{model}}$ features of one token== | [[#6.2 LayerNorm, step by step\|§6.2]], [[#6.3 Learned scale and offset\|§6.3]] |
| BatchNorm | ==$\operatorname{BN}(X)_{bj} = \gamma_j(X_{bj} - \mu_j)/\sqrt{\sigma_j^2+\varepsilon} + \beta_j$, statistics over the batch== | [[#6.4 Why not BatchNorm\|§6.4]] |
| FFN | ==$\operatorname{FFN}(\vec x)^\top = \max(\vec 0^\top, \vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top$== | [[#7.1 The feed-forward network\|§7.1]] |
| Post-norm sub-layer (2017) | ==$\vec y = \operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$, $p_{\text{drop}} = 0.1$== | [[#7.2 The post-norm block, with dropout\|§7.2]] |
| Inverted dropout | ==$\operatorname{Dropout}(\vec f)_i = \xi_i f_i/(1-p_{\text{drop}})$, $\xi_i \sim \operatorname{Bernoulli}(1-p_{\text{drop}})$== | [[#7.2 The post-norm block, with dropout\|§7.2]] |
| Post-norm backprop | ==$\vec\delta_{\text{LN}} = J_{\operatorname{LN}}^\top\vec\delta$, $\nabla_{\vec x}\mathcal L = \vec\delta_{\text{LN}} + J_F^\top\vec\delta_{\text{LN}}$== | [[#8.1 The problem with post-norm\|§8.1]] |
| Linear warm-up | ==$\eta_\nu = \eta_{\text{peak}}\,\nu/T_{\text{warm}}$== | [[#8.2 Learning-rate warm-up\|§8.2]] |
| Output norm | ==$\vec y = \vec x + \operatorname{Norm}(F(\vec x))$; stream grows as $\vec x^{(L)} = \vec x^{(0)} + L\vec u$; $X \mapsto cX$ gives $QK^\top \mapsto c^2QK^\top$== | [[#8.3 Output norm\|§8.3]] |
| Pre-norm | ==$\vec y = \vec x + F(\operatorname{Norm}(\vec x))$== | [[#8.4 Pre-norm\|§8.4]] |
| Peri-norm | ==$\vec y = \vec x + \operatorname{Norm}_{\text{out}}(F(\operatorname{Norm}_{\text{in}}(\vec x)))$== | [[#8.5 Peri-norm\|§8.5]], [[#8.6 Placement summary\|§8.6]] |
| RMSNorm | ==$\operatorname{RMSNorm}(\vec x)_j = \gamma_j x_j/\sqrt{\frac{1}{d_{\text{model}}}\sum_r x_r^2 + \varepsilon}$; $\operatorname{RMS}(\vec x)^2 = \sigma^2 + \mu^2$== | [[#9.1 RMSNorm\|§9.1]] |
| Llama pre-RMSNorm block | ==$X' = X + \operatorname{MHA}(\operatorname{RMSNorm}_1(X))$, $X'' = X' + \operatorname{FFN}(\operatorname{RMSNorm}_2(X'))$== | [[#9.2 Llama's pre-RMSNorm block\|§9.2]] |
| DeepNorm | ==$\vec y = \operatorname{LN}(\alpha\vec x + F(\vec x; W))$, $W_{\text{initial}} = \beta_{\text{init}}W_{\text{standard}}$, $\alpha > 1$, $\beta_{\text{init}} \in (0,1)$== | [[#9.3 DeepNorm\|§9.3]] |
| Decoder sub-layers | ==$Y_1 = \operatorname{LN}(Y_0 + \operatorname{MaskedMHA}(Y_0))$, $Y_2 = \operatorname{LN}(Y_1 + \operatorname{CrossMHA}(Y_1, X_{\text{enc}}))$, $Y_3 = \operatorname{LN}(Y_2 + \operatorname{FFN}(Y_2))$== | [[#10.1 Masked self-attention\|§10.1]], [[#10.2 Cross-attention\|§10.2]], [[#10.3 The output projection\|§10.3]] |
| Output projection | ==$\operatorname{Prob} = \operatorname{softmax}(Y_{\text{final}}W_{\text{vocab}} + \vec 1\vec b_{\text{vocab}}^\top)$; $W_{\text{vocab}} = E_{\text{tok}}^\top$ when tied== | [[#10.3 The output projection\|§10.3]] |
| Autoregressive factorization | ==$p(z_{P+1:P+T}\mid z_{1:P}) = \prod_{r=1}^T p(z_{P+r}\mid z_{1:P+r-1})$== | [[#11.1 Probability of a continuation\|§11.1]] |
| Next-token logits | ==$\vec\lambda_t = W_{\text{vocab}}^\top\vec r_t + \vec b_{\text{vocab}}$, then softmax== | [[#11.2 The next-token distribution\|§11.2]] |
| Matmul cost | ==$(n_1\times n_2)(n_2\times n_3)$: $n_1n_3(2n_2-1)$ FLOPs $= \mathcal O(n_1n_2n_3)$== | [[#12.1 The counting rule and a toy model\|§12.1]] |
| Attention layer cost | ==$\mathcal O(n d_{\text{model}}^2 + n^2 d_{\text{model}})$; causal pairs $n(n+1)/2$== | [[#12.2 Cost of each stage\|§12.2]], [[#12.3 Total cost, causal masking and cross-attention\|§12.3]] |
| Cross-attention cost | ==$\mathcal O((t+n_{\text{enc}})d_{\text{model}}^2 + t\,n_{\text{enc}}\,d_{\text{model}})$== | [[#12.3 Total cost, causal masking and cross-attention\|§12.3]] |
| Generation, no cache | ==$\mathcal O(T^2d_{\text{model}}^2 + T^3d_{\text{model}})$== (fixed $P$) | [[#12.4 Naive generation is cubic\|§12.4]] |
| Generation, KV cache | ==$\mathcal O(Td_{\text{model}}^2 + T^2d_{\text{model}})$; per step $\mathcal O(d_{\text{model}}^2 + t\,d_{\text{model}})$== | [[#13.3 Worked example and savings\|§13.3]] |
| Cached decode step | ==$\vec o_t^\top = \operatorname{softmax}(\vec q_t^\top K_{1:t}^\top/\sqrt d)V_{1:t}$== | [[#13.2 What to cache\|§13.2]] |
| KV cache size | ==MHA $2thd = 2t\,d_{\text{model}}$; GQA $2th_{\text{kv}}d$; MQA $2td$ scalars per layer per sequence== | [[#13.4 Memory cost\|§13.4]], [[#14.4 Dimensions and savings\|§14.4]] |
| Projection mults per new token | ==$d_{\text{model}}^2 + 2d_{\text{model}}h_{\text{kv}}d + d_{\text{model}}^2$== | [[#14.4 Dimensions and savings\|§14.4]] |
| Softmax as a ratio of sums | ==$\vec o_i = \vec{\mathcal A}_i/Z_i = (\vec{\mathcal A}_{i,1} + \vec{\mathcal A}_{i,2})/(Z_{i,1} + Z_{i,2})$== | [[#15.3 Online softmax\|§15.3]] |
| Online rescale | ==$m' = \max(m_{\text{old}}, m_{\text{new}})$, $\rho = e^{m - m'}$, $\tilde Z' = \rho_{\text{old}}\tilde Z_{\text{old}} + \rho_{\text{new}}\tilde Z_{\text{new}}$, same for $\tilde{\vec{\mathcal A}}$, $\vec o_i = \tilde{\vec{\mathcal A}}_i/\tilde Z_i$== | [[#15.3 Online softmax\|§15.3]], [[#15.4 A worked tiled example\|§15.4]] |
| Arithmetic intensity | ==FLOPs performed / bytes moved== | [[#15.5 What it saves, and how the pieces fit\|§15.5]] |

---

## Summary

- **Self-attention ([[#1. Why Self-Attention|§1]], [[#2. Queries, Keys and Values|§2]])**
  - A direct one-hop link between every pair of tokens, all positions computed in parallel, at the price of $n^2$ comparisons; this is why Transformers displaced RNNs.
  - Compare, normalize, blend: the soft blend is differentiable where a hard argmax is not.
  - Each token gets a query, key and value through $W_Q, W_K, W_V$ shared across positions, so parameters do not grow with $n$; keys are for being found, values for being used.
  - $W_Q = W_K$ would force symmetric scores; $W_V = I$ would return only mixtures of raw embeddings.
- **Scaled dot-product attention ([[#3. Scaled Dot-Product Attention|§3]])**
  - $O = \operatorname{softmax}(QK^\top/\sqrt d + M)V$: compare, scale, normalize row-wise, retrieve; the score is a learned compatibility, not semantic similarity.
  - Dividing by $\sqrt d$ brings score variance from $d$ to $1$ under independent unit-variance coordinates; dividing by $d$ overcorrects to $1/d$; it is an approximation, not a guarantee during training.
  - Large scores saturate softmax and shrink the gradient $A_{ij}(1-A_{ij})$ about $664\times$.
  - A score of zero still gets weight ($e^0 = 1$); the mask adds $-\infty$ before softmax so excluded weights are exactly $0$ and the rest renormalize.
  - Attention itself has no learnable parameters; all learning is in $W_Q, W_K, W_V, W_O$.
- **Multi-head attention ([[#4. Multi-Head Attention|§4]])**
  - One head gives one distribution and one scalar $A_{ij}$ for all coordinates of $\vec v_j$; ambiguity and polysemy need several questions at once.
  - $h = 8$ heads of width $64$ for $d_{\text{model}} = 512$; each head sees the full input through its own projection; roles may emerge but are not designed.
  - Concatenation keeps answers separate; $W_O$ mixes heads and restores width; concatenate-then-project equals project-then-sum.
  - Narrow heads are a budget choice (8 beat 1 by about 0.9 BLEU); a narrow head is a rank-64 special case of a wide one; $hd_k = d_{\text{model}}$ is a convention, and $d_k \ne d_v$ is allowed.
- **Residual connections ([[#5. Residual Connections|§5]])**
  - $\vec y = \vec x + F(\vec x)$: keep the draft, add edits; learning $F = \vec 0$ is easier than $F = \vec x$; the residual also restores the positional signal attention would average away.
  - It skips no computation and does not guarantee information survives; its main benefit is trainability.
  - Backward: $\frac{d\mathcal L}{dx} = \frac{d\mathcal L}{dy} + \frac{d\mathcal L}{dy}F'(x)$ ($-0.8 - 0.08 = -0.88$ in the example); for vectors $\nabla_{\vec x}\mathcal L = \vec\delta + J_F^\top\vec\delta$; contributions can still cancel or grow.
- **Normalization ([[#6. Layer Normalization|§6]])**
  - How to compute and where to place a norm are independent choices.
  - LayerNorm standardizes one token across its features ($[1,2,3] \mapsto [-1.225, 0, 1.225]$), then applies learned $\vec\gamma, \vec\beta$ shared across tokens; the output need not have mean 0 or variance 1.
  - BatchNorm normalizes each feature across the batch, so it depends on batch composition and breaks for small batches, padding and one-token decoding.
- **The encoder block ([[#7. The Encoder Block|§7]])**
  - The FFN is a per-token two-layer ReLU network; attention mixes tokens, the FFN transforms features.
  - 2017 post-norm: $\operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$ around MHA and the FFN, twice per encoder layer, three times per decoder layer, $L = 6$ layers.
  - Inverted dropout zeroes activations with probability $p_{\text{drop}}$ and rescales survivors by $1/(1-p_{\text{drop}})$ in training only; $p_{\text{drop}} = 0.1$.
- **Norm placement ([[#8. Where to Put the Norm|§8]])**
  - Post-norm puts LayerNorm on the shortcut, so the direct gradient is $J_{\operatorname{LN}}^\top\vec\delta$; it is sensitive and needed warm-up, because forward normalization does not keep backward gradients small.
  - Warm-up raises $\eta$ linearly ($4{,}000$ steps in 2017, then inverse square root); training continues throughout.
  - Output norm keeps the shortcut clean but the stream grows linearly with depth and $QK^\top$ scales by $c^2$; it needs scaled cosine attention or QK-norm.
  - Pre-norm normalizes $F$'s input, is the GPT-2/GPT-3/Llama default, adds a final norm, and leaves the update unnormalized.
  - Peri-norm normalizes both sides of $F$ with separate parameters.
- **Computing the norm and deep stacks ([[#9. How to Compute the Norm, and Deeper Stacks|§9]])**
  - RMSNorm divides by the root mean square, with no mean and no $\vec\beta$; $\operatorname{RMS}^2 = \sigma^2 + \mu^2$, so it is not LayerNorm minus the mean, and it loses offset invariance.
  - Llama uses pre-RMSNorm.
  - DeepNorm scales the shortcut by $\alpha > 1$ and initial $W_V, W_O$ and FFN weights by $\beta_{\text{init}}$, keeping post-norm's quality at up to 1,000 layers.
- **The decoder ([[#10. The Decoder|§10]])**
  - Masked self-attention is one-directional; teacher forcing feeds gold prefixes, and the mismatch with inference is exposure bias.
  - Cross-attention takes $Q$ from the decoder and $K, V$ from the encoder, computed once, with no causal mask.
  - The final layer projects to the vocabulary, often with tied embeddings, trained with cross-entropy.
  - The three uses of MHA are one function with different sources and masks; GPT uses only masked self-attention.
- **Generation ([[#11. Autoregressive Generation|§11]])**
  - The chain rule turns a continuation's probability into a product of next-token probabilities.
  - Training is parallel; inference is sequential, a prefill over the prompt then one decode step per token.
- **Cost ([[#12. The Cost of Attention|§12]])**
  - One layer costs $\mathcal O(n d_{\text{model}}^2 + n^2 d_{\text{model}})$; the terms cross at $n = d_{\text{model}}$; the causal mask halves but keeps the quadratic.
  - Naive generation recomputes the prefix and costs $\mathcal O(T^2 d_{\text{model}}^2 + T^3 d_{\text{model}})$.
- **KV cache ([[#13. KV Cache|§13]])**
  - Earlier keys and values never change under a causal mask (induction over layers), so they are cached; old queries and weights are not.
  - Generation drops to $\mathcal O(T d_{\text{model}}^2 + T^2 d_{\text{model}})$ (toy: 9 to 4 projected rows, 29 to 11 score entries); it is an inference-only optimization.
  - The price is memory, $2t\,d_{\text{model}}$ scalars per layer per sequence, read at every step.
- **MQA and GQA ([[#14. MQA and GQA|§14]])**
  - MQA shares one $K$/$V$ across all query heads (cache $2td$); it must be trained that way.
  - Heads still specialize through their queries but lose head-specific $K$/$V$ subspaces.
  - GQA shares within $h_{\text{kv}}$ groups (cache $2th_{\text{kv}}d$) and keeps most of MHA's quality; head width and output width are unchanged, and the bound stays $\mathcal O(d_{\text{model}}^2 + t\,d_{\text{model}})$.
- **FlashAttention ([[#15. FlashAttention|§15]])**
  - The bottleneck is moving $n\times n$ matrices between HBM and SRAM; tiling loads, computes, consumes and discards each tile.
  - Online softmax accumulates the unnormalized numerator and denominator with a running maximum, so it is exact; the backward pass recomputes tiles.
  - It saves memory and traffic, not the $\mathcal O(n^2 d_{\text{model}})$ arithmetic; it helps training and prefill, while decoding is bound by reading the KV cache.
  - KV cache, GQA and FlashAttention are complementary; cutting the quadratic needs local, sparse or different architectures.
