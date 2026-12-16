---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[003-Attention-1.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_04_Long_Context_Extension]] · → [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention]] · Cheatsheet: [[Lecture_05_Attention_and_Multi_Head_Attention_Cheatsheet]]
Concepts: [[Self-Attention]], [[Multi-Head Attention]], [[Scaled Dot-Product Attention]], [[Layer Normalization]]
Merged into: [[Lectures_05-07_The_Transformer_Block]]
%% nav:end %%

> [!info] Study time: about 1 h 15 min
> Reading about 45 min and taking notes about 30 min. Estimated from the note's length (5,037 words) read at 100 words per minute (maths-heavy: 64 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# Attention and Multi-Head Attention (CS5326 — Advanced GenAI and Agents, Lecture 5)

*Lectures [[Lecture_01_Position_and_Ordering#Position and Ordering (CS5326 — Advanced GenAI and Agents, Fall 2026, Agha Ali Raza)|1]]–[[Lecture_04_Long_Context_Extension#Long-Context Extension (CS5326 — Advanced GenAI and Agents, Lecture 4)|4]] were all about position, one input to attention. This lecture opens the attention box itself: the intuition, the encoder-decoder pipeline picture by picture, then scaled dot-product and multi-head attention derived properly (including the $\sqrt{d_k}$ that [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature|YaRN (Yet another RoPE extensioN)'s temperature]] modified).*

## Topic Inventory

- 1. Revision: Why Self-Attention Exists
- 2. Building the Encoder Picture: Query, Key, Value
- 3. Multi-Head Attention: The First Pass
- 4. Residual Connections and Layer Normalization
- 5. The Decoder
- 6. Attention: Intuition
- 7. Scaled Dot-Product Attention, Derived
  - 7.1 Notation
  - 7.2 Steps 1-2: project, then compare
  - 7.3 Step 3: scale by $\sqrt d$
  - 7.4 The trouble with large scores
  - 7.5 Step 4: retrieve, and the full formula
  - 7.6 Numerical example
  - 7.7 The additive mask
- 8. From One Head to Many, Formally
  - 8.1 The single-head limitation
  - 8.2 Polysemy and homonymy
  - 8.3 Per-head equations and narrow heads
  - 8.4 Concatenation and the output projection
- 9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)
- 10. Multi-Head Attention in $d_k$, $d_v$ Notation
- 11. Residual Connections, Revisited

**Readings:** Vaswani et al. 2017 ([1706.03762](https://arxiv.org/abs/1706.03762)); Liu et al. 2018 ([1801.10198](https://arxiv.org/abs/1801.10198)); Shazeer 2019, MQA ([1911.02150](https://arxiv.org/abs/1911.02150)); Ainslie et al. 2023, GQA ([2305.13245](https://arxiv.org/abs/2305.13245)); Milakov & Gimelshein 2018, online softmax ([1805.02867](https://arxiv.org/abs/1805.02867)); Dao et al. 2022, FlashAttention ([2205.14135](https://arxiv.org/abs/2205.14135)).

---

## Concept Map

![[02 - Attachments/CS5326_L05_concept_map.svg|850]]

*The lecture makes two passes over the same machine. The left column is the picture-by-picture tour ([[#1. Revision Why Self-Attention Exists|§1]], [[#2. Building the Encoder Picture Query, Key, Value|§2]], [[#3. Multi-Head Attention The First Pass|§3]], [[#4. Residual Connections and Layer Normalization|§4]], [[#5. The Decoder|§5]]); the right column re-derives it from the intuition ([[#6. Attention Intuition|§6]]) through scaled dot-product attention ([[#7. Scaled Dot-Product Attention, Derived|§7]]), multiple heads ([[#8. From One Head to Many, Formally|§8]]) and the $d_k$, $d_v$ restatement ([[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]], [[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]]), with residuals revisited ([[#11. Residual Connections, Revisited|§11]]). Arrows between the columns link each picture to its derivation.*

**The lecture in one walk-through.**

1. Self-attention gives every pair of tokens a direct one-hop link, at the price of $n^2$ comparisons; each token is re-encoded by a dot product with every token, a softmax, and a weighted sum ([[#1. Revision Why Self-Attention Exists|§1]]).
2. To make the matching learned, every token gets three roles from the same positionally encoded embedding $\vec h_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$: row-wise $\vec q_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_Q$, $\vec k_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_K$, and $\vec v_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_V$, using the same matrices at every position of a head ([[#2. Building the Encoder Picture Query, Key, Value|§2]]).
3. One distribution per token is not enough for ambiguous text, so the head is replicated: $h = 8$ heads of width $d_k = 64$ for $d_{\text{model}} = 512$, concatenated and mixed by $W_O$ ([[#3. Multi-Head Attention The First Pass|§3]]).
4. Each sub-layer is wrapped as $\operatorname{LayerNorm}(X+\operatorname{MHA}(X))$, so positional signal and gradients survive and magnitudes stay controlled ([[#4. Residual Connections and Layer Normalization|§4]]).
5. The decoder adds masked self-attention (no look at the future) and encoder-decoder attention, where $Q$ comes from the decoder and $K$, $V$ from the encoder ([[#5. The Decoder|§5]]).
6. The derivation starts from the library intuition of compare, normalize and blend, then writes it as $O=\operatorname{softmax}(QK^\top/\sqrt d+M)V$, where dividing by $\sqrt d$ brings the score variance from $d$ back to $1$ under independent zero-mean unit-variance coordinates and the additive mask $M$ removes padding and future tokens ([[#6. Attention Intuition|§6]], [[#7. Scaled Dot-Product Attention, Derived|§7]]).
7. A single head uses one scalar $A_{ij}$ for all coordinates of $\vec v_j$, so several heads with their own projections are concatenated and mixed by $W_O$: $Y=\operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O$ ([[#8. From One Head to Many, Formally|§8]]).
8. The same maths is restated with model width $d_{\text{model}}$ and distinct head widths $d_k$, $d_v$; attention itself has no learnable parameters, and the three uses of MHA differ only in their sources and mask ([[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]], [[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]]).
9. Every sub-layer, attention and feed-forward network alike, is wrapped as $\operatorname{LayerNorm}(\vec x+\operatorname{Sublayer}(\vec x))$ (post-norm) ([[#11. Residual Connections, Revisited|§11]]).

---

## 1. Revision: Why Self-Attention Exists

**A need for context.** "The chicken didn't cross the street because *it* was too tired." Does *it* mean the chicken or the street? ("I hate tired streets, by the way.") Grammar allows both; only world knowledge decides. Humans do this effortlessly; machines don't. ==**Self-attention** lets a Transformer look at other positions for clues that give **a better encoding of a word**.== The antecedent's content gets mixed into the vector at the position of "it". *(This is a Winograd schema: change "tired" to "wide" and the answer flips while the syntax stays identical.)*

**What it replaces.** RNNs (recurrent neural networks) carry context in a hidden state, so token 1 reaches token 50 only through 49 sequential updates. ==Self-attention gives a **direct one-hop link** between every pair and computes all positions at once. The price is $n^2$ comparisons==, which the "efficient attention" readings (==MQA (multi-query attention)==, ==GQA (grouped-query attention)==, ==FlashAttention (an exact attention algorithm that avoids writing the full score matrix to GPU memory)==) exist to reduce.

**The four-step recipe**, on "the pizza came out of the room and smelled good". To re-encode "the":
1. ==Dot product of "the" with every word, **including itself**.==
2. ==Softmax, so the weights sum to 1.==
3. ==Scale each word's vector by its weight.==
4. ==Sum, giving the new identity of "the".==

![[02 - Attachments/L05_slide5.png|600]]

*Arcs from every word converge on the target "the" (with a self-loop). The slides repeat this for every word; the message is **"for all of the words, in parallel"**.*

==Each word's computation depends only on the input embeddings, never on another word's output. So all $n$ computations are one matrix multiply==, and that parallelism is why Transformers displaced RNNs.

---

## 2. Building the Encoder Picture: Query, Key, Value

[[#1. Revision Why Self-Attention Exists|§1]] said each token gathers information through dot products, but not dot products between *what*. Using the raw embedding on both sides would force one fixed notion of similarity, so each token is given three learned roles.

**Notation used throughout this note.** Matching [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]], every vector is a column (with an over-arrow), and a sequence of $n$ tokens is stacked as rows into $X \in \mathbb{R}^{n \times d_{\text{model}}}$ whose $i$-th row is $\vec x_i^\top$. The learned projection matrices of a head are $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ and $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, so $Q = XW_Q \in \mathbb{R}^{n \times d_k}$, $K = XW_K \in \mathbb{R}^{n \times d_k}$, and $V = XW_V \in \mathbb{R}^{n \times d_v}$; row $i$ of $Q$ is $\vec q_i^\top = \vec x_i^\top W_Q$ (equivalently $\vec q_i = W_Q^\top \vec x_i \in \mathbb{R}^{d_k}$), and a single unscaled score is $\vec q_i^\top \vec k_j \in \mathbb{R}$. Across $h$ heads (indexed $a \in \{1, \dots, h\}$), the output projection is $W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$. *Notation made precise:* the slide deck switches notation three times—writing $W^Q, W^K, W^V, W^O$ and row vectors without transposes in [[#2. Building the Encoder Picture Query, Key, Value|§2]]–[[#3. Multi-Head Attention The First Pass|§3]], writing $D$ for model width and $d = D/h$ for shared head width with $1\times d$ row vectors in [[#7. Scaled Dot-Product Attention, Derived|§7]]–[[#8. From One Head to Many, Formally|§8]], and switching $d$ to model width with $d_k, d_v$ for head widths in [[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]]–[[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]]. Here we keep $d_{\text{model}}$ for model width throughout (so $d$ means only the shared head width $d = d_k = d_v$ in [[#7. Scaled Dot-Product Attention, Derived|§7]]–[[#8. From One Head to Many, Formally|§8]], never model width), use subscript $W_Q, W_K, W_V, W_O$ throughout, write transposes explicitly on row vectors, and reserve $h$ (no arrow) for head count while $\vec h_{\text{pos}}$ denotes the positionally encoded token vector in [[#2. Building the Encoder Picture Query, Key, Value|§2]] and [[#4. Residual Connections and Layer Normalization|§4]].

Starting point: a one-hot token over `{do, eat, not, <\s>}` passes through an embeddings lookup, adds its positional encoding $\vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$, and yields the positionally encoded token vector $\vec h_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$. A token now knows **what** it is and **where** it is, but can't yet find the tokens it needs ("I'm looking for a match!"). The matching function is **learned** ("I wonder if we could learn it!!!").

| Vector | Google analogy | Role |
|---|---|---|
| **Query** | the search you type | ==what this token is looking for== |
| **Key** | keywords on a page | ==how this token advertises itself to be found== |
| **Value** | the page returned | ==what this token delivers once chosen== |

In row form (equivalently $\vec q_{\text{pos}} = W_Q^\top \vec h_{\text{pos}} \in \mathbb{R}^{d_k}$, $\vec k_{\text{pos}} = W_K^\top \vec h_{\text{pos}} \in \mathbb{R}^{d_k}$, $\vec v_{\text{pos}} = W_V^\top \vec h_{\text{pos}} \in \mathbb{R}^{d_v}$),

$$\vec q_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_Q,\qquad \vec k_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_K,\qquad \vec v_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_V$$

- ==**Within one head of one layer, the same $W_Q, W_K, W_V$ are used at every position.** Different heads and layers have their own. So the parameter count doesn't grow with $n$.==
- ==A word's query is also matched with **its own key** (self-similarity).==
- It all runs **in parallel** for the whole encoder.

**Steps:** ==the scaled dot product of each query with all keys gives a **score**; softmax (which **preserves order**) gives weights summing to 1; the weighted sum of values is the **self-attention** output vector $\vec o_i \in \mathbb{R}^{d_v}$ (written $SA_i$ on the slide).== In pipeline order, a token passes through embedding lookup and positional encoding to give $\vec h_i$, projects to $(\vec q_i, \vec k_i, \vec v_i)$, forms scores $\vec q_i^\top \vec k_j / \sqrt{d_k}$, normalizes them by softmax into weights $\operatorname{Sim}(\vec q_i, \vec k_j)$, and blends the values as $\vec o_i = \sum_{j=0}^{n-1} \operatorname{Sim}(\vec q_i, \vec k_j)\vec v_j$.

For position 0 (with $n = 3$ tokens, omitting the $1/\sqrt{d_k}$ scale for illustration): $\operatorname{softmax}(\vec q_0^\top \vec k_0,\, \vec q_0^\top \vec k_1,\, \vec q_0^\top \vec k_2)$ yields weights whose weighted sum $\operatorname{Sim}(\vec q_0,\vec k_0)\vec v_0 + \operatorname{Sim}(\vec q_0,\vec k_1)\vec v_1 + \operatorname{Sim}(\vec q_0,\vec k_2)\vec v_2$ is position 0's output $\vec o_0$ (written $SA_{00}$ on the slide). Positions 1 and 2 use the same projection weights with $\vec q_1$ and $\vec q_2$.

---

## 3. Multi-Head Attention: The First Pass

[[#2. Building the Encoder Picture Query, Key, Value|§2]] gives each token exactly **one** attention distribution. Text usually has several relationships going on at once, so one distribution is not enough.

==One set of Q/K/V matrices is an **attention head**.== Text has multiple layers of relationships, so replicate the head: **multi-head attention**. ==The original paper used **8 heads**.==

![[02 - Attachments/L05_slide22.png|600]]

*==$d_{\text{model}} = 512$, $h = 8$ heads, $d_k = d_v = 512/8 = 64$ each. **A trade-off:** fewer heads (e.g. 2 heads of 256 dimensions each) give richer per-head representations but fewer patterns; more heads (e.g. 16 heads of 32 dimensions each) capture more patterns with less capacity per head. $8 \times 64$ was found **empirically**== (Vaswani et al.).*

**Multiple parses.** Why several heads? One sentence can need several incompatible readings at once.

![[02 - Attachments/L05_slide23.png|600]]

*"Do we have to turn left from here or have we left the street behind?" Head 1 and head 2 focus on different occurrences of "left" (a direction vs a past-tense verb).*

Ambiguous sentences ("Ready to go crazy?"):
- **Time flies like an arrow.** Noun + verb, or "time flies" (the insects) that like arrows, or an imperative.
- **Old men and women.** Does "old" scope over men only, or over both?
- **I shot an elephant in my pajamas.** Who is wearing the pajamas?
- **Locked in a vault for fifty years, the owner decided to sell the jewels.** A dangling modifier: the jewels were locked, not the owner.
- **Plunging a thousand feet into the gorge, we saw Yosemite falls.** Same structure: the falls plunge, not "we".

==A single softmax distribution must compromise between the readings; several heads can hold them simultaneously.==

![[02 - Attachments/L05_slide24.png|600]]

*==Each head has its **own learned $W_Q, W_K, W_V$**, which is why heads attend to different things.== Example: head A syntactic (subject-verb: "The cats … are"), head B positional/local ("New York"), head C semantic ("doctor … hospital"). ==These specializations **may emerge in training; they are not designed**.==*

**Concatenate and project:** the input $X \in \mathbb{R}^{n \times 512}$ enters 8 parallel heads, producing matrices $Z_0, \dots, Z_7 \in \mathbb{R}^{n \times 64}$, which are concatenated horizontally into $\mathbb{R}^{n \times 512}$ and multiplied on the right by $W_O \in \mathbb{R}^{512 \times 512}$ to produce the output $Z \in \mathbb{R}^{n \times 512}$.

![[02 - Attachments/L05_slide25.png|650]]

*Illustrated Transformer: (1) input sentence, (2) embed, (3) split into 8 heads by multiplying $X$ with each head's weight matrices, (4) attention per head, (5) concatenate the head outputs $Z_0, \dots, Z_7$ and multiply by $W_O$. ==**Encoders other than #0 skip the embedding and start from the output of the encoder below.**==*

![[02 - Attachments/L05_slide26.png|600]]

*==Why $W_O$: (1) a **learned combination** instead of naive concatenation; (2) **dimension preservation**, since output width 512 equals input width 512, enabling residuals and stacking; (3) **cross-head interaction**, since the dense projection mixes information across heads.==*

**Why not eight full-width heads?** Suppose each head projected to $d_k = d_v = 512$ instead of $64$:
- ==**It costs $8\times$ more:** per head, $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)}$ become $512\times 512$, the $n^2 d_k$ score cost grows $8\times$, and $W_O$ becomes $4096\times 512$. Eight narrow heads cost the same as one wide head.==
- ==**It is more expressive, not less.** A 64-wide head is a **rank-64 special case** of a 512-wide one (for $W_Q^{(a)}, W_K^{(a)} \in \mathbb{R}^{512 \times 64}$, the product $W_Q^{(a)}(W_K^{(a)})^\top \in \mathbb{R}^{512\times 512}$ has $\operatorname{rank} \le 64$). **Narrowness doesn't cause specialization**: heads differ because of initialization and training, and are partly redundant even at 64 dimensions== (Voita et al. 2019; Michel et al. 2019).
- **So it's a budget decision.** Vaswani Table 3 row A varied $h \in \{1,4,8,16,32\}$ at fixed total width: ==8 heads beat 1 head by **$\approx 0.9$ BLEU** (Bilingual Evaluation Understudy, an n-gram overlap score for machine translation) and slightly beat 16 and 32. **Full-width heads were never tested.** Row B shows $d_k < 64$ hurts.==
- ==**$h d_k = d_{\text{model}}$ is a convention, not a rule.** $W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ maps $h\,d_v$ dimensions back to $d_{\text{model}}$ for any $h$, and $d_k \ne d_v$ is allowed.== Bhojanapalli et al. 2020 widen $d_k$ and gain at long lengths.

---

## 4. Residual Connections and Layer Normalization

![[02 - Attachments/L05_slide28.png|650]]

*The margin complaints are three separate problems. "We are big, fat numbers now… Normalize us!" means magnitudes drift. "Hey! Remind me what my position was!" means ==attention output is a weighted average that dilutes the token's own positional signal, and the skip connection adds the positionally encoded vector $\vec h_{\text{pos}}$ back.== "Also, deal with the vanishing gradients" means the identity path carries gradients.*

The middle point is why this belongs in a positional-encoding course: ==without residuals, position would be averaged away layer by layer.==

$$\boxed{\text{Output} = \operatorname{LayerNorm}\big(X + \operatorname{MultiHeadAttention}(X)\big) \in \mathbb{R}^{n \times d_{\text{model}}}}$$

where $\operatorname{LayerNorm}$ is applied independently to each row of $X + \operatorname{MultiHeadAttention}(X)$.

![[02 - Attachments/L05_slide29.png|600]]

*==The **residual ($+X$)** prevents vanishing gradients in deep (6+ layer) nets and lets each layer learn a **delta** (what to add), not a full transform. **LayerNorm** normalizes each token to zero mean and unit variance, stabilizes training, allows higher learning rates, and is applied **per token, not per batch** (so its statistics don't depend on the batch or on other sequences' lengths).== Without both, you can't stack 12, 24, or 96 layers.*

For a single token vector $\vec x = (x_1, \dots, x_{d_{\text{model}}})^\top \in \mathbb{R}^{d_{\text{model}}}$, define $\operatorname{LayerNorm} : \mathbb{R}^{d_{\text{model}}} \to \mathbb{R}^{d_{\text{model}}}$ by

$$\operatorname{LayerNorm}(\vec x) = \vec\gamma\odot\frac{\vec x - \mu\vec 1}{\sqrt{\sigma^2+\epsilon}} + \vec\beta,\qquad \mu = \frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}} x_r,\qquad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}} (x_r - \mu)^2$$

==$\mu, \sigma^2 \in \mathbb{R}$ are computed **across the $d_{\text{model}}$ features for each token** ($\vec 1 \in \mathbb{R}^{d_{\text{model}}}$ is the all-ones vector). $\vec\gamma, \vec\beta \in \mathbb{R}^{d_{\text{model}}}$ are a learned elementwise scale and shift (with $\odot$ the elementwise product) that let the layer undo the normalization if useful. $\epsilon > 0$ prevents division by zero.==

![[02 - Attachments/L05_slide31.png|550]]

*Summary, "Who am I?": the encoded input carries **word information** (embeddings: words to numbers), **positional information** ([[Lecture_02_Sinusoidal_Positional_Encoding#3.3 The encoding in the embedding pipeline|positional encodings]]: order), and **contextual information** (self-attention: relationships). **And we can train in parallel.***

---

## 5. The Decoder

The encoder now produces contextual representations of the input. Generating an output needs two things it lacks: a way to stop a position seeing tokens not generated yet, and a way to read the encoder's output.

==A decoder has its **own self-attention** Q/K/V matrices plus a **separate set for encoder-decoder attention**.==

==**Masked self-attention.** Decoder self-attention is **one-directional**: only previous states and the current one exist at time $t$ (auto-regressive).== It is used:
- in ==**decoder training** with **teacher forcing**, where the gold future is in the tensor but must be hidden;==
- in ==both training and inference of **decoder-only models like GPT** (Generative Pre-trained Transformer, a decoder-only language model).==

==Without the mask, training would just copy the answer and inference would fail.== *(==Teacher forcing trains on gold prefixes, but inference conditions on the model's own outputs. That mismatch is **exposure bias**.==)*

**Encoder-decoder attention** sits above the masked self-attention: for decoder position 0 attending to 3 encoder positions, $\operatorname{softmax}(\vec q_{D,0}^\top \vec k_{E,0},\, \vec q_{D,0}^\top \vec k_{E,1},\, \vec q_{D,0}^\top \vec k_{E,2})$ (scaled by $1/\sqrt{d_k}$) yields weights $\operatorname{Sim}(\vec q_{D,0}, \vec k_{E,j})$ and output vector $\vec o_{D,0} = \sum_{j=0}^{2} \operatorname{Sim}(\vec q_{D,0}, \vec k_{E,j})\vec v_{E,j} \in \mathbb{R}^{d_v}$ (the slide loosely labels this $EDA_{0j}$ with an unbound index $j$), followed by residual addition and normalization. ==**$Q$ comes from the decoder; $K$ and $V$ come from the encoder.** The encoder's $K$ and $V$ are computed once and reused at every step. There is no causal mask here: every target position may see the whole source.== At the very first step, decoder self-attention has a single term, $\operatorname{Sim}(\vec q_{D,0},\vec k_{D,0})\vec v_{D,0} = \vec v_{D,0}$ (since the lone weight is $1$).

![[02 - Attachments/L05_slide44.png|700]]

*Full picture (targets in Urdu: تم, کھاؤ, مت, `<\s>`). The encoder stays fixed; each decoder column runs masked self-attention, then encoder-decoder attention, then layer normalization, and finally a softmax over the target vocabulary to emit one word ("Ready for the first/second/third output word?").*

==At **inference** the columns are strictly sequential (column $t+1$ needs column $t$'s token), which is why KV caching matters. At **training** with teacher forcing, all columns are computed in one pass and the mask is the only thing stopping column 1 from reading column 3.==

---

## 6. Attention: Intuition

The diagrams above showed the whole pipeline. The rest of the lecture ("Now, let's dive in mathematically!") derives it properly, starting from an intuition the algebra can be checked against.

**The library.** Every book has a label on its spine (a **key**) and contents (a **value**); a reader has a question (a **query**). She compares her question to every label and, **instead of picking one book, takes a little of every book, more from the best matches, and blends them.** ==Three steps: **compare**, **normalize**, **blend**. The soft blend is what makes this differentiable: a hard argmax has zero gradient almost everywhere.==

==**Why separate keys from values?** What makes a token **relevant** and what it **contributes** differ. **Keys are for being found; values are for being used.**== (To resolve *it*, you search for an animate noun, but what you mix in is the content of "chicken".)

**Why three projections of the same $X$?** The raw vector is general-purpose, so each token gets **one outfit for asking, one for being asked, one for answering**. *(==If $W_Q = W_K$, scores would be symmetric, $S_{ij} = S_{ji}$ (since $\vec x_i^\top W_Q W_Q^\top \vec x_j = \vec x_j^\top W_Q W_Q^\top \vec x_i$), which is wrong: *it* needs *chicken* more than the reverse. If $W_V = I_{d_{\text{model}}}$, attention could only return mixtures of the raw embeddings.==)*

**Applied to tokens:** "The cat sat on the mat because it was tired." Understanding "**it**" needs "cat" (long-range coreference); understanding "**on**" needs the relation between "sat" and "mat" (local syntax). Two relation types in one sentence, hence multiple heads. The rest of the course follows what goes wrong when this retrieval runs at scale.

---

## 7. Scaled Dot-Product Attention, Derived

### 7.1 Notation

In this derivation ([[#7. Scaled Dot-Product Attention, Derived|§7]]–[[#8. From One Head to Many, Formally|§8]]), keys, queries, and values share one head width $d = d_k = d_v$; [[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]]–[[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]] relax this to allow $d_k \ne d_v$.

| Symbol | Meaning |
|---|---|
| $n$ | number of tokens in the sequence |
| $d_{\text{model}}$ | model width (written $D$ on these slides) |
| $h$ | number of query heads |
| $d$ | ==shared head width, $d = d_k = d_v = d_{\text{model}}/h$== |
| $X \in \mathbb{R}^{n\times d_{\text{model}}}$ | ==input matrix, row $i$ equal to $\vec x_i^\top$== |
| $Q, K, V \in \mathbb{R}^{n\times d}$ | query, key, value matrices for one head |
| $S, A \in \mathbb{R}^{n\times n}$ | ==scores **before** / weights **after** row-wise softmax== |
| $O \in \mathbb{R}^{n\times d}$ / $Y \in \mathbb{R}^{n\times d_{\text{model}}}$ | one head's output / combined multi-head output |

### 7.2 Steps 1-2: project, then compare

In row form (matching [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]], so as column vectors $\vec q_i = W_Q^\top \vec x_i$, $\vec k_i = W_K^\top \vec x_i$, $\vec v_i = W_V^\top \vec x_i \in \mathbb{R}^d$),

$$\vec q_i^\top = \vec x_i^\top W_Q,\qquad \vec k_i^\top = \vec x_i^\top W_K,\qquad \vec v_i^\top = \vec x_i^\top W_V,\qquad W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}}\times d}$$

Each matrix is learned and maps $d_{\text{model}}$ features into $d$ role-specific features (for a single head with $h = 1$, $d = d_{\text{model}}$). **A projection is a collection of learned weighted sums.** Interpretations such as "looking for the entity being discussed" are illustrative; nobody assigns meanings to coordinates. ==In batch form, $Q = XW_Q$, $K = XW_K$, $V = XW_V \in \mathbb{R}^{n\times d}$. **$Q$ and $K$ must share a width** (for the dot product); $V$ can differ.==

$$\vec q_i^\top \vec k_j = \sum_{r=1}^d q_{ir}k_{jr} \in \mathbb{R},\qquad QK^\top \in \mathbb{R}^{n\times n} \quad\big((n\times d)(d\times n) = n\times n\big)$$

*Notation made precise:* slides 50–56 treat token vectors as $1\times d$ row vectors and write $q_i = x_i W_Q$ and $q_i k_j^\top$; here every vector is a column (so row $i$ of $Q$ is $\vec q_i^\top = \vec x_i^\top W_Q$ and entry $(i,j)$ of $QK^\top$ is $\vec q_i^\top \vec k_j$).

This sums feature-wise agreements. ==It is a **learned compatibility score, not semantic similarity**: a pronoun can seek a noun.== Entry $(i,j)$ answers "how relevant is token $j$ to what token $i$ is seeking?"

### 7.3 Step 3: scale by $\sqrt d$

$$S = \frac{QK^\top}{\sqrt d} \in \mathbb{R}^{n\times n}$$

A dot product adds $d$ terms, so its magnitude grows with $d$ even when no feature is more informative. **A wider head shouldn't become more confident just because it has more coordinates.**

==**Variance argument.** Assume the coordinates $q_{i1}, \dots, q_{id}, k_{j1}, \dots, k_{jd}$ are mutually independent random variables with mean $\mathbb{E}[q_{ir}] = \mathbb{E}[k_{jr}] = 0$ and variance $\operatorname{Var}(q_{ir}) = \operatorname{Var}(k_{jr}) = 1$ (so $\mathbb{E}[q_{ir}^2] = \mathbb{E}[k_{jr}^2] = 1$). By independence of $q_{ir}$ and $k_{jr}$, each product has $\mathbb{E}[q_{ir}k_{jr}] = \mathbb{E}[q_{ir}]\mathbb{E}[k_{jr}] = 0$ and $\operatorname{Var}(q_{ir}k_{jr}) = \mathbb{E}[q_{ir}^2 k_{jr}^2] - (\mathbb{E}[q_{ir}k_{jr}])^2 = \mathbb{E}[q_{ir}^2]\mathbb{E}[k_{jr}^2] = 1$. Summing $d$ mutually independent terms adds their variances:==

$$\operatorname{Var}(\vec q_i^\top \vec k_j) = \sum_{r=1}^d \operatorname{Var}(q_{ir}k_{jr}) = d\ \ (\sigma = \sqrt d),\qquad \boxed{\operatorname{Var}\!\left(\frac{\vec q_i^\top \vec k_j}{\sqrt d}\right) = \frac{d}{(\sqrt d)^2} = 1}$$

==(For any scalar $c \ne 0$, dividing a random variable by $c$ divides its variance by $c^2$.)==

==**Why $\sqrt d$ and not $d$:** fluctuations grow like $\sqrt d$ even though $d$ terms are added. Dividing by $d$ **overcorrects**: variance becomes $d/d^2 = 1/d$, scores become similar, softmax goes nearly uniform, and attention degenerates into averaging.==

The assumptions are an **approximation**, mostly relevant at initialization. Training correlates features and changes variances, and even at initialization $Q$ and $K$ come from the same input $X$. So ==$\sqrt d$ is a sensible fixed correction, **not a guarantee of unit variance throughout training**.== (That gap is why [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature|YaRN]] added a second multiplier.)

### 7.4 The trouble with large scores

$$A_{ij} = \frac{e^{S_{ij}}}{\sum_{r=1}^n e^{S_{ir}}},\qquad i, j \in \{1, \dots, n\}$$

$$\operatorname{softmax}([1,2,3]) \approx [0.090, 0.245, 0.665],\qquad \operatorname{softmax}([8,16,24]) \approx [1.1\times 10^{-7},\, 3.35\times 10^{-4},\, 0.999665]$$

==The **ranking is unchanged, but the result is nearly a hard selection**. Learning also stalls:==

$$\frac{\partial A_{ij}}{\partial S_{ij}} = A_{ij}(1-A_{ij})\qquad \left(\text{and } \frac{\partial A_{ir}}{\partial S_{ij}} = -A_{ir}A_{ij} \text{ for } r \ne j\right)$$

==This is small near 0 or 1: $\approx 0.223$ at $A_{ij} \approx 0.665$ versus $\approx 3.35\times 10^{-4}$ at $A_{ij} \approx 0.999665$, about $664\times$ less gradient. Scaling keeps head width alone from pushing softmax into this **saturated regime**.== This was the original Transformer paper's motivation.

### 7.5 Step 4: retrieve, and the full formula

$$\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j \in \mathbb{R}^d \quad\Big(\text{row } i \text{ of } O = AV \in \mathbb{R}^{n\times d} \text{ is } \vec o_i^\top = \sum_{j=1}^n A_{ij}\vec v_j^\top\Big)$$

$$\boxed{O = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V \in \mathbb{R}^{n\times d}}$$

==**Softmax operates separately on each row**== (each row is one query's probability distribution over the $n$ keys). Read it from the inside out: ==first **compare** ($QK^\top$), then **scale** (divide by $\sqrt d$), then **normalize** (row-wise softmax), and finally **retrieve** (multiply by $V$).==

### 7.6 Numerical example

==One query $\vec q = (\sqrt 2, 0)^\top \in \mathbb{R}^2$ and three keys $\vec k_1 = (1,0)^\top$, $\vec k_2 = (0,1)^\top$, $\vec k_3 = (1,1)^\top \in \mathbb{R}^2$ ($d = 2$). The unscaled dot products are $(\sqrt 2, 0, \sqrt 2)^\top$, so the scaled scores are $\vec s = (1, 0, 1)^\top$.==

$$\vec a = \operatorname{softmax}(\vec s) = \frac{(e, 1, e)^\top}{2e+1} \approx (0.422, 0.155, 0.422)^\top$$

==With values $\vec v_1 = (2,0)^\top$, $\vec v_2 = (0,2)^\top$, $\vec v_3 = (2,2)^\top \in \mathbb{R}^2$: $\vec o = a_1\vec v_1 + a_2\vec v_2 + a_3\vec v_3 \approx 0.422(2,0)^\top + 0.155(0,2)^\top + 0.422(2,2)^\top \approx \boxed{(1.689, 1.155)^\top}$.==

==The zero-score token still gets $\approx 15.5\%$. **A score of zero is not an instruction to ignore a token** ($e^0 = 1$). Excluding a token requires $-\infty$.==

### 7.7 The additive mask

With mask matrix $M \in \{0, -\infty\}^{n\times n}$ (assuming at least one allowed key per row so the softmax denominator is positive),

$$S = \frac{QK^\top}{\sqrt d} + M,\qquad M_{ij} = \begin{cases}0 & \text{if query } i \text{ may attend to key } j\\ -\infty & \text{otherwise}\end{cases}\qquad (e^{-\infty} = 0)$$

This excludes padding and future tokens. ==Adding the mask **before** softmax means the remaining weights **automatically renormalize to 1**; zeroing after softmax would leave rows summing to less than 1.== (In code, $-\infty$ is a large negative number such as $-10^9$, to avoid NaN (not a number) on fully masked rows.) ==**Causal mask:** $M_{ij} = -\infty$ for $j > i$ (and $0$ for $j \le i$).==

---

## 8. From One Head to Many, Formally

### 8.1 The single-head limitation

==A single head gives **one distribution per query**, and that same distribution mixes **every coordinate** of the values.== But a token may need several things at once: an entity, a location, a syntactic relation.

> "Let the token ask several different questions, and keep the answers separate until we combine them."

This is a coupling constraint: ==$\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j$ uses one scalar $A_{ij}$ for all $d$ coordinates of $\vec v_j$. Widening the head doesn't relax it; only adding softmaxes does.==

**MHA** runs several attentions in parallel, each with its **own Q/K/V projections** and so its own notion of relevance (e.g. the cat, its location, grammatical relations). ==These are **possible learned behaviours, not predetermined job descriptions**==, so for polysemous or homonymous tokens a head **may or may not** learn the distinction.

### 8.2 Polysemy and homonymy

| | Polysemy | Homonymy |
|---|---|---|
| Meaning | ==one word, **related** senses== | ==different words, same form, **unrelated**== |
| Examples | ==paper (material / newspaper / article), mouth (person / river), head (body / leader / top)== | ==bank (money / river), bat (animal / sports), sole (only / fish / shoe; some items debatable)== |
| Origin | usually one | usually different |
| Dictionary | one headword, several senses | separate (often numbered) headwords |
| Quick test | explainable by metaphor or extension | feels like pure coincidence |

A single embedding must serve every sense, so context has to disambiguate, and attention is how it does ("bank" attends to "river" or "deposit").

### 8.3 Per-head equations and narrow heads

For each head $a \in \{1, \dots, h\}$, with per-head projections $W_Q^{(a)}, W_K^{(a)}, W_V^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d}$,

$$Q^{(a)} = XW_Q^{(a)},\quad K^{(a)} = XW_K^{(a)},\quad V^{(a)} = XW_V^{(a)} \in \mathbb{R}^{n\times d}$$

$$O^{(a)} = \operatorname{softmax}\!\left(\frac{Q^{(a)}(K^{(a)})^\top}{\sqrt d} + M\right)V^{(a)} \in \mathbb{R}^{n\times d}$$

The superscript $(a)$ is a head index, not an exponent. ==**Each head has its own softmax.** The mask $M \in \{0, -\infty\}^{n\times n}$ is shared across heads.==

**Why narrower heads ($d_{\text{model}} = 512$, $h = 8$, $d = 64$)?** ==Every head sees the **full 512-dimensional input** and learns its own projection to 64 dimensions. It is **not a fixed slice** of the input (the reshape in code happens *after* a dense projection).== Eight full-width heads would give $8\times 512 = 4096$ combined width, so we set $hd = d_{\text{model}}$ and spread a fixed budget across several retrievals.

**Why better than one wide head:** one head might retrieve $0.5\vec v_{\text{cat}} + 0.5\vec v_{\text{mat}}$, while two heads keep $\vec o^{(1)} \approx \vec v^{(1)}_{\text{cat}}$ and $\vec o^{(2)} \approx \vec v^{(2)}_{\text{mat}}$ separate, and the model decides how to combine them. ==The average is lossy (you can't recover which part came from where); separate retrievals aren't. **Different feature groups gather information with different attention patterns.**==

### 8.4 Concatenation and the output projection

Concatenating the $h$ head outputs horizontally along the feature dimension gives

$$O_{\text{concat}} = \operatorname{Concat}(O^{(1)},\dots,O^{(h)}) = \begin{bmatrix}O^{(1)} & \cdots & O^{(h)}\end{bmatrix} \in \mathbb{R}^{n\times hd}$$

(which equals $\mathbb{R}^{n\times d_{\text{model}}}$ when $hd = d_{\text{model}}$). ==**Concatenation preserves the separate answers**; averaging would merge them.==

$$Y = O_{\text{concat}}W_O \in \mathbb{R}^{n\times d_{\text{model}}},\qquad W_O \in \mathbb{R}^{hd\times d_{\text{model}}}$$

$W_O$ **mixes** the features without widening them (for $8\times 64 = 512$, mapping $512$ to $512$). Partitioning $W_O$ vertically into $h$ blocks $W_O^{(a)} \in \mathbb{R}^{d\times d_{\text{model}}}$ gives an equivalent sum:

$$Y = \begin{bmatrix}O^{(1)} & \cdots & O^{(h)}\end{bmatrix}\begin{bmatrix}W_O^{(1)}\\ \vdots\\ W_O^{(h)}\end{bmatrix} = \sum_{a=1}^h O^{(a)}W_O^{(a)} \in \mathbb{R}^{n\times d_{\text{model}}}$$

=="Concatenate, then project" equals "project each head into model space, then sum" (block matrix multiplication).== The second view shows heads only meet as a sum. $W_O$ also restores width $d_{\text{model}}$ for the residual addition.

$$\boxed{\operatorname{MHA}(X) = \operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O \in \mathbb{R}^{n\times d_{\text{model}}}}$$

| Stage | Shape ($d_{\text{model}} = 512$, $h = 8$, $d = 64$) |
|---|---|
| Input $X$ | ==$n\times 512$== |
| $Q^{(a)}, K^{(a)}$ or $V^{(a)}$ for one head | ==$n\times 64$== |
| Attention weights $A^{(a)}$ for one head | ==$n\times n$ (the only quadratic entry)== |
| Output $O^{(a)}$ of one head | ==$n\times 64$== |
| Concatenated $O_{\text{concat}}$ | ==$n\times 512$== |
| Final $Y$ | ==$n\times 512$== |

---

## 9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)

The same operation in Lilian Weng's notation, allowing distinct key/query width $d_k$ and value width $d_v$. *Notation made precise:* Lilian Weng's slides reuse $d$ for the model width and write superscripts $W^Q, W^K, W^V, W^O$; here we keep $d_{\text{model}}$ for the model width (so $d$ never carries two meanings in this note) and subscript $W_Q, W_K, W_V, W_O$.

- **Query:** "here's what I'm interested in". **Key:** "this is what I have". **Value:** "if you find me interesting, here's what I'll communicate".
- **YouTube analogy:** the search text (query) is matched against titles and descriptions (keys), and the best videos (values) are returned.

From a positionally encoded token row $\vec x_{\text{pos}}^\top \in \mathbb{R}^{1\times d_{\text{model}}}$, with $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ and $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$:

$$\vec k_{\text{pos}}^\top = \vec x_{\text{pos}}^\top W_K \in \mathbb{R}^{1\times d_k},\qquad \vec q_{\text{pos}}^\top = \vec x_{\text{pos}}^\top W_Q \in \mathbb{R}^{1\times d_k},\qquad \vec v_{\text{pos}}^\top = \vec x_{\text{pos}}^\top W_V \in \mathbb{R}^{1\times d_v}$$

Matching query and key widths ($d_q = d_k$) is required; for simplicity one often sets $d_k = d_v$. A query must be compared with **all** keys ("imagine Google searching only one webpage"). Stacking rows gives $X \in \mathbb{R}^{n\times d_{\text{model}}}$, $Q, K \in \mathbb{R}^{n\times d_k}$, $V \in \mathbb{R}^{n\times d_v}$, and every pairwise score in one product:

$$QK^\top = \begin{bmatrix}\vec q_1^\top\vec k_1 & \cdots & \vec q_1^\top\vec k_n\\ \vdots & \ddots & \vdots\\ \vec q_n^\top\vec k_1 & \cdots & \vec q_n^\top\vec k_n\end{bmatrix} \in \mathbb{R}^{n\times n}$$

**Scores to weights:** apply softmax to each row, as with classification logits, after dividing by $\sqrt{d_k}$ for stable gradients:

$$\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) = [s_{i,j}] \in \mathbb{R}^{n\times n},\qquad \sum_{j=1}^n s_{\text{pos},j} = 1$$

> [!warning] Possible source inconsistency
> ==The slide text says "divide by the dimensionality of the key vector", but the formula uses $\sqrt{d_k}$ (dividing by $d_k$ overcorrects, [[#7.3 Step 3 scale by $\sqrt d$|§7.3]]). Also note that $s_{i,j}$ here are **post**-softmax weights, which [[#7. Scaled Dot-Product Attention, Derived|§7]] called $A_{ij}$.==

**Multiply by the values:**

$$H = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \in \mathbb{R}^{n\times d_v},\qquad \vec h_i = \sum_{j=1}^n s_{i,j}\,\vec v_j \in \mathbb{R}^{d_v}$$

(where row $i$ of $H$ is $\vec h_i^\top$). **One $d_v$-sized "smoothie" per token.** The same scalar $s_{i,j}$ multiplies every coordinate of $\vec v_j$ (the coupling from [[#8.1 The single-head limitation|§8.1]]).

==**Attention itself has no learnable parameters.**== It is weighted averages of the rows of $V$, one per query, made only of matrix operations. ==All learning lives in $W_Q, W_K, W_V, W_O$. That is also why it works for any $n$.==

---

## 10. Multi-Head Attention in $d_k$, $d_v$ Notation

For general input matrices $X_Q \in \mathbb{R}^{n_q \times d_{\text{model}}}$ and $X_K, X_V \in \mathbb{R}^{n_k \times d_{\text{model}}}$ (in self-attention, $X_Q = X_K = X_V = X \in \mathbb{R}^{n \times d_{\text{model}}}$ with $n_q = n_k = n$; the slide writes $(Q, K, V)$ for these inputs and indexes heads by $i$, whereas we index heads by $a \in \{1, \dots, h\}$ so $i$ stays a token index):

$$\operatorname{MultiHead}(X_Q, X_K, X_V) = \operatorname{Concat}(\operatorname{head}_1,\dots,\operatorname{head}_h)W_O \in \mathbb{R}^{n_q\times d_{\text{model}}}$$
$$\operatorname{head}_a = \operatorname{Attention}\big(X_Q W_Q^{(a)},\, X_K W_K^{(a)},\, X_V W_V^{(a)}\big) \in \mathbb{R}^{n_q\times d_v}$$
$$W_Q^{(a)}, W_K^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_k},\qquad W_V^{(a)} \in \mathbb{R}^{d_{\text{model}}\times d_v},\qquad W_O \in \mathbb{R}^{h d_v\times d_{\text{model}}}$$

**Shape check (for self-attention, $n_q = n_k = n$):**
- $\operatorname{head}_a$ has the row count of $X_Q W_Q^{(a)}$ ($n$) and the column count of $X_V W_V^{(a)}$ ($d_v$), so $\operatorname{head}_a \in \mathbb{R}^{n\times d_v}$.
- Concatenating $h$ heads horizontally gives a matrix in $\mathbb{R}^{n\times h d_v}$.
- Multiplying on the right by $W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ gives a matrix in $\mathbb{R}^{n\times d_{\text{model}}}$: $n$ queries in, $n$ responses out.
- ==$d_k$ is contracted away inside $(X_Q W_Q^{(a)})(X_K W_K^{(a)})^\top \in \mathbb{R}^{n\times n}$ and never appears in the output, which is why it can differ from $d_v$.==

Each head has its own learned transformations.

![[02 - Attachments/L05_slide81.png|500]]

*Lena Voita: "I saw cat on mat" enters multi-head attention, where **heads work independently**.*

**Three uses of MHA in the Transformer:**

| Use | $X_Q$ from | $X_K, X_V$ from | Mask |
|---|---|---|---|
| Encoder self-attention | ==encoder== | ==encoder== | ==padding only (bidirectional)== |
| Decoder masked self-attention | ==decoder== | ==decoder== | ==causal + padding== |
| Encoder-decoder attention | ==**decoder**== | ==**encoder**== | ==source padding== |

==All three are the **same function**, $\operatorname{softmax}(QK^\top/\sqrt{d_k} + M)V$; only the sources and the mask differ. GPT-style models use only row 2.==

---

## 11. Residual Connections, Revisited

==Every sub-layer (MHA **and** FFN (feed-forward network)) is wrapped:== for a token vector $\vec x \in \mathbb{R}^{d_{\text{model}}}$ (or row-wise on $X \in \mathbb{R}^{n \times d_{\text{model}}}$),

$$\boxed{\text{Output} = \operatorname{LayerNorm}\big(\vec x + \operatorname{Sublayer}(\vec x)\big)}$$

- $\vec x \in \mathbb{R}^{d_{\text{model}}}$ is the sub-layer input.
- $\operatorname{Sublayer}(\vec x) \in \mathbb{R}^{d_{\text{model}}}$ is the MHA or FFN output.
- $\vec x + \operatorname{Sublayer}(\vec x)$ is the **residual connection**, which helps gradients flow and avoids vanishing or exploding gradients.

==The pattern appears twice per encoder layer and three times per decoder layer.== (The FFN itself and the decoder's full math come in [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention|Lecture 6]], which then asks what all of this costs at generation time.) *(==This is **post-norm**. Most models since about 2020 use **pre-norm**, $\vec x + \operatorname{Sublayer}(\operatorname{LayerNorm}(\vec x))$, which trains more stably at depth.==)*

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Projections | ==$Q = XW_Q$, $K = XW_K$, $V = XW_V$; $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}}\times d}$== | [[#2. Building the Encoder Picture Query, Key, Value\|§2]], [[#7.2 Steps 1-2 project, then compare\|§7.2]] |
| Score | ==$\vec q_i^\top\vec k_j = \sum_{r=1}^d q_{ir}k_{jr}$; $QK^\top \in \mathbb{R}^{n\times n}$== | [[#7.2 Steps 1-2 project, then compare\|§7.2]], [[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)\|§9]] |
| Scaled scores | ==$S = QK^\top/\sqrt d \in \mathbb{R}^{n\times n}$== | [[#7.3 Step 3 scale by $\sqrt d$\|§7.3]], [[Lecture_04_Long_Context_Extension#6.3 Part 2 attention temperature\|L4 §6.3]] |
| Variance | ==$\operatorname{Var}(\vec q_i^\top\vec k_j) = d$; after scaling $= 1$== (i.i.d. mean 0, var 1) | [[#7.3 Step 3 scale by $\sqrt d$\|§7.3]] |
| Softmax / derivative | ==$A_{ij} = e^{S_{ij}}/\sum_{r=1}^n e^{S_{ir}}$; $\partial A_{ij}/\partial S_{ij} = A_{ij}(1-A_{ij})$== | [[#7.4 The trouble with large scores\|§7.4]] |
| Attention | ==$O = \operatorname{softmax}(QK^\top/\sqrt d)V$; $\vec o_i = \sum_{j=1}^n A_{ij}\vec v_j$== | [[#7.5 Step 4 retrieve, and the full formula\|§7.5]], [[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)\|§9]] |
| Mask | ==$S = QK^\top/\sqrt d + M$; causal $M_{ij} = -\infty$ for $j > i$, $0$ for $j \le i$== | [[#7.7 The additive mask\|§7.7]], [[#5. The Decoder\|§5]] |
| Per head | ==$O^{(a)} = \operatorname{softmax}(Q^{(a)}(K^{(a)})^\top/\sqrt d + M)V^{(a)} \in \mathbb{R}^{n\times d}$== | [[#8.3 Per-head equations and narrow heads\|§8.3]] |
| MHA | ==$\operatorname{Concat}(O^{(1)},\dots,O^{(h)})W_O = \sum_{a=1}^h O^{(a)}W_O^{(a)} \in \mathbb{R}^{n\times d_{\text{model}}}$== | [[#8.4 Concatenation and the output projection\|§8.4]], [[#3. Multi-Head Attention The First Pass\|§3]] |
| $d_k, d_v$ form | ==$\operatorname{head}_a = \operatorname{Attention}(X_Q W_Q^{(a)}, X_K W_K^{(a)}, X_V W_V^{(a)}) \in \mathbb{R}^{n_q\times d_v}$; $W_O \in \mathbb{R}^{h d_v\times d_{\text{model}}}$== | [[#10. Multi-Head Attention in $d_k$, $d_v$ Notation\|§10]] |
| Split | ==$d = d_{\text{model}}/h$ ($512/8 = 64$)== | [[#3. Multi-Head Attention The First Pass\|§3]], [[#8.3 Per-head equations and narrow heads\|§8.3]] |
| Residual + LN | ==$\operatorname{LayerNorm}(\vec x + \operatorname{Sublayer}(\vec x))$== | [[#4. Residual Connections and Layer Normalization\|§4]], [[#11. Residual Connections, Revisited\|§11]] |
| LayerNorm | ==$\vec\gamma\odot(\vec x-\mu\vec 1)/\sqrt{\sigma^2+\epsilon} + \vec\beta$, per token== | [[#4. Residual Connections and Layer Normalization\|§4]] |
| Cost (per layer, $hd = d_{\text{model}}$, no biases) | ==parameters $4d_{\text{model}}^2$; attention weights $hn^2$; $QK^\top$ FLOPs $2hn^2 d_k$== | [[#3. Multi-Head Attention The First Pass\|§3]], [[#8.4 Concatenation and the output projection\|§8.4]] |

---

## Summary

- **Why self-attention ([[#1. Revision Why Self-Attention Exists|§1]], [[#6. Attention Intuition|§6]])**
  - Self-attention gives every pair of tokens a direct one-hop link and computes all positions in parallel, at the price of $n^2$ comparisons; this is why Transformers displaced RNNs.
  - The recipe is compare, normalize, blend: dot product with every token, softmax, weighted sum of values; the soft blend is differentiable where a hard argmax is not.
  - Keys are for being found and values for being used; $W_Q=W_K$ would make scores symmetric and $W_V=I$ would return only mixtures of raw embeddings.
- **Query, key, value ([[#2. Building the Encoder Picture Query, Key, Value|§2]], [[#7. Scaled Dot-Product Attention, Derived|§7]])**
  - Row-wise $\vec q_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_Q$, $\vec k_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_K$, $\vec v_{\text{pos}}^\top = \vec h_{\text{pos}}^\top W_V$ (column-wise $\vec q_{\text{pos}} = W_Q^\top \vec h_{\text{pos}}$, etc.) with the same matrices at every position of a head, so parameters do not grow with $n$.
  - $O=\operatorname{softmax}(QK^\top/\sqrt d+M)V$ with $Q,K,V\in\mathbb{R}^{n\times d}$; the only quadratic tensor is the $n\times n$ score matrix ([[#7.2 Steps 1-2 project, then compare|§7.2]], [[#7.5 Step 4 retrieve, and the full formula|§7.5]]).
  - Under independent zero-mean unit-variance coordinates, dividing by $\sqrt d$ brings the score variance from $d$ back to $1$; dividing by $d$ overcorrects to $1/d$ and a nearly uniform softmax, and the assumption is an approximation, not a guarantee during training ([[#7.3 Step 3 scale by $\sqrt d$|§7.3]]).
  - Large scores saturate softmax and the gradient $A_{ij}(1-A_{ij})$ shrinks about $664\times$ ([[#7.4 The trouble with large scores|§7.4]]).
  - A score of zero is not an instruction to ignore a token; the additive mask $-\infty$ before softmax excludes it and renormalizes rows ([[#7.6 Numerical example|§7.6]], [[#7.7 The additive mask|§7.7]]).
- **Multi-head attention ([[#3. Multi-Head Attention The First Pass|§3]], [[#8. From One Head to Many, Formally|§8]], [[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]])**
  - One head gives one distribution per query and one scalar $A_{ij}$ for all coordinates of $\vec v_j$; several heads with their own projections let a token ask several questions ([[#8.1 The single-head limitation|§8.1]], [[#8.2 Polysemy and homonymy|§8.2]]).
  - $d_{\text{model}}=512$, $h=8$, $d=64$; heads see the full input and learn their own projection; roles may emerge but are not designed.
  - Concatenation keeps each head's answer separate and $W_O$ mixes them and restores width $d_{\text{model}}$; concatenate-then-project equals project-then-sum ([[#8.4 Concatenation and the output projection|§8.4]]).
  - Full-width heads would cost $8\times$ more and are a strictly more expressive but untested option; eight narrow heads are a budget decision, and 8 heads beat 1 by about 0.9 BLEU.
  - The three uses of MHA (encoder, masked decoder, encoder-decoder) are the same function with different sources and masks ([[#10. Multi-Head Attention in $d_k$, $d_v$ Notation|§10]]).
- **Notation ([[#9. Vectorizing Self-Attention ($d_k$, $d_v$ notation)|§9]])**
  - The same maths with model width $d_{\text{model}}$ and distinct head widths $d_k$, $d_v$; attention itself has no learnable parameters, all learning is in $W_Q,W_K,W_V,W_O$.
- **Residuals and normalization ([[#4. Residual Connections and Layer Normalization|§4]], [[#11. Residual Connections, Revisited|§11]])**
  - $\operatorname{LayerNorm}(\vec x+\operatorname{Sublayer}(\vec x))$ wraps MHA and the FFN; the residual carries position and gradients, and LayerNorm works per token over features with learned $\vec\gamma,\vec\beta \in \mathbb{R}^{d_{\text{model}}}$.
  - This is post-norm; most models since about 2020 use pre-norm.
- **The decoder ([[#5. The Decoder|§5]])**
  - Masked self-attention is one-directional; teacher forcing trains in one pass but creates exposure bias, whereas inference is sequential.
  - Encoder-decoder attention takes $Q$ from the decoder and $K,V$ from the encoder, with no causal mask.
