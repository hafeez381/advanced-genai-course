---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[006-FFN-MOE.pdf]]'
- '[[006-FFN-part 1.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_09_FFNs_Dense_and_MoE]] · ← [[Lecture_08_Activations_Cheatsheet]] · → [[Lecture_10_Neural_Scaling_Laws_Cheatsheet]]
%% nav:end %%

# Lecture 9 — FFNs: Dense and Mixture-of-Experts (Cheatsheet)

*Final-exam review sheet for [[Lecture_09_FFNs_Dense_and_MoE|Lecture 9]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. The Position-Wise Feed-Forward Network (attention gathers and the FFN processes, equations and shapes, why expand and why a nonlinearity)
- 2. From Dense Models to the MoE Question (dense coupling, two motivations, gradient interference, specialist intuition)
- 3. A Worked Example The Absolute Value with Two Experts
- 4. Mixture of Experts in LLMs (experts and router, dense layers, sparse layers, what an expert learns, routes through layers)
- 5. Routing (sparse MoE recipe, combining outputs, softmax gate, dense vs sparse MoE, score-select-process-combine, pre-routing, renormalization note)
- 6. Total vs Active Parameters (dense revisited, stored vs used, big-O, side by side)
- 7. Training an MoE (two things learned, expert gradient, router gradient, $w_2$ not a parameter, top-$k$ not differentiable, overall picture, dense MoE, renormalization revisited)
- 8. Expert Collapse and Load Balancing (self-reinforcing loop, balancing objective, $f_i$ and $\bar p_i$, why the product, gradient through $\bar p_i$, assignments flip, factor $N$, specialisation, when computed)
- 9. Other Load-Balancing Methods and Expert Capacity (approaches, routing noise, bias-based, capacity)
- 10. Types of MoE (family, how they differ)

## Concept Map

![[CS5326_L09_concept_map.svg|850]]

*The map follows one spine: the position-wise FFN, the dense coupling of parameters and compute, routing and stored vs active parameters, then training, expert collapse, balancing and capacity, and the MoE family.*

---

## 1. The Position-Wise Feed-Forward Network
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#1. The Position-Wise Feed-Forward Network|§1]]*

### 1.1 Attention gathers, the FFN processes

- Attention mixes information between tokens; the feed-forward network (FFN) transforms features within each token.
- The FFN is position-wise: it runs on each token's vector independently, with the same weights at every position in a layer, and never reads another position directly.

### 1.2 The FFN equations and shapes

$$
\operatorname{FFN}(\vec x)^\top = \operatorname{ReLU}(\vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top, \qquad \vec h^\top = \phi(\vec x^\top W_1 + \vec b_1^\top), \quad \vec y^\top = \vec h^\top W_2 + \vec b_2^\top
$$

$\operatorname{FFN} : \mathbb{R}^{d_{\text{model}}} \to \mathbb{R}^{d_{\text{model}}}$; $\vec x, \vec y \in \mathbb{R}^{d_{\text{model}}}$ (row $\vec x^\top \in \mathbb{R}^{1 \times d_{\text{model}}}$), $\vec h \in \mathbb{R}^{d_{\text{ff}}}$, $d_{\text{model}}$ model width (residual-stream size), $d_{\text{ff}}$ hidden width (classically $4d_{\text{model}}$, e.g. 512 to 2048), $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, $\vec b_1 \in \mathbb{R}^{d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, $\vec b_2 \in \mathbb{R}^{d_{\text{model}}}$, $\phi : \mathbb{R} \to \mathbb{R}$ nonlinear activation applied entry by entry.

- ReLU (rectified linear unit) is a gatekeeper: positive values pass, negative values become zero.
- General form: any $\phi$ (GELU, the Gaussian error linear unit, or SiLU, the sigmoid linear unit). Gated SwiGLU (Swish-gated linear unit) is not such a $\phi$: it uses $(\vec x^\top W_u) \odot \operatorname{SiLU}(\vec x^\top W_g)$ with two expansion matrices $W_u, W_g \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, so three matrices instead of two.
- Whole sequence $X \in \mathbb{R}^{n \times d_{\text{model}}}$: row $i$ of the output depends only on row $i$ of $X$.

### 1.3 Why expand, why a nonlinearity, why return to the model width

| Design choice | Reason |
|---|---|
| Expand $d_{\text{model}} \to d_{\text{ff}}$ | more hidden units learn more feature combinations |
| Nonlinear activation | without it $(\vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top = \vec x^\top(W_1W_2) + (\vec b_1^\top W_2 + \vec b_2^\top)$, one affine map with $W_1W_2 \in \mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}$; expansion alone adds no power |
| Return to $d_{\text{model}}$ | output must match the input size to be added on the residual connection and fed to the next layer |

- Limitation: the FFN cannot access another token directly; it relies on the context already in its input, and the same weights process every position.

---

## 2. From Dense Models to the MoE Question
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#2. From Dense Models to the MoE Question|§2]]*

### 2.1 Dense models every token uses everything

- Dense Transformer: every token passes through the same attention and FFN in each layer.
- Motivation: simple, regular, hardware-friendly computation (large dense matrix multiplies on GPUs, graphics processing units).
- Limitation: wider or deeper increases both parameter capacity and per-token computation; parameters and compute are tied.

### 2.2 Two motivations for MoE learn better, scale better

- A Mixture of Experts (MoE) splits the work across sub-networks called experts (Jacobs et al., 1991, originally about learning, not saving compute).
- Learn better: each expert has its own parameters, encouraging specialisation and reducing interference between conflicting learning signals.
- Scale better: a sparse MoE holds many more parameters but activates only a small subset per token.
- Dense MoE runs every expert on every token and mixes all outputs (serves motivation 1 only); sparse MoE runs only a few (also serves motivation 2); both are defined in [[#5.4 The MoE layer dense MoE vs sparse MoE|§5.4]].

### 2.3 Gradient interference

$$
\big(\nabla_{\vec\theta} L_{\text{math}}\big)^{\top} \nabla_{\vec\theta} L_{\text{translation}} < 0, \qquad \Delta L_{\text{translation}} = -\eta\,(\nabla_{\vec\theta} L_{\text{translation}})^\top \nabla_{\vec\theta} L_{\text{math}} + O(\eta^2) > 0
$$

$\vec\theta \in \mathbb{R}^{P_{\text{ffn}}}$ the flattened FFN parameters, $\eta > 0$ learning rate; first-order Taylor expansion after a step on the math loss.

- Gradients conflict when their dot product is negative (nonzero vectors more than 90 degrees apart); a step that lowers one loss initially raises the other.
- Not "one gradient negative and the other positive" (the slide's wording): gradients are vectors.
- Separate experts means less parameter sharing, potentially less interference, better specialisation; a possible outcome, not guaranteed.

### 2.4 The specialist intuition

- In a dense layer all tokens go through $\vec y = F(\vec x;\vec\theta)$; the transformations differ (nonlinearities make the output input-dependent) but share one set of parameters.
- Experts are not assigned human-readable subjects; what they specialise in is learned and can be far subtler than disciplines.

---

## 3. A Worked Example The Absolute Value with Two Experts
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#3. A Worked Example The Absolute Value with Two Experts|§3]]*

### 3.1 Approach A one dense network

- Affine $\hat y = ax + b$ cannot fit $\lvert x\rvert$ (slope $+1$ for $x \ge 0$, $-1$ for $x < 0$, one affine map has one slope).
- A ReLU network fits it exactly:

$$
\lvert x\rvert = \operatorname{ReLU}(x) + \operatorname{ReLU}(-x), \qquad x \in \mathbb{R}
$$

### 3.2 Approach B two experts and a router

$$
E_1(x) = x, \quad E_2(x) = -x, \quad p_1(x) = \mathbb{1}[x \ge 0], \quad p_2(x) = 1 - p_1(x), \qquad \boxed{y = p_1(x)E_1(x) + p_2(x)E_2(x)}
$$

$E_1, E_2 : \mathbb{R} \to \mathbb{R}$, $p_1, p_2 : \mathbb{R} \to \{0, 1\}$.

- The point: MoE explicitly decomposes the problem into simpler functions plus a learned selector, not that a dense network cannot learn $\lvert x\rvert$.

### 3.3 Observations

- A dense network is not less expressive; the MoE gain is structural: each expert handles one source, sources do not interfere in training, only one expert runs per input.
- Nobody tells the model which source an input came from; gate and experts are trained together and the gate infers the source from the input's features (the toy router uses the sign of $x$).
- The gain comes from features that identify the source; if a token's features say nothing about where it came from, routing cannot help.

---

## 4. Mixture of Experts in LLMs
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#4. Mixture of Experts in LLMs|§4]]*

### 4.1 Experts and the router

- Experts: each FFN layer has a set of experts (typically FFNs themselves), a subset chosen per token.
- Router (gate network): decides which tokens go to which experts; a small feed-forward neural network (FFNN) plus softmax.
- Each layer of an MoE LLM has its own experts; an expert is a sub-model inside one layer, not a whole large language model (LLM).
- Example: router probabilities 0.45, 0.19, 0.05, 0.31 select FFNN 1, whose output is multiplied by $p_1 = 0.45$.

### 4.2 Dense layers the thing MoE replaces

- In a decoder-only Transformer the FFN sits after a LayerNorm (pre-norm) and expands its input, e.g. $512 \to 2048$ ($\times 4$) $\to 512$.

### 4.3 Sparse layers and sparse models

- Dense: all parameters (weights and biases) are used for every input. Sparse: only a portion is activated per input; MoE is the main way of doing this.
- Each expert learns different information in training; at inference only the most relevant experts run (e.g. for "What is 1 + 1?" a "numbers" expert).

### 4.4 What does an expert learn?

- Experts learn fine-grained things, not whole domains (not a "Psychology" or "Biology" expert); an expert specialises in handling specific tokens in specific contexts.
- Encoder (Switch Transformer, Fedus et al., 2022, routes each token to one expert): experts specialise in punctuation, conjunctions and articles, verbs, visual descriptions (colour, spatial position), counting and numbers.
- Decoder (Mixtral 8x7B, Jiang et al., 2024, 8 experts per layer, 2 used per token): no such specialisation, but not interchangeable; experts are used consistently for certain token kinds, tracking syntax (indentation, `self`, keywords) more than domain.

### 4.5 The architecture of experts and routes through layers

- In practice each expert is usually a whole FFN; with many decoder blocks a token passes through several experts, one set per layer.
- Different tokens choose different experts and take different paths; the decoder block changes only in that the single FFN is replaced by several FFNs, one per expert.

---

## 5. Routing
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#5. Routing|§5]]*

### 5.1 The sparse MoE recipe per token

- At each MoE layer: (1) the router scores the experts from the token's current representation; (2) it selects a few, often one or two; (3) only those experts process the token; (4) their outputs are combined with routing weights.

### 5.2 Combining expert outputs

$$
\vec y = 0.7\,E_2(\vec x) + 0.3\,E_5(\vec x) \in \mathbb{R}^{d_{\text{model}}}
$$

$E_2(\vec x), E_5(\vec x) \in \mathbb{R}^{d_{\text{model}}}$, weights illustrative; this is the two-expert formula with most weights zero.

- With $N$ experts and $k$ chosen per token, expert parameters grow with $N$ but per-token expert compute grows only with $k$.
- "Expert" does not guarantee a human-readable specialty; nobody assigns "math" or "Urdu"; behaviour emerges in training.

### 5.3 The routing mechanism a softmax gate

$$
\vec p(\vec x) = \operatorname{softmax}(W_r^\top \vec x) \in \mathbb{R}^N, \qquad W_r \in \mathbb{R}^{d_{\text{model}}\times N}, \qquad \vec p(\vec x)^\top = \operatorname{softmax}(\vec x^\top W_r)
$$

- The router sits just before the experts; the layer returns the selected expert's output multiplied by its gate value (e.g. $0.45\,E_1(\vec x)$).
- Multiplying by the gate value is what lets the router learn: the output depends on $p_1(\vec x)$, so gradients flow into $W_r$; with a hard choice and no multiplier the router gets no gradient.

### 5.4 The MoE layer dense MoE vs sparse MoE

- The router plus the experts (few selected) is the MoE layer, replacing the FFN inside the decoder block.
- Sparse MoE selects only a few experts; dense MoE selects them all, with different weights.
- In current LLMs "MoE" almost always means sparse MoE, because running a subset is computationally cheaper.
- Common error: a dense MoE is not a dense FFN. Dense MoE has several FFNs plus a router, while a dense FFN is one shared FFN.

### 5.5 How the router works score, select, process, combine

$$
\vec s = W_r^\top \vec x \in \mathbb{R}^N, \quad p_i(\vec x) = \frac{e^{s_i}}{\sum_{j=1}^{N} e^{s_j}}, \quad \operatorname{TopK}(\vec x) = \text{indices of the } k \text{ largest } p_i, \quad w_i = \frac{p_i(\vec x)}{\sum_{j \in \operatorname{TopK}(\vec x)} p_j(\vec x)}
$$

$N$ experts, $k$ selected per token, $\vec s \in \mathbb{R}^N$ scores (row $\vec s^\top = \vec x^\top W_r$), $\operatorname{TopK}(\vec x) \subseteq \{1, \dots, N\}$. Softmax gives positive weights summing to 1; renormalizing divides each selected probability by the sum of the selected ones.

- Example: $p = (0.10, 0.60, 0.20, 0.10)$, $k = 2$ selects experts 2 and 3; $w_2 = 0.60/0.80 = 0.75$, $w_3 = 0.20/0.80 = 0.25$, $\vec y = 0.75\,E_2(\vec x) + 0.25\,E_3(\vec x)$.
- Quiz-type example: $p = (0.10, 0.50, 0.30, 0.10)$, top-2 renormalized gives $0.50/0.80 = 0.625$ and $0.30/0.80 = 0.375$ in expert-number order (not $0.375, 0.625$ and not unnormalized $0.50, 0.30$).
- Each $E_i(\vec x) \in \mathbb{R}^{d_{\text{model}}}$ (every expert is an FFN that returns to the model width), so outputs can be added.

### 5.6 Pre-routing the router decides from token features not expert results

- The router scores experts before they execute, from the token representation alone; running every expert and picking the best would cost as much as a dense MoE.
- Example: $E_2(\vec x) = (4, 0)^\top$, $E_3(\vec x) = (2, 6)^\top$, $\vec y = 0.75(4, 0)^\top + 0.25(2, 6)^\top = (3.5, 1.5)^\top$.
- This combines hidden representations (the next residual-stream update), not a vote between complete textual answers.

### 5.7 A first note on renormalization

- Switch Transformer (top-1) keeps the selected expert's original softmax probability, which lets task-loss gradients reach the router; it does not renormalize.
- Top-$k$ with $k \ge 2$ often renormalizes, but this is not mandatory; the gradient consequences are in [[#7.8 Back to renormalization|§7.8]].
- Top-1 can use weight 1, but then ordinary task-loss backpropagation cannot train the router through that weight; another learning mechanism is needed if the router is trainable.

---

## 6. Total vs Active Parameters
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#6. Total vs Active Parameters|§6]]*

### 6.1 Dense models revisited the same machinery for every token

$$
\text{FFN weights} = d_{\text{model}}d_{\text{ff}} + d_{\text{ff}}d_{\text{model}} = 2d_{\text{model}}d_{\text{ff}}, \qquad \text{with biases: } 2d_{\text{model}}d_{\text{ff}} + d_{\text{ff}} + d_{\text{model}}, \qquad \text{FLOPs per token} \approx 4d_{\text{model}}d_{\text{ff}}
$$

$\vec x^\top W_1$ and $\vec h^\top W_2$ each take $d_{\text{model}}d_{\text{ff}}$ multiply-adds and a multiply-add counts as 2 floating-point operations (FLOPs). A gated FFN such as SwiGLU has $3d_{\text{model}}d_{\text{ff}}$ weights.

- Dense advantages: regular computation batches efficiently on GPUs, every token trains the same FFN, no routing complexity; different inputs still activate different features.
- Increasing $d_{\text{ff}}$ increases both parameters and per-token computation: dense scaling couples how much the model can store with how much each token must compute; better activations, quantization and kernels do not remove this.

### 6.2 Stored vs used parameters

$$
\text{total expert parameters per MoE layer} = NP, \qquad \text{used per token per MoE layer} = kP
$$

$P$ parameters per expert ($P = 2d_{\text{model}}d_{\text{ff}}$ for a conventional FFN expert without biases).

- Example: eight experts of 10 million parameters, top-2: 80 million stored, 20 million used per token; eight experts with two selected use roughly one-quarter of the expert computation of running all eight.

| Comparison | What the MoE offers |
|---|---|
| Against one 10-million-parameter dense FFN | eight times the expert parameters, roughly twice the expert computation |
| Against a dense 80-million-parameter FFN | similar expert parameter count, roughly one-quarter of its matrix computation |

- These exclude routing and shared components and do not imply equal quality.
- Limitations: memory (all experts must be stored and loaded), uneven routing (a few experts get most tokens), communication (experts on different GPUs), training complexity (routing and experts must stabilise together).
- Fewer active parameters do not automatically translate into proportionally lower latency, because of the memory, communication and uneven-routing costs above.

### 6.3 Efficiency in big-O terms

$$
\text{Expert computation} = O(Tkd_{\text{model}}d_{\text{ff}}), \qquad \text{Router computation} = O(Td_{\text{model}}N)
$$

$T$ tokens, $N$ experts, $k$ chosen; each token runs $k$ FFNs of about $4d_{\text{model}}d_{\text{ff}}$ FLOPs, and the router is one product of $\vec x^\top$ with $W_r$ per token.

- Increasing $N$ at fixed $k$ grows expert capacity without proportionally increasing expert computation; routing, storage and communication still grow with $N$.
- Sparse FFNs do nothing about attention's sequence-length cost or its KV-cache requirements; MoE only changes the FFN sublayer.

### 6.4 Dense FFN layer vs MoE FFN layer side by side

- Dense: one shared FFN for every token. MoE: router $\vec p^\top = \operatorname{softmax}(\vec x^\top W_r + \vec b_r^\top)$ over experts, only the top-$k$ run, $\vec y = \sum_{i\in\operatorname{TopK}(\vec x)} w_i E_i(\vec x)$; sparse activation with larger total capacity.

---

## 7. Training an MoE
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#7. Training an MoE|§7]]*

### 7.1 Two things are learned

- Experts learn what to compute; the router learns which experts to trust, and by how much.
- Setup: $\vec y = w_2\vec e_2 + w_3\vec e_3$, $\vec e_2 = E_2(\vec x), \vec e_3 = E_3(\vec x) \in \mathbb{R}^{d_{\text{model}}}$, $w_2, w_3 \in (0, 1)$ router-generated scalars, $\vec y \in \mathbb{R}^{d_{\text{model}}}$, $L \in \mathbb{R}$; the error flows back along both branches.

### 7.2 The gradient into an expert

$$
\frac{\partial L}{\partial \vec e_2} = \Big(\frac{\partial \vec y}{\partial \vec e_2}\Big)^{\!\top}\frac{\partial L}{\partial \vec y} = w_2\,\frac{\partial L}{\partial \vec y}, \qquad \frac{\partial L}{\partial \vec\theta_2} = w_2\Big(\frac{\partial \vec e_2}{\partial \vec\theta_2}\Big)^{\!\top}\frac{\partial L}{\partial \vec y}
$$

$\partial \vec y/\partial \vec e_2 = w_2 I_{d_{\text{model}}}$, $\vec\theta_2 \in \mathbb{R}^P$ Expert 2's parameters, $\partial \vec e_2/\partial \vec\theta_2 \in \mathbb{R}^{d_{\text{model}}\times P}$.

- The gradient into an expert is scaled by how much the router used it: $w_2 = 0.8$ gives a strong signal, $w_2 = 0.05$ a weak one.

### 7.3 The gradient into the router weight, and the two gradients

$$
\frac{\partial L}{\partial w_2} = \Big(\frac{\partial L}{\partial \vec y}\Big)^{\!\top}\frac{\partial \vec y}{\partial w_2} = \vec e_2^{\top}\,\frac{\partial L}{\partial \vec y} \in \mathbb{R}
$$

| Gradient | Question it answers |
|---|---|
| $\partial L/\partial \vec e_2 = w_2\,\partial L/\partial \vec y$ | "How should Expert 2 change its answer?" |
| $\partial L/\partial w_2 = \vec e_2^\top\,\partial L/\partial \vec y$ | "Should I have relied more or less on Expert 2's answer?" |

- Each gradient is scaled by the other factor of the product $w_2\vec e_2$: the expert's signal by how much it was used, the weight's by how large the expert's output was.

### 7.4 Subtle point $w_2$ is not a learned parameter

$$
\vec r = W_r^\top \vec x \in \mathbb{R}^N, \quad w_2 = \frac{e^{r_2}}{e^{r_2} + e^{r_3}}, \quad w_3 = \frac{e^{r_3}}{e^{r_2} + e^{r_3}}, \quad \frac{\partial L}{\partial r_j} = \sum_{i \in \{2,3\}} \frac{\partial L}{\partial w_i}\frac{\partial w_i}{\partial r_j}, \quad \frac{\partial L}{\partial W_r} = \vec x\Big(\frac{\partial L}{\partial \vec r}\Big)^{\!\top} \in \mathbb{R}^{d_{\text{model}}\times N}
$$

$\vec r$ = the score vector $\vec s$ under the slides' later letter; dividing the full-softmax probabilities of the selected experts by their sum cancels the denominator and leaves a softmax over the selected logits only.

- Gradient path: $L \to \vec y \to (w_2, w_3) \to (r_2, r_3) \to W_r$; logits of unselected experts do not enter $\vec y$, so their entries of $\partial L/\partial \vec r$ are 0.
- $w_2, w_3$ are not stored parameters, they are computed from the token; $\partial w_2/\partial r_2 = w_2w_3 > 0$.
- A negative $\partial L/\partial w_2$ updates $W_r$ to give Expert 2 more probability for similar tokens.

### 7.5 The top-$k$ decision is not differentiable

- $\operatorname{Top-2}((0.05, 0.45, 0.40, 0.10)^\top) = \{2, 3\}$ is discrete: $0.45 \to 0.451$ changes nothing (derivative zero), while $0.3999 \to 0.4001$ can make an expert suddenly enter or leave (a jump).
- Training differentiates along the chosen computation path, treating the selection as fixed.

| Quantity | Value |
|---|---|
| Setup | $e_2 = 4$, $e_3 = 1$, $w_2 = 0.6$, $w_3 = 0.4$, $\partial L/\partial y = -2$ ($d_{\text{model}} = 1$) |
| Output | $y = 0.6(4) + 0.4(1) = 2.8$ |
| Expert gradients | $\partial L/\partial e_2 = 0.6(-2) = -1.2$, $\partial L/\partial e_3 = 0.4(-2) = -0.8$ |
| Weight gradients | $\partial L/\partial w_2 = 4(-2) = -8$, $\partial L/\partial w_3 = 1(-2) = -2$ |
| Router logit | $\partial L/\partial r_2 = w_2w_3(\partial L/\partial w_2 - \partial L/\partial w_3) = 0.24(-8 + 2) = -1.44$, so $r_2$ rises |

- Both experts get gradients, the one that contributed more gets the stronger one; changing $w_2$ matters more because Expert 2's output is 4 versus 1.

### 7.6 The overall picture, and why load balancing is needed

| Path | Question |
|---|---|
| Loss to expert output to expert parameters | "What should this expert compute?" |
| Loss to mixture weight to router logits to router parameters | "How much should I use this expert?" |

- Ordinary backprop does not learn through the discrete top-$k$ selection; an expert not selected for a token normally gets no main-task gradient from it.
- Real MoEs therefore commonly add auxiliary routing or load-balancing losses to stop the router sending everything to the same few experts ([[#8. Expert Collapse and Load Balancing|§8]]).

### 7.7 Dense MoE fully differentiable routing

| Property | Dense MoE | Sparse MoE |
|---|---|---|
| Experts evaluated | all $N$ | only $k$ |
| Routing | continuous softmax | discrete top-$k$ plus continuous weights |
| Differentiability | end-to-end | along selected paths |
| Expert computation per token | $O(Nd_{\text{model}}d_{\text{ff}})$ | $O(kd_{\text{model}}d_{\text{ff}})$ |
| Primary advantage | smooth learning | computational efficiency |

- Sparse MoE deliberately introduces a discrete selection to cut computation: it gives up differentiability through expert selection but keeps gradients for selected experts and their routing weights.

### 7.8 Back to renormalization

Router $\vec p = \operatorname{softmax}(\vec r) = (0.1, 0.6, 0.2, 0.1)^\top$, top-1, Expert 2 selected.

$$
\text{before: } \vec y = p_2\vec e_2 = 0.6\,\vec e_2, \quad \frac{\partial L}{\partial \vec e_2} = 0.6\frac{\partial L}{\partial \vec y}, \quad \frac{\partial L}{\partial p_2} = \vec e_2^\top\frac{\partial L}{\partial \vec y} \qquad \text{(expert and router both learn)}
$$

$$
\text{after: } w_2 = \frac{p_2}{p_2} = 1 \Rightarrow \vec y = \vec e_2, \quad \frac{\partial L}{\partial \vec e_2} = \frac{\partial L}{\partial \vec y}, \quad \frac{\partial w_2}{\partial p_2} = 0 \Rightarrow \frac{\partial L}{\partial p_2} = \Big(\frac{\partial L}{\partial \vec y}\Big)^{\!\top}\vec e_2 \cdot 0 = 0 \quad (p_2 > 0)
$$

- Top-$k$ with $k \ge 2$, renormalized: the router still gets gradient, because each $w_i$ depends on the relative sizes of the selected probabilities.

- Other mechanisms: auxiliary routing losses (Method A), or the straight-through estimator (STE, Method B); the course does not cover them further.

| Architecture | Routing | Weight treatment |
|---|---|---|
| Switch Transformer | top-1 | original softmax probability |
| Mixtral 8x7B | top-2 | renormalizes selected weights |
| DeepSeek-V2 | top-$k$ | supports non-renormalized weights |
| DeepSeek-V3 | top-8 | normalizes selected sigmoid scores and applies a scaling factor |

- DeepSeek-V3 scores each expert with a sigmoid instead of one softmax, so its selected scores must be normalized to sum to 1; the scaling factor rescales the result.
- Common error: renormalizing top-1 stops the expert learning. The expert still learns, since $\partial L/\partial \vec e_2 = \partial L/\partial \vec y$; it is the router that stops, because $\partial w_2/\partial p_2 = 0$.

---

## 8. Expert Collapse and Load Balancing
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#8. Expert Collapse and Load Balancing|§8]]*

### 8.1 Why some experts starve a self-reinforcing loop

- Loop: an expert receives slightly more tokens, gets more training, becomes more useful for them, the router sends it still more, the others are increasingly underutilised.
- This is routing collapse or expert collapse: many experts, only a few used (identified by Shazeer et al., 2017).
- Example: 100 tokens, top-1, four experts receive 85, 10, 5, 0 tokens (A potential bottleneck, D no task learning).
- Two costs: wasted learning capacity (parameters stored but untrained) and uneven hardware workload (the GPU holding A is overloaded while others idle).

### 8.2 The goal and the balancing objective

$$
\boxed{L_{\text{total}} = L_{\text{task}} + \lambda L_{\text{balance}}}, \qquad \lambda \ge 0
$$

- Task loss: are we producing the correct answer? Balancing loss: are all experts given reasonable opportunities to contribute and learn?

| $\lambda$ | Result | Why |
|---|---|---|
| $\lambda = 0$ | no encouragement from this term to distribute work | balancing loss has no weight |
| $\lambda$ too large | router prioritises balance over choosing the appropriate expert | balance dominates task loss |

- The aim is to avoid systematically starving experts across a collection of tokens, not equal usefulness for every token.

### 8.3 The two quantities $f_i$ and $\bar p_i$

$$
\boxed{L_{\text{balance}} = N\sum_{i=1}^{N} f_i\,\bar p_i}, \qquad f_i = \frac{1}{T}\sum_{\vec x \in B}\mathbb{I}\Big[\arg\max_{j} p_j(\vec x) = i\Big], \qquad \bar p_i = \frac{1}{T}\sum_{\vec x \in B} p_i(\vec x)
$$

Switch Transformer; $N$ experts, batch $B$ of $T$ tokens, $\sum_i f_i = 1$, $\sum_i \bar p_i = 1$, $f_i \in [0, 1]$, $\bar p_i \in (0, 1)$.

- $f_i$: fraction of tokens actually sent to expert $i$ by top-1 routing; discrete.
- $\bar p_i$: average softmax probability for expert $i$ over all tokens, computed before top-1 selection; tokens sent to Expert 2 still contribute their Expert-1 probabilities; differentiable.
- Example (two experts, ten tokens): 8 and 2 tokens, $f = (0.8, 0.2)$, $\bar p = (0.7, 0.3)$.

### 8.4 Why multiplying them encourages balance

$$
L_{\text{balance}} = 2[(0.8)(0.7) + (0.2)(0.3)] = 1.24, \qquad \text{balanced: } 2[(0.5)(0.5) + (0.5)(0.5)] = 1
$$

- The product is large when the expert that already gets most tokens (large $f_i$) is also the one the router is most confident about (large $\bar p_i$).

### 8.5 We cannot change $f_i$ by gradients, but we can change $\bar p_i$

$$
\frac{\partial L_{\text{balance}}}{\partial \bar p_i} = N f_i, \qquad \text{example: } 2(0.8) = 1.6, \ 2(0.2) = 0.4
$$

- $f_i$ is treated as fixed in backpropagation; a larger $f_i$ penalises raising that expert's average probability more, so shifting probability from the overused to the underused expert lowers the loss.
- Example: $\bar p$ from $(0.7, 0.3)$ to $(0.65, 0.35)$ with assignments unchanged gives $2[(0.8)(0.65) + (0.2)(0.35)] = 1.18$, down from 1.24.
- Gradient path: $L_{\text{balance}} \to \bar p_i \to p_i(\vec x) \to r_i \to W_r$, all differentiable with $f_i$ held fixed.

### 8.6 How changing probabilities eventually changes assignments

$$
W_r^{\text{new}} = W_r^{\text{old}} - \eta\,\frac{\partial L_{\text{total}}}{\partial W_r}, \qquad \eta > 0
$$

- Example: a token at $[0.51, 0.49]$ goes to Expert 1; after updates it may become $[0.49, 0.51]$ and go to Expert 2.
- The gradient never passes through the discrete selection; it gradually changes the continuous probabilities until the top-1 decision flips.

### 8.7 Why multiply by $N$?

$$
\sum_{i=1}^{N}\frac{1}{N}\cdot\frac{1}{N} = \frac{N}{N^2} = \frac1N \quad\Rightarrow\quad N \cdot \frac1N = 1 \ \text{at uniform routing}
$$

- Without $N$ the uniform value shrinks as experts are added; with $N$ it is 1 for any number of experts, so the same $\lambda$ means roughly the same thing.
- Heuristic, not a perfect measure: some non-uniform settings score below 1. Example: $N = 2$, $\vec f = (0.6, 0.4)^\top$, $\bar{\vec p} = (0.4, 0.6)^\top$ gives $2(0.24 + 0.24) = 0.96$.
- If $f_i = \bar p_i$ for all $i$, Cauchy-Schwarz gives $N\sum_i \bar p_i^2 \ge (\sum_i \bar p_i)^2 = 1$, equality iff $\bar p_i = 1/N$; values below 1 arise only because $\vec f$ and $\bar{\vec p}$ can differ.

### 8.8 Does balanced usage mean useful specialisation?

- No: all four experts could each receive 25% of tokens and still learn essentially identical functions; balancing encourages equitable usage, not different experts. Specialisation comes from routing, expert training and the task objective together.

### 8.9 When is the balancing loss computed?

- Not after every token: one training batch gives one balancing-loss computation per MoE layer (or routing group), then one backpropagation and update.
- $f_i$ and $\bar p_i$ are not running statistics across training; they are computed afresh each batch. Example: $f_1 = 0.80, 0.65, 0.53, 0.49$ for steps 1 to 4; at step 2 it is $0.65$, not $(80 + 65)/200$.

---

## 9. Other Load-Balancing Methods and Expert Capacity
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#9. Other Load-Balancing Methods and Expert Capacity|§9]]*

### 9.1 Main approaches

- Auxiliary loss: penalise unbalanced routing through gradients.
- Routing noise: encourage exploration so neglected experts get chances to learn.
- Bias-based balancing: adjust selection preferences directly from measured utilisation.

### 9.2 Routing noise encourage exploration

$$
\tilde s_i = s_i + \epsilon_i
$$

$\epsilon_i$ (trainable) random noise; KeepTopK from the original sparsely-gated MoE (Shazeer et al., 2017). KeepTopK keeps the top $k$ noisy scores and sets the rest to $-\infty$ before the softmax, so unselected experts get weight 0.

- Pros: occasionally selects experts that just miss the top $k$; gives less-used experts training gradients. Con: too much noise disrupts useful specialisation.
- Noise encourages exploration; it does not directly guarantee balanced loads.

### 9.3 Bias-based balancing control expert loads directly

$$
\tilde s_i = s_i + b_i, \qquad b_i \leftarrow \begin{cases} b_i - \gamma & \text{expert } i \text{ overused} \\ b_i + \gamma & \text{expert } i \text{ underused} \end{cases} \qquad \gamma > 0,\ b_i \in \mathbb{R}
$$

- $W_r$ still learns scores by task-loss gradients; $b_i$ is adjusted directly from observed loads after each batch, not by backpropagation.
- Adjusted scores decide which experts are selected; the original scores decide how their outputs are weighted.
- Used in DeepSeek-V3 (auxiliary-loss-free balancing, no balancing term in the loss).
- Example (three experts, top-2): scores $0.90, 0.70, 0.60$ with biases $-0.30, 0, +0.20$ give adjusted $0.60, 0.70, 0.80$; without biases E1 and E2 are selected, with them E3 and E2. Weights come from the original scores: $0.70/1.30 \approx 0.54$ and $0.60/1.30 \approx 0.46$.

### 9.4 Expert capacity what if an expert is overloaded?

$$
\boxed{C = \Big\lceil c\,\frac{Tk}{N}\Big\rceil}
$$

$T$ tokens in the routing group, $k$ experts per token, $N$ experts, $c > 0$ capacity factor (extra room for imbalance); $Tk/N$ is the assignments per expert under perfect balance.

- Example: $T = 100$, $N = 4$, $k = 1$, $c = 1.25$: $C = \lceil 1.25 \times 100/4\rceil = \lceil 31.25\rceil = 32$.
- Example: Expert 1 receives 85, 32 processed and 53 overflow; Experts 2 to 4 receive 8, 4, 3, leaving $24 + 28 + 29 = 81$ unused slots, which cannot take the overflow because each expert has its own capacity.
- Quiz example: $T = 80$, $k = 2$, $N = 4$, $c = 1.25$ gives $C = 1.25 \times 80 \times 2/4 = 50$; loads $(70, 35, 30, 25)$ overflow by $70 - 50 = 20$; spare slots $15 + 20 + 25 = 60$ are not used automatically.
- At $c = 1$, $C = Tk/N$ exactly, with no slack, so every expert fits only under perfect balance.

Overflowed tokens are handled in one of three ways:

1. Skip: skip the overflowing expert computation; the token continues through the residual connection (the MoE update is missing for that token in that layer).
2. Reroute: send the token to another expert with spare capacity, if the routing algorithm supports it.
3. Dropless execution: allow variable workloads and use specialised GPU operations to process all assignments (MegaBlocks, Gale et al., 2023, block-sparse matrix multiplies); trade-off: no dropped computations, but uneven workloads can still bottleneck.

- Load balancing tries to prevent overload. Expert capacity manages overload. Dropless execution avoids discarding assignments but does not necessarily balance the workload.

---

## 10. Types of MoE
*Full notes: [[Lecture_09_FFNs_Dense_and_MoE#10. Types of MoE|§10]]*

### 10.1 The family at a glance

| Type | Routing | Key point |
|---|---|---|
| **Dense** | every expert runs, weighted by $p_i$: $\vec y = \sum_i p_iE_i$ | fully differentiable, but $O(N)$ expert cost per token |
| **Sparse top-1** (Switch) | one expert: $\vec y = p_{i^*}E_{i^*}$ | most sparse and simplest to communicate, but prone to overload |
| **Sparse top-$k$** (Mixtral: 8 experts, 2 per token) | $k$ experts combined with weights $w_i$: $\vec y = \sum_{\operatorname{TopK}}w_iE_i$ | several experts contribute; $w_i$ often renormalized |
| **Expert-choice** | reversed: each expert picks its tokens, up to a capacity | equal load per expert; a token may get zero or several experts; in decoding an expert may see future tokens |
| **Soft MoE** | no hard choice: experts get weighted mixtures of tokens | gradients flow everywhere; mixing tokens risks leaking future tokens in language models |
| **Hierarchical** | in stages: input, then choose an expert group, then choose an expert within that group | scoring groups then a few experts avoids scoring all $N$; organises very many experts |
| **Shared + routed** | shared expert always runs, plus routed top-$k$: $\vec y = E_{\text{shared}} + \sum_{\operatorname{TopK}}w_iE_i$ | shared expert holds general knowledge so routed ones specialise (DeepSeekMoE, fine-grained experts) |

- Not mutually exclusive: an MoE can combine top-$k$ routing, hierarchical organisation and shared experts.

### 10.2 How the main architectures differ

- A. Dense MoE: $\vec y = \sum_{i=1}^{4} p_i(\vec x)E_i(\vec x) \in \mathbb{R}^{d_{\text{model}}}$; every expert runs, expensive.

- B. Sparse top-1: with $\vec p = (0.1, 0.6, 0.2, 0.1)^\top$ only Expert 2 runs, $\vec y = p_2(\vec x)E_2(\vec x)$; popularised by Switch Transformer; simplifies computation and communication but creates overloading challenges.
- C. Sparse top-$k$: $k = 2$ selects Experts 2 and 3, $\vec y = w_2E_2(\vec x) + w_3E_3(\vec x)$, $w_2 = 0.75$, $w_3 = 0.25$; Mixtral 8x7B uses eight experts and two per token at each MoE layer.
- D. Expert-choice: asks "which tokens should this expert process?"; each expert picks its preferred tokens up to a predetermined capacity, so experts get equal numbers of tokens while a token can be processed by different numbers of experts (possibly zero); addresses imbalance more directly but in autoregressive decoding an expert choosing among a batch's tokens would see future tokens.

- E. Soft MoE (Puigcerver et al., 2024, mainly vision Transformers): continuously weighted combinations of tokens are sent to experts, gradients flow without hard assignments; needs care in autoregressive language models because mixing tokens could leak information from future tokens.

- F. Shared + routed:

$$
\vec y = E_{\text{shared}}(\vec x) + \sum_{i\in\operatorname{TopK}(\vec x)} w_i E_i(\vec x), \qquad E_{\text{shared}} : \mathbb{R}^{d_{\text{model}}} \to \mathbb{R}^{d_{\text{model}}}
$$

- The always-active shared expert learns broadly applicable transformations, freeing routed experts to specialise; central to DeepSeekMoE (Dai et al., 2024), which also uses smaller fine-grained experts (many small experts, more selected per token).
- Hierarchical MoE: routing in stages (input, choose an expert group, choose an expert within the group); organises very large numbers of experts, benefits depend on routing design and hardware; goes back to Jordan and Jacobs in the 1990s.

---

## Asked Before

| Quiz, Q | What it asked (one line) | Answer (one line, with the number) | Where |
|---|---|---|---|
| Quiz 5, Q1 | Dense vs sparse MoE expert computation | dense combines all experts, sparse selects a subset (b) | [[#5.4 The MoE layer dense MoE vs sparse MoE\|§5.4]], [[#7.7 Dense MoE fully differentiable routing\|§7.7]] |
| Quiz 5, Q2 | Router $(0.10, 0.50, 0.30, 0.10)$, top-2 renormalized weights | $(0.625, 0.375)$ in expert-number order (a) | [[#5.5 How the router works score, select, process, combine\|§5.5]] |
| Quiz 5, Q3 | Backpropagation through hard top-$k$ routing | gradients reach chosen experts and gate weights, not the hard selection indices (c) | [[#7.5 The top-$k$ decision is not differentiable\|§7.5]] |
| Quiz 5, Q4 | How the Switch balancing loss influences the router when $f_i$ is discrete | hard assignments fixed, differentiate through routing probabilities (b) | [[#8.5 We cannot change $f_i$ by gradients, but we can change $\bar p_i$\|§8.5]] |
| Quiz 5, Q5 | Top-1 renormalized to 1: can the expert learn, and show the router gradient vanishes | yes, $\partial L/\partial E_2 = \partial L/\partial y$; $\partial w_2/\partial p_2 = (p_2 - p_2)/p_2^2 = 0$; with $y = p_2E_2(x)$, $\partial L/\partial p_2 = \frac{\partial L}{\partial y}E_2(x)$ | [[#7.8 Back to renormalization\|§7.8]] |
| Quiz 5, Q6 | $T = 80$, $k = 2$, $N = 4$, $c = 1.25$, loads $(70, 35, 30, 25)$: capacity, overflow, why spare slots do not help | $C = 50$; overflow $20$; capacity is per expert, no automatic rerouting (60 spare slots) | [[#9.4 Expert capacity what if an expert is overloaded?\|§9.4]] |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Original FFN | $\operatorname{FFN}(\vec x)^\top = \max(\vec x^\top W_1 + \vec b_1^\top, \vec 0^\top)W_2 + \vec b_2^\top$ | [[#1. The Position-Wise Feed-Forward Network\|§1]], [[Lecture_09_FFNs_Dense_and_MoE#1.2 The FFN equations and shapes\|full §1.2]] |
| General FFN | $\vec h^\top = \phi(\vec x^\top W_1 + \vec b_1^\top)$, $\vec y^\top = \vec h^\top W_2 + \vec b_2^\top$ | [[#1. The Position-Wise Feed-Forward Network\|§1]], [[Lecture_09_FFNs_Dense_and_MoE#1.3 Why expand, why a nonlinearity, why return to the model width\|full §1.3]] |
| Collapse without $\phi$ | $\vec x^\top(W_1W_2) + (\vec b_1^\top W_2 + \vec b_2^\top)$ | [[#1. The Position-Wise Feed-Forward Network\|§1]], [[Lecture_09_FFNs_Dense_and_MoE#1.3 Why expand, why a nonlinearity, why return to the model width\|full §1.3]] |
| FFN parameters (with biases) | $2d_{\text{model}}d_{\text{ff}} + d_{\text{ff}} + d_{\text{model}}$ | [[#6. Total vs Active Parameters\|§6]], [[Lecture_09_FFNs_Dense_and_MoE#6.1 Dense models revisited the same machinery for every token\|full §6.1]] |
| Dense FFN parameters (no bias) | $2d_{\text{model}}d_{\text{ff}}$; about $4d_{\text{model}}d_{\text{ff}}$ FLOPs per token | [[#6. Total vs Active Parameters\|§6]], [[Lecture_09_FFNs_Dense_and_MoE#6.1 Dense models revisited the same machinery for every token\|full §6.1]] |
| Gradient conflict | $(\nabla_{\vec\theta} L_A)^\top \nabla_{\vec\theta} L_B < 0$ | [[#2. From Dense Models to the MoE Question\|§2]], [[Lecture_09_FFNs_Dense_and_MoE#2.3 Gradient interference\|full §2.3]] |
| $\lvert x\rvert$ by ReLU | $\lvert x\rvert = \operatorname{ReLU}(x) + \operatorname{ReLU}(-x)$ | [[#3. A Worked Example The Absolute Value with Two Experts\|§3]], [[Lecture_09_FFNs_Dense_and_MoE#3.1 Approach A one dense network\|full §3.1]] |
| Two-expert MoE | $y = p_1(x)E_1(x) + p_2(x)E_2(x)$, $p_2 = 1 - p_1$ | [[#3. A Worked Example The Absolute Value with Two Experts\|§3]], [[Lecture_09_FFNs_Dense_and_MoE#3.2 Approach B two experts and a router\|full §3.2]] |
| Sparse MoE output | $\vec y = \sum_{i \in \operatorname{TopK}(\vec x)} w_iE_i(\vec x)$ | [[#5. Routing\|§5]], [[Lecture_09_FFNs_Dense_and_MoE#5.5 How the router works score, select, process, combine\|full §5.5]] |
| Router | $\vec p(\vec x) = \operatorname{softmax}(W_r^\top \vec x) \in \mathbb{R}^N$ | [[#5. Routing\|§5]], [[Lecture_09_FFNs_Dense_and_MoE#5.3 The routing mechanism a softmax gate\|full §5.3]] |
| Router scores | $\vec s = W_r^\top \vec x \in \mathbb{R}^N$ | [[#5. Routing\|§5]], [[Lecture_09_FFNs_Dense_and_MoE#5.5 How the router works score, select, process, combine\|full §5.5]] |
| Top-1 output | $\vec y = p_{i^*}(\vec x)E_{i^*}(\vec x)$, $i^* = \arg\max_i p_i(\vec x)$ | [[#5. Routing\|§5]], [[Lecture_09_FFNs_Dense_and_MoE#10.2 How the main architectures differ\|full §10.2]] |
| Top-$k$ renormalization | $w_i = p_i(\vec x)/\sum_{j\in\operatorname{TopK}(\vec x)}p_j(\vec x)$ | [[#5. Routing\|§5]], [[Lecture_09_FFNs_Dense_and_MoE#5.7 A first note on renormalization\|full §5.7]] |
| Stored vs active | $NP$ stored, $kP$ used per token per layer | [[#6. Total vs Active Parameters\|§6]], [[Lecture_09_FFNs_Dense_and_MoE#6.2 Stored vs used parameters\|full §6.2]] |
| MoE compute | experts $O(Tkd_{\text{model}}d_{\text{ff}})$, router $O(Td_{\text{model}}N)$ | [[#6. Total vs Active Parameters\|§6]], [[Lecture_09_FFNs_Dense_and_MoE#6.3 Efficiency in big-O terms\|full §6.3]] |
| Gradient into expert | $\partial L/\partial \vec e_i = w_i\,\partial L/\partial \vec y$ | [[#7. Training an MoE\|§7]], [[Lecture_09_FFNs_Dense_and_MoE#7.2 The gradient into an expert\|full §7.2]] |
| Gradient into router weight | $\partial L/\partial w_i = \vec e_i^\top\,\partial L/\partial \vec y$ | [[#7. Training an MoE\|§7]], [[Lecture_09_FFNs_Dense_and_MoE#7.3 The gradient into the router weight, and the two gradients\|full §7.3]] |
| Router gradient path | $\partial L/\partial W_r = \vec x(\partial L/\partial \vec r)^\top$, $\vec r = W_r^\top \vec x$ | [[#7. Training an MoE\|§7]], [[Lecture_09_FFNs_Dense_and_MoE#7.4 Subtle point $w_2$ is not a learned parameter\|full §7.4]] |
| Top-1 renormalized | $w_{i^*} = 1 \Rightarrow \partial L/\partial p_{i^*} = 0$ | [[#7. Training an MoE\|§7]], [[Lecture_09_FFNs_Dense_and_MoE#7.8 Back to renormalization\|full §7.8]] |
| Shared + routed | $\vec y = E_{\text{shared}}(\vec x) + \sum_{i\in\operatorname{TopK}(\vec x)}w_iE_i(\vec x)$ | [[#10. Types of MoE\|§10]], [[Lecture_09_FFNs_Dense_and_MoE#10.2 How the main architectures differ\|full §10.2]] |
| Total loss | $L_{\text{total}} = L_{\text{task}} + \lambda L_{\text{balance}}$, $\lambda \ge 0$ | [[#8. Expert Collapse and Load Balancing\|§8]], [[Lecture_09_FFNs_Dense_and_MoE#8.2 The goal and the balancing objective\|full §8.2]] |
| Switch balancing loss | $L_{\text{balance}} = N\sum_{i=1}^{N}f_i\bar p_i$; uniform routing gives 1 | [[#8. Expert Collapse and Load Balancing\|§8]], [[Lecture_09_FFNs_Dense_and_MoE#8.4 Why multiplying them encourages balance\|full §8.4]] |
| Average router probability | $\bar p_i = \frac1T\sum_{\vec x\in B}p_i(\vec x)$ | [[#8. Expert Collapse and Load Balancing\|§8]], [[Lecture_09_FFNs_Dense_and_MoE#8.3 The two quantities $f_i$ and $\bar p_i$\|full §8.3]] |
| Balancing gradient | $\partial L_{\text{balance}}/\partial \bar p_i = Nf_i$ ($f_i$ fixed) | [[#8. Expert Collapse and Load Balancing\|§8]], [[Lecture_09_FFNs_Dense_and_MoE#8.5 We cannot change $f_i$ by gradients, but we can change $\bar p_i$\|full §8.5]] |
| Router update | $W_r^{\text{new}} = W_r^{\text{old}} - \eta\,\partial L_{\text{total}}/\partial W_r$ | [[#8. Expert Collapse and Load Balancing\|§8]], [[Lecture_09_FFNs_Dense_and_MoE#8.6 How changing probabilities eventually changes assignments\|full §8.6]] |
| Routing noise | $\tilde s_i = s_i + \epsilon_i$ | [[#9. Other Load-Balancing Methods and Expert Capacity\|§9]], [[Lecture_09_FFNs_Dense_and_MoE#9.2 Routing noise encourage exploration\|full §9.2]] |
| Bias-based balancing | $\tilde s_i = s_i + b_i$; $b_i \leftarrow b_i \mp \gamma$ if over/underused | [[#9. Other Load-Balancing Methods and Expert Capacity\|§9]], [[Lecture_09_FFNs_Dense_and_MoE#9.3 Bias-based balancing control expert loads directly\|full §9.3]] |
| Expert capacity | $C = \lceil c\,Tk/N\rceil$, e.g. $\lceil 1.25\cdot 100/4\rceil = 32$ | [[#9. Other Load-Balancing Methods and Expert Capacity\|§9]], [[Lecture_09_FFNs_Dense_and_MoE#9.4 Expert capacity what if an expert is overloaded?\|full §9.4]] |

---

## Summary

- **The position-wise FFN ([[#1. The Position-Wise Feed-Forward Network|§1]])**
  - Expand $d_{\text{model}} \to d_{\text{ff}}$, apply $\phi$, project back; same weights at every position.
  - Attention mixes between tokens; the FFN transforms within each token.
  - Without $\phi$ the two maps collapse into one; returning to $d_{\text{model}}$ lets the residual add work.
- **Why MoE ([[#2. From Dense Models to the MoE Question|§2]], [[#6. Total vs Active Parameters|§6.1]])**
  - Dense FFN: $2d_{\text{model}}d_{\text{ff}}$ weights, about $4d_{\text{model}}d_{\text{ff}}$ FLOPs per token, so capacity and compute grow together.
  - Learn better (less gradient interference, negative dot product) and scale better (more parameters, same per-token compute).
  - A dense network is not less expressive ($\lvert x\rvert = \operatorname{ReLU}(x) + \operatorname{ReLU}(-x)$); the MoE gain is structural.
- **Experts and what they learn ([[#3. A Worked Example The Absolute Value with Two Experts|§3]], [[#4. Mixture of Experts in LLMs|§4]])**
  - An MoE layer is experts plus a router; each layer has its own experts, tokens take different paths.
  - Experts specialise in token types and syntax, not human topics; Switch encoder: punctuation, verbs, numbers; Mixtral decoder: syntax more than domain.
- **Routing ([[#5. Routing|§5]])**
  - Scores $\vec s = W_r^\top \vec x$, softmax, top-$k$, run only those experts, $\vec y = \sum_{i\in\operatorname{TopK}} w_iE_i(\vec x)$; example $0.60/0.80 = 0.75$, $0.25$.
  - The router scores before experts run; gate-value multiplication is what gives $W_r$ a gradient.
  - Sparse MoE runs $k$ experts, dense MoE all; Switch keeps the raw probability, Mixtral renormalizes.
- **Total vs active parameters ([[#6. Total vs Active Parameters|§6]])**
  - $NP$ stored, $kP$ used (80 million stored, 20 million used for eight 10-million experts, top-2); expert cost $O(Tkd_{\text{model}}d_{\text{ff}})$, router $O(Td_{\text{model}}N)$.
  - Memory, uneven routing, communication and training complexity mean latency does not fall in proportion; attention and KV cache are unchanged.
- **Training an MoE ([[#7. Training an MoE|§7]])**
  - $\partial L/\partial \vec e_i = w_i\,\partial L/\partial \vec y$ and $\partial L/\partial w_i = \vec e_i^\top\,\partial L/\partial \vec y$; the example gives $-1.2, -0.8, -8, -2$ and $\partial L/\partial r_2 = -1.44$.
  - Top-$k$ selection is discrete: differentiate along the chosen path; unselected experts get no task gradient.
  - Top-1 renormalized to 1 gives $\partial L/\partial p_{i^*} = 0$ (needs auxiliary losses or STE); $k \ge 2$ still passes gradient.
  - Dense MoE is end-to-end differentiable but costs $O(N)$ experts per token.
- **Expert collapse and the balancing loss ([[#8. Expert Collapse and Load Balancing|§8]])**
  - Rich-get-richer loop starves experts: wasted capacity and uneven hardware load.
  - $L_{\text{total}} = L_{\text{task}} + \lambda L_{\text{balance}}$, $L_{\text{balance}} = N\sum_i f_i\bar p_i$; uniform gives 1, example $1.24 \to 1.18$, counter-example $0.96$.
  - $f_i$ discrete and held fixed, gradient $Nf_i$ on $\bar p_i$ (all tokens, before selection); computed fresh per batch per layer.
  - Balanced usage does not imply different experts.
- **Other balancing and capacity ([[#9. Other Load-Balancing Methods and Expert Capacity|§9]])**
  - Noise $\tilde s_i = s_i + \epsilon_i$ explores; bias $\tilde s_i = s_i + b_i$ (DeepSeek-V3) changes who is selected while original scores set weights, with $b_i$ set from loads, not backprop.
  - $C = \lceil cTk/N\rceil$: 32 for $c = 1.25$, $T = 100$, $k = 1$, $N = 4$; 50 for $T = 80$, $k = 2$; overflow is skipped, rerouted or handled dropless; spare slots elsewhere cannot absorb it.
- **The MoE family ([[#10. Types of MoE|§10]])**
  - Dense, top-1 (Switch), top-$k$ (Mixtral 8x7B), expert-choice, soft, hierarchical, shared + routed (DeepSeekMoE, fine-grained experts); they can be combined.
  - Expert-choice balances load but a token may get zero experts; soft MoE must avoid leaking future tokens.
