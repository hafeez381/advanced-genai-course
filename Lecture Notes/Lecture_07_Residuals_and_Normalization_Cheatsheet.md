---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[004-Residuals and Norms.pdf]]'
- '[[004-residuals-and-normalization.html]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_07_Residuals_and_Normalization]] · ← [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention_Cheatsheet]] · → [[Lecture_08_Activations_Cheatsheet]]
Merged into: [[Lectures_05-07_The_Transformer_Block_Cheatsheet]]
%% nav:end %%

# Lecture 7 — Residual Connections and Normalization (Cheatsheet)

*Final-exam review sheet for [[Lecture_07_Residuals_and_Normalization|Lecture 7]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. Residual Connections (1.1 where they sit in the 2017 Transformer, 1.2 a world without residuals, 1.3 what residuals make easier to learn, 1.4 what they do at inference, 1.5 gradients through a scalar block, 1.6 numerical example, 1.7 vectors, 1.8 summary)
- 2. Why and How to Normalize (2.1 two separate questions, 2.2 why normalize, 2.3 LayerNorm step by step, 2.4 learned scale and offset)
- 3. Where to Put the Norm (3.1 post-norm, 3.2 its problem, 3.3 dropout, 3.4 learning-rate warm-up, 3.5 why post-norm needed warm-up, 3.6 output norm, 3.7 its problems, 3.8 pre-norm, 3.9 its problem, 3.10 peri-norm, 3.11 placement summary)
- 4. How to Compute the Norm, and Deeper Stacks (4.1 RMSNorm, 4.2 its properties and Llama's block, 4.3 BatchNorm, 4.4 DeepNorm)

## Concept Map

![[CS5326_L07_concept_map.svg|850]]

*The residual connection makes the placement of normalization matter; normalization splits into where to put the norm (post, output, pre, peri) and how to compute it (LayerNorm, RMSNorm, BatchNorm), with DeepNorm modifying post-norm for very deep stacks.*

---

## 1. Residual Connections
*Full notes: [[Lecture_07_Residuals_and_Normalization#1. Residual Connections|§1]]*

### 1.1 Where they sit in the 2017 Transformer
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.1 Where they sit in the 2017 Transformer|§1.1]]*

- Every attention and feed-forward sublayer (FFN) is followed by "Add and Norm": Add is the residual connection, Norm is LayerNorm.

### 1.2 A world without residuals
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.2 A world without residuals|§1.2]]*

$$\text{without: } \vec y = F(\vec x),\qquad \text{with (He et al., 2016, ResNets): } \vec y = \vec x + F(\vec x),\qquad \vec x, \vec y \in \mathbb{R}^{d_{\text{model}}},\ F : \mathbb{R}^{d_{\text{model}}}\to\mathbb{R}^{d_{\text{model}}}$$

- The existing representation is supplied automatically; the layer concentrates on an update ("keep the current draft and add edits").
- Common error: the residual does not guarantee that information survives, because an update can overwrite or cancel parts of $\vec x$.
- Common error: the residual does not skip computation; $F(\vec x)$ is still evaluated.

- The running sum carried through the stack is the residual stream; $\vec x$ is the input to this sublayer, not necessarily to the whole model.
- Notation: $\mathcal{L} \in \mathbb{R}$ scalar loss, $L \in \mathbb{Z}_{>0}$ layer depth, $\beta_{\text{init}}$ DeepNorm's initialization constant, $\vec\beta \in \mathbb{R}^{d_{\text{model}}}$ LayerNorm offset, $\varepsilon > 0$ stability constant.

### 1.3 What residuals make easier to learn
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.3 What residuals make easier to learn|§1.3]]*

| Desired behaviour | Without a residual | With a residual |
|---|---|---|
| Preserve the input | learn $F(\vec x) = \vec x$ | learn $F(\vec x) = \vec 0$ |
| Small adjustment $\Delta(\vec x)$ | learn $F(\vec x) = \vec x + \Delta(\vec x)$ | learn $F(\vec x) = \Delta(\vec x)$ |

- Producing a small or zero update is easier than reproducing the input through several nonlinear transformations; updates can still be large or negative.

### 1.4 What they do at inference
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.4 What they do at inference|§1.4]]*

- Common error: the residual's main benefit is not at inference; it is making a deep network trainable, which is a backward-pass story ([[#1.5 Gradients through a scalar residual block|§1.5]]).

### 1.5 Gradients through a scalar residual block
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.5 Gradients through a scalar residual block|§1.5]]*

$$\text{no residual } (y = F(x)):\quad \frac{\partial\mathcal{L}}{\partial x} = \frac{\partial\mathcal{L}}{\partial y}F'(x)$$

$$\text{residual } (y = x + F(x)):\quad \frac{dy}{dx} = 1 + F'(x),\qquad \frac{d\mathcal{L}}{dx} = \underbrace{\frac{d\mathcal{L}}{dy}}_{\text{direct}} + \underbrace{\frac{d\mathcal{L}}{dy}F'(x)}_{\text{learned}}$$

- $x, y, F(x) \in \mathbb{R}$; without a residual, small $\lvert F'(x)\rvert$ shrinks the gradient and repeated shrinking over many layers is the vanishing gradient problem.
- The 1 means a unit change in the input gives a unit change along the direct branch.

### 1.6 A numerical example
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.6 A numerical example|§1.6]]*

- Example: $F(x) = 0.1x$, $x = 2$, so $y = 2 + 0.2 = 2.2$; target $y^* = 3$, loss $\mathcal{L} = \tfrac12(y-y^*)^2$.

$$\frac{d\mathcal{L}}{dy} = y - y^* = -0.8,\qquad \frac{dy}{dx} = 1.1,\qquad \frac{d\mathcal{L}}{dx} = -0.88 = \underbrace{-0.8}_{\text{direct}} + \underbrace{(-0.8)(0.1)}_{\text{learned}} = -0.8 - 0.08$$

### 1.7 Vectors the 1 becomes an identity matrix
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.7 Vectors the 1 becomes an identity matrix|§1.7]]*

$$\frac{\partial\vec y}{\partial\vec x} = I_{d_{\text{model}}} + J_F,\qquad \nabla_{\vec x}\mathcal{L} = (I_{d_{\text{model}}}+J_F)^\top\vec g = \vec g + J_F^\top\vec g$$

- $J_F \in \mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}$ Jacobian with $(J_F)_{ij} = \partial F_i/\partial x_j$; $\vec g = \nabla_{\vec y}\mathcal{L} \in \mathbb{R}^{d_{\text{model}}}$; uses $I^\top = I$ and $I\vec g = \vec g$.
- The extra $1$ is only on the diagonal (the shortcut connects each input coordinate only to the matching output coordinate); the transpose appears because backprop sums over output coordinates (a column of the Jacobian).
- Across $L$ blocks: $\nabla_{\vec x^{(0)}}\mathcal{L} = (I + J_{F_1}^\top)\cdots(I + J_{F_L}^\top)\nabla_{\vec x^{(L)}}\mathcal{L}$, which expands to $\nabla_{\vec x^{(L)}}\mathcal{L}$ plus all learned-branch path products.

### 1.8 Summary of the residual argument
*Full notes: [[Lecture_07_Residuals_and_Normalization#1.8 Summary of the residual argument|§1.8]]*

- Example: incoming gradient $2$, $F'(x) = 0.01$: through $F$ alone $2\times0.01 = 0.02$; with the residual $2 + 0.02 = 2.02$.
- The two contributions are added, so they can cancel or become too large; residuals give a direct contribution, not a guarantee against all gradient problems.
- Forward: carry the existing representation and add a learned update; backward: a direct route for the learning signal; anything placed on the shortcut sits in that route.
- Slide numbering jumps from 16 to 20 (slides 17-19 are not in the PDF).

---

## 2. Why and How to Normalize
*Full notes: [[Lecture_07_Residuals_and_Normalization#2. Why and How to Normalize|§2]]*

### 2.1 Two separate questions
*Full notes: [[Lecture_07_Residuals_and_Normalization#2.1 Two separate questions|§2.1]]*

- Where or when to apply a norm (placement, [[#3. Where to Put the Norm|§3]]) and how to compute it (LayerNorm, RMSNorm, BatchNorm) are independent; any computation combines with any placement (Llama: RMSNorm with pre-norm).

### 2.2 Why normalize at all
*Full notes: [[Lecture_07_Residuals_and_Normalization#2.2 Why normalize at all|§2.2]]*

- Feature magnitudes drift as layers add representations; normalization gives each sublayer consistently scaled inputs; it helps optimization but does not guarantee every activation or gradient stays small.

### 2.3 LayerNorm, step by step
*Full notes: [[Lecture_07_Residuals_and_Normalization#2.3 LayerNorm, step by step|§2.3]]*

$$\mu = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}z_j,\qquad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}(z_j-\mu)^2,\qquad \hat{\vec z} = \frac{\vec z - \mu\vec 1}{\sqrt{\sigma^2+\varepsilon}}$$

- LayerNorm (Ba, Kiros and Hinton, 2016) works across the $d_{\text{model}}$ features of one token $\vec z \in \mathbb{R}^{d_{\text{model}}}$; $\vec 1 \in \mathbb{R}^{d_{\text{model}}}$ all-ones; $\sigma^2$ is the population variance (divide by $d_{\text{model}}$).
- Example: $\vec z = [1,2,3]^\top$: $\mu = 2$, $\vec z - \mu\vec 1 = [-1,0,1]^\top$, $\sigma^2 = 2/3$, $\sigma \approx 0.816$, $\hat{\vec z} \approx [-1.225, 0, 1.225]^\top$.
- With $\varepsilon = 0$ and $\sigma^2 > 0$, $\hat{\vec z}$ has mean $0$ and variance $1$ exactly (standardization); with $\varepsilon > 0$ the mean is still $0$ but the variance is $\sigma^2/(\sigma^2+\varepsilon) < 1$, because $\varepsilon$ is added inside the square root.
- For a near-constant token ($\sigma^2 \approx 0$) there is no division by (almost) zero, which is the purpose of $\varepsilon$.

### 2.4 Learned scale and offset
*Full notes: [[Lecture_07_Residuals_and_Normalization#2.4 Learned scale and offset|§2.4]]*

$$\operatorname{LN}(\vec z)_j = \gamma_j\frac{z_j-\mu}{\sqrt{\sigma^2+\varepsilon}} + \beta_j,\qquad \operatorname{LN}(\vec z) = \vec\gamma\odot\hat{\vec z} + \vec\beta,\qquad \vec\gamma, \vec\beta \in \mathbb{R}^{d_{\text{model}}}$$

- $j \in \{1,\dots,d_{\text{model}}\}$ indexes a feature; $\gamma_j$ learned scale (gain), $\beta_j$ learned offset (bias); $\mu, \sigma^2$ computed afresh per token; the same $\vec\gamma, \vec\beta$ shared across all tokens through that module.
- After scale and offset the output need not have mean 0 or variance 1 (the network can undo the normalization); normalization does not make values Gaussian.
- For a tensor (batch size, sequence length, $d_{\text{model}}$), Transformer LayerNorm normalizes along the last dimension only; never mixes statistics between tokens or examples.

---

## 3. Where to Put the Norm
*Full notes: [[Lecture_07_Residuals_and_Normalization#3. Where to Put the Norm|§3]]*

### 3.1 Post-norm in the original Transformer
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.1 Post-norm in the original Transformer|§3.1]]*

$$\vec y = \operatorname{LN}\big(\vec x + F(\vec x)\big),\qquad \vec h = \operatorname{LN}_1\big(\vec x + \operatorname{Attention}(\vec x)\big),\quad \vec y = \operatorname{LN}_2\big(\vec h + \operatorname{FFN}(\vec h)\big)$$

- Post-norm is normalization after the residual addition; the two LayerNorms have their own learned parameters; the original model also applied dropout (see [[#3.3 Digression dropout|§3.3]]) to sublayer outputs before adding the residual.

### 3.2 The problem with post-norm
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.2 The problem with post-norm|§3.2]]*

$$\vec z = \vec x + F(\vec x),\ \vec y = \operatorname{LN}(\vec z):\qquad \vec g_{\text{LN}} = J_{\operatorname{LN}}^\top\vec g,\qquad \nabla_{\vec x}\mathcal{L} = \vec g_{\text{LN}} + J_F^\top\vec g_{\text{LN}}$$

- $J_{\operatorname{LN}}, J_F \in \mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}$; the direct contribution is $\vec g_{\text{LN}}$, already transformed by LayerNorm, not the untouched $\vec g$.
- Across many blocks the normalization Jacobians repeatedly change gradient magnitudes and directions; no clean identity path from the loss to early layers.
- Post-norm is more sensitive to initialization and learning-rate choices.
- Xiong et al. (2020, "On Layer Normalization in the Transformer Architecture"): large expected parameter gradients near the output at initialization for post-norm, which helps explain its reliance on learning-rate warm-up (defined in [[#3.4 Learning-rate warm-up|§3.4]]).
- Not a claim that post-norm always fails: it worked in the original Transformer and in BERT (Bidirectional Encoder Representations from Transformers).

### 3.3 Digression dropout
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.3 Digression dropout|§3.3]]*

$$\operatorname{Dropout}(\vec a)_i = \frac{m_ia_i}{1-p},\quad m_i \stackrel{\text{i.i.d.}}{\sim}\operatorname{Bernoulli}(1-p),\ p\in[0,1),\qquad \mathbb{E}[\operatorname{Dropout}(\vec a)_i\mid a_i] = (1-p)\frac{a_i}{1-p} + p\cdot0 = a_i$$

- $\vec a \in \mathbb{R}^{d_{\text{model}}}$; during training dropout randomly sets some activations to zero, fresh random choice each application; survivors are scaled (inverted dropout); needs $p < 1$.
- Example: $F(\vec x) = [2,4,6,8]^\top$, $p = 0.5$: one possible result $[4,0,12,0]^\top$; expectation $0.5(2a_i) + 0.5(0) = a_i$.
- At inference dropout is off and every activation is used without extra scaling (the scaling was done at training time).
- Original sublayer: $\vec y = \operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$, base Transformer $p = 0.1$; Lecture 8 writes the same scaling with keep probability $q = 1 - p$.

### 3.4 Learning-rate warm-up
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.4 Learning-rate warm-up|§3.4]]*

$$\vec\theta_{\text{new}} = \vec\theta_{\text{old}} - \eta\nabla_{\vec\theta}\mathcal{L},\qquad \eta_t = \eta_{\text{peak}}\frac{t}{T},\ t\in\{1,\dots,T\}$$

- Warm-up starts $\eta > 0$ small and increases it gradually (training and weight updates happen throughout warm-up, so it is not a pause; only the step size is small); $T \in \mathbb{Z}_{>0}$ warm-up steps.
- Example: $\eta_{\text{peak}} = 0.001$, $T = 1000$: step 100 gives $0.0001$, step 500 gives $0.0005$, step 1000 gives $0.001$.
- The original Transformer increased its learning rate linearly for 4,000 steps, then decreased it with an inverse-square-root schedule ($\eta \propto 1/\sqrt t$).

### 3.5 Why post-norm needed warm-up
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.5 Why post-norm needed warm-up|§3.5]]*

- Parameter gradient $\partial\mathcal{L}/\partial w$: sensitivity of the loss to a weight; "near the output" means later layers; "expected" means averaged over random initializations under the paper's assumptions.
- Normalizing forward-pass activations does not guarantee well-scaled backward-pass gradients.
- Large gradients cause large updates $w_{\text{new}} = w_{\text{old}} - \eta\,\partial\mathcal{L}/\partial w$.
- Example: $w = 1$, gradient $100$: $\eta = 0.01$ changes $w$ by $-1$ to $0$ (weight wiped out); $\eta = 0.0001$ changes it by $-0.01$ to $0.99$.
- Warm-up keeps updates small even when gradients are large; pre-norm has a direct residual gradient route and better-behaved gradients at initialization, reducing the instability warm-up was patching.

### 3.6 Output norm
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.6 Output norm|§3.6]]*

$$\vec y = \vec x + \operatorname{Norm}\big(F(\vec x)\big),\qquad H(\vec x) = \operatorname{Norm}(F(\vec x)):\ \nabla_{\vec x}\mathcal{L} = \vec g + J_H^\top\vec g$$

- The update is normalized before entering the residual stream; the direct route through $\vec x$ bypasses both $F$ and the normalization; the direct contribution $\vec g$ is preserved.

### 3.7 Output norm's problems residual growth and attention
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.7 Output norm's problems residual growth and attention|§3.7]]*

$$\vec x^{(L)} = \vec x^{(0)} + L\vec u\ (\text{same normalized }\vec u \in \mathbb{R}^{d_{\text{model}}}\text{ each layer}),\qquad X \mapsto cX\ (c>0):\ (cQ)(cK)^\top = c^2QK^\top\ (c = 10 \Rightarrow 100\times)$$

- Each update is controlled, yet $\lVert\vec x^{(L)}\rVert_2$ grows linearly with depth $L$; the accumulated $\vec x$ is not normalized before entering $F$.
- Larger $QK^\top$ makes softmax concentrated, closer to a hardmax (all weight on the largest score); normalizing the attention output afterwards cannot undo a change in which values were selected.
- Fixes: Swin Transformer V2 (vision Transformer attending within shifted windows) uses scaled cosine attention, scores $\frac{\vec q_i^\top\vec k_j}{\lVert\vec q_i\rVert_2\lVert\vec k_j\rVert_2}/\tau$ with learned scalar temperature $\tau > 0$ (positive input scaling cancels); OLMo 2 (fully open language model from the Allen Institute for AI) uses QK-norm (query-key normalization: normalize $\vec q_i$ and $\vec k_j$ before the dot product), and reports the reordered norm and QK-norm worked better together than either alone.

### 3.8 Pre-norm
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.8 Pre-norm|§3.8]]*

$$\vec y = \vec x + F\big(\operatorname{Norm}(\vec x)\big)$$

- Normalized copy of $\vec x$ goes to $F$, the update is added to the original $\vec x$; clean residual gradient route and $F$ receives a controlled-scale input even as the stream grows.
- For attention it reduces sensitivity to the overall scale of the incoming representation, though learned projections can still amplify queries and keys.
- Favourable gradients at initialization; makes deep Transformers easier to train; GPT-2 (Generative Pre-trained Transformer), GPT-3, Llama default.
- Pre-norm stacks add one final normalization after the last block, before the output head.
- Common error: pre-norm does not remove the need for warm-up; it often reduces the sensitivity, but warm-up remains useful (Xiong et al. trained pre-norm without warm-up).

### 3.9 Pre-norm's problem
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.9 Pre-norm's problem|§3.9]]*

- It gives up explicit normalization of the update: even with a well-scaled input, $F$'s learned weights can produce a large output that goes straight into the residual stream.

| Design | Directly normalizes | Locally unnormalized |
|---|---|---|
| Output norm | $F$'s update | $F$'s input |
| Pre-norm | $F$'s input | $F$'s update |

- A different allocation of scale control, not an automatic improvement over output norm in every architecture.

### 3.10 Peri-norm
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.10 Peri-norm|§3.10]]*

$$\vec y = \vec x + \operatorname{Norm}_{\text{out}}\Big(F\big(\operatorname{Norm}_{\text{in}}(\vec x)\big)\Big)$$

- "Peri" means around: input-scale control, update-scale control and a direct residual route; the two norm modules have separate parameters.
- Peri-LN (peripheral LayerNorm; Kim et al., 2025) reports improved activation and gradient behaviour in its experiments.
- Limitations: extra normalization work; it does not force the stream to constant magnitude or guarantee stability under every recipe; a final normalization after the full stack remains part of the design.
- Related: NormFormer also adds extra norms inside pre-norm blocks.

### 3.11 Placement summary
*Full notes: [[Lecture_07_Residuals_and_Normalization#3.11 Placement summary|§3.11]]*

| Placement | Sublayer equation | Shortcut clean? | Normalizes $F$'s input | Normalizes the update |
|---|---|---|---|---|
| Post-norm | $\vec y = \operatorname{Norm}(\vec x + F(\vec x))$ | No | Yes (via previous block's output) | Yes (with $\vec x$) |
| Output norm | $\vec y = \vec x + \operatorname{Norm}(F(\vec x))$ | Yes | No | Yes |
| Pre-norm | $\vec y = \vec x + F(\operatorname{Norm}(\vec x))$ | Yes | Yes | No |
| Peri-LN | $\vec y = \vec x + \operatorname{Norm}_{\text{out}}(F(\operatorname{Norm}_{\text{in}}(\vec x)))$ | Yes | Yes | Yes |

---

## 4. How to Compute the Norm, and Deeper Stacks
*Full notes: [[Lecture_07_Residuals_and_Normalization#4. How to Compute the Norm, and Deeper Stacks|§4]]*

### 4.1 RMSNorm
*Full notes: [[Lecture_07_Residuals_and_Normalization#4.1 RMSNorm|§4.1]]*

$$\operatorname{RMS}(\vec x) = \sqrt{\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}x_j^2},\qquad \operatorname{RMSNorm}(\vec x)_j = \gamma_j\frac{x_j}{\sqrt{\frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}}x_r^2+\varepsilon}}$$

- RMSNorm (Zhang and Sennrich, 2019) asks whether controlling magnitude alone is enough; $\operatorname{RMS} : \mathbb{R}^{d_{\text{model}}}\to[0,\infty)$; learned scale $\vec\gamma \in \mathbb{R}^{d_{\text{model}}}$; no offset $\vec\beta$ in the standard form.
- Example: $\vec x = [1,2,3]^\top$: $\operatorname{RMS} = \sqrt{(1+4+9)/3} = \sqrt{14/3} \approx 2.160$, $\hat{\vec x} \approx [0.463, 0.926, 1.389]^\top$; RMS is one (exact when $\varepsilon = 0$, $\vec x \ne \vec 0$) but the mean is not zero.

### 4.2 RMSNorm's properties and Llama's pre-RMSNorm block
*Full notes: [[Lecture_07_Residuals_and_Normalization#4.2 RMSNorm's properties and Llama's pre-RMSNorm block|§4.2]]*

$$\sigma^2 = \frac{1}{d_{\text{model}}}\sum_j x_j^2 - \mu^2\ \Rightarrow\ \operatorname{RMS}(\vec x)^2 = \sigma^2 + \mu^2,\quad \operatorname{RMS}(\vec x) = \sigma\iff\mu = 0$$

- Common error: RMSNorm is not LayerNorm with the mean subtraction deleted from the numerator; the numerator and the denominator both differ, because RMS about zero is not the standard deviation about the mean (equal only when $\mu = 0$).
- Common error: RMSNorm is not invariant to adding a constant; only LayerNorm is, because $\vec x \mapsto \vec x + c\vec 1$ leaves $x_j-\mu$ and $\sigma^2$ unchanged, whereas $\operatorname{RMS}(\vec x + c\vec 1)^2 = \operatorname{RMS}(\vec x)^2 + 2c\mu + c^2$.
- Example: $[1,2,3]^\top$ and $[11,12,13]^\top$ give the same LayerNorm output $\approx[-1.225,0,1.225]^\top$ but different RMSNorm outputs $\approx[0.463,0.926,1.389]^\top$ and $\approx[0.915,0.998,1.081]^\top$.
- Strength: simpler computation (no mean, no $\vec\beta$) keeping scale normalization; limitation: loses offset invariance (whether it matters depends on model and task); both cost $O(d_{\text{model}})$ per token, real gains depend on implementation and hardware.

$$\text{Pre-RMSNorm (Llama 3 reference):}\quad \vec h = \vec x + \operatorname{Attention}\big(\operatorname{RMSNorm}_1(\vec x)\big),\quad \vec y = \vec h + \operatorname{FFN}\big(\operatorname{RMSNorm}_2(\vec h)\big)$$

### 4.3 BatchNorm, and why Transformers use LayerNorm
*Full notes: [[Lecture_07_Residuals_and_Normalization#4.3 BatchNorm, and why Transformers use LayerNorm|§4.3]]*

$$\operatorname{BN}(X)_{bj} = \gamma_j\frac{X_{bj}-\mu_j}{\sqrt{\sigma_j^2+\varepsilon}}+\beta_j,\quad \mu_j = \frac1B\sum_{r=1}^BX_{rj},\quad \sigma_j^2 = \frac1B\sum_{r=1}^B(X_{rj}-\mu_j)^2,\quad X \in \mathbb{R}^{B\times d_{\text{model}}}$$

- Example: $X = \begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix}$: LayerNorm normalizes each row ($[1,2,3]$, $[4,5,6]$, $[7,8,9]$); BatchNorm (Ioffe and Szegedy, 2015) normalizes each column ($[1,4,7]^\top$, $[2,5,8]^\top$, $[3,6,9]^\top$).
- $\vec\gamma, \vec\beta \in \mathbb{R}^{d_{\text{model}}}$, $\varepsilon > 0$; training uses current batch statistics and keeps running estimates; inference uses the stored estimates.
- Written $\operatorname{BN}(X)_{bj}$ because the output depends on the entire column $j$.
- Common error: Transformers could not use BatchNorm just as well; LayerNorm suits them, because each token is normalized independently of other batch examples with the same computation in training and inference, whereas BatchNorm makes outputs depend on batch composition and gives noisy statistics for small batches, variable-length padded sequences and one-token-at-a-time decoding.

### 4.4 DeepNorm
*Full notes: [[Lecture_07_Residuals_and_Normalization#4.4 DeepNorm|§4.4]]*

$$\text{post-norm: }\vec y = \operatorname{LN}\big(\vec x + F(\vec x)\big)\ \longrightarrow\ \text{DeepNorm: }\vec y = \operatorname{LN}\big(\alpha\vec x + F(\vec x;W)\big),\quad W_{\text{initial}} = \beta_{\text{init}}W_{\text{standard}}$$

- DeepNorm (Wang et al., DeepNet, 2022/2024) trains Transformers up to 1,000 layers.
- $\alpha > 1$ scales the direct branch by a fixed, architecture-dependent factor, strengthening the existing representation before addition.
- $\beta_{\text{init}} \in (0,1)$ initializes selected weights inside $F$ smaller: both FFN matrices and attention's $W_V, W_O$, but not $W_Q, W_K$.
- Encoder-only model with $L$ layers ($N$ in the paper): $\alpha = (2L)^{1/4}$, $\beta_{\text{init}} = (8L)^{-1/4}$.
- Example: $\beta_{\text{init}} = 0.2$ turns an initial weight $0.5$ into $0.1$; scaling happens once at initialization, then weights learn normally; $\beta_{\text{init}}$ is neither learned nor reapplied to the branch output each forward pass.
- Because LayerNorm follows the addition, increasing $\alpha$ changes the balance between branches rather than just multiplying the output by $\alpha$.
- The initialization recipe is essential (more than inserting a multiplier); unlike pre-norm it keeps normalization on the direct route, retaining post-norm's typically better final quality.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Residual block | $\vec y = \vec x + F(\vec x)$ ($\vec x, \vec y \in \mathbb{R}^{d_{\text{model}}}$) | [[#1.2 A world without residuals\|§1.2]], [[Lecture_07_Residuals_and_Normalization#1.2 A world without residuals\|full §1.2]] |
| Scalar residual derivative | $dy/dx = 1 + F'(x)$ | [[#1.5 Gradients through a scalar residual block\|§1.5]], [[Lecture_07_Residuals_and_Normalization#1.5 Gradients through a scalar residual block\|full §1.5]] |
| Scalar residual gradient | $\frac{d\mathcal{L}}{dx} = \frac{d\mathcal{L}}{dy} + \frac{d\mathcal{L}}{dy}F'(x)$ | [[#1.6 A numerical example\|§1.6]], [[Lecture_07_Residuals_and_Normalization#1.6 A numerical example\|full §1.6]] |
| Vector Jacobian | $\partial\vec y/\partial\vec x = I_{d_{\text{model}}} + J_F \in \mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}$ | [[#1.7 Vectors the 1 becomes an identity matrix\|§1.7]], [[Lecture_07_Residuals_and_Normalization#1.7 Vectors the 1 becomes an identity matrix\|full §1.7]] |
| Vector backprop | $\nabla_{\vec x}\mathcal{L} = \vec g + J_F^\top\vec g$ | [[#1.7 Vectors the 1 becomes an identity matrix\|§1.7]], [[Lecture_07_Residuals_and_Normalization#3.6 Output norm\|full §3.6]] |
| LayerNorm | $\gamma_j(z_j-\mu)/\sqrt{\sigma^2+\varepsilon}+\beta_j$, statistics over $j = 1,\dots,d_{\text{model}}$ | [[#2.4 Learned scale and offset\|§2.4]], [[Lecture_07_Residuals_and_Normalization#2.4 Learned scale and offset\|full §2.4]] |
| Post-norm | $\vec y = \operatorname{LN}(\vec x + F(\vec x))$; $\vec g_{\text{LN}} = J_{\operatorname{LN}}^\top\vec g$, $\nabla_{\vec x}\mathcal{L} = \vec g_{\text{LN}} + J_F^\top\vec g_{\text{LN}}$ | [[#3.2 The problem with post-norm\|§3.2]], [[Lecture_07_Residuals_and_Normalization#3.2 The problem with post-norm\|full §3.2]] |
| Inverted dropout | $m_ia_i/(1-p)$, $m_i \stackrel{\text{i.i.d.}}{\sim}\operatorname{Bernoulli}(1-p)$, $p\in[0,1)$ | [[#3.3 Digression dropout\|§3.3]], [[Lecture_07_Residuals_and_Normalization#3.3 Digression dropout\|full §3.3]] |
| Original sublayer | $\vec y = \operatorname{LN}(\vec x + \operatorname{Dropout}(F(\vec x)))$, $p = 0.1$ | [[#3.3 Digression dropout\|§3.3]], [[Lecture_07_Residuals_and_Normalization#3.3 Digression dropout\|full §3.3]] |
| Linear warm-up | $\eta_t = \eta_{\text{peak}}t/T$ ($t = 1,\dots,T$) | [[#3.4 Learning-rate warm-up\|§3.4]], [[Lecture_07_Residuals_and_Normalization#3.4 Learning-rate warm-up\|full §3.4]] |
| Output norm | $\vec y = \vec x + \operatorname{Norm}(F(\vec x))$ | [[#3.6 Output norm\|§3.6]], [[Lecture_07_Residuals_and_Normalization#3.6 Output norm\|full §3.6]] |
| Output-norm growth | $\vec x^{(L)} = \vec x^{(0)} + L\vec u$ | [[#3.7 Output norm's problems residual growth and attention\|§3.7]], [[Lecture_07_Residuals_and_Normalization#3.7 Output norm's problems residual growth and attention\|full §3.7]] |
| Attention scale | $X\mapsto cX \Rightarrow QK^\top\mapsto c^2QK^\top$ ($c>0$) | [[#3.7 Output norm's problems residual growth and attention\|§3.7]], [[Lecture_07_Residuals_and_Normalization#3.7 Output norm's problems residual growth and attention\|full §3.7]] |
| Pre-norm | $\vec y = \vec x + F(\operatorname{Norm}(\vec x))$ | [[#3.8 Pre-norm\|§3.8]], [[Lecture_07_Residuals_and_Normalization#3.8 Pre-norm\|full §3.8]] |
| Peri-LN | $\vec y = \vec x + \operatorname{Norm}_{\text{out}}(F(\operatorname{Norm}_{\text{in}}(\vec x)))$ | [[#3.10 Peri-norm\|§3.10]], [[Lecture_07_Residuals_and_Normalization#3.10 Peri-norm\|full §3.10]] |
| Root mean square | $\operatorname{RMS}(\vec x) = \sqrt{\frac{1}{d_{\text{model}}}\sum_{j=1}^{d_{\text{model}}}x_j^2}$ | [[#4.1 RMSNorm\|§4.1]], [[Lecture_07_Residuals_and_Normalization#4.1 RMSNorm\|full §4.1]] |
| RMSNorm | $\gamma_jx_j/\sqrt{\frac{1}{d_{\text{model}}}\sum_{r=1}^{d_{\text{model}}}x_r^2+\varepsilon}$ | [[#4.1 RMSNorm\|§4.1]], [[Lecture_07_Residuals_and_Normalization#4.2 RMSNorm's properties and Llama's pre-RMSNorm block\|full §4.2]] |
| Llama pre-RMSNorm block | $\vec h = \vec x + \operatorname{Attention}(\operatorname{RMSNorm}_1(\vec x))$, $\vec y = \vec h + \operatorname{FFN}(\operatorname{RMSNorm}_2(\vec h))$ | [[#4.2 RMSNorm's properties and Llama's pre-RMSNorm block\|§4.2]], [[Lecture_07_Residuals_and_Normalization#4.2 RMSNorm's properties and Llama's pre-RMSNorm block\|full §4.2]] |
| BatchNorm | $\gamma_j(X_{bj}-\mu_j)/\sqrt{\sigma_j^2+\varepsilon}+\beta_j$, statistics over $b = 1,\dots,B$ | [[#4.3 BatchNorm, and why Transformers use LayerNorm\|§4.3]], [[Lecture_07_Residuals_and_Normalization#4.3 BatchNorm, and why Transformers use LayerNorm\|full §4.3]] |
| DeepNorm | $\vec y = \operatorname{LN}(\alpha\vec x + F(\vec x;W))$, $W_{\text{initial}} = \beta_{\text{init}}W_{\text{standard}}$ ($\alpha>1$, $\beta_{\text{init}}\in(0,1)$) | [[#4.4 DeepNorm\|§4.4]], [[Lecture_07_Residuals_and_Normalization#4.4 DeepNorm\|full §4.4]] |

---

## Summary

- **Residual connections ([[#1. Residual Connections|§1]])**
  - $\vec y = \vec x + F(\vec x)$ adds an update to the residual stream, so learning $F = \vec 0$ replaces learning $F = \vec x$ ([[#1.3 What residuals make easier to learn|§1.3]]).
  - At inference it skips no computation and guarantees nothing; its benefit is trainability ([[#1.4 What they do at inference|§1.4]]).
  - Scalar: $d\mathcal{L}/dx = \frac{d\mathcal{L}}{dy}(1 + F'(x))$; example $-0.8 - 0.08 = -0.88$ ([[#1.5 Gradients through a scalar residual block|§1.5]], [[#1.6 A numerical example|§1.6]]).
  - Vector: $1$ becomes $I_{d_{\text{model}}}$, $\nabla_{\vec x}\mathcal{L} = \vec g + J_F^\top\vec g$; terms can still cancel or grow ([[#1.7 Vectors the 1 becomes an identity matrix|§1.7]], [[#1.8 Summary of the residual argument|§1.8]]).
- **Normalization ([[#2. Why and How to Normalize|§2]])**
  - Placement and computation are independent; Llama pairs RMSNorm with pre-norm.
  - LayerNorm: per token over features, $[1,2,3]^\top \mapsto[-1.225,0,1.225]^\top$, then shared learned $\vec\gamma, \vec\beta$; output need not be mean 0, variance 1 ([[#2.3 LayerNorm, step by step|§2.3]], [[#2.4 Learned scale and offset|§2.4]]).
- **Placement ([[#3. Where to Put the Norm|§3]])**
  - Post-norm puts LayerNorm on the shortcut; direct gradient is $J_{\operatorname{LN}}^\top\vec g$; sensitive, needs warm-up ([[#3.2 The problem with post-norm|§3.2]]).
  - Dropout: zero with probability $p$, scale survivors by $1/(1-p)$, off at inference; base $p = 0.1$ ([[#3.3 Digression dropout|§3.3]]).
  - Warm-up $\eta_t = \eta_{\text{peak}}t/T$; original 4,000 steps then inverse-square-root; forward normalization does not keep backward gradients small ([[#3.4 Learning-rate warm-up|§3.4]], [[#3.5 Why post-norm needed warm-up|§3.5]]).
  - Output norm: clean shortcut, but stream grows $\vec x^{(0)} + L\vec u$ and $QK^\top$ scales by $c^2$; needs scaled cosine attention or QK-norm ([[#3.6 Output norm|§3.6]], [[#3.7 Output norm's problems residual growth and attention|§3.7]]).
  - Pre-norm: normalizes the input, default in GPT-2, GPT-3, Llama; update unnormalized ([[#3.8 Pre-norm|§3.8]], [[#3.9 Pre-norm's problem|§3.9]]).
  - Peri-norm: both sides of $F$, separate parameters, extra cost ([[#3.10 Peri-norm|§3.10]], [[#3.11 Placement summary|§3.11]]).
- **Computing the norm ([[#4. How to Compute the Norm, and Deeper Stacks|§4]])**
  - RMSNorm: no mean, no $\vec\beta$; $\operatorname{RMS}^2 = \sigma^2 + \mu^2$; loses offset invariance ([[#4.1 RMSNorm|§4.1]], [[#4.2 RMSNorm's properties and Llama's pre-RMSNorm block|§4.2]]).
  - BatchNorm normalizes each feature across the batch, hence Transformers use LayerNorm ([[#4.3 BatchNorm, and why Transformers use LayerNorm|§4.3]]).
  - DeepNorm: $\alpha = (2L)^{1/4}$ on the shortcut, $\beta_{\text{init}} = (8L)^{-1/4}$ on initial weights (not $W_Q, W_K$), 1,000 layers ([[#4.4 DeepNorm|§4.4]]).
