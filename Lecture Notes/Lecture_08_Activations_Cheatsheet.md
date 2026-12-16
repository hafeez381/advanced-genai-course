---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[005-Activations.pdf]]'
- '[[005-ReLU-Boundary-Explorer.html]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_08_Activations]] · ← [[Lectures_05-07_The_Transformer_Block_Cheatsheet|Merged L5–7 cheatsheet]] · ← [[Lecture_07_Residuals_and_Normalization_Cheatsheet]] · → [[Lecture_09_FFNs_Dense_and_MoE_Cheatsheet]]
%% nav:end %%

# Lecture 8 — Activation Functions: From Sigmoid to SwiGLU (Cheatsheet)

*Final-exam review sheet for [[Lecture_08_Activations|Lecture 8]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. The Case for Non-Linearity (neuron, affine collapse, XOR, output-only nonlinearity)
- 2. What a Useful Activation Needs (requirements, what is not needed, derivative scales the learning signal, vanishing and exploding gradients)
- 3. Bounded Activations Sigmoid and Tanh (sigmoid, odds and log-odds, saturation, sigmoid with cross-entropy, tanh)
- 4. ReLU (definition, why discard negatives, two-ReLU trick, piecewise linear, dead ReLU and controls)
- 5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus
- 6. Self-Regulating Activations GELU, SiLU, Swish (GELU, its probabilistic reading and derivative, SiLU, Swish, the negative dip, vanishing gradients)
- 7. Separately Regulated Activations GLU and Gated FFNs (GLU, why separate content and control, whole layer, gradients through two branches, conventional vs gated FFN, ReGLU/GEGLU/SwiGLU, parameter budget)
- 8. Choosing an Activation (hidden vs output, starting points, summary table)

## Concept Map

![[CS5326_L08_concept_map.svg|850]]

*The map follows the lecture's progression from "some nonlinearity is mandatory" through sigmoid, ReLU, its negative-side fixes and the smooth self-gated units to the separately gated FFNs.*

---

## 1. The Case for Non-Linearity
*Full notes: [[Lecture_08_Activations#1. The Case for Non-Linearity|§1]]*

### 1.1 What a neuron computes

$$
z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b = \vec w^\top \vec x + b \in \mathbb{R}, \qquad a = \phi(z) \in \mathbb{R}
$$

$\vec x, \vec w \in \mathbb{R}^{d_{\text{in}}}$ input and learned weights, $b \in \mathbb{R}$ bias, $z$ the preactivation (learned score), $\phi : \mathbb{R} \to \mathbb{R}$ the activation function, $a$ the neuron's output (its activation).

- The weights decide what the neuron looks for; the activation decides how it responds.
- Vector inputs: $\phi$ acts elementwise, $\phi(\vec z) = [\phi(z_1), \dots, \phi(z_k)]^\top \in \mathbb{R}^k$.

### 1.2 Affine layers collapse

Two layers with no activation, $\vec x \in \mathbb{R}^{d_{\text{in}}}$, $W_1 \in \mathbb{R}^{d_{\text{in}} \times d_h}$, $W_2 \in \mathbb{R}^{d_h \times d_{\text{out}}}$, $\vec b_1 \in \mathbb{R}^{d_h}$, $\vec b_2 \in \mathbb{R}^{d_{\text{out}}}$:

$$
\begin{aligned}
\vec y^\top &= (\vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top && \text{(substitute } \vec h^\top\text{)}\\
&= \vec x^\top (W_1W_2) + (\vec b_1^\top W_2 + \vec b_2^\top) && \text{(distribute)}\\
&= \vec x^\top W_{\text{effective}} + \vec b_{\text{effective}}^\top, \quad W_{\text{effective}} = W_1W_2 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}},\ \vec b_{\text{effective}} = W_2^\top \vec b_1 + \vec b_2
\end{aligned}
$$

- The same substitution applies to any number of affine layers (induction). An affine map is a linear map plus a bias.

### 1.3 What the collapse costs

- More width or depth of an affine stack adds no representable function; depth changes optimization and parameterization only, not what is representable.
- One sufficiently wide nonlinear hidden layer can already create complex boundaries; extra depth makes some patterns far more efficient (fewer units).

| Network | Decision boundary |
|---|---|
| One affine neuron plus sigmoid | Probability is nonlinear in $x$, but thresholding gives a linear boundary |
| Several affine layers, no activations | Collapse to one affine map, linear boundary |
| Hidden layer with nonlinear activations plus a combining layer | Nonlinear features, so the boundary can be nonlinear |

### 1.4 A concrete failure XOR

XOR (exclusive or) is 1 exactly when the two binary inputs differ: 00 gives 0, 01 gives 1, 10 gives 1, 11 gives 0.

- No single line separates the positives (01, 10) from the negatives (00, 11); the limitation is representational, not a training failure.
- Proof: need $b < 0$ (00), $w_1 + b > 0$ and $w_2 + b > 0$ (01, 10), $w_1 + w_2 + b < 0$ (11); adding the middle two gives $w_1 + w_2 + 2b > 0$, so $w_1 + w_2 + b > -b > 0$, a contradiction.

### 1.5 How a nonlinear hidden layer solves XOR

$$
h_1 = \operatorname{ReLU}(x_1 + x_2), \qquad h_2 = \operatorname{ReLU}(x_1 + x_2 - 1), \qquad y = h_1 - 2h_2, \qquad \operatorname{ReLU}(z) = \max(0, z)
$$

| Inputs | $h_1$ | $h_2$ | $y$ |
|---|---|---|---|
| (0, 0) | 0 | 0 | 0 |
| (0, 1) | 1 | 0 | 1 |
| (1, 0) | 1 | 0 | 1 |
| (1, 1) | 2 | 1 | 0 |

- Example: 01 and 10 both map to $(h_1, h_2) = (1, 0)$, 00 to $(0, 0)$, 11 to $(2, 1)$; one line now separates them.
- $h_2$ switches on only when both inputs are 1: an AND detector that the output subtracts twice.

### 1.6 Why not put nonlinearity only at the output?

$$
p = \sigma(z),\ z = \vec w^\top \vec x + b: \qquad p > 0.5 \iff z > 0
$$

$\sigma$ strictly increasing with $\sigma(0) = 0.5$, so the boundary is still the hyperplane $\vec w^\top \vec x + b = 0$. The network needs nonlinear feature construction inside it.

- Nonlinearity can also come from products, attention or normalization, not only named scalar activations; the collapse argument assumes an all-affine network.

---

## 2. What a Useful Activation Needs
*Full notes: [[Lecture_08_Activations#2. What a Useful Activation Needs|§2]]*

### 2.1 Requirements and preferences

| Property | Mandatory? |
|---|---|
| Nonlinearity | Necessary somewhere, to stop the affine collapse |
| Usable derivatives | Practically important; isolated nondifferentiable points are acceptable |
| Useful gradient magnitudes, manageable activation magnitudes, efficient computation | Desirable |
| Appropriate output range | Essential for some output and gating roles |

### 2.2 What an activation does not need

| Not required | Counterexample |
|---|---|
| Bounded | ReLU is unbounded above |
| Monotonic | GELU and SiLU are not monotonic everywhere |
| Smooth everywhere | ReLU has a corner at 0 |
| Nonnegative | tanh and GELU can be negative |
| Zero-centered | sigmoid and ReLU are not symmetric around zero |

- A hard step $\mathbb{1}[z > 0]$ is nonlinear but its derivative is 0 almost everywhere (undefined at 0), so backpropagation gets zero gradient; it needs tricks such as straight-through estimators (pretend the derivative is 1 backward).
- Being nonlinear is enough to escape affine collapse; it is not enough to make a network easy to train.

### 2.3 The activation derivative scales the learning signal

$$
\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a}\,\phi'(z)\,x_i
$$

$L \in \mathbb{R}$ scalar loss, $\partial L/\partial a$ incoming error signal, $\phi'(z)$ activation sensitivity ($\partial a/\partial z$), $x_i = \partial z/\partial w_i$ the input to that weight. If $\phi'(z) = 0$ the neuron sends no gradient to its incoming weights for this example.

### 2.4 Vanishing, exploding and blocked gradients

- Repeated small factors give vanishing gradients (early layers barely learn); repeated large factors give exploding gradients; a zero factor blocks a path.
- The forward function decides what information passes; its derivative decides how readily that decision can change during learning.
- The outcome depends on weights, architecture, initialization and normalization too, not on the activation alone.

---

## 3. Bounded Activations Sigmoid and Tanh
*Full notes: [[Lecture_08_Activations#3. Bounded Activations Sigmoid and Tanh|§3]]*

### 3.1 Sigmoid and its derivative

$$
\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1), \qquad \sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big)
$$

$\sigma : \mathbb{R} \to (0, 1)$; if $a = \sigma(z)$ then $\sigma'(z) = a(1 - a)$, computable from the forward output alone. Range $(0, 1)$, $\sigma(0) = 0.5$, $\sigma'(z) \to 0$ in both tails.

| $z$ | $\sigma(z)$ | $\sigma'(z)$ |
|---|---|---|
| $-10$ | $\approx 4.5 \times 10^{-5}$ | $\approx 4.5 \times 10^{-5}$ |
| $-5$ | $\approx 0.007$ | $\approx 0.0066$ |
| $0$ | $0.5$ | $0.25$ (maximum) |
| $5$ | $\approx 0.993$ | $\approx 0.0066$ |
| $10$ | $\approx 0.99995$ | $\approx 4.5 \times 10^{-5}$ |

### 3.2 Odds, log-odds, and why sigmoid converts one to the other

$$
\operatorname{odds}(p) = \frac{p}{1-p} \in (0, \infty), \qquad \text{log-odds (logit)} = \ln\frac{p}{1-p} \in \mathbb{R}
$$

$$
z = \ln\tfrac{p}{1-p} \;\Rightarrow\; e^z = \tfrac{p}{1-p} \;\Rightarrow\; e^z(1-p) = p \;\Rightarrow\; p = \tfrac{e^z}{1+e^z} = \tfrac{1}{1+e^{-z}} = \sigma(z)
$$

| $p$ | Odds | Log-odds |
|---|---|---|
| $0.2$ | $1/4$ | $\approx -1.386$ |
| $0.5$ | $1$ | $0$ |
| $0.8$ | $4$ | $\approx +1.386$ |

- Example: rain $p = 0.8$ gives odds $0.8/0.2 = 4$ ("4 to 1").
- Calibrated: among cases where the model predicts 0.8, about 80% are actually positive.

### 3.3 Sigmoid's main limitation saturation

$$
\sigma'(z) = a(1-a) = \tfrac14 - (a - \tfrac12)^2 \le \tfrac14, \ \text{equality iff } a = \tfrac12 \iff z = 0 \qquad \text{(completing the square)}
$$

- Saturation: the output flattens at both ends, so $\sigma'$ is at most $0.25$ and tends to 0 at both extremes.
- Example: ten sigmoid layers, even in the best case, give $0.25^{10} \approx 9.54 \times 10^{-7}$.
- Useful for binary outputs and bounded gates; a poor default for many stacked hidden layers.

### 3.4 Why sigmoid still works well at the output

$$
L = -y\log p - (1-y)\log(1-p), \quad \frac{\partial L}{\partial p} = \frac{p-y}{p(1-p)}, \quad \frac{\partial p}{\partial z} = p(1-p) \;\Rightarrow\; \boxed{\frac{\partial L}{\partial z} = p - y}
$$

$p = \sigma(z)$, $y \in \{0, 1\}$ label, $L$ the binary cross-entropy (BCE). The sigmoid's small derivative cancels exactly against the loss's $1/(p(1-p))$.

- Example: confidently wrong, $p = 0.001$ with $y = 1$, gives $\partial L/\partial z = -0.999$, a strong gradient although sigmoid is deeply saturated.
- An activation must be judged together with its loss.

### 3.5 Tanh bounded but signed

$$
\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1 \in (-1, 1), \qquad \tanh'(z) = 1 - \tanh^2(z)
$$

$\tanh : \mathbb{R} \to (-1, 1)$; if $a = \tanh(z)$ then $\tanh'(z) = 1 - a^2 \in (0, 1]$, with equality iff $z = 0$. Tanh is a sigmoid scaled horizontally by 2, stretched vertically by 2 and shifted down by 1 (the slide's "shifted version" is incomplete).

- At $z = 0$, $\tanh = 0$ and $\tanh' = 1$, the peak slope, four times sigmoid's peak $0.25$; at $z = \pm 10$, $\tanh \approx \pm 1$ and $\tanh' \approx 0$ (saturated tails).
- At $a = 0.6$ the gradient factor is $1 - 0.6^2 = 0.64$.

- Zero-mean outputs only for symmetrically distributed inputs; it does not force zero mean in general.
- Centering does not remove vanishing-gradient risk; tanh still saturates in both tails.
- Used for bounded signed outputs and recurrent cells such as the long short-term memory (LSTM) cell.

---

## 4. ReLU
*Full notes: [[Lecture_08_Activations#4. ReLU|§4]]*

### 4.1 Definition and derivative

$$
\operatorname{ReLU}(z) = \max(0, z) \in [0, \infty), \qquad \operatorname{ReLU}'(z) = \begin{cases} 0 & z < 0 \\ 1 & z > 0 \\ \text{undefined} & z = 0 \end{cases}
$$

Rectified linear unit; $\operatorname{ReLU} : \mathbb{R} \to [0, \infty)$.

- Derivative exactly 1 for all large positive $z$ (no positive-side saturation).
- Range is $[0, \infty)$, not $(0, \infty)$ as the slide says, since $\operatorname{ReLU}(z) = 0$ for all $z \le 0$.
- At $z = 0$ a subgradient convention is used; implementations commonly use $\operatorname{ReLU}'(0) = 0$ (PyTorch does), the slide used 1. Either is fine: $z = 0$ exactly has probability zero for continuous distributions.

### 4.2 Why discard negative values?

- Activation condition: $\vec w^\top \vec x > -b$; weights set the direction of evidence, bias sets the threshold.
- Example: $x = -5$, $w = -1$, $b = 0$ gives $z = 5$, which passes; a negative input is not necessarily discarded.
- A nonnegative activation does not prevent negative contributions later, because the next layer can use negative weights.
- Strengths: cheap, selective, exactly zero for inactive features (sparse activations), derivative 1 on the positive side.
- Common error: a neuron $B$ with $a_B = \operatorname{ReLU}(-2x - 0.5)$, fed by the output $x \ge 0$ of a ReLU neuron $A$, can be active when $A$ is inactive. It never is, because $z_B \le -0.5$ always; when $A$ is off, $x = 0$ but the bias still gives $z_B = -0.5$.

### 4.3 Recovering the negative side with two ReLUs

$$
z = \operatorname{ReLU}(z) - \operatorname{ReLU}(-z) \quad \text{for all } z \in \mathbb{R}
$$

- Example: $z = +3$ gives $3 - 0 = 3$; $z = -3$ gives $0 - 3 = -3$; $z = 0$ gives $0$.
- Network form: $h_1 = \operatorname{ReLU}(\vec w^\top \vec x + b)$, $h_2 = \operatorname{ReLU}(-\vec w^\top \vec x - b)$, $y = h_1 - h_2$ (weights $+1, -1$, zero bias).
- One ReLU alone loses sign information ($z = -2$ and $z = -7$ both give 0); a network can preserve it, but training does not automatically learn such pairs.

### 4.4 How a piecewise-linear function makes a nonlinear network

- Within a fixed activation pattern (which neurons are active) a ReLU network is affine; across patterns it is nonlinear.
- Nonlinearity does not need a curved graph: changing which linear rule applies is already nonlinear.
- The number of linear regions can grow exponentially with depth.

### 4.5 Blocked learning and dead ReLUs

$$
z < 0 \;\Rightarrow\; \frac{\partial a}{\partial z} = 0 \;\Rightarrow\; \frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a}\times 0 \times x_i = 0, \qquad \frac{\partial L}{\partial b} = 0
$$

- Dead ReLU example: inputs $0 \le x \le 1$ and $z = x - 2$ give $-2 \le z \le -1$ on the whole dataset, so every gradient is zero and $w_{\text{new}} = w - \eta\cdot 0 = w$, $b_{\text{new}} = b$ (learning rate $\eta$).
- Causes: unlucky initialization, or one large update that pushes a useful neuron negative for all relevant inputs.

### 4.6 Dead or deadish, and the controls

- Not always dead forever: earlier layers keep learning and can change the inputs, and optimizer momentum or weight decay can still move the weights.
- "Dead" means persistent inactivity and no task gradient through the ReLU, not that recovery is impossible.
- Controls: He initialization (weight variance $2/n_{\text{in}}$, compensating for ReLU zeroing about half its inputs), sensible learning rates, monitoring persistently inactive units, a nonzero negative slope (Leaky ReLU).
- The corner at zero is minor; the real issue is the whole negative half-line with zero derivative.

---

## 5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus
*Full notes: [[Lecture_08_Activations#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus|§5]]*

### 5.1 Leaky ReLU

$$
\operatorname{LeakyReLU}(z) = \begin{cases} z & z \ge 0 \\ \alpha z & z < 0 \end{cases} = \max(\alpha z, z), \quad 0 < \alpha < 1, \ \text{e.g. } \alpha = 0.01
$$

- Range $(-\infty, \infty)$; derivative $\alpha$ for $z < 0$, $1$ for $z > 0$, undefined at 0 (conventionally 1 or $\alpha$).
- Example: $\alpha = 0.01$, $\operatorname{LeakyReLU}(-3) = -0.03$.
- Weight gradient for $z < 0$: $\frac{\partial L}{\partial a}\,\alpha\, x_i$, reduced but not zero.
- Limitations: a small slope can still give weak gradients; exact sparsity is lost; the slope is a manual trade-off.

### 5.2 PReLU and the $\alpha = 1$ problem

- PReLU (Parametric ReLU, He et al., 2015) has the Leaky ReLU form but $\alpha$ is learned, often one per channel.
- Limitations: no guaranteed better generalization; the learned slope need not stay small and positive.

| $\alpha$ | Result | Why |
|---|---|---|
| $\alpha = 1$ | $\operatorname{PReLU}(z) = z$, identity | both branches are $z$, the bend vanishes |
| $\alpha = 0$ | ordinary ReLU | negative branch is 0 |
| $\alpha = 1$ in every activation between two layers | those layers collapse to one affine map | affine collapse |
| $\alpha = 1$ in a single neuron | network is not linear if other nonlinearities remain | only that neuron is linear |

### 5.3 ELU

$$
\operatorname{ELU}(z) = \begin{cases} z & z > 0 \\ \alpha(e^z - 1) & z \le 0 \end{cases}, \quad \alpha > 0, \qquad \operatorname{ELU} : \mathbb{R} \to (-\alpha, \infty)
$$

Exponential linear unit (Clevert et al., 2016). As $z \to -\infty$ the output tends to $-\alpha$ (the negative saturation level).

- Mean example ($\alpha = 1$, preactivations $-1$ and $+1$): ReLU outputs $0, 1$ with mean $0.5$; ELU outputs $\approx -0.632, 1$ with mean $\approx 0.184$. The mean moves toward zero but does not become zero; ELU does not compute or subtract a mean; if all preactivations are positive it changes nothing.
- Negative-side slope ($\alpha = 1$): $\operatorname{ELU}'(z) = e^z$; at $z = -1, -3, -5, -10$ the output is $-0.6321, -0.9502, -0.9933, -0.99995$ and the slope $0.3679, 0.0498, 0.0067, 0.000045$.
- Smoothness at 0: right-hand derivative 1, left-hand derivative $\alpha e^0 = \alpha$; for $\alpha = 1$ they match, so ELU is $C^1$ (continuously differentiable).
- Gradient on the negative side $\frac{\partial L}{\partial a}\,\alpha e^z\, x_i$: never exactly zero at finite inputs, but can be extremely small; the exponential costs more than ReLU's comparison; validation decides whether it helps.
- Common error: PReLU and ELU both become linear at $\alpha = 1$. Only PReLU does; ELU is not the identity and has no corner at 0, because its negative branch still contains $e^z$ and the two slopes match.

### 5.4 SELU and self-normalization

$$
\operatorname{SELU}(z) = \begin{cases} \lambda z & z > 0 \\ \lambda\alpha(e^z - 1) & z \le 0 \end{cases}, \quad \alpha \approx 1.6733, \ \lambda \approx 1.0507, \qquad \operatorname{SELU} : \mathbb{R} \to (-\lambda\alpha, \infty)
$$

Scaled ELU (Klambauer et al., 2017); constants target mean 0 and variance 1.

- Example: $\operatorname{SELU}(2) \approx 2.1014$; negative branch tends to $-\lambda\alpha \approx -1.7581$.
- Shape roles: positive and negative outputs balance around zero; negative saturation compresses large negative variation; slope $\lambda > 1$ amplifies positives against shrinking spread.
- Self-normalization: under suitable conditions small deviations from $(0, 1)$ shrink layer by layer (attracting fixed point of the mean-variance map); it is the whole layer, weighted sum then SELU, that does it.
- Conditions: standardized inputs, suitable feed-forward layers, LeCun normal initialization, approximate independence and roughly Gaussian sums.

$$
\mathbb{E}[w_i] = 0, \quad \operatorname{Var}(w_i) = \frac{1}{n_{\text{in}}}; \qquad \operatorname{Var}(z) = \sum_{i=1}^{n_{\text{in}}}\operatorname{Var}(w_ix_i) = n_{\text{in}}\cdot\frac{1}{n_{\text{in}}}\cdot 1 = 1
$$

$n_{\text{in}}$ fan-in (incoming connections), with independent zero-mean $w_i, x_i$ and $\operatorname{Var}(x_i) = 1$.

- AlphaDropout: ordinary inverted dropout keeps each activation with probability $q \in (0, 1]$ and divides survivors by $q$; it keeps the mean but changes the variance:

$$
\operatorname{Var}\!\Big(\tfrac{xm}{q}\Big) = \mathbb{E}\Big[\tfrac{x^2m^2}{q^2}\Big] = \tfrac{\mathbb{E}[x^2]\,q}{q^2} = \frac{\operatorname{Var}(x)}{q} \qquad (\mathbb{E}[x] = 0,\ m \sim \operatorname{Bernoulli}(q),\ m^2 = m)
$$

- Keeping half ($q = 0.5$) doubles the variance and breaks SELU's statistics; AlphaDropout sets dropped values to the negative saturation value $-\lambda\alpha$, then applies a scale and shift restoring mean 0 and variance 1.
- A fixed activation cannot normalize every input collection: if all inputs equal 2, all outputs are $\approx 2.1014$ with variance 0.
- With much larger weights $\operatorname{Var}(z) \ne 1$, so the variance blows up before SELU sees it.

### 5.5 Why SELU cannot replace Transformer normalization

$$
\operatorname{Var}(y_j) = \operatorname{Var}(x_j) + \operatorname{Var}(F(\vec x)_j) + 2\operatorname{Cov}(x_j, F(\vec x)_j), \qquad \vec y = \vec x + F(\vec x)
$$

- Both branches variance 1: sum has variance 2 if uncorrelated, up to 4 if perfectly positively correlated (Cauchy-Schwarz: $\lvert\operatorname{Cov}\rvert \le 1$, equality $+1$ iff correlation $+1$).
- Attention mixes representations with input-dependent weights; SELU's feed-forward argument does not extend, so LayerNorm or RMSNorm cannot be safely dropped.

### 5.6 Softplus

$$
\operatorname{Softplus}(z) = \log(1 + e^z) \in (0, \infty), \qquad \operatorname{Softplus}'(z) = \frac{e^z}{1 + e^z} = \sigma(z)
$$

- Large positive $z$ gives $\approx z$, large negative gives $\to 0$: a smooth ReLU whose derivative is the sigmoid.
- Strictly positive for finite inputs; use for quantities that must be positive (scale, standard deviation); add a small constant for a positive floor.
- Limitations: very negative inputs have tiny derivatives; costlier than ReLU; no exact zeros; never negative, so no signed weak signals.
- Stable form: $\operatorname{Softplus}(z) = \max(z, 0) + \log(1 + e^{-\lvert z\rvert})$, exact for all $z \in \mathbb{R}$.

---

## 6. Self-Regulating Activations GELU, SiLU, Swish
*Full notes: [[Lecture_08_Activations#6. Self-Regulating Activations GELU, SiLU, Swish|§6]]*

### 6.1 GELU ReLU's gate made gradual

$$
\operatorname{ReLU}(z) = z\,\mathbb{1}[z > 0], \qquad \boxed{\operatorname{GELU}(z) = z\,\Phi(z)}, \quad \Phi(z) = \mathbb{P}(U \le z) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^{z} e^{-u^2/2}\,du, \ U \sim \mathcal{N}(0, 1)
$$

Gaussian error linear unit (Hendrycks and Gimpel, 2016); $\Phi$ is the standard normal cumulative distribution function (CDF). GELU does not estimate the distribution of the current inputs.

| $z$ | $\Phi(z)$ | $z\Phi(z)$ | ReLU |
|---|---|---|---|
| $-3$ | 0.00135 | $-0.00405$ | 0 |
| $-1$ | 0.1587 | $-0.1587$ | 0 |
| $0$ | 0.5 | 0 | 0 |
| $1$ | 0.8413 | 0.8413 | 1 |
| $3$ | 0.99865 | 2.99595 | 3 |

- Values to know: $\Phi(0) = 0.5$, $\Phi(1) \approx 0.8413$, $\Phi(-1) \approx 0.1587$.
- At $z = 0$ the weight is 0.5 but the output is $0 \times 0.5 = 0$; the weight is in $(0,1)$, the output need not be.

### 6.2 The probabilistic interpretation

- GELU is the expected output of a random keep-or-discard switch that keeps the score $z$ with probability $\Phi(z)$ and outputs 0 otherwise, computed directly with no randomness.

$$
\mathbb{E}[\text{output} \mid z] = z\,\Phi(z) + 0\cdot(1 - \Phi(z)) = z\Phi(z)
$$

- Example: $z = 1$ gives $1(0.8413) + 0(0.1587) = 0.8413$ (10,000 runs: about 8,413 ones and 1,587 zeros).
- Example: $z = 2$ gives $\operatorname{GELU}(2) = 2\Phi(2) \approx 2(0.97725) = 1.9545$ (the quiz used $\Phi(2) \approx 0.977$, giving $1.954$).
- $\Phi(z)$ is the retention probability; $z\Phi(z)$ is the activation value, not a probability, so it can exceed 1 ($\operatorname{GELU}(2) \approx 1.954$).

### 6.3 GELU's derivative, non-monotonicity and limitations

$$
\operatorname{GELU}'(z) = \Phi(z) + z\,\varphi(z), \qquad \varphi(z) = \Phi'(z) = \tfrac{1}{\sqrt{2\pi}}e^{-z^2/2}, \qquad \operatorname{GELU}'(0) = 0.5
$$

Product rule; $\varphi$ is the standard normal density (the slides write $\phi$).

- Not monotonic: from $z = -3$ to $-1$ the output goes $-0.004 \to -0.159$ (more negative); the minimum is at $z \approx -0.752$ with $\operatorname{GELU}(z) \approx -0.170$.
- Far negative tail: both terms tend to 0, so learning can still become very slow.
- Limitations: many small nonzero values (nonzero for every finite $z \ne 0$), ReLU gives exact zeros; $\Phi$ or an approximation costs more than a maximum.
- Used in a conventional two-matrix FFN, e.g. BERT (Bidirectional Encoder Representations from Transformers) and GPT-2 (Generative Pre-trained Transformer 2); usefulness is empirical.

### 6.4 SiLU and self-gating

$$
\boxed{\operatorname{SiLU}(z) = z\,\sigma(z)}
$$

Sigmoid linear unit (Elfwing et al., 2017), the same idea as GELU with a sigmoid multiplier.

- Self-gating: the same scalar is the value being passed ($z$) and the fraction retained ($\sigma(z)$); there is no separate gate neuron (contrast GLU, [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]]).
- Example: $z = 2$: $\sigma(2) \approx 0.881$, $\operatorname{SiLU}(2) \approx 1.762$; $z = -2$: $\sigma(-2) \approx 0.119$, $\operatorname{SiLU}(-2) \approx -0.238$.
- Why multiply by $z$: sigmoid alone saturates ($\sigma(5) \approx 0.993$, $\sigma(10) \approx 1$); SiLU gives $5\sigma(5) \approx 4.967$ and $10\sigma(10) \approx 10$, so $z\sigma(z) \approx z$ for large positive $z$ with derivative approaching 1.

### 6.5 Swish

$$
\operatorname{Swish}_\beta(z) = z\,\sigma(\beta z), \qquad \beta \in \mathbb{R} \ (\text{typically } \beta > 0, \text{fixed or learned})
$$

Ramachandran, Zoph and Le (2017), found by automated search over activation functions.

| $\beta$ | Multiplier $\sigma(\beta z)$ | Result |
|---|---|---|
| $0$ | $\sigma(0) = \tfrac12$ for every input | $\operatorname{Swish}_0(z) = z/2$, linear |
| $1$ | $\sigma(z)$ | SiLU |
| larger positive | switches faster from near 0 to near 1 | sharper bend |
| $\beta \to \infty$ | $\to 0$ for $z < 0$, $\to 1$ for $z > 0$ | approaches ReLU (output at $z = 0$ already 0) |

- Swish interpolates between a linear function and ReLU, with SiLU in between.

### 6.6 Smooth is not monotonic the negative dip

$$
\operatorname{SiLU}(-2) \approx (-2)(0.1192) = -0.238, \qquad \operatorname{SiLU}(-1) \approx (-1)(0.2689) = -0.269, \qquad \operatorname{SiLU}'(z) = \sigma(z) + z\,\sigma(z)\big(1 - \sigma(z)\big)
$$

- From $-2$ to $-1$ the input magnitude halves but the retained fraction more than doubles, so the output becomes more negative; SiLU's minimum is at $z \approx -1.278$ with value $\approx -0.278$.
- Quiz example: $z = -3 \to -1$ gives $\operatorname{SiLU}(-3) \approx -0.14$ then $\operatorname{SiLU}(-1) \approx -0.27$, so the output decreases ($\sigma(-3) \approx 0.047$, $\sigma(-1) \approx 0.269$).
- A derivative above 1 is possible although the multiplier is below 1, because increasing $z$ raises both the value and the retained fraction.

| $z$ | $\operatorname{SiLU}'(z)$ | Meaning |
|---|---|---|
| $-2$ | $-0.091$ | raising the input makes the output more negative |
| $0$ | $0.5$ | gradient passes through the origin |
| $2$ | $1.091$ | output changes slightly faster than the input |

| $z$ | Sigmoid | Tanh | ReLU | GELU | SiLU |
|---|---|---|---|---|---|
| $-2$ | 0.119 | $-0.964$ | 0 | $-0.046$ | $-0.238$ |
| $-1$ | 0.269 | $-0.762$ | 0 | $-0.159$ | $-0.269$ |
| $0$ | 0.500 | 0 | 0 | 0 | 0 |
| $1$ | 0.731 | 0.762 | 1 | 0.841 | 0.731 |
| $2$ | 0.881 | 0.964 | 2 | 1.954 | 1.762 |

- The slide calling SiLU "monotonically increasing" is wrong: the dip and $\operatorname{SiLU}'(-2) \approx -0.091$ show it is not monotonic.

### 6.7 Why gradients can still vanish

$$
z \to -\infty:\ \sigma(z) \approx e^z,\ 1 - \sigma(z) \approx 1 \;\Rightarrow\; \operatorname{SiLU}'(z) \approx e^z + z e^z = (1 + z)e^z \to 0
$$

- The gate is almost closed, so input changes barely affect the output.
- SiLU avoids ReLU's flat negative half-line but not tiny gradients; this holds for Swish with any fixed $\beta > 0$, while $\beta = 0$ has constant derivative $1/2$.

---

## 7. Separately Regulated Activations GLU and Gated FFNs
*Full notes: [[Lecture_08_Activations#7. Separately Regulated Activations GLU and Gated FFNs|§7]]*

### 7.1 From one neuron to a gated pair

$$
u = \vec w_u^\top \vec x + b_u, \qquad g = \vec w_g^\top \vec x + b_g, \qquad \boxed{h = u\,\sigma(g)}
$$

Gated linear unit (GLU, Dauphin et al., 2017); $\vec x, \vec w_u, \vec w_g \in \mathbb{R}^{d_{\text{in}}}$, $b_u, b_g \in \mathbb{R}$.

- $u$ is the content (the value available to pass forward); $g$ is the gate score (how much passes).
- The two sums are parallel computations on the same input with different weights, not two successive layers.
- A SiLU neuron has one score supplying both value and multiplier; GLU has two.

### 7.2 Why separate content from control

- Content and control separated: the conditions under which a feature is useful may differ from the evidence that it is present (intuition only, no guaranteed roles).
- Example, content $u = 4$: gate score $g = -3$ gives $\sigma(g) = 0.047$, output $0.190$; $g = 0$ gives $0.5$, output $2.000$; $g = 3$ gives $0.953$, output $3.810$.

### 7.3 Extending to a whole layer

$$
\vec u^\top = \vec x^\top W_u, \quad \vec g^\top = \vec x^\top W_g, \quad \vec h = \vec u \odot \sigma(\vec g) \in \mathbb{R}^{d_{\text{ff}}}, \quad \vec y^\top = \vec h^\top W_{\text{out}}
$$

$\vec x \in \mathbb{R}^{d_{\text{model}}}$ (row $\vec x^\top \in \mathbb{R}^{1\times d_{\text{model}}}$), $W_u, W_g \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ (called $W_{\text{up}}$, $W_{\text{gate}}$ in LLM code), $W_{\text{out}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ ($W_{\text{down}}$), $\odot$ elementwise product $h_j = u_j\sigma(g_j)$, $j = 1, \dots, d_{\text{ff}}$.

- Each branch is fully connected to all $d_{\text{model}}$ inputs; the product only pairs corresponding outputs.

### 7.4 Why sigmoid returns gradients through the two branches

$$
\frac{\partial h}{\partial u} = \sigma(g), \qquad \frac{\partial h}{\partial g} = u\,\sigma(g)\big(1 - \sigma(g)\big), \qquad \frac{\partial L}{\partial w_{u,i}} = \frac{\partial L}{\partial h}\,\sigma(g)\,x_i, \qquad \frac{\partial L}{\partial w_{g,i}} = \frac{\partial L}{\partial h}\,u\,\sigma(g)\big(1-\sigma(g)\big)\,x_i
$$

Only the gate-weight path contains the sigmoid derivative; for the content weights the fixed gate just scales the gradient.

| Gate score ($u = 4$) | $\sigma(g)$ | $\partial h/\partial u$ | $\partial h/\partial g$ |
|---|---|---|---|
| $g = 5$ nearly open | 0.9933 | 0.9933 | 0.0266 |
| $g = 0$ intermediate | 0.5 | 0.5 | 1 |
| $g = -5$ nearly closed | 0.0067 | 0.0067 | 0.0266 |

- A saturated-open gate is slow to adjust but the content keeps learning (the linear gradient path was an explicit GLU motivation).
- Caveats: a saturated-closed gate ($\sigma(g) \approx 0$) suppresses content learning too; the downstream $\partial L/\partial h$ can itself be small.

### 7.5 Conventional vs gated FFN

$$
\text{conventional: } \vec y^\top = \phi(\vec x^\top W_1)W_2, \qquad \text{gated: } \vec y^\top = \big(\vec x^\top W_u \odot f(\vec x^\top W_g)\big)W_{\text{out}}
$$

$f : \mathbb{R} \to \mathbb{R}$ is sigmoid, ReLU, GELU or SiLU applied elementwise; $y_k = \sum_{j=1}^{d_{\text{ff}}} h_j (W_{\text{out}})_{jk}$. Biases are omitted (modern LLMs usually drop them).

- No activation usually follows the output projection; its job is to return to width $d_{\text{model}}$ so the result can be added to the residual stream.

### 7.6 ReGLU, GEGLU and SwiGLU

| Variant | $\vec h \in \mathbb{R}^{d_{\text{ff}}}$ | What the multiplier permits |
|---|---|---|
| GLU | $\vec u \odot \sigma(\vec g)$ | attenuation or approximate preservation, multiplier in $(0, 1)$ |
| ReGLU | $\vec u \odot \operatorname{ReLU}(\vec g)$ | suppression or amplification, multiplier in $[0, \infty)$ |
| GEGLU | $\vec u \odot \operatorname{GELU}(\vec g)$ | smooth suppression, amplification or sign change |
| SwiGLU | $\vec u \odot \operatorname{SiLU}(\vec g) = \vec u \odot \vec g \odot \sigma(\vec g)$ | smooth suppression, amplification or sign change |

- Shazeer (2020): GEGLU and SwiGLU did best in controlled experiments (evidence, not a universal ranking). SwiGLU is the FFN in LLaMA, PaLM and most current open LLMs.
- ReGLU keeps a zero-gradient region for negative gate scores; each coordinate product $u_jg_j$ in SwiGLU is quadratic in $\vec x$.
- SwiGLU limitations: added computation, small gradients for strongly negative gate scores, potentially large products.

| Gate $g$ ($u = 4$) | GLU $4\sigma(g)$ | SwiGLU $4g\sigma(g)$ |
|---|---|---|
| $-2$ | 0.477 | $-0.954$ |
| $0$ | 2.000 | 0 |
| $2$ | 3.523 | 7.046 |

- At $g = 0$ GLU passes half the content, SwiGLU outputs zero; at positive $g$ SwiGLU amplifies ($7.046 > 4$); at negative $g$ it reverses the sign. A "gate" is a learned multiplier, not necessarily an on-off switch; the content $u$ can be negative too.
- Quiz case, shared projection $W_u = W_g$: $u = g$, so $h_j = g_j^2\,\sigma(g_j) \ge 0$ since $g_j^2 \ge 0$ and $\sigma(g_j) > 0$; independent gating is lost, it becomes the single activation $z^2\sigma(z)$ with two distinct weight matrices.

### 7.7 The SwiGLU parameter budget

$$
P_{\text{conventional}} = 2\,d_{\text{model}}\,d_{\text{ff}}^{\text{conv}}, \qquad P_{\text{SwiGLU}} = 3\,d_{\text{model}}\,d_{\text{ff}}^{\text{SwiGLU}}, \qquad \boxed{d_{\text{ff}}^{\text{SwiGLU}} = \tfrac23\,d_{\text{ff}}^{\text{conv}}}
$$

Conventional has $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}^{\text{conv}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}}^{\text{conv}} \times d_{\text{model}}}$ (two matrices); SwiGLU has $W_u, W_g, W_{\text{out}}$ (three), biases ignored.

- Example: $d_{\text{ff}}^{\text{conv}} = 4d_{\text{model}}$ gives $d_{\text{ff}}^{\text{SwiGLU}} = \tfrac83 d_{\text{model}} \approx 2.67\,d_{\text{model}}$, usually rounded to a hardware-friendly multiple; LLaMA uses this.
- At a matched budget SwiGLU trades width for richer feature interactions; it is more than a scalar activation swap.
- Common error: SwiGLU with the same $d_{\text{ff}}$ as a conventional FFN does not have the same parameters; it has $3/2$ as many, because it has three matrices, not two.

---

## 8. Choosing an Activation
*Full notes: [[Lecture_08_Activations#8. Choosing an Activation|§8]]*

### 8.1 Hidden vs output activations

| Prediction task | Output transformation | Reason |
|---|---|---|
| Unrestricted real regression | Identity | any real value |
| Binary classification | Sigmoid | one probability |
| Multilabel classification | Separate sigmoids | several labels true at once |
| Mutually exclusive multiclass | Softmax | probabilities compete, sum to 1 |
| Strictly positive parameter | Softplus or exponential | enforces positivity |
| Bounded signed quantity | Scaled tanh | bounded interval |

$$
\operatorname{softmax}(\vec z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \ \vec z \in \mathbb{R}^K, \qquad K = 2:\ \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \sigma(z_1 - z_2)
$$

$\operatorname{softmax} : \mathbb{R}^K \to (0, 1)^K$.

### 8.2 Practical starting points

| Situation | Starting point | Main concern |
|---|---|---|
| Simple hidden baseline | ReLU | persistent inactivity |
| ReLU units die | Leaky ReLU | choosing the slope |
| Learnable negative response | PReLU | flexibility vs generalization |
| Smooth conventional FFN | GELU or SiLU | quality and runtime |
| More expressive gated FFN | GEGLU or SwiGLU | matched width, memory, kernels |
| Self-normalizing architecture | SELU with its intended setup | assumptions |
| Positive output | Softplus | small gradients for very negative logits |
| Existing pretrained model | keep its activation | replacing changes the learned function |

- Compare on validation quality, stability, memory and measured time; no activation alone guarantees stable gradients.
- Replacing an activation in a trained network is not a free upgrade (weights were optimized for the original); moving from an ordinary FFN to SwiGLU also needs a new projection and training.

### 8.3 Summary of activation functions

| Activation | Summary |
|---|---|
| Sigmoid | $(0,1)$; vanishing gradients in deep nets (slide's $[0,1]$ is wrong) |
| Tanh | $(-1, 1)$, zero-centered |
| ReLU | cheap, helps vanishing gradients, dead neurons |
| Leaky ReLU / PReLU | small negative slope, fixed / learned |
| ELU | pushes mean toward zero; negative outputs in $(-\alpha, 0)$ |
| SELU | self-normalizes (mean 0, variance 1) under specific conditions |
| Softplus | smooth positive ReLU |
| Softsign | $z/(1 + \lvert z\rvert)$, tanh-like in $(-1, 1)$ with polynomial rather than exponential tails; rarely used |
| Hard Sigmoid | piecewise-linear sigmoid, e.g. $\max(0, \min(1, z/6 + 1/2))$ in PyTorch; cheaper than the exponential |
| Swish | $z\sigma(\beta z)$, found by search at Google |
| Mish | $z\tanh(\operatorname{Softplus}(z))$, smooth, non-monotonic, SiLU-like |

- Almost all modern choices are near-identity for large positive inputs and differ in the negative side and around zero.

---

## Asked Before

| Quiz, Q | What it asked (one line) | Answer (one line, with the number) | Where |
|---|---|---|---|
| Quiz 4, Q1 | PReLU and ELU at $\alpha = 1$: which is true | PReLU becomes the identity, ELU's negative branch stays curved (c) | [[#5.2 PReLU and the $\alpha = 1$ problem\|§5.2]], [[#5.3 ELU\|§5.3]] |
| Quiz 4, Q2 | tanh output $a = 0.6$: fraction of gradient passed | $1 - 0.6^2 = 0.64$ (c) | [[#3.5 Tanh bounded but signed\|§3.5]] |
| Quiz 4, Q3 | SiLU input moves $-3 \to -1$ with a positive downstream weight | contribution decreases, $\approx -0.14 \to -0.27$ (c) | [[#6.6 Smooth is not monotonic the negative dip\|§6.6]] |
| Quiz 4, Q4 | Neuron B $= \operatorname{ReLU}(-2x - 0.5)$ with $x = \operatorname{ReLU}(z_A) \ge 0$ | always inactive, $z_B \le -0.5$ (d) | [[#4.5 Blocked learning and dead ReLUs\|§4.5]] |
| Quiz 4, Q5 | $\operatorname{GELU}(2)$ with $\Phi(2) \approx 0.977$; correct "probability" and "random" claims | $2 \times 0.977 = 1.954$, not a probability ($> 1$), not random | [[#6.2 The probabilistic interpretation\|§6.2]] |
| Quiz 4, Q6 | General Swish and its behaviour at $\beta = 0, 1, \infty$ | $z\sigma(\beta z)$; $z/2$ (linear), SiLU, ReLU | [[#6.5 Swish\|§6.5]] |
| Quiz 4, Q7 | SwiGLU with shared $W_u = W_g$: $h_j$ in $g_j$, sign, matrices | $h_j = g_j^2\sigma(g_j) \ge 0$; independent gating lost; two matrices | [[#7.6 ReGLU, GEGLU and SwiGLU\|§7.6]] |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Neuron | $z = \vec w^\top \vec x + b$, $a = \phi(z)$ | [[#1. The Case for Non-Linearity\|§1]], [[Lecture_08_Activations#1.1 What a neuron computes\|full §1.1]] |
| Affine collapse | $W_{\text{eff}} = W_1W_2$, $\vec b_{\text{eff}}^\top = \vec b_1^\top W_2 + \vec b_2^\top$ | [[#1. The Case for Non-Linearity\|§1]], [[Lecture_08_Activations#1.2 Affine layers collapse\|full §1.2]] |
| XOR network | $h_1 = \operatorname{ReLU}(x_1 + x_2)$, $h_2 = \operatorname{ReLU}(x_1 + x_2 - 1)$, $y = h_1 - 2h_2$ | [[#1. The Case for Non-Linearity\|§1]], [[Lecture_08_Activations#1.5 How a nonlinear hidden layer solves XOR\|full §1.5]] |
| Weight gradient | $\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a}\phi'(z)x_i$ | [[#2. What a Useful Activation Needs\|§2]], [[Lecture_08_Activations#2.3 The activation derivative scales the learning signal\|full §2.3]] |
| Sigmoid | $\sigma(z) = \frac{1}{1+e^{-z}}$, $\sigma' = \sigma(1-\sigma) \le 0.25$ | [[#3. Bounded Activations Sigmoid and Tanh\|§3]], [[Lecture_08_Activations#3.1 Sigmoid and its derivative\|full §3.1]] |
| Odds, log-odds | $\frac{p}{1-p}$, $z = \ln\frac{p}{1-p} \Leftrightarrow p = \sigma(z)$ | [[#3. Bounded Activations Sigmoid and Tanh\|§3]], [[Lecture_08_Activations#3.2 Odds, log-odds, and why sigmoid converts one to the other\|full §3.2]] |
| BCE through sigmoid | $\partial L/\partial z = p - y$ | [[#3. Bounded Activations Sigmoid and Tanh\|§3]], [[Lecture_08_Activations#3.4 Why sigmoid still works well at the output\|full §3.4]] |
| Tanh | $2\sigma(2z) - 1$, $\tanh' = 1 - \tanh^2$ | [[#3. Bounded Activations Sigmoid and Tanh\|§3]], [[Lecture_08_Activations#3.5 Tanh bounded but signed\|full §3.5]] |
| ReLU | $\max(0, z)$, derivative 1 for $z > 0$, 0 for $z < 0$ | [[#4. ReLU\|§4]], [[Lecture_08_Activations#4.1 Definition and derivative\|full §4.1]] |
| Sign-preserving ReLU pair | $z = \operatorname{ReLU}(z) - \operatorname{ReLU}(-z)$ | [[#4. ReLU\|§4]], [[Lecture_08_Activations#4.3 Recovering the negative side with two ReLUs\|full §4.3]] |
| Leaky ReLU and PReLU | $z$ if $z \ge 0$, $\alpha z$ otherwise | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.1 Leaky ReLU\|full §5.1]] |
| ELU | $z$ if $z > 0$, $\alpha(e^z - 1)$ otherwise, $\operatorname{ELU}' = \alpha e^z$ for $z < 0$ | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.3 ELU\|full §5.3]] |
| SELU | $\lambda z$ if $z > 0$, $\lambda\alpha(e^z - 1)$ otherwise; $\alpha \approx 1.6733$, $\lambda \approx 1.0507$ | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.4 SELU and self-normalization\|full §5.4]] |
| SELU initialization | $\mathbb{E}[w_i] = 0$, $\operatorname{Var}(w_i) = 1/n_{\text{in}}$ | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.4 SELU and self-normalization\|full §5.4]] |
| Inverted dropout variance | $\operatorname{Var}(xm/q) = \operatorname{Var}(x)/q$ | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.4 SELU and self-normalization\|full §5.4]] |
| Residual variance | $\operatorname{Var}(x_j) + \operatorname{Var}(F(\vec x)_j) + 2\operatorname{Cov}(x_j, F(\vec x)_j)$ | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.5 Why SELU cannot replace Transformer normalization\|full §5.5]] |
| Softplus | $\log(1 + e^z)$, derivative $\sigma(z)$ | [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus\|§5]], [[Lecture_08_Activations#5.6 Softplus\|full §5.6]] |
| GELU | $z\Phi(z)$, $\operatorname{GELU}' = \Phi(z) + z\varphi(z)$, $\operatorname{GELU}'(0) = 0.5$ | [[#6. Self-Regulating Activations GELU, SiLU, Swish\|§6]], [[Lecture_08_Activations#6.3 GELU's derivative, non-monotonicity and limitations\|full §6.3]] |
| SiLU | $z\sigma(z)$, $\operatorname{SiLU}' = \sigma(z) + z\sigma(z)(1-\sigma(z))$ | [[#6. Self-Regulating Activations GELU, SiLU, Swish\|§6]], [[Lecture_08_Activations#6.6 Smooth is not monotonic the negative dip\|full §6.6]] |
| SiLU negative tail | $\operatorname{SiLU}' \approx (1+z)e^z \to 0$ | [[#6. Self-Regulating Activations GELU, SiLU, Swish\|§6]], [[Lecture_08_Activations#6.7 Why gradients can still vanish\|full §6.7]] |
| Swish | $z\sigma(\beta z)$; $\beta = 0$: $z/2$; $\beta = 1$: SiLU; $\beta \to \infty$: ReLU | [[#6. Self-Regulating Activations GELU, SiLU, Swish\|§6]], [[Lecture_08_Activations#6.5 Swish\|full §6.5]] |
| Softmax | $e^{z_k}/\sum_{j=1}^K e^{z_j}$ | [[#8. Choosing an Activation\|§8]], [[Lecture_08_Activations#8.1 Hidden vs output activations\|full §8.1]] |
| GLU | $\vec h = \vec u \odot \sigma(\vec g)$, $\vec u^\top = \vec x^\top W_u$, $\vec g^\top = \vec x^\top W_g$ | [[#7. Separately Regulated Activations GLU and Gated FFNs\|§7]], [[Lecture_08_Activations#7.3 Extending to a whole layer\|full §7.3]] |
| GLU gradients | $\partial h/\partial u = \sigma(g)$, $\partial h/\partial g = u\sigma(g)(1-\sigma(g))$ | [[#7. Separately Regulated Activations GLU and Gated FFNs\|§7]], [[Lecture_08_Activations#7.4 Why sigmoid returns gradients through the two branches\|full §7.4]] |
| Gated FFN | $\vec y^\top = (\vec x^\top W_u \odot f(\vec x^\top W_g))W_{\text{out}}$ | [[#7. Separately Regulated Activations GLU and Gated FFNs\|§7]], [[Lecture_08_Activations#7.5 Conventional vs gated FFN\|full §7.5]] |
| SwiGLU | $\vec h = \vec u \odot \vec g \odot \sigma(\vec g)$ | [[#7. Separately Regulated Activations GLU and Gated FFNs\|§7]], [[Lecture_08_Activations#7.6 ReGLU, GEGLU and SwiGLU\|full §7.6]] |
| Parameter match | $3d_{\text{model}}d_{\text{ff}}^{\text{SwiGLU}} = 2d_{\text{model}}d_{\text{ff}}^{\text{conv}}$, so $\tfrac23 d_{\text{ff}}^{\text{conv}} = \tfrac83 d_{\text{model}}$ when $d_{\text{ff}}^{\text{conv}} = 4d_{\text{model}}$ | [[#7. Separately Regulated Activations GLU and Gated FFNs\|§7]], [[Lecture_08_Activations#7.7 The SwiGLU parameter budget\|full §7.7]] |

---

## Summary

- **The case for non-linearity ([[#1. The Case for Non-Linearity|§1]])**
  - Stacked affine layers collapse to $W_{\text{eff}} = W_1W_2$; depth and width add nothing without a nonlinearity.
  - XOR is not linearly separable; $h_1 = \operatorname{ReLU}(x_1 + x_2)$, $h_2 = \operatorname{ReLU}(x_1 + x_2 - 1)$, $y = h_1 - 2h_2$ solves it.
  - Nonlinearity only at the output keeps a linear boundary since $\sigma(z) > 0.5 \iff z > 0$.
- **What a useful activation needs ([[#2. What a Useful Activation Needs|§2]])**
  - Nonlinearity and a usable derivative are essential; boundedness, monotonicity, smoothness, nonnegativity and zero-centering are not.
  - $\partial L/\partial w_i = \frac{\partial L}{\partial a}\phi'(z)x_i$; small, large and zero derivative factors give vanishing, exploding and blocked gradients.
- **Sigmoid and tanh ([[#3. Bounded Activations Sigmoid and Tanh|§3]])**
  - $\sigma' = \sigma(1-\sigma) \le 0.25$, $0.25^{10} \approx 9.54 \times 10^{-7}$; outputs always positive.
  - Sigmoid turns log-odds into a probability; with cross-entropy $\partial L/\partial z = p - y$.
  - $\tanh = 2\sigma(2z) - 1$, $\tanh' = 1 - a^2$ (peak 1 at 0), still saturates.
- **ReLU ([[#4. ReLU|§4]])**
  - Derivative 1 for $z > 0$, 0 for $z < 0$, convention at 0; range $[0, \infty)$.
  - $z = \operatorname{ReLU}(z) - \operatorname{ReLU}(-z)$; affine within an activation pattern, nonlinear across patterns.
  - Dead ReLU: $z < 0$ on every input gives zero gradient; recoverable via earlier layers or momentum; He initialization $2/n_{\text{in}}$.
- **Repairing the negative side ([[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus|§5]])**
  - Leaky ReLU slope $\alpha = 0.01$; PReLU learns $\alpha$ and $\alpha = 1$ is the identity.
  - ELU saturates at $-\alpha$, is $C^1$ at $\alpha = 1$, mean $0.5 \to \approx 0.184$ in the example.
  - SELU $\lambda \approx 1.0507$, $\alpha \approx 1.6733$, $\operatorname{Var}(w_i) = 1/n_{\text{in}}$, AlphaDropout; not a Transformer normalization replacement (residual variance 2 to 4).
  - Softplus $\log(1 + e^z)$, derivative $\sigma(z)$, for positive outputs.
- **Self-regulating activations ([[#6. Self-Regulating Activations GELU, SiLU, Swish|§6]])**
  - GELU $= z\Phi(z)$ is the expectation of a keep-or-discard switch; $\operatorname{GELU}(2) \approx 1.954$; derivative $\Phi + z\varphi$, $0.5$ at 0.
  - SiLU $= z\sigma(z)$; Swish $z\sigma(\beta z)$ goes $z/2$, SiLU, ReLU as $\beta = 0, 1, \infty$.
  - Smooth is not monotonic: dips at $z \approx -0.752$ (GELU) and $-1.278$ (SiLU); $\operatorname{SiLU}'(-2) \approx -0.091$; tails still vanish.
- **Separately gated FFNs ([[#7. Separately Regulated Activations GLU and Gated FFNs|§7]])**
  - GLU $h = u\sigma(g)$ with two parallel projections; only the gate path carries $\sigma'$.
  - ReGLU, GEGLU, SwiGLU change the gate activation; SwiGLU can amplify and flip signs ($4g\sigma(g)$ at $g = 2$ gives 7.046).
  - Three matrices: $d_{\text{ff}}^{\text{SwiGLU}} = \tfrac23 d_{\text{ff}}^{\text{conv}}$, $\tfrac83 d_{\text{model}}$ for $4d_{\text{model}}$.
- **Choosing an activation ([[#8. Choosing an Activation|§8]])**
  - Output activation follows the prediction (identity, sigmoid, separate sigmoids, softmax, softplus, scaled tanh); hidden: ReLU baseline, then Leaky ReLU, GELU or SiLU, gated units.
  - Keep a pretrained model's activation; replacing it is not a free upgrade.
