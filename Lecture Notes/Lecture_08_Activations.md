---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[005-Activations.pdf]]'
- '[[005-ReLU-Boundary-Explorer.html]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lectures_05-07_The_Transformer_Block|Merged L5–7]] · ← [[Lecture_07_Residuals_and_Normalization]] · [[Lecture_09_FFNs_Dense_and_MoE]] → · Cheatsheet: [[Lecture_08_Activations_Cheatsheet]]
Concepts: [[Activation Function]], [[ReLU]], [[GELU]], [[SwiGLU]], [[Gated Linear Unit]]
%% nav:end %%

> [!info] Study time: about 3 h 15 min
> Reading about 2 h and taking notes about 1 h 15 min. Estimated from the note's length (11,833 words) read at 100 words per minute (maths-heavy: 53 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# Activation Functions: From Sigmoid to SwiGLU (CS5326, Lecture 8)

*Follows [[Lecture_07_Residuals_and_Normalization|Lecture 7]], which looked at the residual stream and LayerNorm/RMSNorm around each Transformer sublayer. This lecture opens the remaining box inside the FFN (feed-forward network) sublayer: the activation function. It asks why any nonlinearity is needed, what a good one must provide, and how the field moved from sigmoid to ReLU (rectified linear unit), to smooth self-gated units (GELU, the Gaussian error linear unit, and SiLU, the sigmoid linear unit), and finally to the separately gated FFNs (SwiGLU, the Swish-gated linear unit) used in modern LLMs (large language models).*

## Topic Inventory

- 1. The Case for Non-Linearity
  - 1.1 What a neuron computes
  - 1.2 Affine layers collapse
  - 1.3 What the collapse costs
  - 1.4 A concrete failure: XOR
  - 1.5 How a nonlinear hidden layer solves XOR
  - 1.6 Why not put nonlinearity only at the output?
- 2. What a Useful Activation Needs
  - 2.1 Requirements and preferences
  - 2.2 What an activation does not need
  - 2.3 The activation derivative scales the learning signal
  - 2.4 Vanishing, exploding and blocked gradients
- 3. Bounded Activations: Sigmoid and Tanh
  - 3.1 Sigmoid and its derivative
  - 3.2 Odds, log-odds, and why sigmoid converts one to the other
  - 3.3 Sigmoid's main limitation: saturation
  - 3.4 Why sigmoid still works well at the output
  - 3.5 Tanh: bounded but signed
- 4. ReLU
  - 4.1 Definition and derivative
  - 4.2 Why discard negative values?
  - 4.3 Recovering the negative side with two ReLUs
  - 4.4 How a piecewise-linear function makes a nonlinear network
  - 4.5 Blocked learning and dead ReLUs
  - 4.6 Dead or deadish, and the controls
- 5. Fixing the Negative Side: Leaky ReLU, PReLU, ELU, SELU, Softplus
  - 5.1 Leaky ReLU
  - 5.2 PReLU and the $\alpha = 1$ problem
  - 5.3 ELU
  - 5.4 SELU and self-normalization
  - 5.5 Why SELU cannot replace Transformer normalization
  - 5.6 Softplus
- 6. Self-Regulating Activations: GELU, SiLU, Swish
  - 6.1 GELU: ReLU's gate made gradual
  - 6.2 The probabilistic interpretation
  - 6.3 GELU's derivative, non-monotonicity and limitations
  - 6.4 SiLU and self-gating
  - 6.5 Swish
  - 6.6 Smooth is not monotonic: the negative dip
  - 6.7 Why gradients can still vanish
- 7. Separately Regulated Activations: GLU and Gated FFNs
  - 7.1 From one neuron to a gated pair
  - 7.2 Why separate content from control
  - 7.3 Extending to a whole layer
  - 7.4 Why sigmoid returns: gradients through the two branches
  - 7.5 Conventional vs gated FFN
  - 7.6 ReGLU, GEGLU and SwiGLU
  - 7.7 The SwiGLU parameter budget
- 8. Choosing an Activation
  - 8.1 Hidden vs output activations
  - 8.2 Practical starting points
  - 8.3 Summary of activation functions

---

## Concept Map

![[02 - Attachments/CS5326_L08_concept_map.svg|850]]

*The map follows the lecture's progression of activation functions. [[#1. The Case for Non-Linearity|§1]] shows that some nonlinearity is mandatory and [[#2. What a Useful Activation Needs|§2]] sets what a useful one must provide; the lecture then moves from the bounded sigmoid and tanh ([[#3. Bounded Activations Sigmoid and Tanh|§3]]) to ReLU ([[#4. ReLU|§4]]), to the fixes for its negative side ([[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus|§5]]), to smooth self-gated units ([[#6. Self-Regulating Activations GELU, SiLU, Swish|§6]]) and finally to separately gated FFNs ([[#7. Separately Regulated Activations GLU and Gated FFNs|§7]]), before [[#8. Choosing an Activation|§8]] says how to choose.*

**The lecture in one walk-through.**

1. A neuron computes $z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b$ and $a = \phi(z)$; without $\phi$, two affine layers collapse into $\vec y^\top = \vec x^\top W_{\text{effective}} + \vec b_{\text{effective}}^\top$, and XOR (exclusive or, $1$ exactly when the two inputs differ) is solved by $h_1 = \operatorname{ReLU}(x_1 + x_2)$, $h_2 = \operatorname{ReLU}(x_1 + x_2 - 1)$, $y = h_1 - 2h_2$ ([[#1.2 Affine layers collapse|§1.2]], [[#1.5 How a nonlinear hidden layer solves XOR|§1.5]]).
2. A useful activation needs a usable derivative, because $\partial L/\partial w_i = \frac{\partial L}{\partial a}\,\phi'(z)\,x_i$, while boundedness, monotonicity, and smoothness are not required ([[#2.2 What an activation does not need|§2.2]], [[#2.3 The activation derivative scales the learning signal|§2.3]]).
3. Sigmoid has $\sigma'(z) = \sigma(z)(1-\sigma(z)) \le 0.25$, so it saturates, yet it works well at the output because with binary cross-entropy $\partial L/\partial z = p - y$; $\tanh$ has range $(-1, 1)$ but also saturates ([[#3.3 Sigmoid's main limitation saturation|§3.3]]–[[#3.5 Tanh bounded but signed|§3.5]]).
4. ReLU, $\max(0, z)$, avoids positive saturation and is cheap, but a neuron with $z < 0$ for every input receives zero gradient and can stay dead ([[#4.1 Definition and derivative|§4.1]], [[#4.5 Blocked learning and dead ReLUs|§4.5]]).
5. Leaky ReLU keeps the slope $\alpha = 0.01$ on the negative side, PReLU learns $\alpha$ (and $\alpha = 1$ removes the nonlinearity), ELU (exponential linear unit) saturates at $-\alpha$, and SELU (scaled ELU) uses $\lambda \approx 1.0507$, $\alpha \approx 1.6733$ with $\operatorname{Var}(w) = 1/n_{\text{in}}$ to self-normalize ([[#5.1 Leaky ReLU|§5.1]]–[[#5.4 SELU and self-normalization|§5.4]]).
6. GELU, $z\,\Phi(z)$, and SiLU, $z\,\sigma(z)$, replace ReLU's all-or-nothing gate by a smooth weight on the same score, at the price of a non-monotonic dip below zero ([[#6.1 GELU ReLU's gate made gradual|§6.1]], [[#6.4 SiLU and self-gating|§6.4]], [[#6.6 Smooth is not monotonic the negative dip|§6.6]]).
7. GLU (gated linear unit) computes two parallel scores and gates the content, $\vec h = \vec u \odot \sigma(\vec g)$; ReGLU, GEGLU, and SwiGLU ($\vec u \odot \operatorname{SiLU}(\vec g)$) change the gate activation, and SwiGLU with three weight matrices needs $d_{\text{ff}}^{\text{SwiGLU}} = \tfrac{2}{3} d_{\text{ff}}^{\text{conv}}$ to match the parameter count ([[#7.1 From one neuron to a gated pair|§7.1]], [[#7.6 ReGLU, GEGLU and SwiGLU|§7.6]], [[#7.7 The SwiGLU parameter budget|§7.7]]).
8. In practice the output activation follows the prediction (identity, sigmoid, softmax, softplus), ReLU is the simple hidden baseline, GELU, SiLU or SwiGLU suit modern FFNs, and a pretrained model keeps its own activation ([[#8.1 Hidden vs output activations|§8.1]], [[#8.2 Practical starting points|§8.2]]).

---

## 1. The Case for Non-Linearity

### 1.1 What a neuron computes

A neuron performs two operations: a weighted sum, then an activation.

$$
z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b = \vec w^\top \vec x + b \in \mathbb{R}, \qquad a = \phi(z) \in \mathbb{R}
$$

| Symbol | Meaning |
|---|---|
| $\vec x \in \mathbb{R}^{d_{\text{in}}}$ | input feature vector, with entries $x_1, \dots, x_{d_{\text{in}}}$ |
| $\vec w \in \mathbb{R}^{d_{\text{in}}}$ | learned weight vector, with entries $w_1, \dots, w_{d_{\text{in}}}$ |
| $b \in \mathbb{R}$ | learned scalar bias |
| $z \in \mathbb{R}$ | ==the **preactivation**, or learned score== |
| $\phi : \mathbb{R} \to \mathbb{R}$ | ==the **activation function**== |
| $a \in \mathbb{R}$ | ==the neuron's output (its **activation**)== |

**Notation used throughout this note.** Every vector is a column (such as $\vec x, \vec w \in \mathbb{R}^{d_{\text{in}}}$ for a neuron, or $\vec x, \vec y \in \mathbb{R}^{d_{\text{model}}}$ and $\vec u, \vec g, \vec h \in \mathbb{R}^{d_{\text{ff}}}$ for the FFN layers in [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]]). When a single input sits on the left of a weight matrix (as in the slides' row-vector FFN equations in [[#1.2 Affine layers collapse|§1.2]] and [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]], matching [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]]), it enters as a row $\vec x^\top$. Every activation in [[#3. Bounded Activations Sigmoid and Tanh|§3]]–[[#6. Self-Regulating Activations GELU, SiLU, Swish|§6]] is defined as a scalar map $\phi : \mathbb{R} \to \mathbb{R}$; when applied to a vector $\vec z \in \mathbb{R}^k$ (as in [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]]), it acts elementwise, $\phi(\vec z) = [\phi(z_1), \dots, \phi(z_k)]^\top \in \mathbb{R}^k$ (and likewise on row vectors $\vec z^\top$). Throughout, $\log$ and $\ln$ both denote the natural logarithm (base $e$); $L \in \mathbb{R}$ is the scalar training loss; $n_{\text{in}}$ is a neuron's fan-in (the slides write $n$, which is reserved across the course for sequence length); $\varphi$ is the standard normal density in [[#6.3 GELU's derivative, non-monotonicity and limitations|§6.3]] (so $\phi$ stays the generic activation); and $d_{\text{ff}}$ is the FFN hidden width in [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]] (the slides write $m$, which is reserved for the dropout mask in [[#5.4 SELU and self-normalization|§5.4]]).

The weighted sum detects a learned combination of input features; the activation decides how the neuron responds to that combination. For example, a neuron could respond strongly only when two features jointly provide enough evidence for a pattern. In short: ==**the weights decide what the neuron looks for; the activation decides how it responds.**==

### 1.2 Affine layers collapse

Suppose we stack two layers with no activation between them, with input $\vec x \in \mathbb{R}^{d_{\text{in}}}$, hidden vector $\vec h \in \mathbb{R}^{d_h}$, output $\vec y \in \mathbb{R}^{d_{\text{out}}}$, weight matrices $W_1 \in \mathbb{R}^{d_{\text{in}} \times d_h}$ and $W_2 \in \mathbb{R}^{d_h \times d_{\text{out}}}$, and bias vectors $\vec b_1 \in \mathbb{R}^{d_h}$ and $\vec b_2 \in \mathbb{R}^{d_{\text{out}}}$. Writing each vector as a row:

$$
\vec h^\top = \vec x^\top W_1 + \vec b_1^\top, \qquad \vec y^\top = \vec h^\top W_2 + \vec b_2^\top .
$$

Substituting the first equation into the second and distributing (inner dimensions agree: $(1\times d_{\text{in}})(d_{\text{in}}\times d_h)(d_h\times d_{\text{out}}) = 1\times d_{\text{out}}$),

$$
\vec y^\top = (\vec x^\top W_1 + \vec b_1^\top)W_2 + \vec b_2^\top = \vec x^\top(W_1W_2) + (\vec b_1^\top W_2 + \vec b_2^\top).
$$

==Defining $W_{\text{effective}} = W_1W_2 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ and $\vec b_{\text{effective}} = W_2^\top \vec b_1 + \vec b_2 \in \mathbb{R}^{d_{\text{out}}}$ (so $\vec b_{\text{effective}}^\top = \vec b_1^\top W_2 + \vec b_2^\top$) gives==

$$
\boxed{\vec y^\top = \vec x^\top W_{\text{effective}} + \vec b_{\text{effective}}^\top}
$$

==The two layers collapse into one **affine** transformation (a linear map plus a bias==; neural-network discussions often loosely call both "linear"). ==The same substitution applies to any number of affine layers, by induction==: collapse the first two, then collapse the result with the third, and so on.

### 1.3 What the collapse costs

Because the whole stack equals one affine map, more layers cannot create a nonlinear relationship between input and output.

- ==Increasing hidden width does not remove this restriction either.==
- ==Depth can change the *optimization* and *parameterization* of a linear model (how training moves through weight space), but not what the model can represent.== A hundred affine layers can rearrange a linear transformation; they cannot turn it into a nonlinear one.

Adding nonlinear activations (such as sigmoid or ReLU) changes the picture. Compare three cases:

| Network | Decision boundary |
|---|---|
| One affine neuron + sigmoid | ==The probability output is nonlinear in $x$, but thresholding it gives a **linear** boundary== ([[#1.6 Why not put nonlinearity only at the output?\|§1.6]]) |
| Several affine layers, no activations | ==Collapse to one affine map, so the boundary stays **linear**== |
| A hidden layer with nonlinear activations + a layer combining its outputs | ==Builds nonlinear features, so the boundary can be **nonlinear**== |

For example, different hidden ReLU neurons can introduce bends at different locations, and the next layer combines those responses into a more complex boundary. The key is the combination: layers compose transformations, and nonlinear activations stop that composition from collapsing into one affine map. One sufficiently wide nonlinear hidden layer can already create complex boundaries *(expanding on this: ==this is the universal approximation theorem: one hidden layer with enough units can approximate any continuous function on a bounded domain==)*; ==extra depth makes some patterns more efficient to represent, needing far fewer units.==

### 1.4 A concrete failure: XOR

XOR outputs 1 when its two binary inputs differ:

| $x_1$ | $x_2$ | Required output |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

![[02 - Attachments/L08_xor_input_space.png|380]]

*XOR in input space. The positive examples (01, 10, blue squares) sit on opposite corners of the square, the negatives (00, 11, orange circles) on the other two. The dashed line shows one attempt; any single line leaves at least one point on the wrong side.*

==No single straight line separates the positives from both negatives. The limitation is **representational**: no amount of training can make an affine model (or an affine model with a thresholded output) represent this boundary on the raw inputs.== *(Why, in one line: ==a linear separator would need $b < 0$ for 00, $w_1 + b > 0$ and $w_2 + b > 0$ for 01/10, and $w_1 + w_2 + b < 0$ for 11; adding the middle two gives $w_1 + w_2 + 2b > 0$, so $w_1 + w_2 + b > -b > 0$, a contradiction.==)*

### 1.5 How a nonlinear hidden layer solves XOR

Define ReLU (covered properly in [[#4. ReLU|§4]]) simply as ==$\operatorname{ReLU}(z) = \max(0, z)$==. Build two hidden neurons and a linear output:

$$
h_1 = \operatorname{ReLU}(x_1 + x_2), \qquad h_2 = \operatorname{ReLU}(x_1 + x_2 - 1), \qquad y = h_1 - 2h_2 .
$$

| Inputs | $h_1$ | $h_2$ | $y = h_1 - 2h_2$ |
|---|---|---|---|
| (0, 0) | 0 | 0 | 0 |
| (0, 1) | 1 | 0 | 1 |
| (1, 0) | 1 | 0 | 1 |
| (1, 1) | 2 | 1 | 0 |

![[02 - Attachments/L08_xor_hidden_space.png|380]]

*The same four points after the hidden layer. 01 and 10 both map to $(h_1, h_2) = (1, 0)$; 00 maps to $(0,0)$ and 11 to $(2,1)$. Now one straight line separates the classes.*

The output layer is still linear, but it receives nonlinear features of the original inputs. The hidden layer transforms the representation so that a simple output rule becomes sufficient. ==$h_2$ only switches on when *both* inputs are 1; it acts as an "AND" detector that the output subtracts twice.==

### 1.6 Why not put nonlinearity only at the output?

Suppose all hidden layers collapse into one scalar affine score $z = \vec w^\top \vec x + b$ (with $\vec x, \vec w \in \mathbb{R}^{d_{\text{in}}}$ and $b \in \mathbb{R}$), and we apply a sigmoid, $p = \sigma(z)$. ==Although $p$ is nonlinear in $\vec x$, sigmoid is strictly increasing with $\sigma(0) = 0.5$, so classifying at $p > 0.5$ is equivalent to==

$$
z > 0 .
$$

==The classification boundary is still the hyperplane $\vec w^\top \vec x + b = 0$. A nonlinear conversion of the final score does not necessarily produce a nonlinear decision boundary; the network needs **nonlinear feature construction inside it**.==

More generally, ==nonlinearity can also come from other operations: products, attention, or normalization, not only named scalar activation functions.== The collapse argument assumes the network is made entirely of affine operations.

---

## 2. What a Useful Activation Needs

[[#1. The Case for Non-Linearity|Section 1]] showed that *some* nonlinearity is mandatory. Almost any nonlinear function would do for expressiveness, so the real question is which ones also make the network trainable.

### 2.1 Requirements and preferences

Separate the mathematical purpose from practical preferences:

| Property | Why it matters | Is it mandatory? |
|---|---|---|
| Nonlinearity | Prevents an otherwise affine stack from collapsing | Necessary somewhere for nonlinear modeling |
| Usable derivatives | Enables ordinary gradient-based learning | Practically important; isolated nondifferentiable points are acceptable |
| Useful gradient magnitudes | Helps learning signals reach earlier layers | Desirable, not guaranteed everywhere |
| Manageable activation magnitudes | Reduces numerical and optimization problems | Desirable |
| Efficient computation | Matters when applied billions of times | Desirable |
| Appropriate output range | Matches the variable being predicted or controlled | Essential for some output/gating roles |
| Sufficient expressiveness | Allows useful learned representations | Must be assessed with the whole architecture |

### 2.2 What an activation does not need

An activation does **not** have to be:

| Not required | Counterexample in common use |
|---|---|
| Bounded | ==ReLU is unbounded above== |
| Monotonic | ==GELU and SiLU are not monotonic everywhere== ([[#6.6 Smooth is not monotonic the negative dip\|§6.6]]) |
| Smooth everywhere | ==ReLU has a corner at 0== |
| Nonnegative | ==tanh and GELU can be negative== |
| Zero-centered | ==sigmoid and ReLU are not symmetric around zero== |

==A hard step function, $\mathbb{1}[z > 0]$, is nonlinear, but its derivative is zero almost everywhere (and undefined at 0). Gradients through it are always zero==, so it is unsuitable for straightforward backpropagation without special training methods *(e.g. straight-through estimators, which pretend the derivative is 1 in the backward pass)*. ==**Being nonlinear is enough to escape affine collapse; it is not enough to make a network easy to train.**==

### 2.3 The activation derivative scales the learning signal

For one neuron with $z = \sum_{j=1}^{d_{\text{in}}} w_j x_j + b$, $a = \phi(z)$ (assuming $\phi$ is differentiable at $z$), and scalar loss $L$, changing $w_i$ changes $z$, which changes $a$, which can change the loss:

$$
w_i \longrightarrow z \longrightarrow a \longrightarrow L .
$$

The chain rule follows this path backward:

$$
\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w_i},
$$

read as: how much the loss changes with the activation, times how much the activation changes with its input, times how much that input changes with the weight. The two local derivatives are ==$\partial a / \partial z = \phi'(z)$ (from $a = \phi(z)$) and $\partial z / \partial w_i = x_i$ (from the weighted sum)==. Therefore

$$
\boxed{\frac{\partial L}{\partial w_i} = \underbrace{\frac{\partial L}{\partial a}}_{\text{incoming error signal}} \cdot \underbrace{\phi'(z)}_{\text{activation sensitivity}} \cdot \underbrace{x_i}_{\text{input to this weight}}}
$$

==The activation's derivative scales the learning signal that reaches the weight. If $\phi'(z) = 0$, this neuron contributes no gradient to its incoming weights for this example.==

### 2.4 Vanishing, exploding and blocked gradients

Across many layers, backpropagation repeatedly multiplies by activation derivatives and weight matrices:

- Repeatedly **small** factors can produce ==**vanishing gradients** (early layers barely learn)==.
- Repeatedly **large** factors can produce ==**exploding gradients** (updates blow up)==.
- ==A **zero** factor can block a particular path entirely.==

The full behaviour depends on the weights, architecture, initialization and normalization, not only the activation. A useful summary: ==**the forward function decides what information passes; its derivative decides how readily that decision can change during learning.**==

---

## 3. Bounded Activations: Sigmoid and Tanh

With the two criteria from [[#2. What a Useful Activation Needs|§2]] in hand (nonlinearity and a usable derivative), the historical starting point is the sigmoid.

### 3.1 Sigmoid and its derivative

![[02 - Attachments/L08_sigmoid.png|380]]

*The sigmoid: an S-shaped curve rising from 0 to 1, equal to 0.5 at $z = 0$, with flat tails on both sides.*

The **sigmoid** function $\sigma : \mathbb{R} \to (0, 1)$ is

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

*Notation made precise:* Andrew Ng's slides denote a generic activation by $g(z)$; here each activation keeps its own symbol so $g$ stays reserved for the gate score in [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]].

- ==**Range:** $(0, 1)$, with midpoint $\sigma(0) = 0.5$ (so symmetrically distributed scores around $0$ give mean output $0.5$).==
- ==**Derivative $\sigma'(z) \to 0$** as $|z| \to \infty$ (both tails).==

Differentiating with the chain rule, $\frac{d}{dz}(1 + e^{-z})^{-1} = \frac{e^{-z}}{(1+e^{-z})^2} = \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}}$, and since $\frac{e^{-z}}{1+e^{-z}} = 1 - \frac{1}{1+e^{-z}}$,

$$
\sigma'(z) = \frac{1}{1+e^{-z}}\left(1 - \frac{1}{1+e^{-z}}\right) = \boxed{\sigma(z)\big(1 - \sigma(z)\big)} .
$$

So ==if $a = \sigma(z)$, then $\sigma'(z) = a(1 - a)$: the derivative is computable from the forward output alone.==

| $z$ | $\sigma(z)$ | $\sigma'(z)$ |
|---|---|---|
| $-10$ | $\approx 4.5 \times 10^{-5}$ | $\approx 4.5 \times 10^{-5}$ |
| $-5$ | $\approx 0.007$ | $\approx 0.0066$ |
| $0$ | ==$0.5$== | ==$\tfrac{1}{2}(1 - \tfrac{1}{2}) =$ **$0.25$**== |
| $5$ | $\approx 0.993$ | $\approx 0.0066$ |
| $10$ | $\approx 0.99995$ | $\approx 4.5 \times 10^{-5}$ |

**Motivation:** replace an abrupt binary threshold with a smooth transition. Sigmoid turns an unrestricted score into a bounded response, and it has a useful probability interpretation: ==if $p = \sigma(z)$, then $z = \log \frac{p}{1-p}$. **Sigmoid converts log-odds into a probability.**==

### 3.2 Odds, log-odds, and why sigmoid converts one to the other

A probability $p \in (0, 1)$ compares an outcome with all possibilities. ==**Odds** compare it with the alternative:==

$$
\operatorname{odds}(p) = \frac{p}{1-p} \in (0, \infty) .
$$

If the probability of rain is $p = 0.8$, the probability of no rain is $0.2$, so the odds of rain are $0.8/0.2 = 4$, or "4 to 1 in favour of rain". ==**Log-odds** (also called the **logit**) take the natural log of that ratio, $\ln \frac{p}{1-p} \in \mathbb{R}$:==

| Probability $p$ | Odds $\frac{p}{1-p}$ | Log-odds |
|---|---|---|
| $0.2$ | $1/4$ | $\approx -1.386$ |
| $0.5$ | $1$ | $0$ |
| $0.8$ | $4$ | $\approx +1.386$ |

Negative log-odds favour the negative class, zero means equal chances, and positive log-odds favour the positive class. Log-odds range over all of $\mathbb{R}$, which is exactly the range of a neuron's score.

To see that sigmoid is the conversion, ==interpret the score as log-odds, $z = \ln\frac{p}{1-p}$, and undo the logarithm: $e^z = \frac{p}{1-p}$. Multiplying out, $e^z(1-p) = p$, so $e^z = p(1 + e^z)$, and isolating $p$,==

$$
p = \frac{e^z}{1 + e^z} = \frac{1}{1 + e^{-z}} = \sigma(z).
$$

The neuron can produce any real score, and sigmoid turns it into a value in $(0,1)$ used as the predicted probability. Whether that prediction matches real-world frequencies depends on how well the model is trained and ==**calibrated** (a model is calibrated if, among the cases where it predicts 0.8, about 80% are actually positive)==.

### 3.3 Sigmoid's main limitation: saturation

**Strengths:** smooth, bounded, differentiable, and suitable for binary probabilities or gates. ==**Main limitation: saturation**, meaning the output flattens at both ends, so the derivative $\sigma'(z) = \sigma(z)(1-\sigma(z))$ is at most $0.25$ (at $z = 0$) and approaches zero at either extreme.== *(Proof:* writing $a = \sigma(z) \in (0, 1)$, completing the square gives $a(1-a) = \tfrac{1}{4} - (a - \tfrac{1}{2})^2 \le \tfrac{1}{4}$, with equality if and only if $a = \tfrac{1}{2}$, i.e., $z = 0$.)*

Ignoring weights just to illustrate the multiplication ==across ten sigmoid layers, even the *best case* gives==

$$
0.25^{10} \approx 9.54 \times 10^{-7} .
$$

==Sigmoid's outputs are also always positive==, which makes hidden representations less conveniently centered *(expanding on this: ==if every input $x_i$ to the next neuron is positive, then all its weight gradients $\frac{\partial L}{\partial a}\phi'(z)x_i$ share the sign of $\frac{\partial L}{\partial a}$, so the weights can only all increase or all decrease together in one step, which produces zig-zag updates==)*. Saturation and initialization were central issues in early analyses of deep-network training (Glorot & Bengio, 2010).

**When useful:** binary-classification outputs and bounded gates. It is a less attractive default for many stacked hidden layers.

### 3.4 Why sigmoid still works well at the output

For binary classification with $p = \sigma(z)$ and label $y \in \{0, 1\}$, ==the **binary cross-entropy (BCE)** loss is==

$$
L = -y \log p - (1-y)\log(1-p).
$$

Differentiating with respect to $p$ and combining over a common denominator,

$$
\frac{\partial L}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{p - y}{p(1-p)} .
$$

Since $\partial p / \partial z = p(1-p)$, the chain rule gives

$$
\frac{\partial L}{\partial z} = \frac{p-y}{p(1-p)} \cdot p(1-p) = \boxed{p - y} .
$$

==The sigmoid's small derivative cancels exactly against the loss's $1/(p(1-p))$ term. For a confidently wrong prediction, $p = 0.001$ when $y = 1$, the logit gets $\partial L / \partial z = -0.999$: a strong corrective gradient, even though sigmoid is deeply saturated there. **An activation must be judged together with its loss**==: sigmoid plus cross-entropy behaves very differently from sigmoid buried inside many hidden layers.

### 3.5 Tanh: bounded but signed

![[02 - Attachments/L08_tanh.png|380]]

*Tanh: an S-shaped curve from $-1$ to $1$, equal to 0 at $z = 0$, with flat tails on both sides.*

The **hyperbolic tangent** $\tanh : \mathbb{R} \to (-1, 1)$ is

$$
\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1
$$

*(Proof of the identity:* $2\sigma(2z) - 1 = \frac{2}{1 + e^{-2z}} - 1 = \frac{1 - e^{-2z}}{1 + e^{-2z}} = \frac{e^z - e^{-z}}{e^z + e^{-z}} = \tanh(z)$.)* The identity shows ==$\tanh$ is a sigmoid that has been scaled horizontally (by 2), stretched vertically (by 2), and shifted down (by 1)==.

> [!warning] Possible source inconsistency
> The Andrew Ng slide calls $\tanh$ a "shifted version of the sigmoid". It is shifted *and* rescaled, per the identity on the next slide, $\tanh(z) = 2\sigma(2z) - 1$.

- ==**Range:** $(-1, 1)$, with $\tanh(0) = 0$.==
- ==**Derivative:** $\tanh'(z) = 1 - \tanh^2(z)$, so if $a = \tanh(z)$, then $\tanh'(z) = 1 - a^2 \in (0, 1]$ (with equality $\tanh'(z) = 1$ iff $z = 0$).==
- Examples: $z = 10$ gives $\tanh(10) \approx 1$, $\tanh'(10) \approx 0$; $z = -10$ gives $\tanh(-10) \approx -1$, $\tanh'(-10) \approx 0$; ==$z = 0$ gives $\tanh(0) = 0$, $\tanh'(0) = 1$.==

**Motivation:** represent positive and negative evidence symmetrically. ==For symmetrically distributed inputs it gives zero-mean outputs; it does not force zero mean for arbitrary inputs. The derivative at zero is 1 (four times sigmoid's peak), but it approaches zero at large positive or negative inputs.==

**Strengths:** smooth, signed, bounded, and sensitive near zero. ==**Limitation:** it still saturates in both tails; centering improves one aspect of the representation but does not remove vanishing-gradient risks.== **When useful:** bounded signed outputs and architectures that specifically use tanh, including many recurrent-state constructions (e.g. the LSTM, long short-term memory, cell of a recurrent network). Tanh improves the symmetry of the response; it does not remove the cost of squeezing large magnitudes into a bounded range.

---

## 4. ReLU

Both bounded activations die in their tails. The fix that made deep networks practical was to stop bounding the positive side at all.

### 4.1 Definition and derivative

![[02 - Attachments/L08_relu.png|380]]

*ReLU: zero for $z < 0$ and the identity line for $z > 0$, with a corner at $z = 0$.*

==The **Rectified Linear Unit (ReLU)** $\operatorname{ReLU} : \mathbb{R} \to [0, \infty)$ is==

$$
\operatorname{ReLU}(z) = \max(0, z), \qquad
\operatorname{ReLU}'(z) = \begin{cases} 0 & z < 0 \\ 1 & z > 0 \\ \text{undefined} & z = 0 \end{cases}
$$

- ==**Range:** $[0, \infty)$.==
- ==Removes the diminished gradients for large positive $z$: the derivative is exactly $1$ however large $z$ gets.==
- ==Derivative is $0$ for $z < 0$ and undefined at $z = 0$; in practice a subgradient convention is chosen at $z = 0$.==

> [!warning] Possible source inconsistency
> The Ng slide writes ReLU's range as $(0, \infty)$; ==since $\operatorname{ReLU}(z) = 0$ for all $z \le 0$, it is $[0, \infty)$.== It also uses the convention $\operatorname{ReLU}'(0) = 1$ (grouping $z \ge 0$), while a later slide says ==implementations commonly use $\operatorname{ReLU}'(0) = 0$ (PyTorch does). Either convention is fine: for continuous distributions, $z$ is exactly $0$ with probability zero.==

**Motivation:** keep nonlinearity using an extremely cheap operation, while letting positive signals grow without saturating.

### 4.2 Why discard negative values?

Remember that $z = \vec w^\top \vec x + b$ (with $\vec x, \vec w \in \mathbb{R}^{d_{\text{in}}}$ and $b \in \mathbb{R}$) is a *learned score*. ReLU says: "activate this feature when its evidence crosses a threshold." The activation condition is

$$
\vec w^\top \vec x > -b ,
$$

so the weights decide which direction counts as evidence, and the bias sets the threshold. ==A negative *input* is not necessarily discarded: with $x = -5$, $w = -1$, $b = 0$, the score is $z = 5$ and passes. Nor does a nonnegative activation prevent negative contributions later, because the following layer can use negative weights.==

==**Strengths:** cheap, selective, exactly zero for inactive features (**sparse** activations), and derivative 1 on the positive side==; these properties supported successful training of deep rectifier networks (Glorot, Bordes & Bengio, 2011). **When useful:** a simple and efficient hidden-layer baseline. ReLU's negative cutoff defines a learned feature detector; it does not declare negative information worthless.

### 4.3 Recovering the negative side with two ReLUs

One ReLU does lose information about negative inputs: $z = -2$ and $z = -7$ both give $0$. But two neurons can capture complementary information, $\operatorname{ReLU}(z)$ for the positive part and $\operatorname{ReLU}(-z)$ for the magnitude of the negative part:

| Input $z$ | $\operatorname{ReLU}(z)$ | $\operatorname{ReLU}(-z)$ | First minus second |
|---|---|---|---|
| $+3$ | 3 | 0 | $+3$ |
| $-3$ | 0 | 3 | $-3$ |
| 0 | 0 | 0 | 0 |

$$
\boxed{z = \operatorname{ReLU}(z) - \operatorname{ReLU}(-z)} \qquad (\text{for all } z \in \mathbb{R})
$$

A network can implement this when $z = \vec{w}^\top\vec{x} + b$ ($\vec x, \vec w \in \mathbb{R}^{d_{\text{in}}}$, $b \in \mathbb{R}$) by ==giving two hidden neurons opposite weights and biases, $h_1 = \operatorname{ReLU}(\vec{w}^\top\vec{x} + b)$ and $h_2 = \operatorname{ReLU}(-\vec{w}^\top\vec{x} - b)$, then a linear neuron with weights $+1, -1$ and zero bias: $y = h_1 - h_2 = z$.== The sign is preserved by *which* neuron activates, the magnitude by *how strongly*. This shows a ReLU network *can* preserve negative information; it does not mean training automatically learns such pairs.

### 4.4 How a piecewise-linear function makes a nonlinear network

ReLU is made of straight segments, but it is not one global straight line. A weighted ReLU $a = \max(0, wx + b)$ changes behaviour at the threshold $wx + b = 0$. Combining several such units creates multiple regions with different slopes; in higher dimensions, each combination of active neurons (an **activation pattern**) applies a different affine transformation in its own region of input space.

==**Within a fixed activation pattern, a ReLU network is affine; across patterns, it is nonlinear.**== Nonlinearity does not require a smoothly curved graph: changing *which* linear rule applies is already nonlinear. Greater depth composes these changes to build increasingly complex representations ==(the number of regions can grow exponentially with depth)==. The companion page [[005-ReLU-Boundary-Explorer.html|ReLU Boundary Explorer]] lets you place ReLU units and watch the boundary bend.

### 4.5 Blocked learning and dead ReLUs

ReLU's limitation: when a neuron outputs zero, it also blocks the gradient that could adjust its incoming weights. Whether this is **temporary** or **persistent** is the key distinction.

For one neuron with $z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b$ and $a = \max(0, z)$, the chain rule from [[#2.3 The activation derivative scales the learning signal|§2.3]] is

$$
\frac{\partial L}{\partial w_i} = \underbrace{\frac{\partial L}{\partial a}}_{\text{output} \to \text{loss}} \; \underbrace{\frac{\partial a}{\partial z}}_{\text{preact} \to \text{output}} \; \underbrace{\frac{\partial z}{\partial w_i}}_{\text{weight} \to \text{preact}} .
$$

==For $z < 0$, small changes to $z$ leave the output at zero== (moving from $z = -3$ to $z = -2.9$ still gives $a = 0$), ==so $\partial a / \partial z = 0$ and==

$$
\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a} \times 0 \times x_i = 0, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial a} \times 0 \times 1 = 0 .
$$

Even if changing this neuron's output would reduce the loss, the zero derivative stops that signal from reaching its weights and bias.

==**Dead ReLU.** Suppose all relevant inputs satisfy $0 \le x \le 1$, but the neuron has $z = x - 2$. Then every input gives $-2 \le z \le -1$: the neuron outputs zero on the entire dataset, every example gives zero gradient, and gradient descent with learning rate $\eta$ leaves the parameters unchanged:==

$$
w_{\text{new}} = w - \eta \cdot 0 = w, \qquad b_{\text{new}} = b - \eta \cdot 0 = b .
$$

The neuron would need to cross into $z > 0$ to receive a gradient, but its gradients provide no update that would move it there. ==This can come from an unlucky initialization or from one large update that pushes a previously useful neuron into the negative region for all relevant inputs.==

### 4.6 Dead or deadish, and the controls

Is a dead neuron necessarily dead forever? Not always.

- ==In a hidden layer, **earlier layers keep learning** and can change the inputs reaching this neuron, possibly making $z > 0$ again.==
- ==**Optimizer momentum** or other parameter updates (e.g. weight decay) can also move it.==

"Dead" describes persistent inactivity and lack of task gradient through the ReLU, not a guarantee that recovery is impossible.

==**Controls:** appropriate initialization (e.g. **He initialization**, weight variance $2/n_{\text{in}}$ for $n_{\text{in}}$ incoming connections, which compensates for ReLU zeroing about half its inputs), sensible learning rates, monitoring persistently inactive units, and using a nonzero negative-side slope (Leaky ReLU, [[#5.1 Leaky ReLU|§5.1]]).== The corner at zero is easily handled by a derivative convention; the much larger issue is the ==**whole negative half-line with zero derivative**==.

---

## 5. Fixing the Negative Side: Leaky ReLU, PReLU, ELU, SELU, Softplus

Every variant in this section keeps ReLU's identity-like positive branch and changes only what happens for $z < 0$, trading off sparsity, sign information and gradient flow differently.

### 5.1 Leaky ReLU

![[02 - Attachments/L08_leaky_relu.png|380]]

*Leaky ReLU: the identity for $z \ge 0$ and a small positive slope $\alpha$ for $z < 0$, so the negative side is no longer flat.*

Leaky ReLU ($\operatorname{LeakyReLU} : \mathbb{R} \to \mathbb{R}$, with fixed slope $\alpha \in (0, 1)$) keeps a small positive slope on the negative side:

$$
\operatorname{LeakyReLU}(z) = \begin{cases} z & z \ge 0 \\ \alpha z & z < 0 \end{cases} \;=\; \max(\alpha z, z) \quad (0 < \alpha < 1), \qquad \text{e.g. } \alpha = 0.01 .
$$

- ==**Range:** $(-\infty, \infty)$. Derivative: $\alpha$ for $z < 0$, $1$ for $z > 0$, undefined at $0$ (conventionally $1$ or $\alpha$).==
- Example with $\alpha = 0.01$: $\operatorname{LeakyReLU}(-3) = -0.03$.

For a negative preactivation the weight gradient becomes

$$
\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a} \times \alpha \times x_i ,
$$

==which is reduced but no longer forced to zero, so the incoming parameters keep learning.== **Motivation:** a suppressed feature should still receive some corrective signal. **Strengths:** cheap, preserves signed outputs, no completely flat negative half-line. ==**Limitations:** a small slope can still give weak gradients; exact sparsity disappears; the slope is a manually chosen trade-off.== **When useful:** a minimal fix when dead ReLUs are a concern.

### 5.2 PReLU and the $\alpha = 1$ problem

![[02 - Attachments/L08_prelu.svg|380]]

*PReLU: the same shape as Leaky ReLU, but the negative-side slope $\alpha$ is learned.*

==**PReLU** (Parametric ReLU; He et al., 2015) uses the same form but *learns* $\alpha$ during training, often one $\alpha$ per channel.== <mark style="background: #FFF3A3A6;">Its advantage: features can learn how strongly to respond on the negative side.</mark> Its limitation:<mark style="background: #ABF7F7A6;"> extra flexibility does not guarantee better generalization, and unless constrained, the learned slope need not stay small and positive</mark>.

==In particular, if $\alpha = 1$, both branches follow the same rule:==

$$
\operatorname{PReLU}(z) = \begin{cases} z & z \ge 0 \\ z & z < 0 \end{cases} \;\Rightarrow\; \operatorname{PReLU}(z) = z \qquad (\operatorname{PReLU} : \mathbb{R} \to \mathbb{R}).
$$

==The bend disappears and the activation simply passes its input. If every activation between two successive layers becomes the identity, those layers collapse into one affine map ([[#1.2 Affine layers collapse|§1.2]]), and the activation adds no nonlinear power. A single neuron learning $\alpha = 1$ does not make the whole network linear if other nonlinearities remain.== **Leaky ReLU preserves a small negative response; PReLU learns that response.**

### 5.3 ELU

==The **Exponential Linear Unit (ELU)** $\operatorname{ELU} : \mathbb{R} \to (-\alpha, \infty)$ (Clevert et al., 2016) is==

$$
\operatorname{ELU}(z) = \begin{cases} z & z > 0 \\ \alpha(e^z - 1) & z \le 0 \end{cases}, \qquad \alpha > 0 .
$$

**Motivation:** keep ReLU's positive branch but replace the negative side with a curve that gradually flattens. ==As $z \to -\infty$, $e^z \to 0$, so the output approaches $-\alpha$: $\alpha$ sets the **negative saturation level**. Unlike PReLU, ELU does not become linear at $\alpha = 1$, because the negative branch still contains $e^z$. That is the sense in which "ELU fixes the $\alpha = 1$ linearity".==

![[02 - Attachments/L08_elu.png|450]]

*ELU for $\alpha = 0.1, 0.2, 0.3, 1.0$. The positive branch is the identity for all of them; $\alpha$ only sets how far below zero the negative branch levels off ($-\alpha$).*

**Negative outputs move the mean toward zero.** ReLU outputs are all nonnegative, so their mean is positive whenever some outputs are positive; ELU's negative outputs can offset positive ones (a motivation from the original paper). For one neuron with preactivations $-1$ and $+1$ and $\alpha = 1$:

| Activation | Output for $-1$ | Output for $+1$ | Mean output |
|---|---|---|---|
| ReLU | $0$ | $1$ | $0.5$ |
| ELU | $\approx -0.632$ | $1$ | $\approx 0.184$ |

==The mean moves closer to zero but does not become zero. ELU does not compute or subtract a mean; the result depends on the inputs and parameters, and if all preactivations are positive ELU leaves them unchanged.==

**Negative saturation makes strongly inactive responses less sensitive.** For $\alpha = 1$ and $z < 0$, $\operatorname{ELU}(z) = e^z - 1$ with slope $e^z$:

| $z$ | $\operatorname{ELU}(z)$ (rounded) | Slope $e^z$ (rounded) |
|---|---|---|
| $-1$ | $-0.6321$ | $0.3679$ |
| $-3$ | $-0.9502$ | $0.0498$ |
| $-5$ | $-0.9933$ | $0.0067$ |
| $-10$ | $-0.99995$ | $0.000045$ |

Moving from $-5$ to $-10$ barely changes the output; both are about $-1$. Intuitively, if the neuron detects a feature, a very negative score means "this feature is absent", and once it is clearly absent, further differences in that score matter little. This suppresses noise in strongly inactive responses. ("Inactive" here means in the negative, saturated region; the output is not zero.)

==**Smoothness at zero.** Away from zero, $\operatorname{ELU}'(z) = 1$ for $z > 0$ and $\alpha e^z$ for $z < 0$. Approaching zero, the right-hand limit of the derivative is $1$ and the left-hand limit is $\alpha e^0 = \alpha$. When $\alpha = 1$ these match, so the curved negative branch joins the straight positive branch without a corner ($\operatorname{ELU}$ is $C^1$, i.e. continuously differentiable everywhere).==

**Limitations.** The same small slope that reduces sensitivity also weakens learning:
$$
\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a} \; \underbrace{\alpha e^z}_{\text{very small for very negative } z} \; x_i .
$$

- ==ELU's negative branch never has ReLU's *exactly* zero derivative at finite inputs, but the gradient can become so small that learning is extremely slow.==
- ==The negative branch needs an exponential, which costs more than ReLU's comparison.==
- Signed outputs and smooth saturation do not guarantee better predictions; validation performance decides whether they help a given model.

### 5.4 SELU and self-normalization

==**SELU** (Scaled Exponential Linear Unit; Klambauer et al., 2017), $\operatorname{SELU} : \mathbb{R} \to (-\lambda\alpha, \infty)$, aims to keep activations at a stable centre and spread as they pass through many layers:==

$$
\operatorname{SELU}(z) = \begin{cases} \lambda z & z > 0 \\ \lambda\alpha(e^z - 1) & z \le 0 \end{cases}, \qquad \alpha \approx 1.6733, \quad \lambda \approx 1.0507 .
$$

==These constants target **mean 0 and variance 1** under the paper's assumptions.==

![[02 - Attachments/L08_selu.png|400]]

*SELU: slope $\lambda \approx 1.05$ on the positive side, and a negative branch that saturates at $-\lambda\alpha \approx -1.758$.*

**What stable mean and variance means.** Watch one neuron's output across many inputs. Its **mean** is the average output (near zero means positive and negative responses balance), and its **variance** is how widely outputs spread around that average (near one gives a consistent scale). Across many layers we want neither statistic drifting toward huge values nor collapsing toward a constant. ==**Self-normalization** means that, under suitable conditions, small deviations from the target $(0, 1)$ shrink as signals pass through successive layers; the paper proves the mean–variance map has a stable, attracting fixed point. It is the whole layer, weighted sum followed by SELU, that does this.==

**How the shape helps.** Three properties work together:

| Property | Intuitive role |
|---|---|
| Positive and negative outputs | Allow responses to balance around zero |
| Negative saturation | Compresses large negative variations, limiting excessive spread |
| Positive slope $\lambda > 1$ | Amplifies positive responses slightly, countering shrinking spread |

The constants balance these effects under the assumed input distribution. For example, $z = 2$ gives $\operatorname{SELU}(2) \approx 2.1014$, and ==the negative branch approaches $-\lambda\alpha \approx -1.7581$. But a fixed activation cannot normalize *every* collection of inputs: if all inputs equal $2$, all outputs equal $\operatorname{SELU}(2) \approx 2.1014$, and their variance stays zero.==

**Conditions.** ==The intended setup needs standardized inputs, suitable feed-forward layers, and weights initialized with==

$$
\mathbb{E}[w_i] = 0, \qquad \operatorname{Var}(w_i) = \frac{1}{n_{\text{in}}},
$$

==where $n_{\text{in}}$ is the number of incoming connections (**LeCun normal** initialization; written $n$ on the slide, renamed $n_{\text{in}}$ here so $n$ stays sequence length).== The analysis also assumes approximate independence and roughly Gaussian weighted sums. The initialization rationale: if $w_1, \dots, w_{n_{\text{in}}}$ and $x_1, \dots, x_{n_{\text{in}}}$ are mutually independent with $\mathbb{E}[w_i] = \mathbb{E}[x_i] = 0$, $\operatorname{Var}(w_i) = 1/n_{\text{in}}$, and $\operatorname{Var}(x_i) = 1$, then $\mathbb{E}[w_i x_i] = 0$ and $\operatorname{Var}(w_i x_i) = \mathbb{E}[w_i^2]\mathbb{E}[x_i^2] = 1/n_{\text{in}}$, so summing independent terms gives

$$
z = \sum_{i=1}^{n_{\text{in}}} w_i x_i \;\Rightarrow\; \operatorname{Var}(z) = \sum_{i=1}^{n_{\text{in}}} \operatorname{Var}(w_i x_i) = n_{\text{in}} \times \frac{1}{n_{\text{in}}} \times 1 = 1 .
$$

Much larger weights would blow up the variance before SELU ever sees it.

**Why AlphaDropout?** **Dropout** randomly zeroes activations during training to regularize the network. ==Ordinary **inverted dropout** keeps each activation with probability $q \in (0, 1]$ and divides survivors by $q$==, <mark style="background: #ABF7F7A6;">which keeps the mean but, for zero-mean inputs, changes the variance</mark>:

$$
\operatorname{Var}(\text{dropout output}) = \frac{\operatorname{Var}(\text{input})}{q} .
$$

*(Why: ==for a zero-mean activation $x$ and independent mask $m \sim \operatorname{Bernoulli}(q)$ with $q \in (0, 1]$, the output $x m / q$ has mean $\mathbb{E}[x]\cdot q/q = 0$, and since $m^2 = m$ we have $\operatorname{Var}(xm/q) = \mathbb{E}[(xm/q)^2] = \mathbb{E}[x^2]\mathbb{E}[m^2]/q^2 = \mathbb{E}[x^2] \cdot q / q^2 = \operatorname{Var}(x)/q$==.)* ==Keeping half the activations therefore doubles the variance and breaks SELU's statistics.== ==**AlphaDropout**== <mark style="background: #FFF3A3A6;">instead sets dropped values to SELU's negative saturation value</mark> ==$-\lambda\alpha$==, then <mark style="background: #FFF3A3A6;">applies a scale and shift</mark> ==designed to restore mean 0 and variance 1==.

==**Key limitation:** SELU's self-normalization depends on the network design, initialization and assumptions. It is not a general replacement for normalization layers in arbitrary Transformers.==

### 5.5 Why SELU cannot replace Transformer normalization

A Transformer contains other operations that change these statistics. For a residual addition $\vec y = \vec x + F(\vec x)$, any scalar coordinate $y_j = x_j + F(\vec x)_j$ obeys

$$
\operatorname{Var}(y_j) = \operatorname{Var}(x_j) + \operatorname{Var}\big(F(\vec x)_j\big) + 2\operatorname{Cov}\big(x_j, F(\vec x)_j\big) .
$$

==Even if both branches have variance $1$, the sum has variance $2$ when they are uncorrelated (and up to $4$ if perfectly positively correlated, since Cauchy–Schwarz gives $|\operatorname{Cov}(x_j, F(\vec x)_j)| \le \sqrt{\operatorname{Var}(x_j)\operatorname{Var}(F(\vec x)_j)} = 1$, with equality $+1$ iff the correlation is $+1$). Attention also mixes representations with input-dependent weights. SELU's feed-forward argument does not automatically extend to these operations, so swapping the FFN activation for SELU does not show that LayerNorm or RMSNorm (the per-token normalization layers from [[Lecture_07_Residuals_and_Normalization|Lecture 7]]) can be safely removed.==

### 5.6 Softplus

The **softplus** function $\operatorname{Softplus} : \mathbb{R} \to (0, \infty)$ is

$$
\operatorname{Softplus}(z) = \log(1 + e^z), \qquad \operatorname{Softplus}'(z) = \frac{e^z}{1+e^z} = \sigma(z) .
$$

==For strongly positive $z$, $\log(1 + e^z) \approx \log e^z = z$; for strongly negative $z$, it approaches $\log 1 = 0$. So softplus is a smooth version of ReLU, and its derivative is exactly the sigmoid.==

![[02 - Attachments/L08_softplus.png|450]]

*Softplus (purple) and its derivative (red). The derivative is the sigmoid: it rises smoothly from 0 to 1 instead of jumping, as ReLU's does.*

**Motivation:** a smooth rectifier without ReLU's hard corner or exactly flat negative half-line. ==**Strengths:** smooth and strictly positive for finite inputs (in exact arithmetic).== **Limitations:** <mark style="background: #ABF7F7A6;">very negative inputs still have tiny derivatives; it is more expensive than ReLU; no exact zeros.</mark> ==**When useful:** predicting a quantity that must be positive, such as a scale or standard deviation==; a small constant can be added when a positive floor is needed. Stable implementations avoid computing $e^z$ for large $z$ *(e.g. ==$\operatorname{Softplus}(z) = \max(z, 0) + \log(1 + e^{-|z|})$==, exact for all $z \in \mathbb{R}$ since for $z \ge 0$ we have $\log(1+e^z) = \log(e^z(e^{-z}+1)) = z + \log(1+e^{-z})$ and for $z < 0$ we have $\max(z,0)=0$ and $-|z|=z$)*. Softplus addresses smoothness; it does not preserve signed weak signals (it is never negative).

---

## 6. Self-Regulating Activations: GELU, SiLU, Swish

The [[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus|§5]] variants each patch ReLU's negative side with a different hand-designed curve. GELU and SiLU take a different route: they rewrite ReLU as "input times gate" and make the gate smooth.

### 6.1 GELU: ReLU's gate made gradual

ReLU can be rewritten as the input multiplied by a binary gate:

$$
\operatorname{ReLU}(z) = z \cdot \mathbb{1}[z > 0], \qquad \mathbb{1}[z > 0] = \begin{cases} 1 & z > 0 \text{ (retain the whole input)} \\ 0 & \text{otherwise (discard it)} \end{cases}
$$

==The **Gaussian Error Linear Unit (GELU)** $\operatorname{GELU} : \mathbb{R} \to \mathbb{R}$ (Hendrycks & Gimpel, 2016) replaces that all-or-nothing gate with a gradual weight:==

$$
\boxed{\operatorname{GELU}(z) = z\,\Phi(z)}, \qquad \Phi(z) = \mathbb{P}(U \le z) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^{z} e^{-u^2/2}\,du, \quad U \sim \mathcal{N}(0, 1) .
$$

==$\Phi$ is the **standard normal CDF** (cumulative distribution function): the area under the standard bell curve (mean 0, standard deviation 1) to the left of $z$. For example, $\Phi(0) = 0.5$, $\Phi(1) \approx 0.8413$ (about 84% lies below one), $\Phi(-1) \approx 0.1587$. The bell curve only supplies the weighting rule; GELU does not estimate the distribution of the current inputs or compute their percentiles.==

**Motivation:** soften ReLU's all-or-nothing decision while letting strong positive signals pass almost unchanged; probability provides a principled way to build the gradual weighting. Larger scores get weights closer to one, smaller scores weights closer to zero.

![[02 - Attachments/L08_gelu.png|420]]

*GELU on $[-3, 3]$: almost the identity for large positive $z$, near zero for large negative $z$, with a smooth shallow dip just below zero.*

| Score $z$ | Weight $\Phi(z)$ | GELU $z\Phi(z)$ | ReLU |
|---|---|---|---|
| $-3$ | 0.00135 | $-0.00405$ | 0 |
| $-1$ | 0.1587 | $-0.1587$ | 0 |
| 0 | 0.5 | 0 | 0 |
| 1 | 0.8413 | 0.8413 | 1 |
| 3 | 0.99865 | 2.99595 | 3 |

So strongly positive scores are almost fully retained, moderately positive ones partially, moderately negative ones leave a small negative response, and strongly negative ones are almost fully suppressed. ==At $z = 0$ the weight is 0.5 but the output is $0 \times 0.5 = 0$. The *weight* lies in $(0,1)$, but the *output* need not; GELU is not producing a class probability.==

*(Expanding on this: $\Phi$ has no elementary closed form, so implementations often use the $\tanh$ approximation ==$\operatorname{GELU}(z) \approx \tfrac{1}{2} z\big(1 + \tanh[\sqrt{2/\pi}(z + 0.044715z^3)]\big)$==, from the GELU paper, or the cheaper ==$z\,\sigma(1.702z)$==, which already looks like SiLU from [[#6.4 SiLU and self-gating|§6.4]].)*

### 6.2 The probabilistic interpretation

==GELU outputs the average value you would get if you randomly kept or discarded the neuron's score with a particular probability, but it computes that average directly, with no randomness.==

Imagine a switch that either keeps the score (output $z$) or discards it (output 0), keeping it with probability $\Phi(z)$, so larger scores are more likely kept. Fix $z = 1$, where $\Phi(1) \approx 0.8413$. Running the switch 10,000 times would give about 8,413 outputs of 1 and 1,587 outputs of 0, with average $\frac{8413(1) + 1587(0)}{10000} = 0.8413$. The exact expectation is

$$
\mathbb{E}[\text{output} \mid z = 1] = 1 \cdot \Phi(1) + 0 \cdot (1 - \Phi(1)) \approx 1(0.8413) + 0(0.1587) = 0.8413,
$$

where "$\mid z = 1$" means the input is fixed at $1$ and we average over switch outcomes, not over different inputs. GELU skips the repetitions and simply returns that expectation:

$$
\mathbb{E}[\text{hypothetical output} \mid z] = z\Phi(z), \qquad \operatorname{GELU}(1) = 1 \times \Phi(1) \approx 0.8413 .
$$

| Hypothetical random switch | Actual GELU |
|---|---|
| Returns either 1 or 0 on each trial | Returns 0.8413 every time |
| Its expected output is 0.8413 | Directly computes that expected output |

The switch keeps $z$, not necessarily the number 1; the $z = 1$ example hides this. ==For $z = 2$ it would output $2$ with probability $\Phi(2) \approx 0.97725$ and $0$ otherwise, so $\operatorname{GELU}(2) = 2\Phi(2) \approx 1.9545$. **$\Phi(z)$ is the retention probability in the story; $z\Phi(z)$ is the activation value, which is not itself a probability.**== *(Expanding on this: the GELU paper motivates the story by dropout-like stochastic regularizers such as zoneout, which multiply inputs by random 0/1 masks; GELU makes the mask probability depend on the input itself.)*

### 6.3 GELU's derivative, non-monotonicity and limitations

==By the product rule, with $\varphi(z) = \Phi'(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}$ the standard normal **density** (the bell curve's height),==

$$
\frac{d}{dz}\big[z\Phi(z)\big] = \underbrace{\Phi(z)}_{\text{current weight}} + \underbrace{z\,\varphi(z)}_{\text{effect of changing the weight}}, \qquad \operatorname{GELU}'(0) = \Phi(0) + 0 \cdot \varphi(0) = 0.5 .
$$

*Notation made precise:* the slides write $\phi(z)$ for the standard normal density; here it is $\varphi(z)$ so $\phi$ stays the generic activation function of [[#1. The Case for Non-Linearity|§1]]–[[#2. What a Useful Activation Needs|§2]] and [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]].

Near zero, the neuron receives gradients from either side, unlike ReLU. Far into the negative tail both terms approach zero, so learning can still become very slow.

==**GELU is not monotonic.** In the table, moving from $-3$ to $-1$ makes the output *more* negative ($-0.004 \to -0.159$): the input's magnitude decreases, but the retained fraction increases enough to outweigh that. The derivative is negative in part of this region and zero at the minimum== *(==at $z \approx -0.752$, where $\operatorname{GELU}(z) \approx -0.170$==)*.

==**Practical limitations:** GELU produces many small nonzero values (it is nonzero for every finite $z \ne 0$), whereas ReLU gives exact zeros for every negative input; and computing $\Phi$ or an approximation costs more than ReLU's maximum.==

| GELU | |
|---|---|
| Strengths | Smooth transition, small negative outputs, no exactly flat negative half-line |
| Limitations | Tiny negative-tail gradients, more involved computation, little exact sparsity |
| When useful | A smooth activation in a conventional two-matrix FFN (as in BERT, Bidirectional Encoder Representations from Transformers, and GPT-2, Generative Pre-trained Transformer 2). Its usefulness is empirical, not a consequence of smoothness alone |

### 6.4 SiLU and self-gating

==**SiLU** (Sigmoid Linear Unit; Elfwing et al., 2017), $\operatorname{SiLU} : \mathbb{R} \to \mathbb{R}$, follows the same idea as GELU with sigmoid as the multiplier:==

$$
\operatorname{GELU}(z) = z\Phi(z), \qquad \boxed{\operatorname{SiLU}(z) = z\,\sigma(z)} .
$$

It is applied like any scalar activation: compute $z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b$ and then $a = \operatorname{SiLU}(z) = z\sigma(z)$.

![[02 - Attachments/L08_silu.png|420]]

*SiLU on $[-10, 10]$: zero far left, a small dip just below zero, then nearly the identity on the right.*

**Self-gating.** The same scalar $z$ plays two roles:

$$
\operatorname{SiLU}(z) = \underbrace{z}_{\text{value being passed}} \; \underbrace{\sigma(z)}_{\text{fraction retained}} .
$$

For $z = 2$ the multiplier is $\sigma(2) \approx 0.881$ and the output is $\operatorname{SiLU}(2) \approx 1.762$; for $z = -2$ the multiplier is $\sigma(-2) \approx 0.119$ and the output is $\operatorname{SiLU}(-2) \approx -0.238$. ==It is called **self-gating** because the value controls its own retention; there is no separate neuron generating the gate (contrast GLU, [[#7. Separately Regulated Activations GLU and Gated FFNs|§7]]).==

**Why multiply by $z$ instead of using sigmoid alone?** Sigmoid alone approaches a ceiling, $\sigma(5) \approx 0.993$, $\sigma(10) \approx 1$, so large positive scores become indistinguishable and the derivative vanishes. ==With SiLU, $5\sigma(5) \approx 4.967$ and $10\sigma(10) \approx 10$: although the multiplier saturates near one, the output keeps growing,==

$$
z\sigma(z) \approx z \quad \text{for large positive } z,
$$

==which keeps a nearly linear positive branch with derivative approaching one.==

### 6.5 Swish

==**Swish** (Ramachandran, Zoph & Le, 2017, found by an automated search over activation functions and evaluated empirically across several architectures) generalizes SiLU to $\operatorname{Swish}_\beta : \mathbb{R} \to \mathbb{R}$ with a parameter $\beta \in \mathbb{R}$ (typically $\beta > 0$, fixed or learned):==

$$
\operatorname{Swish}_\beta(z) = z\,\sigma(\beta z) .
$$

$\beta$ controls how abruptly the multiplier changes around zero:

| $\beta$ | Multiplier $\sigma(\beta z)$ | Result |
|---|---|---|
| 0 | ==$\sigma(0) = \tfrac{1}{2}$ for every input== | ==$\operatorname{Swish}_0(z) = z/2$, **linear**== |
| 1 | $\sigma(z)$ | ==SiLU== |
| Larger positive | Switches more rapidly from near 0 to near 1 | ==Sharper bend== |
| $\beta \to \infty$ | ==$\to 0$ for $z < 0$, $\to 1$ for $z > 0$== | ==Approaches **ReLU** (at $z = 0$ the output is already 0)== |

![[02 - Attachments/L08_swish.png|420]]

*Swish for $\beta = 0.1$ (nearly the line $z/2$), $\beta = 1$ (SiLU, with its dip) and $\beta = 10$ (nearly ReLU).*

So Swish interpolates between a linear function and ReLU, with SiLU in between.

### 6.6 Smooth is not monotonic: the negative dip

Why can the output decrease while the input increases? Both factors change, and for negative inputs, opening the gate lets *more negative content* through:

$$
\operatorname{SiLU}(-2) = (-2)\sigma(-2) \approx (-2)(0.1192) \approx -0.238, \qquad \operatorname{SiLU}(-1) = (-1)\sigma(-1) \approx (-1)(0.2689) \approx -0.269 .
$$

==Moving from $-2$ to $-1$, the input's magnitude halves but the retained fraction more than doubles, so the output becomes slightly more negative.== Eventually, as $z \to 0$, the input itself goes to zero and the output rises back to zero, producing a small dip *(==minimum at $z \approx -1.278$, value $\approx -0.278$==)*.

> [!warning] Possible source inconsistency
> The slide calls SiLU "smooth … and monotonically increasing (increasing the input never decreases the output)". ==The dip just described, and the next slide's negative derivative $\operatorname{SiLU}'(-2) \approx -0.091$, show SiLU is **not** monotonic.== The slide's own point stands: a curve can be smooth while still having a dip.

The product rule gives

$$
\operatorname{SiLU}'(z) = \underbrace{1 \cdot \sigma(z)}_{\text{change in the value}} + \underbrace{z \cdot \sigma(z)(1 - \sigma(z))}_{\text{change in the gate}}, \qquad \operatorname{SiLU}'(0) = 0.5 .
$$

For negative $z$ the second term is negative and can outweigh the first:

| $z$ | $\operatorname{SiLU}'(z)$ | Meaning |
|---|---|---|
| $-2$ | ==$-0.091$== | Increasing the input makes the output more negative |
| 0 | ==0.5== | Gradients pass through the origin |
| 2 | ==1.091== | Locally, the output changes slightly faster than the input |

==A derivative above one is possible even though the multiplier is below one, because increasing $z$ increases both the value and the fraction retained.==

All five activations side by side:

| $z$ | Sigmoid | Tanh | ReLU | GELU | SiLU |
|---|---|---|---|---|---|
| $-2$ | 0.119 | $-0.964$ | 0 | $-0.046$ | $-0.238$ |
| $-1$ | 0.269 | $-0.762$ | 0 | $-0.159$ | $-0.269$ |
| 0 | 0.500 | 0 | 0 | 0 | 0 |
| 1 | 0.731 | 0.762 | 1 | 0.841 | 0.731 |
| 2 | 0.881 | 0.964 | 2 | 1.954 | 1.762 |

For both GELU and SiLU, moving from $-2$ to $-1$ makes the output more negative: at very negative inputs the multiplier is almost closed, and as the input rises the multiplier opens and lets more negative content through, before the input finally reaches zero. These functions are smooth nonlinear modulation, not merely softened versions of a monotonic threshold.

### 6.7 Why gradients can still vanish

==For very negative $z$, $\sigma(z) = \frac{1}{1 + e^{-z}} \approx e^z$ (since $e^{-z}$ dominates the denominator) and $1 - \sigma(z) \approx 1$, so==

$$
\operatorname{SiLU}'(z) \approx e^z + z e^z = (1 + z)e^z \xrightarrow{z \to -\infty} 0
$$

(since exponential decay $e^z$ dominates linear growth $|1+z|$ as $z \to -\infty$).

The gate is almost closed, so changes in the input barely affect the output. ==SiLU avoids ReLU's entire flat negative half-line but does not eliminate very small gradients. This applies to SiLU and Swish with any fixed $\beta > 0$; the special case $\beta = 0$ has constant derivative $1/2$.==

---

## 7. Separately Regulated Activations: GLU and Gated FFNs

SiLU and GELU let a score gate *itself*. The structural change in this section is to compute the gate from a *different* learned projection of the input.

### 7.1 From one neuron to a gated pair

ReLU, GELU, and SiLU each transform one weighted sum: an ordinary SiLU neuron computes $z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b$ and $h = z\sigma(z)$, so one score supplies both the value and its multiplier. ==A **Gated Linear Unit (GLU)** (Dauphin et al., 2017) computes two weighted sums from the same input $\vec x \in \mathbb{R}^{d_{\text{in}}}$ (with separate parameter vectors $\vec w_u, \vec w_g \in \mathbb{R}^{d_{\text{in}}}$ and biases $b_u, b_g \in \mathbb{R}$) and combines them by multiplication:==

$$
u = \sum_{i=1}^{d_{\text{in}}} w_{u,i}x_i + b_u = \vec w_u^\top \vec x + b_u, \qquad g = \sum_{i=1}^{d_{\text{in}}} w_{g,i}x_i + b_g = \vec w_g^\top \vec x + b_g, \qquad \boxed{h = u\,\sigma(g)}
$$

The two sums use different learned weights and biases:

- ==$u$ (the **content**) decides the value available to pass forward;==
- ==$g$ (the **gate score**) decides how much of that value passes forward.==

==They are **parallel** computations on the same input vector, not two successive layers.== This separation is the defining GLU mechanism. (The original GLU paper used it in gated convolutional language models.)

### 7.2 Why separate content from control

**Motivation:** the conditions under which a feature is useful may differ from the evidence that the feature is present. SiLU lets a feature regulate itself; GLU lets a separately learned signal regulate it. (These are useful intuitions, not guaranteed semantic roles.)

Imagine a feature for "evidence for the financial meaning of *bank*". A useful division of work might be: the content branch produces a candidate financial feature, and the gate branch looks at contextual evidence such as "deposit" versus "river" and controls its contribution. In a Transformer FFN both branches see the token's representation, which may already contain context gathered by attention. With content fixed at $u = 4$:

| Context-dependent gate score $g$ | Multiplier $\sigma(g)$ | Output $h = 4\sigma(g)$ |
|---|---|---|
| $-3$ | 0.047 | 0.190 |
| 0 | 0.500 | 2.000 |
| 3 | 0.953 | 3.810 |

The same content can contribute weakly or strongly depending on another learned score. This shows the architecture's flexibility; training does not guarantee that individual branches acquire such clean meanings.

### 7.3 Extending to a whole layer

Omitting biases, for a token vector $\vec x \in \mathbb{R}^{d_{\text{model}}}$ (entering as a row $\vec x^\top \in \mathbb{R}^{1 \times d_{\text{model}}}$) and $d_{\text{ff}}$ hidden units, with weight matrices $W_u, W_g \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ (often named $W_{\text{up}}$ and $W_{\text{gate}}$ in LLM implementations) and $W_{\text{out}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ (often named $W_{\text{down}}$),

$$
\underset{1\times d_{\text{ff}}}{\vec u^\top} = \underset{1\times d_{\text{model}}}{\vec x^\top}\,\underset{d_{\text{model}}\times d_{\text{ff}}}{W_u}, \qquad \underset{1\times d_{\text{ff}}}{\vec g^\top} = \underset{1\times d_{\text{model}}}{\vec x^\top}\,\underset{d_{\text{model}}\times d_{\text{ff}}}{W_g}, \qquad \vec h = \vec u \odot \sigma(\vec g) \in \mathbb{R}^{d_{\text{ff}}},
$$

==where $\sigma$ acts elementwise and $\odot$ is **elementwise multiplication**: $h_j = u_j\,\sigma(g_j)$ for $j = 1, \dots, d_{\text{ff}}$==, i.e., $\vec h = [u_1\sigma(g_1), \dots, u_{d_{\text{ff}}}\sigma(g_{d_{\text{ff}}})]^\top$. ==Each branch is fully connected to all $d_{\text{model}}$ inputs; the multiplication only pairs corresponding outputs.== A complete gated FFN then maps back to width $d_{\text{model}}$:

$$
\underset{1\times d_{\text{model}}}{\vec y^\top} = \underset{1\times d_{\text{ff}}}{\vec h^\top}\,\underset{d_{\text{ff}}\times d_{\text{model}}}{W_{\text{out}}} .
$$

*Notation made precise:* the slides write $d$ for $d_{\text{model}}$ and $m$ for $d_{\text{ff}}$ (and $W_o$ for $W_{\text{out}}$ in [[#7.7 The SwiGLU parameter budget|§7.7]]); here we use $d_{\text{model}}$, $d_{\text{ff}}$, and $W_{\text{out}}$ consistently to match the course convention and keep $m$ reserved for the dropout mask of [[#5.4 SELU and self-normalization|§5.4]].

### 7.4 Why sigmoid returns: gradients through the two branches

[[#3.3 Sigmoid's main limitation saturation|Section 3.3]] dismissed sigmoid for hidden layers because of saturation. In GLU it controls a *separate linear* content branch, which changes the gradient picture. ==The two local derivatives of $h = u\sigma(g)$ are==

$$
\frac{\partial h}{\partial u} = \sigma(g), \qquad \frac{\partial h}{\partial g} = u\,\sigma(g)\big(1 - \sigma(g)\big) .
$$

For one pair with $u = \sum_{i=1}^{d_{\text{model}}} w_{u,i}x_i$ and $g = \sum_{i=1}^{d_{\text{model}}} w_{g,i}x_i$, the chain rule gives, for each $i \in \{1, \dots, d_{\text{model}}\}$ on the content and gate weights respectively,

$$
\frac{\partial L}{\partial w_{u,i}} = \frac{\partial L}{\partial h}\frac{\partial h}{\partial u}\frac{\partial u}{\partial w_{u,i}} = \frac{\partial L}{\partial h}\,\sigma(g)\,x_i, \qquad
\frac{\partial L}{\partial w_{g,i}} = \frac{\partial L}{\partial h}\frac{\partial h}{\partial g}\frac{\partial g}{\partial w_{g,i}} = \frac{\partial L}{\partial h}\,u\,\sigma(g)\big(1-\sigma(g)\big)\,x_i .
$$

==**Only the gate-weight path contains the sigmoid derivative.** When adjusting the content weights we change $u$ while the separately computed $g$ stays fixed, so the fixed gate just scales the content gradient.== With $u = 4$:

| Gate score | Gate value $\sigma(g)$ | Content sensitivity $\partial h/\partial u$ | Gate sensitivity $\partial h/\partial g$ |
|---|---|---|---|
| $g = 5$: nearly open | 0.9933 | 0.9933 | 0.0266 |
| $g = 0$: intermediate | 0.5 | 0.5 | 1 |
| $g = -5$: nearly closed | 0.0067 | 0.0067 | 0.0266 |

When the gate is nearly open, $h \approx u$: changing $u$ changes $h$ almost one-for-one, while changing an already large $g$ barely moves the gate. ==So a saturated-open gate is slow to adjust but the content passing through it keeps learning; this linear gradient path was an explicit motivation for GLU. Two caveats: a saturated-*closed* gate ($\sigma(g) \approx 0$) suppresses content learning too, and none of this guarantees a large overall gradient, since the downstream factor $\partial L / \partial h$ can itself be small.==

### 7.5 Conventional vs gated FFN

A conventional FFN is

$$
x \longrightarrow \text{weighted sums} \longrightarrow \text{activation} \longrightarrow \text{output weighted sums}.
$$

A gated FFN replaces the first weighted sums and activation with two parallel branches:

$$
\vec u^\top = \vec x^\top W_u, \qquad \vec g^\top = \vec x^\top W_g, \qquad \vec h = \vec u \odot f(\vec g), \qquad \vec y^\top = \vec h^\top W_{\text{out}},
$$

where $f : \mathbb{R} \to \mathbb{R}$ is sigmoid, ReLU, GELU, or SiLU (applied elementwise) depending on the variant. The last equation is a layer of output neurons, each combining all $d_{\text{ff}}$ gated hidden features: $y_k = \sum_{j=1}^{d_{\text{ff}}} h_j (W_{\text{out}})_{jk}$ for $k = 1, \dots, d_{\text{model}}$. Biases are omitted throughout (modern LLMs usually drop them). ==Usually no activation follows this output projection in a Transformer FFN; its job is to turn the hidden representation back into a $d_{\text{model}}$-dimensional vector that can be added to the residual stream.==

### 7.6 ReGLU, GEGLU and SwiGLU

Shazeer (2020) kept the two-branch structure and changed the activation on the gate score:

| Variant | Hidden representation $\vec h \in \mathbb{R}^{d_{\text{ff}}}$ | What the multiplier permits |
|---|---|---|
| GLU | ==$\vec u \odot \sigma(\vec g)$== | ==Attenuation or approximate preservation (multiplier in $(0,1)$)== |
| ReGLU | ==$\vec u \odot \operatorname{ReLU}(\vec g)$== | ==Suppression or amplification (multiplier in $[0, \infty)$)== |
| GEGLU | ==$\vec u \odot \operatorname{GELU}(\vec g)$== | ==Smooth suppression, amplification, or sign change== |
| SwiGLU | ==$\vec u \odot \operatorname{SiLU}(\vec g) = \vec u \odot \vec g \odot \sigma(\vec g)$== | ==Smooth suppression, amplification, or sign change== |

ReGLU offers simple multiplicative gating but keeps a zero-gradient region for negative gate scores. GEGLU replaces the hard cutoff with Gaussian-based smooth weighting. **SwiGLU** uses sigmoid-based smooth weighting,

$$
\vec h = \vec u \odot \vec g \odot \sigma(\vec g) \in \mathbb{R}^{d_{\text{ff}}} .
$$

Its strength is the combination of a smooth activation with interactions between two learned projections (==each coordinate product $u_j g_j$ is quadratic in $\vec x$==). Its limitations: added computation, small gradients for strongly negative gate scores, and potentially large products. GEGLU and SwiGLU did best in Shazeer's controlled Transformer experiments; that is evidence of usefulness, not a universal ranking. ==SwiGLU is the FFN in LLaMA (Meta's open language model family), PaLM (Google's Pathways Language Model), and most current open LLMs.==

![[02 - Attachments/L08_gated_ffns.png|650]]

*Three gated FFNs with the same two-branch structure. The input row $\vec x^\top$ ($1 \times d_{\text{model}}$) feeds a content projection $\vec u^\top = \vec x^\top W_u$ and a gate projection $\vec g^\top = \vec x^\top W_g$ (both $d_{\text{model}} \times d_{\text{ff}}$); only the gate activation differs (ReLU, GELU, SiLU). The $d_{\text{ff}}$ hidden outputs are multiplied elementwise and projected back by $W_{\text{out}}$ ($d_{\text{ff}} \times d_{\text{model}}$).*

**A numerical SwiGLU example.** Fix the content at $u = 4$:

| Gate score $g$ | GLU output $4\sigma(g)$ | SwiGLU output $4g\sigma(g)$ |
|---|---|---|
| $-2$ | 0.477 | $-0.954$ |
| 0 | 2.000 | 0 |
| 2 | 3.523 | 7.046 |

Three observations follow: ==at $g = 0$, GLU passes half the content while SwiGLU outputs zero; with sufficiently positive $g$, SwiGLU can **amplify** (7.046 > 4); and with negative $g$, SwiGLU can **reverse the content's sign**. So "gate" here means a learned multiplier, not necessarily an on/off switch.== The content $u$ can itself be negative, so the final sign depends on both branches.

### 7.7 The SwiGLU parameter budget

A conventional FFN (hidden width $d_{\text{ff}}^{\text{conv}}$, weights $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}^{\text{conv}}}$ and $W_2 \in \mathbb{R}^{d_{\text{ff}}^{\text{conv}} \times d_{\text{model}}}$) and a SwiGLU FFN (hidden width $d_{\text{ff}}^{\text{SwiGLU}}$, weights $W_u, W_g \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}^{\text{SwiGLU}}}$ and $W_{\text{out}} \in \mathbb{R}^{d_{\text{ff}}^{\text{SwiGLU}} \times d_{\text{model}}}$) are

$$
\underset{1\times d_{\text{model}}}{\vec y^\top} = \phi\big(\underset{1\times d_{\text{model}}}{\vec x^\top}\,\underset{d_{\text{model}}\times d_{\text{ff}}^{\text{conv}}}{W_1}\big)\,\underset{d_{\text{ff}}^{\text{conv}}\times d_{\text{model}}}{W_2}, \qquad
\underset{1\times d_{\text{model}}}{\vec y^\top} = \big(\underbrace{\vec x^\top W_u \odot \operatorname{SiLU}(\vec x^\top W_g)}_{1\times d_{\text{ff}}^{\text{SwiGLU}}}\big)\,\underset{d_{\text{ff}}^{\text{SwiGLU}}\times d_{\text{model}}}{W_{\text{out}}} .
$$

==The conventional version has two weight matrices; SwiGLU has three. Ignoring biases,==

$$
P_{\text{conventional}} = 2 d_{\text{model}}\, d_{\text{ff}}^{\text{conv}}, \qquad P_{\text{SwiGLU}} = 3 d_{\text{model}}\, d_{\text{ff}}^{\text{SwiGLU}} .
$$

Setting them equal gives

$$
\boxed{d_{\text{ff}}^{\text{SwiGLU}} = \tfrac{2}{3}\,d_{\text{ff}}^{\text{conv}}} .
$$

==If the conventional hidden width is $d_{\text{ff}}^{\text{conv}} = 4 d_{\text{model}}$, the matched SwiGLU width is $d_{\text{ff}}^{\text{SwiGLU}} = \frac{8}{3} d_{\text{model}} \approx 2.67\, d_{\text{model}}$, usually rounded to a hardware-friendly multiple; LLaMA uses this adjustment.== At a matched budget, SwiGLU trades some width for richer feature interactions. It is therefore more than a scalar activation swap: the architecture, parameter count and intermediate activations all change.

---

## 8. Choosing an Activation

[[#3. Bounded Activations Sigmoid and Tanh|§3]]–[[#7. Separately Regulated Activations GLU and Gated FFNs|§7]] covered the options for hidden layers. The last question is how to choose among them, and output layers follow different rules.

### 8.1 Hidden vs output activations

A hidden activation should support useful representations and effective learning. An output activation must also match the meaning and allowed range of the prediction:

| Prediction task | Typical output transformation | Reason |
|---|---|---|
| Unrestricted real-valued regression | ==Identity== | Allows any real value |
| Binary classification | ==Sigmoid== | One probability |
| Multilabel classification | ==Separate sigmoids== | Several labels may be true at once |
| Mutually exclusive multiclass classification | ==Softmax== | Probabilities compete and sum to one |
| Strictly positive parameter | ==Softplus or exponential== | Enforces positivity |
| Bounded signed quantity | ==Scaled tanh== | Enforces a bounded interval |

These are common constructions, not the only possible modelling choices. (==**Softmax** $\operatorname{softmax} : \mathbb{R}^K \to (0, 1)^K$ maps a score vector $\vec z \in \mathbb{R}^K$ to $\operatorname{softmax}(\vec z)_k = e^{z_k}/\sum_{j=1}^K e^{z_j}$ for $k = 1, \dots, K$; with $K = 2$ classes it reduces to the sigmoid of the score difference==, since $\frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$.)

### 8.2 Practical starting points

| Situation | Sensible starting point | Main concern |
|---|---|---|
| Simple hidden-layer baseline | ReLU | Persistent inactivity |
| ReLU units frequently die | Leaky ReLU | Choosing the negative slope |
| A learnable negative response is useful | PReLU | Added flexibility vs generalization |
| Smooth conventional FFN | GELU or SiLU | Quality and runtime on the target architecture |
| More expressive gated FFN | GEGLU or SwiGLU | Matched width, memory and kernel efficiency |
| Architecture built for self-normalization | SELU with its intended setup | Assumptions and component compatibility |
| Positive output parameter | Softplus | Small gradients for very negative logits |
| Existing pretrained model | Keep its trained activation | A replacement changes the learned function |

Guidance for choosing:

- Compare choices on validation quality, training stability, memory and measured execution time, not on how the curve looks.
- Initialization, learning rate, normalization and residual connections all interact with the activation; no activation guarantees stable gradients on its own.
- ==Replacing an activation in a trained network is not a free upgrade: the weights were optimized for the original function. Moving from an ordinary FFN to SwiGLU also requires a new projection and training or adaptation.==

### 8.3 Summary of activation functions

The deck closes with two reference tables (a large comparison table from a Medium article, and the infographic below). The one-line summaries from the closing slide, with three functions that appear only there defined:

| Activation | One-line summary |
|---|---|
| Sigmoid | Squashes input into $(0,1)$; historically popular, causes vanishing gradients in deep nets |
| Tanh | Like sigmoid but range $(-1, 1)$; zero-centered, which helps somewhat |
| ReLU | Activates when input exceeds a threshold; cheap, helps vanishing gradients, can create dead neurons |
| Leaky ReLU | Small negative slope stops neurons from dying |
| PReLU | Like Leaky ReLU, but the negative slope is learned |
| ELU | Pushes mean activations toward zero; negative outputs in $(-\alpha, 0)$ |
| SELU | Scaled ELU that self-normalizes (mean 0, variance 1) under specific conditions |
| Softplus | Smooth, always-positive approximation to ReLU |
| **Softsign** | ==$z / (1 + \lvert z\rvert)$: tanh-like shape in $(-1,1)$ but with polynomial rather than exponential tails==; rarely used |
| **Hard Sigmoid** | ==Piecewise-linear sigmoid, e.g. $\max(0, \min(1, z/6 + 1/2))$ in PyTorch==; cheaper than the exponential |
| Swish | Self-gated $z\sigma(\beta z)$ found by search at Google; often beats ReLU |
| **Mish** | ==$z \tanh(\operatorname{Softplus}(z))$: smooth, non-monotonic, SiLU-like==; reported to beat several older activations |

*(Softsign, Hard Sigmoid and Mish formulas are added from outside the deck; hard-sigmoid slopes vary by library, e.g. Keras historically used $0.2z + 0.5$.)*

> [!warning] Possible source inconsistency
> The closing summary slide gives sigmoid's range as $[0, 1]$ (the open interval $(0,1)$ is correct, [[#3.1 Sigmoid and its derivative|§3.1]]) and says tanh's zero-centering "can help mitigate the vanishing gradient problem to some extent", while [[#3.5 Tanh bounded but signed|§3.5]]'s slide says centering "does not remove vanishing-gradient risks". The two are compatible (helps a little, does not fix), but tanh still saturates. The ELU line's "slowing down the learning but producing a more robust model" is the summary author's claim; [[#5.3 ELU|§5.3]]'s slides say only validation can show whether ELU helps.

![[02 - Attachments/L08_activation_summary.png|420]]

*Shapes of the twelve activations above. The family resemblance is clear: almost all modern choices are near-identity for large positive inputs and differ only in how they treat the negative side and the region around zero.*

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Neuron | ==$z = \sum_{i=1}^{d_{\text{in}}} w_i x_i + b = \vec w^\top \vec x + b, \; a = \phi(z)$== ($\vec x, \vec w \in \mathbb{R}^{d_{\text{in}}}$) | [[#1.1 What a neuron computes\|§1.1]] |
| Affine collapse | ==$W_{\text{eff}} = W_1W_2, \; \vec b_{\text{eff}}^\top = \vec b_1^\top W_2 + \vec b_2^\top$== | [[#1.2 Affine layers collapse\|§1.2]], [[#1.3 What the collapse costs\|§1.3]] |
| XOR network | ==$h_1 = \operatorname{ReLU}(x_1 + x_2), \; h_2 = \operatorname{ReLU}(x_1 + x_2 - 1), \; y = h_1 - 2h_2$== | [[#1.4 A concrete failure XOR\|§1.4]], [[#1.5 How a nonlinear hidden layer solves XOR\|§1.5]] |
| Weight gradient | ==$\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial a}\,\phi'(z)\,x_i$== | [[#2.3 The activation derivative scales the learning signal\|§2.3]], [[#4.5 Blocked learning and dead ReLUs\|§4.5]] |
| Sigmoid | ==$\sigma(z) = \frac{1}{1+e^{-z}}, \; \sigma'(z) = \sigma(z)(1-\sigma(z)) \le 0.25$== ($\sigma : \mathbb{R} \to (0,1)$) | [[#3.1 Sigmoid and its derivative\|§3.1]], [[#3.3 Sigmoid's main limitation saturation\|§3.3]] |
| Odds and log-odds | ==$\frac{p}{1-p}, \; z = \ln\frac{p}{1-p} \Leftrightarrow p = \sigma(z)$== ($p \in (0, 1)$) | [[#3.2 Odds, log-odds, and why sigmoid converts one to the other\|§3.2]] |
| BCE through sigmoid | ==$\frac{\partial L}{\partial z} = p - y$== | [[#3.4 Why sigmoid still works well at the output\|§3.4]] |
| Tanh | ==$\tanh(z) = 2\sigma(2z) - 1, \; \tanh'(z) = 1 - \tanh^2(z)$== ($\tanh : \mathbb{R} \to (-1, 1)$) | [[#3.5 Tanh bounded but signed\|§3.5]] |
| ReLU | ==$\operatorname{ReLU}(z) = \max(0, z)$, derivative $1$ for $z > 0$, $0$ for $z < 0$== ($\mathbb{R} \to [0, \infty)$) | [[#4.1 Definition and derivative\|§4.1]], [[#4.2 Why discard negative values?\|§4.2]] |
| Sign-preserving ReLU pair | ==$z = \operatorname{ReLU}(z) - \operatorname{ReLU}(-z)$== | [[#4.3 Recovering the negative side with two ReLUs\|§4.3]], [[#4.4 How a piecewise-linear function makes a nonlinear network\|§4.4]] |
| Leaky ReLU and PReLU | ==$z$ if $z \ge 0$, $\alpha z$ otherwise ($\alpha$ fixed in $(0,1)$ or learned)== | [[#5.1 Leaky ReLU\|§5.1]], [[#5.2 PReLU and the $\alpha = 1$ problem\|§5.2]] |
| ELU | ==$z$ if $z > 0$, $\alpha(e^z - 1)$ otherwise; $\operatorname{ELU}'(z) = \alpha e^z$ for $z<0$== ($\alpha > 0$) | [[#5.3 ELU\|§5.3]] |
| SELU | ==$\lambda z$ if $z>0$, $\lambda\alpha(e^z - 1)$ otherwise, $\alpha \approx 1.6733, \lambda \approx 1.0507$== | [[#5.4 SELU and self-normalization\|§5.4]] |
| SELU initialization | ==$\mathbb{E}[w_i] = 0, \; \operatorname{Var}(w_i) = 1/n_{\text{in}}$== | [[#5.4 SELU and self-normalization\|§5.4]] |
| Inverted dropout variance | ==$\operatorname{Var}(xm/q) = \operatorname{Var}(x)/q$== ($\mathbb{E}[x]=0$, $m \sim \operatorname{Bernoulli}(q)$ indep.) | [[#5.4 SELU and self-normalization\|§5.4]], [[Lecture_07_Residuals_and_Normalization#3.3 Digression dropout\|L7 §3.3]] |
| Residual variance | ==$\operatorname{Var}(x_j + F(\vec x)_j) = \operatorname{Var}(x_j) + \operatorname{Var}(F(\vec x)_j) + 2\operatorname{Cov}(x_j, F(\vec x)_j)$== | [[#5.5 Why SELU cannot replace Transformer normalization\|§5.5]], [[Lecture_07_Residuals_and_Normalization#1.2 A world without residuals\|L7 §1.2]] |
| Softplus | ==$\operatorname{Softplus}(z) = \log(1 + e^z), \; \operatorname{Softplus}'(z) = \sigma(z)$== ($\mathbb{R} \to (0, \infty)$) | [[#5.6 Softplus\|§5.6]], [[#8.1 Hidden vs output activations\|§8.1]] |
| GELU | ==$z\Phi(z), \; \operatorname{GELU}'(z) = \Phi(z) + z\varphi(z), \; \operatorname{GELU}'(0) = 0.5$== | [[#6.1 GELU ReLU's gate made gradual\|§6.1]], [[#6.2 The probabilistic interpretation\|§6.2]], [[#6.3 GELU's derivative, non-monotonicity and limitations\|§6.3]] |
| SiLU | ==$z\sigma(z), \; \operatorname{SiLU}'(z) = \sigma(z) + z\sigma(z)(1 - \sigma(z))$== | [[#6.4 SiLU and self-gating\|§6.4]], [[#6.6 Smooth is not monotonic the negative dip\|§6.6]] |
| SiLU negative tail | ==$\operatorname{SiLU}'(z) \approx (1+z)e^z \to 0$ as $z \to -\infty$== | [[#6.7 Why gradients can still vanish\|§6.7]] |
| Swish | ==$z\sigma(\beta z)$; $\beta = 0$: $z/2$; $\beta = 1$: SiLU; $\beta \to \infty$: ReLU== | [[#6.5 Swish\|§6.5]] |
| Softmax | ==$\operatorname{softmax}(\vec z)_k = e^{z_k}/\sum_{j=1}^K e^{z_j}$== ($\vec z \in \mathbb{R}^K$) | [[#8.1 Hidden vs output activations\|§8.1]] |
| GLU | ==$\vec h = \vec u \odot \sigma(\vec g), \; \vec u^\top = \vec x^\top W_u, \; \vec g^\top = \vec x^\top W_g$== ($W_u, W_g \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$) | [[#7.1 From one neuron to a gated pair\|§7.1]], [[#7.3 Extending to a whole layer\|§7.3]] |
| GLU gradients | ==$\partial h/\partial u = \sigma(g), \; \partial h/\partial g = u\sigma(g)(1 - \sigma(g))$== | [[#7.4 Why sigmoid returns gradients through the two branches\|§7.4]] |
| Gated FFN | ==$\vec y^\top = (\vec x^\top W_u \odot f(\vec x^\top W_g))W_{\text{out}}$== ($W_{\text{out}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$) | [[#7.5 Conventional vs gated FFN\|§7.5]] |
| SwiGLU | ==$\vec h = \vec u \odot \vec g \odot \sigma(\vec g)$== | [[#7.6 ReGLU, GEGLU and SwiGLU\|§7.6]] |
| Parameter match | ==$3 d_{\text{model}} d_{\text{ff}}^{\text{SwiGLU}} = 2 d_{\text{model}} d_{\text{ff}}^{\text{conv}} \Rightarrow d_{\text{ff}}^{\text{SwiGLU}} = \tfrac{2}{3} d_{\text{ff}}^{\text{conv}} = \tfrac{8}{3} d_{\text{model}}$ (when $d_{\text{ff}}^{\text{conv}} = 4 d_{\text{model}}$)== | [[#7.7 The SwiGLU parameter budget\|§7.7]] |

---

## Summary

- **The case for non-linearity ([[#1. The Case for Non-Linearity|§1]])**
  - A neuron computes a weighted sum $z$ and then $a = \phi(z)$: the weights decide what it looks for, the activation how it responds ([[#1.1 What a neuron computes|§1.1]]).
  - Stacked affine layers collapse into one, $W_{\text{eff}} = W_1W_2$, so extra depth or width adds nothing ([[#1.2 Affine layers collapse|§1.2]], [[#1.3 What the collapse costs|§1.3]]).
  - XOR is not linearly separable; two ReLU hidden units, $y = h_1 - 2h_2$, solve it ([[#1.4 A concrete failure XOR|§1.4]], [[#1.5 How a nonlinear hidden layer solves XOR|§1.5]]).
  - A nonlinearity only at the output keeps a linear boundary, because $\sigma(z) > 0.5 \iff z > 0$ ([[#1.6 Why not put nonlinearity only at the output?|§1.6]]).
- **What a useful activation needs ([[#2. What a Useful Activation Needs|§2]])**
  - Nonlinearity and a usable derivative are essential; boundedness, monotonicity, smoothness and zero-centring are not ([[#2.1 Requirements and preferences|§2.1]], [[#2.2 What an activation does not need|§2.2]]).
  - $\partial L/\partial w_i = \frac{\partial L}{\partial a}\phi'(z)x_i$, so $\phi'$ scales the learning signal; small, large or zero factors give vanishing, exploding or blocked gradients ([[#2.3 The activation derivative scales the learning signal|§2.3]], [[#2.4 Vanishing, exploding and blocked gradients|§2.4]]).
- **Sigmoid and tanh ([[#3. Bounded Activations Sigmoid and Tanh|§3]])**
  - $\sigma' = \sigma(1-\sigma) \le 0.25$, so both tails saturate and stacked sigmoids vanish ($0.25^{10} \approx 10^{-6}$) ([[#3.1 Sigmoid and its derivative|§3.1]], [[#3.3 Sigmoid's main limitation saturation|§3.3]]).
  - Sigmoid turns log-odds into a probability ([[#3.2 Odds, log-odds, and why sigmoid converts one to the other|§3.2]]), and with cross-entropy $\partial L/\partial z = p - y$, so it suits outputs ([[#3.4 Why sigmoid still works well at the output|§3.4]]).
  - Tanh $= 2\sigma(2z) - 1$ is signed and zero-centred but still saturates ([[#3.5 Tanh bounded but signed|§3.5]]).
- **ReLU ([[#4. ReLU|§4]])**
  - $\max(0, z)$ has derivative 1 for $z > 0$ and 0 for $z < 0$; its value at $z = 0$ is a convention ([[#4.1 Definition and derivative|§4.1]], [[#4.2 Why discard negative values?|§4.2]]).
  - $z = \operatorname{ReLU}(z) - \operatorname{ReLU}(-z)$ recovers the negative side, and a ReLU network is affine within one activation pattern and nonlinear across patterns ([[#4.3 Recovering the negative side with two ReLUs|§4.3]], [[#4.4 How a piecewise-linear function makes a nonlinear network|§4.4]]).
  - A neuron with $z < 0$ on every input gets zero gradient (dead ReLU), though earlier layers, momentum or weight decay can revive it; He initialization and sensible learning rates help ([[#4.5 Blocked learning and dead ReLUs|§4.5]], [[#4.6 Dead or deadish, and the controls|§4.6]]).
- **Repairing the negative side ([[#5. Fixing the Negative Side Leaky ReLU, PReLU, ELU, SELU, Softplus|§5]])**
  - Leaky ReLU keeps slope $\alpha$ ($0.01$) on the negative side; PReLU learns $\alpha$, and $\alpha = 1$ makes it the identity ([[#5.1 Leaky ReLU|§5.1]], [[#5.2 PReLU and the $\alpha = 1$ problem|§5.2]]).
  - ELU saturates at $-\alpha$, pulls the mean toward zero and stays curved yet continuously differentiable at 0 for $\alpha = 1$ ([[#5.3 ELU|§5.3]]).
  - SELU with $\lambda \approx 1.0507$, $\alpha \approx 1.6733$ self-normalizes only with standardized inputs, $\operatorname{Var}(w_i) = 1/n_{\text{in}}$, and AlphaDropout, and cannot replace Transformer normalization ([[#5.4 SELU and self-normalization|§5.4]], [[#5.5 Why SELU cannot replace Transformer normalization|§5.5]]).
  - Softplus $\log(1+e^z)$ is a smooth, positive ReLU whose derivative is the sigmoid ([[#5.6 Softplus|§5.6]]).
- **Self-regulating activations ([[#6. Self-Regulating Activations GELU, SiLU, Swish|§6]])**
  - GELU $= z\Phi(z)$ replaces ReLU's binary gate by a smooth weight, the expected output of a keep-or-discard switch ([[#6.1 GELU ReLU's gate made gradual|§6.1]], [[#6.2 The probabilistic interpretation|§6.2]]).
  - $\operatorname{GELU}'(z) = \Phi(z) + z\varphi(z)$ equals $0.5$ at $0$, and GELU is not monotonic ([[#6.3 GELU's derivative, non-monotonicity and limitations|§6.3]]).
  - SiLU $= z\sigma(z)$ gates a value by its own score; Swish $z\sigma(\beta z)$ interpolates from $z/2$ to ReLU ([[#6.4 SiLU and self-gating|§6.4]], [[#6.5 Swish|§6.5]]).
  - Smooth units dip below zero because the gate opens faster than the input shrinks, and their gradients still vanish far into the negative tail ([[#6.6 Smooth is not monotonic the negative dip|§6.6]], [[#6.7 Why gradients can still vanish|§6.7]]).
- **Separately gated FFNs ([[#7. Separately Regulated Activations GLU and Gated FFNs|§7]])**
  - GLU $\vec h = \vec u \odot \sigma(\vec g)$ uses two parallel projections: content $\vec u^\top = \vec x^\top W_u$ and gate $\vec g^\top = \vec x^\top W_g$ ([[#7.1 From one neuron to a gated pair|§7.1]], [[#7.2 Why separate content from control|§7.2]], [[#7.3 Extending to a whole layer|§7.3]]).
  - Only the gate path carries $\sigma'$; a nearly open gate still passes content gradient ([[#7.4 Why sigmoid returns gradients through the two branches|§7.4]]).
  - A gated FFN is $\vec y^\top = (\vec x^\top W_u \odot f(\vec x^\top W_g))W_{\text{out}}$; ReGLU, GEGLU, and SwiGLU change $f$ to ReLU, GELU, and SiLU, and SwiGLU can amplify or flip signs ([[#7.5 Conventional vs gated FFN|§7.5]], [[#7.6 ReGLU, GEGLU and SwiGLU|§7.6]]).
  - With three matrices instead of two, matching parameters needs $d_{\text{ff}}^{\text{SwiGLU}} = \tfrac{2}{3} d_{\text{ff}}^{\text{conv}}$, or $\frac{8}{3} d_{\text{model}}$ when $d_{\text{ff}}^{\text{conv}} = 4 d_{\text{model}}$ ([[#7.7 The SwiGLU parameter budget|§7.7]]).
- **Choosing an activation ([[#8. Choosing an Activation|§8]])**
  - Output activations follow the prediction (identity, sigmoid, softmax, softplus, scaled tanh); hidden ones start from ReLU, then Leaky ReLU, GELU or SiLU, or gated units ([[#8.1 Hidden vs output activations|§8.1]], [[#8.2 Practical starting points|§8.2]]).
  - Compare on validation quality, stability and runtime; keep a pretrained model's activation ([[#8.2 Practical starting points|§8.2]], [[#8.3 Summary of activation functions|§8.3]]).
