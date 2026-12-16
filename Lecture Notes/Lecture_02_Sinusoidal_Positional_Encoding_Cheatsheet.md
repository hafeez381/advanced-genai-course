---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-2.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding]] · ← [[Lecture_01_Position_and_Ordering_Cheatsheet]] · → [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE_Cheatsheet]]
%% nav:end %%

# Lecture 2 — Sinusoidal Positional Encoding (Cheatsheet)

*Final-exam review sheet for [[Lecture_02_Sinusoidal_Positional_Encoding|Lecture 2]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- [[#1. From Square Waves to Sine Waves|1. From Square Waves to Sine Waves]]
- [[#2. Building a Multi-Frequency Sinusoidal Encoding|2. Building a Multi-Frequency Sinusoidal Encoding]]
- [[#3. The Sinusoidal Positional Encoding Formula|3. The Sinusoidal Positional Encoding Formula]]
- [[#4. Choosing the Frequencies|4. Choosing the Frequencies]]
- [[#5. Why Is the Base 10,000?|5. Why Is the Base 10,000?]]
- [[#6. Visualizing the Encoding|6. Visualizing the Encoding]]
- [[#7. The Wave Vocabulary|7. The Wave Vocabulary]]
- [[#8. Why Both Sine and Cosine?|8. Why Both Sine and Cosine?]]

## Concept Map

![[CS5326_L02_concept_map.svg|850]]

*Replaces binary's square waves with sine waves and answers three questions: the sin/cos pair formula, geometric frequency choice and base 10,000, and why both sine and cosine are needed for linear shifts.*

---

## 1. From Square Waves to Sine Waves
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#1. From Square Waves to Sine Waves|§1]]*

- The **sine wave** is the smoothest periodic function (cosine is the same wave shifted in phase): nearby positions always produce nearby values, fixing binary's carry jumps.
- Sine spans $[-1, 1]$, matching token embedding scale while keeping binary's multi-frequency vector structure.

---

## 2. Building a Multi-Frequency Sinusoidal Encoding
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#2. Building a Multi-Frequency Sinusoidal Encoding|§2]]*

$$(\vec p_{\text{pos}})_r = \sin(\text{pos}\cdot\omega_r),\qquad e^{jx} = \cos x + j\sin x$$

$\vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ positional encoding (PE) vector at integer $\text{pos} \in \{0, 1, 2, \dots\}$ ($d_{\text{model}}$ even), $r \in \{0, \dots, d_{\text{model}} - 1\}$ single dimension index, $\omega_r > 0$ angular frequency (radians per token), $x \in \mathbb{R}$, $j$ imaginary unit ($j^2 = -1$).

- Fast dimensions act like binary's least significant bit (LSB) and slow dimensions like the most significant bit (MSB).
- By **Euler's formula** $e^{jx} = \cos x + j\sin x$, cosine and sine are the horizontal and vertical shadows of one rotating point on the unit circle, not two independent features.

---

## 3. The Sinusoidal Positional Encoding Formula
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#3. The Sinusoidal Positional Encoding Formula|§3]]*

### 3.1 The formula and the sin/cos pair

$$(\vec p_{\text{pos}})_{2i} = \sin\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right),\qquad (\vec p_{\text{pos}})_{2i+1} = \cos\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right)$$

$$(\vec p_{\text{pos}})_{2i+1} + j\,(\vec p_{\text{pos}})_{2i} = e^{j\theta_i(\text{pos})},\qquad \theta_i(\text{pos}) = \frac{\text{pos}}{10000^{2i/d_{\text{model}}}}$$

$\vec p : \mathbb{Z}_{\ge 0} \to [-1, 1]^{d_{\text{model}}}$, $i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$ pair index (even dims get sine, odd dims get cosine), $\theta_i(\text{pos})$ angle in radians; the swapped order reflects Transformer storing $(\sin, \cos)$ vs Euler's $(\cos, \sin)$.

- At $\text{pos} = 0$ the even dims are $\sin 0 = 0$ and the odd dims are $\cos 0 = 1$, so half the embedding's features are shifted by $+1$, not left unchanged.

### 3.2 What the denominator does

- Denominator $10000^{2i/d_{\text{model}}}$ controls each pair's wavelength: low-$i$ pairs oscillate rapidly (fine local differences), high-$i$ pairs oscillate slowly (long-range differences), giving a smooth fast-to-slow spectrum and a unique fingerprint per position.
- Payoff ([[#8. Why Both Sine and Cosine?|§8]]): $\vec p_{\text{pos}+k}$ is a fixed linear rotation of $\vec p_{\text{pos}}$, making relative position learnable by attention.

### 3.3 The encoding in the embedding pipeline

- The PE vector is added elementwise to the token embedding: $\vec x_{\text{pos}} + \vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$, taking a vertical slice across the frequency stack at $\text{pos}$.

---

## 4. Choosing the Frequencies
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies|§4]]*

$$\omega_i = \frac{1}{10000^{2i/d_{\text{model}}}},\qquad \frac{\omega_{i+1}}{\omega_i} = 10000^{-2/d_{\text{model}}},\qquad i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$$

- High frequencies separate neighbors sharply; low frequencies carry long-range position without repeating.
- Frequencies decrease **geometrically** (continuous analogue of bit-period doubling), from $\omega_0 = 1\text{ rad/token}$ down to $\omega_{d_{\text{model}}/2-1} = 10000^{-(d_{\text{model}}-2)/d_{\text{model}}}$ (approaching $1/10000\text{ rad/token}$).
- Example (cycles over $[0, 100]$): $\sin(x) \approx 15.9$ (cycle $2\pi$), $\sin(x/10) \approx 1.59$ (cycle $20\pi \approx 63$), $\sin(x/50) \approx 0.32$, $\sin(x/100) \approx 0.16$ (under one cycle; neighbors look identical).
- Common error: a collision in the fastest pair does not make two positions identical; the full PE vectors stay distinct, because slower-oscillating pairs still differ across the geometric frequency spectrum.

---

## 5. Why Is the Base 10,000?
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#5. Why Is the Base 10,000?|§5]]*

$$\lambda_{\max} \approx 2\pi B$$

$B > 1$ is the base (a constant, not a frequency). The slowest pair has divisor $\tau \approx B$ (positions per radian; $\tau_i$ and the wavelength $\lambda_i = 2\pi\tau_i$ are defined in [[#6.2 Wavelengths across dimension pairs|§6.2]]), so it is roughly $\sin(\text{pos}/B)$ with angular frequency $\omega_{\min} \approx 1/B$ rad/token; it repeats when $\text{pos}/B = 2\pi$, i.e. its wavelength is $\lambda_{\max} \approx 2\pi B$ positions.

| Base $B$ | Slowest wave repeats after $\approx$ | Effect across spectrum |
|---|---|---|
| $100$ | $628$ positions | Too small: even slowest dims oscillate, so far-apart positions can collide |
| $10{,}000$ | $62{,}832$ positions | Goldilocks: no repetition within typical context, full useful spectrum |
| $10^8$ | $628$ million positions | Too large: most dims are flat at $0$ and carry no information |

- Pair $i = 0$ (dimension 0) is **always fast** regardless of $B$, because $B^0 = 1$ (so $\omega_0 = 1\text{ rad/token}$ and $\lambda_0 = 2\pi \approx 6.3$).
- Example ($d_{\text{model}} = 256$, $B = 10{,}000$, positions $0$–$1{,}000$): $i = 0$ fast; $i = 64$ has $\approx 1.6$ cycles; $i = 96$ has $< 1$ cycle (smooth rise separating $100$ from $800$); $i = 127$ is nearly flat ($\sin(1000/9306) \approx 0.11$).
- The last pair $i = d_{\text{model}}/2 - 1$ has $\tau = B^{(d_{\text{model}}-2)/d_{\text{model}}} < B$, because the index stops at $d_{\text{model}}/2 - 1$; $\tau$ approaches $B$ only in the limit.

---

## 6. Visualizing the Encoding
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#6. Visualizing the Encoding|§6]]*

### 6.1 The positional encoding heatmap

- Rows = position, columns = dimension: fast checkerboard on the left (separates neighbors), widening stripes moving right (long-range), near-uniform bars on the far right; every row has a unique fingerprint from the combination of fast, medium, and slow waves.

### 6.2 Wavelengths across dimension pairs

$$\tau_i = 10000^{2i/d_{\text{model}}},\qquad \lambda_i = 2\pi\tau_i$$

$\tau_i$ divisor in **positions per radian** (not wavelength); $\lambda_i$ wavelength in **positions per cycle** ($1$ step adds $1/\tau_i$ rad, a cycle is $2\pi$ rad).

- Example ($d_{\text{model}} = 512$, $i \in \{0, \dots, 255\}$): $i = 0 \implies \tau_0 = 1.00,\ \lambda_0 \approx 6.3$; $i = 128 \implies \tau_{128} = 100,\ \lambda_{128} \approx 628$; $i = 200 \implies \tau_{200} \approx 1{,}334,\ \lambda_{200} \approx 8{,}379$; $i = 253 \implies \tau_{253} \approx 8{,}977,\ \lambda_{253} \approx 56{,}403$; $i = 255 \implies \tau_{255} = 10000^{510/512} \approx 9{,}647,\ \lambda_{255} \approx 60{,}611$ (approaching $2\pi \cdot 10000 \approx 62{,}832$).

---

## 7. The Wave Vocabulary
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#7. The Wave Vocabulary|§7]]*

$$\omega = 2\pi f,\qquad f = \frac{1}{T},\qquad T = \frac{2\pi}{\omega},\qquad \cos(\omega x) = \sin\!\left(\omega x + \frac{\pi}{2}\right)$$

- A **radian** is arc length / radius (full circle $= 2\pi$), making $\frac{d}{dx}\sin x = \cos x$ with no conversion constant.
- For PE: $\omega_i = 1/\tau_i$ (angular frequency, rad/token), $f_i = 1/(2\pi\tau_i)$ (frequency, cycles/token), $\lambda_i = T_i = 2\pi\tau_i$ (wavelength/period, tokens/cycle), $\tau_i = 1/\omega_i$ (tokens/rad). Example at $i = 0$: $\omega_0 = 1\text{ rad/token}$, $f_0 \approx 0.16\text{ cycles/token}$, $\lambda_0 \approx 6.3\text{ tokens/cycle}$.
- **Phase / quadrature pair:** $\cos(\omega x) = \sin(\omega x + \pi/2)$ samples the same wave a quarter cycle apart, enabling fixed linear rotations.

---

## 8. Why Both Sine and Cosine?
*Full notes: [[Lecture_02_Sinusoidal_Positional_Encoding#8. Why Both Sine and Cosine?|§8]]*

### 8.1 Linear transformability

- Goal: $\vec p_{\text{pos}+k} = M_k\,\vec p_{\text{pos}}$ where $M_k$ depends **only on offset $k \in \mathbb{Z}$**, not on $\text{pos}$, so linear projections $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ can learn relative position.

### 8.2 The rotation matrix

$$\vec p_{\text{pos}+k} = M_k\,\vec p_{\text{pos}},\qquad M_k = \begin{bmatrix}\cos(k\omega) & \sin(k\omega)\\ -\sin(k\omega) & \cos(k\omega)\end{bmatrix} \in \mathbb{R}^{2\times 2}$$

$\vec p_{\text{pos}} = (\sin(\text{pos}\,\omega), \cos(\text{pos}\,\omega))^\top \in \mathbb{R}^2$, $\omega > 0$ pair angular frequency; $M_k$ is orthogonal ($M_k^\top M_k = I_2$, $\det M_k = 1$). Across all $d_{\text{model}}/2$ pairs, the full shift matrix is block-diagonal $\operatorname{diag}(M_k^{(0)}, \dots, M_k^{(d_{\text{model}}/2-1)}) \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$.

- Derivation skeleton (angles $\alpha = \text{pos}\,\omega$, $\beta = k\omega$; not the base $B$ of [[#5. Why Is the Base 10,000?|§5]]):

$$
\begin{aligned}
\sin((\text{pos}+k)\omega) &= \sin(\text{pos}\,\omega)\cos(k\omega) + \cos(\text{pos}\,\omega)\sin(k\omega) &&\text{sine angle addition}\\
\cos((\text{pos}+k)\omega) &= -\sin(\text{pos}\,\omega)\sin(k\omega) + \cos(\text{pos}\,\omega)\cos(k\omega) &&\text{cosine angle addition}\\
\begin{bmatrix}\sin((\text{pos}+k)\omega)\\ \cos((\text{pos}+k)\omega)\end{bmatrix} &= \begin{bmatrix}\cos(k\omega) & \sin(k\omega)\\ -\sin(k\omega) & \cos(k\omega)\end{bmatrix}\begin{bmatrix}\sin(\text{pos}\,\omega)\\ \cos(\text{pos}\,\omega)\end{bmatrix} &&\text{factor } M_k \text{ independent of pos}
\end{aligned}
$$

### 8.3 Why sine alone cannot do this

$$\sin^2\phi + \cos^2\phi = 1 \implies \cos\phi = \pm\sqrt{1 - \sin^2\phi}$$

- Expanding $\sin((\text{pos}+k)\omega)$ requires $\cos(\text{pos}\,\omega)$; recovering it from $\sin\phi$ is both **sign-ambiguous** ($\pm$) and **nonlinear** (cannot be absorbed by $W_Q, W_K$).
- Example: $30^\circ$ ($\pi/6\text{ rad}$) and $150^\circ$ ($5\pi/6\text{ rad}$) both give $\sin\phi = 0.5$ (one sine value maps to two opposite-moving phases on the circle) with $\cos\phi = \pm\sqrt{3}/2 \approx \pm 0.87$, and move in opposite directions when shifted.
- **Corollary:** sinusoidal PE has $d_{\text{model}}/2$ sin/cos **pairs** sharing one $\omega_i$ each, not $d_{\text{model}}$ independent frequencies (each pair is one point on the unit circle, needed for the linear rotation $M_k$); adding PE to embeddings later entangles position with content, motivating Rotary Positional Embedding (RoPE).

---

## Asked Before

| Quiz, Q | What it asked | Answer | Where |
|---|---|---|---|
| Quiz 2, Q1 | Why pair sine and cosine for each frequency instead of sine alone? | Allows $\vec p_{\text{pos}+k}$ to be computed as a fixed linear rotation of $\vec p_{\text{pos}}$ for any offset $k$ | [[#8.1 Linear transformability\|§8.1]], [[#8.2 The rotation matrix\|§8.2]] |
| Quiz 2, Q3 | With additive $\vec x_i + \vec p_i$, can two distinct pairs $(t_1, p_1) \ne (t_2, p_2)$ give the exact same vector? | Yes, if the difference between the two token embeddings equals the difference between their positional encodings | [[#3.3 The encoding in the embedding pipeline\|§3.3]] |
| Quiz 2, Q4 | If $p_1, p_2$ match in the fastest sinusoidal pair, are their full PE vectors identical? | No, slower-oscillating pairs generally differ, keeping the full vectors distinct | [[#3.2 What the denominator does\|§3.2]], [[#6.1 The positional encoding heatmap\|§6.1]] |
| Quiz 2, Q5 | At $\text{pos} = 0$, even dims are $\sin 0 = 0$; what happens to odd dims? | $(\vec p_0)_{2i+1} = \cos 0 = 1$ across all odd dims, shifting half the embedding features by $+1$ | [[#3.1 The formula and the sin/cos pair\|§3.1]] |
| Quiz 2, Q6 | With geometrically spread frequencies, do two different positions in a typical window get identical full PE vectors? | No, multiple distinct wavelengths keep full positional vectors unique | [[#4. Choosing the Frequencies\|§4]], [[#5. Why Is the Base 10,000?\|§5]] |

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| General multi-frequency form | $(\vec p_{\text{pos}})_r = \sin(\text{pos}\,\omega_r)$, $\vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ | [[#2. Building a Multi-Frequency Sinusoidal Encoding\|§2]], [[Lecture_02_Sinusoidal_Positional_Encoding#2. Building a Multi-Frequency Sinusoidal Encoding\|full §2]] |
| Euler's formula | $e^{jx} = \cos x + j\sin x$ ($x \in \mathbb{R}$, $j^2 = -1$) | [[#2. Building a Multi-Frequency Sinusoidal Encoding\|§2]], [[Lecture_02_Sinusoidal_Positional_Encoding#2. Building a Multi-Frequency Sinusoidal Encoding\|full §2]] |
| Sinusoidal PE | $(\vec p_{\text{pos}})_{2i} = \sin(\text{pos}/10000^{2i/d_{\text{model}}})$, $(\vec p_{\text{pos}})_{2i+1} = \cos(\cdot)$, $i \in \{0, \dots, d_{\text{model}}/2 - 1\}$ | [[#3.1 The formula and the sin/cos pair\|§3.1]], [[Lecture_02_Sinusoidal_Positional_Encoding#3.1 The formula and the sin/cos pair\|full §3.1]] |
| Pair on unit circle | $(\vec p_{\text{pos}})_{2i+1} + j\,(\vec p_{\text{pos}})_{2i} = e^{j\theta_i(\text{pos})}$, $\theta_i(\text{pos}) = \text{pos}/10000^{2i/d_{\text{model}}}$ | [[#3.1 The formula and the sin/cos pair\|§3.1]], [[Lecture_02_Sinusoidal_Positional_Encoding#3.1 The formula and the sin/cos pair\|full §3.1]] |
| Pair angular frequency | $\omega_i = 1/10000^{2i/d_{\text{model}}}$ (rad/token), ratio $\omega_{i+1}/\omega_i = 10000^{-2/d_{\text{model}}}$ | [[#4. Choosing the Frequencies\|§4]], [[Lecture_02_Sinusoidal_Positional_Encoding#4. Choosing the Frequencies\|full §4]] |
| Slowest wavelength | $\lambda_{\max} \approx 2\pi B$ | [[#5. Why Is the Base 10,000?\|§5]], [[Lecture_02_Sinusoidal_Positional_Encoding#5. Why Is the Base 10,000?\|full §5]] |
| Divisor and wavelength | $\tau_i = 10000^{2i/d_{\text{model}}}$ (positions/rad); $\lambda_i = 2\pi\tau_i$ (positions/cycle) | [[#6.2 Wavelengths across dimension pairs\|§6.2]], [[Lecture_02_Sinusoidal_Positional_Encoding#6.2 Wavelengths across dimension pairs\|full §6.2]] |
| Wave relations | $\omega = 2\pi f$, $f = 1/T$, $T = 2\pi/\omega$ | [[#7. The Wave Vocabulary\|§7]], [[Lecture_02_Sinusoidal_Positional_Encoding#7. The Wave Vocabulary\|full §7]] |
| Quadrature phase | $\cos(\omega x) = \sin(\omega x + \pi/2)$ | [[#7. The Wave Vocabulary\|§7]], [[Lecture_02_Sinusoidal_Positional_Encoding#7. The Wave Vocabulary\|full §7]] |
| Angle addition | $\sin(\alpha+\beta) = \sin\alpha\cos\beta + \cos\alpha\sin\beta$; $\cos(\alpha+\beta) = \cos\alpha\cos\beta - \sin\alpha\sin\beta$ | [[#8.2 The rotation matrix\|§8.2]], [[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix\|full §8.2]] |
| Linear shift rotation | $\vec p_{\text{pos}+k} = M_k\,\vec p_{\text{pos}}$, $M_k = \begin{bmatrix}\cos(k\omega) & \sin(k\omega)\\ -\sin(k\omega) & \cos(k\omega)\end{bmatrix} \in \mathbb{R}^{2\times 2}$ | [[#8.2 The rotation matrix\|§8.2]], [[Lecture_02_Sinusoidal_Positional_Encoding#8.2 The rotation matrix\|full §8.2]] |
| Sine sign ambiguity | $\cos\phi = \pm\sqrt{1 - \sin^2\phi}$ | [[#8.3 Why sine alone cannot do this\|§8.3]], [[Lecture_02_Sinusoidal_Positional_Encoding#8.3 Why sine alone cannot do this\|full §8.3]] |

---

## Summary

- **From square waves to multi-frequency sines ([[#1. From Square Waves to Sine Waves|§1]], [[#2. Building a Multi-Frequency Sinusoidal Encoding|§2]])**
  - Sine waves keep binary's multi-frequency vector structure while being smooth and bounded in $[-1, 1]$.
  - Fast dimensions act as LSB, slow as MSB; Euler's formula $e^{jx} = \cos x + j\sin x$ pairs cosine and sine as two shadows of one rotating point.
- **Sinusoidal formula and pipeline ([[#3. The Sinusoidal Positional Encoding Formula|§3]])**
  - Even dimensions take $\sin(\text{pos}/10000^{2i/d_{\text{model}}})$ and odd dimensions take $\cos(\cdot)$, forming $d_{\text{model}}/2$ unit-circle pairs added elementwise to token embeddings ($\vec x_{\text{pos}} + \vec p_{\text{pos}}$).
- **Frequencies and base 10,000 ([[#4. Choosing the Frequencies|§4]], [[#5. Why Is the Base 10,000?|§5]])**
  - Frequencies $\omega_i = 10000^{-2i/d_{\text{model}}}$ decrease geometrically from $1$ toward $10^{-4}\text{ rad/token}$; pair $i = 0$ is always fast since $B^0 = 1$.
  - Slowest wave has wavelength $\lambda_{\max} \approx 2\pi B$ positions: $B = 100$ collides after $\approx 628$, $B = 10^8$ leaves most dims flat, and $B = 10{,}000$ repeats at $\approx 62{,}832$.
- **Visualizing and wave vocabulary ([[#6. Visualizing the Encoding|§6]], [[#7. The Wave Vocabulary|§7]])**
  - $\tau_i = 10000^{2i/d_{\text{model}}}$ is positions per radian and $\lambda_i = 2\pi\tau_i$ is wavelength ($\approx 6.3, 628, 60{,}611$ at $i = 0, 128, 255$ for $d_{\text{model}} = 512$); $\omega = 2\pi f = 2\pi/T$, and sin/cos form a quarter-cycle quadrature pair.
- **Why both sine and cosine ([[#8. Why Both Sine and Cosine?|§8]])**
  - Angle-addition identities give $\vec p_{\text{pos}+k} = M_k\,\vec p_{\text{pos}}$ with a $\text{pos}$-independent $2\times 2$ orthogonal rotation $M_k$, which linear $W_Q, W_K$ can exploit for relative position.
  - Sine alone fails because $\cos\phi = \pm\sqrt{1 - \sin^2\phi}$ is nonlinear and sign-ambiguous ($30^\circ$ vs $150^\circ$ both have $\sin\phi = 0.5$ and shift oppositely).
