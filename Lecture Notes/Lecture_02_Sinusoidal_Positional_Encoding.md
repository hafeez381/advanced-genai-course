---
type: lecture
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[001-PositionAndOrdering-2.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_01_Position_and_Ordering]] · [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE]] → · Cheatsheet: [[Lecture_02_Sinusoidal_Positional_Encoding_Cheatsheet]]
Concepts: [[Sinusoidal Positional Encoding]]
%% nav:end %%

> [!info] Study time: about 45 min
> Reading about 30 min and taking notes about 15 min. Estimated from the note's length (2,588 words) read at 100 words per minute (maths-heavy: 78 formulas per 1,000 words), plus note-taking at 60% of the reading time. Blank-page recall and practice questions are extra.

# Sinusoidal Positional Encoding (CS5326 — Advanced GenAI and Agents, Lecture 2)

*[[Lecture_01_Position_and_Ordering#4.5 The discontinuity problem and the bridge to smooth encodings|Lecture 1]] ended with binary encoding ([[Lecture_01_Position_and_Ordering#4.3 Attempt 3 — binary encoding vectors|Lecture 1 §4.3]]): right **structure** (stacked waves at geometrically decreasing frequencies, one vector per position), wrong **waveform** (square waves that jump at carries). This lecture keeps the structure and swaps the waveform.*

## Topic Inventory

- [[#1. From Square Waves to Sine Waves|1. From Square Waves to Sine Waves]]
- [[#2. Building a Multi-Frequency Sinusoidal Encoding|2. Building a Multi-Frequency Sinusoidal Encoding]]
- [[#3. The Sinusoidal Positional Encoding Formula|3. The Sinusoidal Positional Encoding Formula]]
  - [[#3.1 The formula and the sin/cos pair|3.1 The formula and the sin/cos pair]]
  - [[#3.2 What the denominator does|3.2 What the denominator does]]
  - [[#3.3 The encoding in the embedding pipeline|3.3 The encoding in the embedding pipeline]]
- [[#4. Choosing the Frequencies|4. Choosing the Frequencies]]
- [[#5. Why Is the Base 10,000?|5. Why Is the Base 10,000?]]
- [[#6. Visualizing the Encoding|6. Visualizing the Encoding]]
  - [[#6.1 The positional encoding heatmap|6.1 The positional encoding heatmap]]
  - [[#6.2 Wavelengths across dimension pairs|6.2 Wavelengths across dimension pairs]]
- [[#7. The Wave Vocabulary|7. The Wave Vocabulary]]
- [[#8. Why Both Sine and Cosine?|8. Why Both Sine and Cosine?]]
  - [[#8.1 Linear transformability|8.1 Linear transformability]]
  - [[#8.2 The rotation matrix|8.2 The rotation matrix]]
  - [[#8.3 Why sine alone cannot do this|8.3 Why sine alone cannot do this]]

---

## Concept Map

![[02 - Attachments/CS5326_L02_concept_map.svg|850]]

*The map is a question tree. The lecture swaps binary's square waves for sine waves ([[#1. From Square Waves to Sine Waves|§1]]), stacks them at many frequencies and poses three questions ([[#2. Building a Multi-Frequency Sinusoidal Encoding|§2]]). Each question has its own answer: how the scheme works ([[#3. The Sinusoidal Positional Encoding Formula|§3]]), how the frequencies are chosen ([[#4. Choosing the Frequencies|§4]], [[#5. Why Is the Base 10,000?|§5]]), and why both sine and cosine are needed ([[#8. Why Both Sine and Cosine?|§8]]). The tools for reading the encoding ([[#6. Visualizing the Encoding|§6]], [[#7. The Wave Vocabulary|§7]]) serve the first two answers, and the last answer motivates the [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#1. How Sinusoidal Encoding Enters the Model|next lecture]].*

**The lecture in one walk-through.**

1. Binary encoding had the right structure but the wrong waveform, so the lecture replaces the square wave by the smoothest periodic function, the sine, which keeps nearby positions near each other and spans $[-1,1]$ like the embeddings ([[#1. From Square Waves to Sine Waves|§1]]).
2. Stacking sines at different frequencies, $(\vec p_{\text{pos}})_r=\sin(\text{pos}\cdot\omega_r)$, makes fast dimensions play the least significant bit and slow ones the most significant bit; this leaves three questions (how it works, how to choose the frequencies, and whether sine is enough), and Euler's formula $e^{jx}=\cos x+j\sin x$ (with $j^2=-1$) is the background for the third ([[#2. Building a Multi-Frequency Sinusoidal Encoding|§2]]).
3. First answer: even dimensions get $\sin(\text{pos}/10000^{2i/d_{\text{model}}})$ and odd ones the matching cosine, so dimensions $2i$ and $2i+1$ form one point $e^{j\theta_i}$ on the unit circle, and the denominator sets a smooth fast-to-slow spectrum ([[#3. The Sinusoidal Positional Encoding Formula|§3]]).
4. Second answer: the pair frequencies $\omega_i=1/10000^{2i/d_{\text{model}}}$ run from $\omega_0=1$ down toward $10^{-4}$ across $i\in\{0,\dots,d_{\text{model}}/2-1\}$, the geometric analogue of bit-period doubling ([[#4. Choosing the Frequencies|§4]]).
5. The base $B$ sets when the slowest wave repeats, at $\text{pos}\approx2\pi B$: about 628 positions for $B=100$, about 62,832 for $B=10{,}000$, and nearly flat dimensions for $B=10^8$, so 10,000 is the middle choice ([[#5. Why Is the Base 10,000?|§5]]).
6. To read the encoding, the heatmap shows a unique fingerprint per position, the divisor $\tau_i=10000^{2i/512}$ is positions per radian and the wavelength is $\lambda_i=2\pi\tau_i$ (about 6.3, 628 and 60,611 positions at $i=0,128,255$), and the wave vocabulary relates $\omega=2\pi f$, $f=1/T$ ([[#6. Visualizing the Encoding|§6]], [[#7. The Wave Vocabulary|§7]]).
7. Third answer: we want $\vec p_{\text{pos}+k}=M_k\,\vec p_{\text{pos}}$ with $M_k$ independent of $\text{pos}$, and the angle-addition identities give exactly this, with $M_k$ a $2\times 2$ rotation by $k\omega$ on each pair ([[#8. Why Both Sine and Cosine?|§8]], [[#8.2 The rotation matrix|§8.2]]).
8. Sine alone cannot do it, because recovering the cosine needs $\cos\phi=\pm\sqrt{1-\sin^2\phi}$ and $30^\circ$ and $150^\circ$ give the same sine but shift in opposite directions; so the encoding is $d_{\text{model}}/2$ sine and cosine pairs, and the [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#1. How Sinusoidal Encoding Enters the Model|next lecture]] asks how it behaves once added to the embeddings ([[#8.3 Why sine alone cannot do this|§8.3]]).

---

## 1. From Square Waves to Sine Waves

==The smoothest periodic function is the **sine wave**== (cosine is the same wave at a different phase). It rises and falls continuously, so <mark style="background: #FFF3A3A6;font-weight: bold;">two positions that are near each other will always produce sine values that are near each other.</mark>

![[02 - Attachments/Pasted image 20260908154529.png]]
*Square vs. sine at the same frequency: same period, same rate. The only difference is how they get from low to high: the square wave jumps, the sine moves smoothly. ==The sine also spans $[-1, 1]$, matching embedding scale.==*

---

## 2. Building a Multi-Frequency Sinusoidal Encoding

==Stack sine waves at different frequencies, just as [[Lecture_01_Position_and_Ordering#4.4 The frequency structure hidden inside binary encoding|binary encoding]] stacked bits:==

$$(\vec p_{\text{pos}})_r = \sin(\text{pos}\cdot\omega_r)$$

**Notation used throughout this note.** Every positional encoding is a column vector $\vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ (consistent with [[Lecture_01_Position_and_Ordering#3.5 Why equivariance without position still breaks language understanding|Lecture 1 §3.5]], where $d_{\text{model}}$ is the even embedding width), at integer position $\text{pos} \in \{0, 1, 2, \dots\}$. Its coordinate in dimension $r \in \{0, \dots, d_{\text{model}}-1\}$ is written $(\vec p_{\text{pos}})_r$ (the slides write $PE(\text{pos}, r)$ or $PE_{(\text{pos}, r)}$). Once dimensions are grouped into sine/cosine pairs in [[#3. The Sinusoidal Positional Encoding Formula|§3]], $i \in \{0, \dots, d_{\text{model}}/2 - 1\}$ indexes pairs, $\omega_i > 0$ is pair $i$'s angular frequency (in radians per token), $\theta_i(\text{pos}) = \text{pos}\,\omega_i$ is its angle (in radians), and $j$ denotes the imaginary unit ($j^2 = -1$).

==$(\vec p_{\text{pos}})_r$ is the positional encoding (PE) at position $\text{pos}$ in dimension $r$, and $\omega_r$ is the angular frequency of dimension $r$. Fast dimensions play the LSB (least significant bit) role; slow dimensions play the MSB (most significant bit) role.== This leaves three questions: (1) how does the scheme work, (2) how do we choose the frequencies, (3) is sine enough, or do we need cosine?

==**Background: Euler's formula.**== For any real angle $x \in \mathbb{R}$,

$$e^{jx} = \cos x + j\sin x$$

*Notation made precise:* the Euler slide writes $i$ for the imaginary unit and the initial formula writes $i$ for a single dimension; here $r$ indexes single dimensions and $j$ is the imaginary unit ($j^2 = -1$) so that $i$ stays reserved for dimension pairs from [[#3.1 The formula and the sin/cos pair|§3.1]] onward.

![[02 - Attachments/L02_slide3.png|600]]

*"The two shadows": $e^{jx}$ is where you are on the unit circle; $je^{jx}$ is your velocity, a quarter turn ahead with length 1, so elapsed time $x$ equals the angle. Growth perpendicular to your position is circular. ==Cosine and sine are the **horizontal and vertical shadows of one rotating point**, not two independent features.== [[#8. Why Both Sine and Cosine?|§8]] builds on this.*

---

## 3. The Sinusoidal Positional Encoding Formula

### 3.1 The formula and the sin/cos pair

$$(\vec p_{\text{pos}})_{2i} = \sin\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right),\qquad (\vec p_{\text{pos}})_{2i+1} = \cos\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right)$$

for $\text{pos} \in \{0, 1, 2, \dots\}$ and $i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$, defining $\vec p : \mathbb{Z}_{\ge 0} \to [-1, 1]^{d_{\text{model}}}$. ==$\text{pos}$ is the token position; $d_{\text{model}}$ is the even embedding size (e.g. 512); $i$ indexes **pairs**, with even dimensions getting sine and odd dimensions cosine.==

==Dimensions $2i$ and $2i+1$ are **one point on the unit circle**, not two independent features. With $\theta_i(\text{pos}) = \text{pos}/10000^{2i/d_{\text{model}}}$, Euler's formula gives==

$$(\vec p_{\text{pos}})_{2i+1} + j\,(\vec p_{\text{pos}})_{2i} = e^{j\theta_i(\text{pos})}$$

==The order looks swapped only because the Transformer stores $(\sin, \cos)$ while Euler writes $(\cos, \sin)$.==

### 3.2 What the denominator does

<mark style="background: #FFF3A3A6;">Low-index dimensions oscillate rapidly, capturing fine-grained local position differences; high-index dimensions oscillate slowly, capturing long-range position differences. The mechanism is the denominator </mark>==$10000^{2i/d_{\text{model}}}$==, <mark style="background: #FFF3A3A6;">which controls the wavelength (time period) of each sinusoid.</mark>

==As $i$ grows the denominator grows exponentially, giving a smooth fast-to-slow spectrum and a unique fingerprint per position.== The real payoff (proved in [[#8. Why Both Sine and Cosine?|§8]]): ==$\vec p_{\text{pos}+k}$ is a **fixed linear (rotation) function of $\vec p_{\text{pos}}$**, which makes relative position learnable by attention.==

### 3.3 The encoding in the embedding pipeline

![[02 - Attachments/Pasted image 20260914152754.png]]
*StatQuest (a statistics YouTube channel): a one-hot token passes through an embeddings lookup to give $\vec x_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$, and we add, per dimension, the value of a stack of alternating sine and cosine waves of decreasing frequency sampled at the token's position ($\vec x_{\text{pos}} + \vec p_{\text{pos}}$). As the position advances, the sample point slides right along every wave: fast waves change a lot, slow ones barely move. A token's positional encoding is a vertical slice through the stack.*

---

## 4. Choosing the Frequencies

==We need **high** frequencies to separate neighbours sharply and **low** ones to carry long-range information without repeating:==

$$\omega_i = \frac{1}{10000^{2i/d_{\text{model}}}},\qquad i \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$$

*Notation made precise:* the slide writes $d$ for the embedding width and evaluates the slowest frequency at $i = d/2$; here we write $d_{\text{model}}$ (consistent with [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]]) and note that the last valid pair is $i = d_{\text{model}}/2 - 1$, whose frequency approaches the limiting value $1/10000$.

- ==$i = 0$: $\omega_0 = 1\text{ rad/token}$, changes every position (the **fast bit**).==
- ==$i = d_{\text{model}}/2 - 1$: $\omega_{d_{\text{model}}/2-1} = 10000^{-(d_{\text{model}}-2)/d_{\text{model}}}$ (approaching $1/10000\text{ rad/token}$ at the $i = d_{\text{model}}/2$ limit), barely moves over thousands of positions (the **slow bit**).==
- ==In between, frequencies decrease **geometrically** with constant ratio $\omega_{i+1}/\omega_i = 10000^{-2/d_{\text{model}}}$, the continuous analogue of bit-period doubling.==

==Dividing $x$ by a constant stretches the wave by that factor:==

| Wave | Cycles over [0, 100] | Behaviour |
|---|---|---|
| $\sin(x)$ | ==≈ 15.9== | ==Baseline, cycle every $2\pi$== |
| $\sin(x/10)$ | ==≈ 1.59== | ==Cycle $20\pi \approx 63$ positions== |
| $\sin(x/50)$ | ≈ 0.32 | Gentle curve |
| $\sin(x/100)$ | ==≈ 0.16== | ==Under one cycle; neighbours look identical== |

![[02 - Attachments/Pasted image 20260914153440.png|448]]
![[02 - Attachments/Pasted image 20260914153507.png|446]]
![[02 - Attachments/Pasted image 20260914153522.png|444]]
![[02 - Attachments/Pasted image 20260914153534.png|440]]
![[02 - Attachments/Pasted image 20260914153840.png|474]]
*The four waves individually and overlaid on [0, 100]: binary's stack of square waves, made smooth. Each wave tells the model something different about position, and the base 10000 controls the whole spectrum.*

---

## 5. Why Is the Base 10,000?

==The slowest dimension is roughly $\sin(\text{pos}/B)$ (for base $B > 1$), which repeats when $\text{pos}/B = 2\pi$:==

$$\boxed{\text{pos} \approx 2\pi B}$$

| Base $B$ | Slowest wave repeats after $\approx$ |
|---|---|
| ==100== | ==628 positions== |
| ==10,000== | ==62,832 positions== |
| ==100 million== | ==628 million positions== |

![[02 - Attachments/Pasted image 20260914154005.png]]
*$\sin(\text{pos}/B^{2i/256})$ ($d_{\text{model}} = 256$, 128 pairs) for bases 100, 10,000, and $10^8$ (rows) at pair indices $i = 0, 64, 96, 127$ (labelled "dim" on the slide; even dimensions $0, 128, 192, 254$), over positions 0 to 1,000 (the slide plots 0 to 1,000, giving about $1.59$ cycles at $i=64$ and $\sin(1000/9306) \approx 0.11$ at $i=127$ for $B=10{,}000$).*

| | pair $i = 0$ | pair $i = 64$ | pair $i = 96$ | pair $i = 127$ |
|---|---|---|---|---|
| **$B = 100$** | fast | many cycles | many cycles | several cycles in 1,000 positions |
| **$B = 10{,}000$** | fast | $\approx 1.6$ cycles (slide: $\approx 2$) per 1,000 | $< 1$ cycle, smooth rise (separates 100 from 800) | nearly flat (0 to $\approx 0.11$) |
| **$B = 10^8$** | fast | nearly a straight line | flat at 0 | flat at 0 |

- ==Pair $i = 0$ (dimension 0) is **always fast**, whatever the base, since $B^0 = 1$.==
- ==**Too small (100):** even the slowest dims oscillate, so far-apart positions can collide in every dimension.==
- ==**Too large ($10^8$):** most dims are flat and carry no information.==
- ==**10,000 is the Goldilocks choice:** no repetition within typical context lengths, and a spectrum that is still useful.==

---

## 6. Visualizing the Encoding

### 6.1 The positional encoding heatmap

![[02 - Attachments/Pasted image 20260914154126.png]]
*Lilian Weng: rows = position (0-31), columns = dimension (0-127). Left: rapid checkerboard (fast waves, separate neighbours). Moving right: stripes widen (slow waves, long-range structure). Far right: near-uniform bars. Every **row** has a unique fingerprint; no single dimension identifies a position, but the combination of fast, medium and slow does.*

### 6.2 Wavelengths across dimension pairs

==For $d_{\text{model}} = 512$: $\tau_i = 10000^{2i/512}$, $\lambda_i = 2\pi\tau_i$, for $i \in \{0, \dots, 255\}$.==

| $i$ | $\tau_i$ (positions/rad) | $\lambda_i$ (positions/cycle) | |
|---|---|---|---|
| ==0== | ==1.00== | ==6.3== | "who is next to me" |
| 1 | 1.04 | 6.5 | |
| 2 | 1.07 | 6.8 | |
| 3 | 1.11 | 7.0 | early pairs similar (exponential starts slowly) |
| ==128== | ==100== | ==628== | coarse, long-range |
| 200 | 1,334 | 8,379 | |
| 253 | 8,977 | 56,403 | |
| ==255== | ==9,647== | ==60,611== | $\approx$ linear over realistic lengths |

==A geometric progression from $2\pi \approx 6.28$ to $2\pi\cdot 10000^{510/512} \approx 60{,}611$ (approaching $2\pi\cdot 10000 \approx 62{,}832$).==

> [!warning] Possible source inconsistency
> A later slide repeats this table with $i = 127$ as "halfway" ($\tau = 100$), $\tau_{200} = 1{,}445$, $\tau_{253} = 7{,}880$, and $\tau_{255}$ = "the full 10,000" ($\lambda \approx 62{,}832$). ==The formula gives $\tau_{128} = 100$ exactly and $\tau_{255} = 10000^{510/512} \approx 9{,}647$== (giving $\lambda_{255} = 2\pi\tau_{255} \approx 60{,}611$; the exact table above corrects minor rounding drift in the earlier slide's $\lambda_{200}, \lambda_{253}, \lambda_{255}$). The conclusion ($\approx 6$ to $\approx 60{,}000$ positions per cycle) is the same either way.

![[02 - Attachments/Pasted image 20260914155820.png|525]]
*$\sin(\text{pos}/\tau_i)$ for $i = 0, 1, 3$ (three bunched fast waves) and $i = 127$ (nearly linear).*

==**$\tau_i$ is positions per radian, not the wavelength.** One step forward adds $1/\tau_i$ radians, and a cycle is $2\pi$ radians, so $\lambda_i = 2\pi\tau_i$ positions. Check: $\tau_0 = 1$ gives $\lambda_0 \approx 6.3$.==

---

## 7. The Wave Vocabulary

For $\sin(\omega x + \phi)$, every quantity answers **how fast the angle turns as $x$ advances**. ==A **radian** is arc length / radius: a pure number, with a full circle $= 2\pi$. Radians (unlike the human-chosen 360°) make $\frac{d}{dx}\sin x = \cos x$ with no conversion constant.==

| Symbol | Name | Units | Meaning |
|---|---|---|---|
| ==$\omega$== | ==angular frequency== | ==rad per unit $x$== | radians turned per step |
| ==$f$== | ==frequency== | ==cycles per unit $x$== | cycles per step |
| ==$T$ / $\lambda$== | ==period / wavelength== | ==$x$ per cycle== | distance to repeat (period for time, wavelength for space) |
| ==$\tau$== | ==$1/\omega$== | ==$x$ per radian== | distance to turn one radian |

$$\omega = 2\pi f,\qquad f = 1/T,\qquad T = 2\pi/\omega$$

==For the PE: $\omega_i = 1/\tau_i$, $f_i = 1/(2\pi\tau_i)$, $\lambda_i = 2\pi\tau_i$. At $i = 0$: $\omega_0 = 1\text{ rad/token}$, $f_0 \approx 0.16\text{ cycles/token}$, $\lambda_0 \approx 6.3\text{ tokens/cycle}$.==

==**Phase.** $\cos(\omega x) = \sin(\omega x + \pi/2)$. The sine/cosine pair is one wave sampled a quarter cycle apart (a **quadrature pair**), which is what lets a fixed rotation carry $\vec p_{\text{pos}}$ to $\vec p_{\text{pos}+k}$.==

---

## 8. Why Both Sine and Cosine?

Sine alone already gives a smooth, bounded, unique, multi-frequency encoding. So why does the paper put sine on even dims and cosine on odd ones? ==Because of **linear transformability**.==

### 8.1 Linear transformability

==We want $\vec p_{\text{pos}+k}$ to equal $M_k\,\vec p_{\text{pos}}$ for a matrix $M_k$ that **depends only on the offset $k \in \mathbb{Z}$**, not on $\text{pos}$. Attention's $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ are linear layers, so a fixed-matrix relationship is something attention can learn to use for **relative** position.==

### 8.2 The rotation matrix

Take one pair with angular frequency $\omega > 0$ and column vector $\vec p_{\text{pos}} = \big(\sin(\text{pos}\,\omega),\ \cos(\text{pos}\,\omega)\big)^\top \in \mathbb{R}^2$. *Notation made precise:* the slide writes $\theta$ for the angular frequency here; we write $\omega$ to match [[#4. Choosing the Frequencies|§4]] and [[#7. The Wave Vocabulary|§7]], keeping $\theta_i(\text{pos}) = \text{pos}\,\omega_i$ for the angle in [[#3.1 The formula and the sin/cos pair|§3.1]]. ==Using $\sin(A+B) = \sin A\cos B + \cos A\sin B$ and $\cos(A+B) = \cos A\cos B - \sin A\sin B$ with $A = \text{pos}\,\omega$, $B = k\omega$:==

$$\sin((\text{pos}+k)\omega) = \sin(\text{pos}\,\omega)\cos(k\omega) + \cos(\text{pos}\,\omega)\sin(k\omega)$$
$$\cos((\text{pos}+k)\omega) = \cos(\text{pos}\,\omega)\cos(k\omega) - \sin(\text{pos}\,\omega)\sin(k\omega)$$

==Both are linear in $\big(\sin(\text{pos}\,\omega),\ \cos(\text{pos}\,\omega)\big)^\top$ with coefficients independent of $\text{pos}$:==

$$\boxed{\vec p_{\text{pos}+k} = M_k\,\vec p_{\text{pos}},\qquad M_k = \begin{bmatrix}\cos(k\omega) & \sin(k\omega)\\ -\sin(k\omega) & \cos(k\omega)\end{bmatrix} \in \mathbb{R}^{2\times 2}}$$

==$M_k$ depends only on $k$: it is a 2D orthogonal rotation matrix by angle $k\omega$ ($M_k^\top M_k = I_2$ and $\det M_k = \cos^2(k\omega) + \sin^2(k\omega) = 1$). Shifting position rotates each pair's point on its circle by a fixed angle.== Stacking all $d_{\text{model}}/2$ pairs yields the $d_{\text{model}} \times d_{\text{model}}$ block-diagonal shift matrix $\operatorname{diag}(M_k^{(0)}, \dots, M_k^{(d_{\text{model}}/2-1)})$ acting on the full vector $\vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$.

### 8.3 Why sine alone cannot do this

==With only $\sin(\text{pos}\,\omega)$ stored, the expansion of $\sin((\text{pos}+k)\omega)$ needs $\cos(\text{pos}\,\omega)$, which we don't have.== Could we recover it for an angle $\phi = \text{pos}\,\omega$?

$$\sin^2\phi + \cos^2\phi = 1 \Rightarrow \boxed{\cos\phi = \pm\sqrt{1-\sin^2\phi}}$$

==The $\pm$ is fatal: **one sine value maps to two phases**. $30^\circ$ ($\pi/6\text{ rad}$) and $150^\circ$ ($5\pi/6\text{ rad}$) both give $\sin\phi = 0.5$ (with $\cos\phi = \pm\sqrt{3}/2 \approx \pm 0.87$), and they move in **opposite** directions when shifted. The recovery is also **nonlinear**, so $W_Q, W_K$ couldn't absorb it anyway.==

![[02 - Attachments/Pasted image 20260914160147.png|510]]
*Two points with the same height $\sin\phi = 0.5$ on opposite sides of the circle: one projection loses the phase, two coordinates recover it.*

==**Corollary:** the encoding is $d_{\text{model}}/2$ **pairs** sharing one $\omega_i$ each, not $d_{\text{model}}$ independent frequencies. A pair is one feature (a point on a circle) stored so that it supports linear shifts.==

So far the encoding has been studied in isolation. [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE#2. The Entanglement Problem|Lecture 3]] asks what happens once it is added to the embeddings and passed through $W_Q, W_K$, and finds that this clean rotation structure gets tangled with content, which motivates ==RoPE (rotary positional embedding)==.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| General form | ==$(\vec p_{\text{pos}})_r = \sin(\text{pos}\,\omega_r)$==, $\vec p_{\text{pos}} \in \mathbb{R}^{d_{\text{model}}}$ | [[#2. Building a Multi-Frequency Sinusoidal Encoding\|§2]], [[Lecture_01_Position_and_Ordering#4.4 The frequency structure hidden inside binary encoding\|L1 §4.4]] |
| Euler | ==$e^{jx} = \cos x + j\sin x$== ($x \in \mathbb{R}$, $j^2 = -1$) | [[#2. Building a Multi-Frequency Sinusoidal Encoding\|§2]], [[#3.1 The formula and the sin/cos pair\|§3.1]] |
| Sinusoidal PE | ==$(\vec p_{\text{pos}})_{2i} = \sin(\text{pos}/10000^{2i/d_{\text{model}}})$, $(\vec p_{\text{pos}})_{2i+1} = \cos(\cdot)$==, $i \in \{0,\dots,d_{\text{model}}/2-1\}$ | [[#3.1 The formula and the sin/cos pair\|§3.1]], [[#3.2 What the denominator does\|§3.2]] |
| Pair as complex number | ==$(\vec p_{\text{pos}})_{2i+1} + j\,(\vec p_{\text{pos}})_{2i} = e^{j\theta_i(\text{pos})}$, $\theta_i(\text{pos}) = \text{pos}/10000^{2i/d_{\text{model}}}$== | [[#3.1 The formula and the sin/cos pair\|§3.1]] |
| Frequency | ==$\omega_i = 1/10000^{2i/d_{\text{model}}}$== (rad/token) | [[#4. Choosing the Frequencies\|§4]] |
| Divisor / wavelength | ==$\tau_i = 10000^{2i/d_{\text{model}}}$ (positions/radian); $\lambda_i = 2\pi\tau_i$ (positions/cycle)== | [[#6.2 Wavelengths across dimension pairs\|§6.2]], [[#7. The Wave Vocabulary\|§7]] |
| Slowest repeat | ==$\text{pos} \approx 2\pi B$== | [[#5. Why Is the Base 10,000?\|§5]] |
| Wave relations | ==$\omega = 2\pi f$, $f = 1/T$, $T = 2\pi/\omega$== | [[#7. The Wave Vocabulary\|§7]] |
| Quadrature | ==$\cos(\omega x) = \sin(\omega x + \pi/2)$== | [[#7. The Wave Vocabulary\|§7]] |
| Angle addition | ==$\sin(A+B) = \sin A\cos B + \cos A\sin B$; $\cos(A+B) = \cos A\cos B - \sin A\sin B$== | [[#8.2 The rotation matrix\|§8.2]] |
| Shift matrix | ==$\vec p_{\text{pos}+k} = M_k\,\vec p_{\text{pos}}$, $M_k = \begin{bmatrix}\cos(k\omega) & \sin(k\omega)\\ -\sin(k\omega) & \cos(k\omega)\end{bmatrix} \in \mathbb{R}^{2\times 2}$== | [[#8.1 Linear transformability\|§8.1]], [[#8.2 The rotation matrix\|§8.2]] |
| Sign ambiguity | ==$\cos\phi = \pm\sqrt{1-\sin^2\phi}$== | [[#8.3 Why sine alone cannot do this\|§8.3]] |

---

## Summary

- **From square waves to sine waves ([[#1. From Square Waves to Sine Waves|§1]])**
  - The sine is the smoothest periodic function, so nearby positions get nearby values, and it spans $[-1,1]$ like the embeddings.
  - Binary's structure (one vector, geometrically spaced periods) is kept; only the waveform changes.
- **Multi-frequency encoding ([[#2. Building a Multi-Frequency Sinusoidal Encoding|§2]])**
  - $(\vec p_{\text{pos}})_r=\sin(\text{pos}\cdot\omega_r)$: fast dimensions play the least significant bit, slow ones the most significant bit.
  - Three questions follow: how the scheme works, how to choose the frequencies, and whether sine alone is enough.
  - Euler's formula $e^{jx}=\cos x+j\sin x$ makes cosine and sine two shadows of one rotating point.
- **The formula ([[#3. The Sinusoidal Positional Encoding Formula|§3]])**
  - Even dimensions take $\sin(\text{pos}/10000^{2i/d_{\text{model}}})$ and odd ones the matching cosine, so each pair is one point $e^{j\theta_i(\text{pos})}$ on the unit circle ([[#3.1 The formula and the sin/cos pair|§3.1]]).
  - The denominator sets the wavelength, giving a smooth fast-to-slow spectrum and a unique fingerprint per position ([[#3.2 What the denominator does|§3.2]]).
  - The encoding is added to the token embedding ([[#3.3 The encoding in the embedding pipeline|§3.3]]).
- **Choosing the frequencies ([[#4. Choosing the Frequencies|§4]], [[#5. Why Is the Base 10,000?|§5]])**
  - $\omega_i=1/10000^{2i/d_{\text{model}}}$ runs geometrically from $\omega_0=1$ down toward $10^{-4}$ across $i\in\{0,\dots,d_{\text{model}}/2-1\}$, the continuous analogue of bit-period doubling ([[#4. Choosing the Frequencies|§4]]).
  - The slowest wave repeats at $\text{pos}\approx2\pi B$: about 628 for $B=100$, about 62,832 for $B=10{,}000$, and nearly flat dimensions for $B=10^8$; pair $i=0$ (dimension 0) is fast for any base ([[#5. Why Is the Base 10,000?|§5]]).
- **Reading the encoding ([[#6. Visualizing the Encoding|§6]], [[#7. The Wave Vocabulary|§7]])**
  - The heatmap shows fast checkerboard columns on the left, slow bars on the right, and a unique fingerprint per row ([[#6.1 The positional encoding heatmap|§6.1]]).
  - $\tau_i$ is positions per radian and the wavelength is $\lambda_i=2\pi\tau_i$: about 6.3, 628 and 60,611 positions at $i=0,128,255$ ([[#6.2 Wavelengths across dimension pairs|§6.2]]).
  - $\omega=2\pi f$, $f=1/T$, $T=2\pi/\omega$; cosine is sine shifted by a quarter cycle, a quadrature pair ([[#7. The Wave Vocabulary|§7]]).
- **Why both sine and cosine ([[#8. Why Both Sine and Cosine?|§8]])**
  - A fixed matrix taking $\vec p_{\text{pos}}$ to $\vec p_{\text{pos}+k}$ is something the linear $W_Q,W_K$ can use for relative position ([[#8.1 Linear transformability|§8.1]]).
  - The angle-addition identities give $M_k$, a $2\times 2$ rotation by $k\omega$ on each pair that does not depend on $\text{pos}$ ([[#8.2 The rotation matrix|§8.2]]).
  - Sine alone would need $\cos\phi=\pm\sqrt{1-\sin^2\phi}$, and $30^\circ$ and $150^\circ$ share a sine but shift in opposite directions, so the encoding is $d_{\text{model}}/2$ sine and cosine pairs ([[#8.3 Why sine alone cannot do this|§8.3]]).
