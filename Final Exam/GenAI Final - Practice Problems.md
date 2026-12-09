---
type: study-aid
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
tags:
- course/cs5326
- exam-prep
---

# GenAI Final — Practice Problems

*Worked numerical problems for Lectures 1–9, moved here from the lecture notes on 2026-12-09 when the notes were brought up to the current note format (lecture notes now hold only the professor's own exercises). None of these problems is from the professor's slides; they are practice in the style of the course quizzes. Each problem is collapsed: attempt it on paper with a calculator first, then open it. Highlights are kept from the lecture notes.*

## Lecture 1 — Position and Ordering

*Theory: [[Lecture_01_Position_and_Ordering|Lecture 1]].*

> [!example]- Problem 1 — Scale problem
> **Problem 1 — Scale problem.** ==$e = (0.42, -0.31, 0.55, -0.18)$, raw addition at $i = 300$. Find $\|e'\|/\|e\|$.==
>
> $e' = (300.42, 299.69, 300.55, 299.82)$. ==$\|e\| = \sqrt{0.1764 + 0.0961 + 0.3025 + 0.0324} = \sqrt{0.6074} \approx 0.779$.== $\|e'\|^2 \approx 90252.2 + 89814.1 + 90330.3 + 89892.0 = 360288.6$, so ==$\|e'\| \approx 600.2$.==
>
> $$\boxed{\|e'\|/\|e\| \approx 770}$$
>
> ==The position term inflates the vector about 770×, burying the semantics.==

> [!example]- Problem 2 — Binary encoding
> **Problem 2 — Binary encoding.** ==$L = 512$ (9 bits). Encode position 37 and check bit 5 with the period formula.==
>
> ==$37 = 32 + 4 + 1 = 2^5 + 2^2 + 2^0$, so bits 5, 2, 0 are set. Check: bit 5 has period $2^6 = 64$ and is 1 for positions 32-63 (then 96-127, ...).== 37 is in [32, 63]. ✓
>
> $$\boxed{\text{PE}(37) = [0,0,0,1,0,0,1,0,1]}$$

---

## Lecture 2 — Sinusoidal Positional Encoding

*Theory: [[Lecture_02_Sinusoidal_Positional_Encoding|Lecture 2]].*

> [!example]- Problem 1 — PE by hand
> **Problem 1 — PE by hand.** ==$d_{model} = 4$, $pos = 3$.==
>
> ==$\tau_0 = 1$, $\tau_1 = 10000^{0.5} = 100$. Pair 0: $\theta = 3$ gives $(\sin 3, \cos 3) = (0.1411, -0.9900)$. Pair 1: $\theta = 0.03$ gives $(0.0300, 0.9996)$.==
>
> $$\boxed{PE(3) \approx (0.1411, -0.9900, 0.0300, 0.9996)}$$
>
> The fast pair is nearly halfway around its circle; the slow pair has barely moved.

> [!example]- Problem 2 — Wavelength of pair i = 64
> **Problem 2 — Wavelength of ==pair $i = 64$==** ($d_{model} = 512$).
>
> ==$\tau_{64} = 10000^{128/512} = 10^{4\times0.25} = 10$, so $\omega = 0.1$ rad/token and $\lambda = 20\pi \approx 62.8$. Over 1000 tokens: $1000/62.8 \approx 15.9$ cycles.==
>
> $$\boxed{\tau = 10,\ \lambda \approx 62.8,\ \approx 15.9 \text{ cycles}}$$
>
> This is exactly the $\sin(x/10)$ wave from §4.

> [!example]- Problem 3 — Verify $M_3$
> **Problem 3 — Verify $M_3$.** ==$\theta = 1$: $PE(2) = (0.9093, -0.4161)$ and $M_3 = \begin{bmatrix}-0.9900 & 0.1411\\ -0.1411 & -0.9900\end{bmatrix}$.==
>
> $M_3PE(2) = (-0.9001 - 0.0587,\ -0.1283 + 0.4119) = (-0.9588, 0.2836)$, and $PE(5) = (\sin 5, \cos 5) = (-0.9589, 0.2837)$. ✓
>
> $$\boxed{M_3\,PE(2) \approx PE(5)}$$
>
> ==$M_3$ never used the starting position 2, so it would equally map $PE(10) \to PE(13)$.==

> [!example]- Problem 4 — Base 100 vs 10,000 at i = 255
> **Problem 4 — ==Base 100 vs 10,000 at $i = 255$==** ($d_{model} = 512$). ==The exponent is $510/512 = 0.9961$.==
>
> - ==$B = 100$: $\tau = 10^{1.992} \approx 98.2$, $\lambda \approx 617$, so $1000/617 \approx 1.6$ cycles in 1000 tokens. It wraps.==
> - ==$B = 10^4$: $\tau = 10^{3.984} \approx 9647$, $\lambda \approx 60{,}616$, so $0.016$ cycles. No wrap.==
>
> $$\boxed{B = 100 \text{ wraps within 1000 tokens};\ B = 10^4 \text{ does not}}$$

---

## Lecture 3 — From Sinusoidal Limitations to RoPE

*Theory: [[Lecture_03_From_Sinusoidal_Limitations_to_RoPE|Lecture 3]].*

> [!example]- Problem 1 — Dot-product property
> **Problem 1 — Dot-product property.** $\theta = 0.2$, $m = 10$, $n = 4$.
>
> $\vec p_{10} = (\sin 2, \cos 2) = (0.9093, -0.4161)$ and $\vec p_4 = (\sin 0.8, \cos 0.8) = (0.7174, 0.6967)$. ==The dot product is $0.6523 - 0.2899 = 0.3624$, and $\cos(0.2\cdot6) = \cos 1.2 = 0.3624$.==
>
> $$\boxed{0.3624}$$
>
> (110, 104) would give the same value, since only the gap matters.

> [!example]- Problem 2 — Shift invariance
> **Problem 2 — Shift invariance.** $\alpha = 0°$, $\beta = 60°$, $\theta = 10°$.
>
> - ==$(5, 8)$: $\cos(50° - 140°) = \cos(-90°) = 0$.==
> - ==$(105, 108)$: $\cos(1050° - 1140°) = \cos(-90°) = 0$.==
> - Closed form: $\cos(-60° - 30°) = 0$.
>
> $$\boxed{\text{score}(5,8) = \text{score}(105,108) = 0}$$

> [!example]- Problem 3 — Aliasing distance
> **Problem 3 — Aliasing distance.** ==$d = 64$, $i = 8$: $\theta_8 = 10000^{-16/64} = 10^{-1} = 0.1$. Setting $k = 1$ gives $g_1 - g_2 = 2\pi/0.1 \approx 62.8$.==
>
> $$\boxed{\text{aliases every} \approx 63 \text{ positions}}$$
>
> ==The aliasing distance is the band's wavelength.==

> [!example]- Problem 4 — Dilution
> **Problem 4 — Dilution.** ==$g = 3$ ($e^3 = 20.086$).==
>
> - ==$N = 7$: $20.086/27.086 = 74.2\%$.==
> - ==$N = 127$: $20.086/147.086 = 13.7\%$.==
>
> $$\boxed{74.2\% \to 13.7\%,\ \approx 5.4\times\ \text{smaller}}$$
>
> The score is unchanged; only the denominator grew.

---

## Lecture 4 — Long-Context Extension

*Theory: [[Lecture_04_Long_Context_Extension|Lecture 4]].*

> [!example]- Problem 1 — Extrapolation boundary
> $d = 64$, $b = 10^4$, $L = 2048$.
>
> ==$\theta_i = 2\pi/2048 = 3.068\times10^{-3}$ and $\theta_i = 10^{-i/8}$, so $-i/8 = \log_{10}(3.068\times10^{-3}) = -2.513$ and $i \approx 20.1$.==
>
> $$\boxed{i \approx 20;\ \text{pairs } 20\text{-}31 \ (\approx 12 \text{ of } 32) \text{ at risk}}$$
>
> ==Halving $L$ halves every $r_i$ and moves the boundary lower== (compare 45/64 for $L = 4096$, $d = 128$).
>

> [!example]- Problem 2 — PI resolution
> ==$L = 4096 \to 32{,}768$, so $s = 8$. Pair 0: $\theta_0' = 0.125$ rad/token.==
>
> $$\boxed{\text{one token now looks like } 1/8 \text{ of an old token}}$$
>
> This sits right at PI's ~8× ceiling.
>

> [!example]- Problem 3 — NTK-aware base
> $d = 64$, $s = 8$.
>
> ==$b' = 10^4\cdot8^{64/62} = 10^4\cdot e^{1.0323\ln8} = 10^4\cdot8.559 \approx 85{,}590$, so $b/b' = 0.11683$.==
> - Pair 16: $0.11683^{0.5} = 0.3418$.
> - Pair 31: $0.11683^{0.96875} = 0.1251$.
>
> $$\boxed{b' \approx 85{,}590;\ \text{pair 16 keeps } 34.2\%;\ \text{pair 31 keeps } 12.5\% = 1/s}$$
>
> Under PI, pair 16 would keep only 12.5%.
>

> [!example]- Problem 4 — By-parts ramp
> $d = 128$, $L = 4096$, $s = 16$, $i = 35$.
>
> 1. ==$\theta_{35} = 10^{-4\cdot70/128} = 10^{-2.1875} = 6.494\times10^{-3}$.==
> 2. ==$r = 4096\,\theta/2\pi = 4.233$.==
> 3. ==$\gamma = 3.233/31 = 0.1043$.==
> 4. ==Multiplier $= 0.8957/16 + 0.1043 = 0.1603$.==
>
> $$\boxed{r \approx 4.23,\ \gamma \approx 0.104,\ \times0.160\ (\approx 1/6.2),\ \theta' \approx 1.04\times10^{-3}}$$
>
> This lies between pair 30 (≈ 1/3.4) and pair 40 (≈ 1/10.6). ✓
>

> [!example]- Problem 5 — YaRN temperature
> ==$s = 32$: $c = 0.1\ln32 + 1 = 1.3466$ and $c^2 = 1.8133$.== Relevant logit 3.0 against 200 competitors at 0:
> - ==Before: $e^3/(e^3 + 200) = 20.09/220.09 = 9.13\%$.==
> - ==After: logit $3\times1.8133 = 5.44$, so $230.4/430.4 = 53.5\%$.==
>
> $$\boxed{c \approx 1.347,\ c^2 \approx 1.813;\ 9.1\% \to 53.5\%}$$
>
> The winner doesn't change; only the gap widens.

---

## Lecture 5 — Attention and Multi-Head Attention

*Theory: [[Lecture_05_Attention_and_Multi_Head_Attention|Lecture 5]].*

> [!example]- Problem 1 — Scaling changes shape, not ranking
> ==$d = 16$, raw scores $[4, 2, 1]$. Scaled by 4: $[1, 0.5, 0.25]$==, and $e$-values $2.718, 1.649, 1.284$ (sum 5.651).
>
> $$\boxed{\text{scaled} \approx [0.481, 0.292, 0.227];\ \text{unscaled} \approx [0.844, 0.114, 0.042]}$$
>
> ==Same order; without scaling the top key takes 84% instead of 48%.==

> [!example]- Problem 2 — Why $\sqrt d$
> ==$d = 64$ gives $\text{Var} = 64$ and $\sigma = 8$.== Scores 8 vs 0 give $e^8/(e^8+1) = 0.99966$, already saturated. ==Dividing by $\sqrt d$: $\sigma = 1$. Dividing by $d$: $\text{Var} = 1/64$, $\sigma = 0.125$, and 3-key weights ≈ [0.35, 0.33, 0.32], nearly uniform.==
>
> $$\boxed{\sigma: 8 \to 1 \ (\sqrt d) \text{ vs } 0.125 \ (d)}$$

> [!example]- Problem 3 — Full forward pass
> $q = [2,1]$; $k_1 = [2,0]$, $k_2 = [0,2]$, $k_3 = [1,1]$; $v_1 = [1,0]$, $v_2 = [0,1]$, $v_3 = [1,1]$.
> - ==Raw scores $[4, 2, 3]$; divided by $\sqrt2$: $[2.828, 1.414, 2.121]$.==
> - $e$-values $16.918, 4.113, 8.342$ (sum 29.373), so ==$A = [0.576, 0.140, 0.284]$.==
> - $o = [0.576 + 0.284,\ 0.140 + 0.284]$.
>
> $$\boxed{o \approx [0.860, 0.424]}$$
>
> It leans toward $v_1$, and ==lies inside the convex hull of the values.==

> [!example]- Problem 4 — Causal mask
> $S = \begin{bmatrix}1.0&2.0&0.5\\0.4&1.4&2.0\\0.2&0.7&1.2\end{bmatrix}$.
> - Row 1 → $[1, -\infty, -\infty]$ gives $[1, 0, 0]$.
> - Row 2 → $[0.4, 1.4, -\infty]$: $e^{0.4} = 1.492$, $e^{1.4} = 4.055$.
>
> $$\boxed{A_1 = [1,0,0],\ A_2 = [0.269, 0.731, 0]}$$
>
> Both rows sum to 1 automatically. ==Shortcut: a two-way softmax is $\sigma(1.4 - 0.4) = 0.731$.==

> [!example]- Problem 5 — MHA layer cost
> $D = 512$, $h = 8$, $d = 64$, $n = 1000$.
> - ==Q/K/V: $3\times512\times512 = 786{,}432$; $W_O$: 262,144. Total $4D^2 = 1{,}048{,}576$.==
> - ==Weights: $hn^2 = 8\times10^6$ entries ≈ 16 MB (megabytes) in fp16.==
> - ==$QK^\top$: $2hn^2d = 1.024\times10^9$ FLOPs (floating-point operations).==
>
> $$\boxed{4D^2 \approx 1.05\text{M params};\ 16\text{ MB};\ 1.02\text{ GFLOP}}$$
>
> ==Parameters don't depend on $n$; activations and FLOPs grow with $n^2$.==

> [!example]- Problem 6 — Full-width heads
> ==Each head's Q/K/V becomes $512\times512$: $8\times786{,}432 = 6{,}291{,}456$. $W_O$ becomes $4096\times512 = 2{,}097{,}152$. Total 8,388,608.==
>
> $$\boxed{= 8\times1{,}048{,}576}$$

> [!example]- Problem 7 — Gradient starvation
> ==$A(1-A)$: $0.665 \to 0.2228$; $0.999665 \to 3.35\times10^{-4}$. The maximum is 0.25 at $A = 0.5$.==
>
> $$\boxed{\approx 665\times \text{ less gradient; max at } A = 0.5}$$
>
> ==The gradient vanishes at **both** extremes.==

---

## Lecture 6 — Decoding, KV Cache, MQA/GQA and FlashAttention

*Theory: [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention|Lecture 6]].*

> [!example]- Problem 1 — KV cache size of a real model
> $D = 4096$, $h = 32$, $L = 32$ layers, context $t = 4096$, fp16 (2 bytes). Find the KV cache for MHA, GQA ($h_{kv} = 8$) and MQA.
>
> ==$d = 4096/32 = 128$. MHA per layer: $2thd = 2\cdot4096\cdot32\cdot128 = 33{,}554{,}432$ numbers; × 32 layers × 2 bytes $= 2^{31}$ bytes. GQA divides by $h/h_{kv} = 4$, MQA by 32.==
>
> $$
> \boxed{\text{MHA} = 2\ \text{GiB},\quad \text{GQA} = 512\ \text{MiB},\quad \text{MQA} = 64\ \text{MiB}}
> $$
>
> ==This is per sequence, so batching multiplies it. That is why cache size, not FLOPs (floating-point operations), often limits decoding.==

> [!example]- Problem 2 — Projections vs interactions
> $D = 4096$. Which term of $O(nD^2 + n^2D)$ dominates at $n = 1024$ and at $n = 32{,}768$?
>
> ==The ratio $n^2D / nD^2 = n/D$. At $n = 1024$: $0.25$, so projections are 4× the interaction work. At $n = 32{,}768$: $8$, so interactions dominate 8×.==
>
> $$
> \boxed{\text{crossover at } n = D;\ \ n{=}1024: \text{projections};\ \ n{=}32768: \text{attention}}
> $$

> [!example]- Problem 3 — Cached vs uncached generation (toy)
> Prompt of $P = 2$ tokens, generate 3 tokens, per head. Count projected rows and dense score entries.
>
> ==Without cache the prefix length is 2, 3, 4: rows $2 + 3 + 4 = 9$, scores $4 + 9 + 16 = 29$. With cache, prefill is 2 rows / 4 scores, then 1 row + 3 scores, then 1 row + 4 scores.==
>
> $$
> \boxed{\text{rows: } 9 \to 4,\quad \text{scores: } 29 \to 11}
> $$
>
> Consistent with the $O(T^3D) \to O(T^2D)$ reduction.

> [!example]- Problem 4 — Online softmax with a running max
> Scores $[2, 1, 4, 3]$, values $[10, 20, 30, 40]$, blocks of 2. Compute $O$ with the $m, \ell, u$ recurrence.
>
> ==Block 1: $m = 2$, $\ell = 1 + e^{-1} = 1.3679$, $u = 10 + 20e^{-1} = 17.358$. Block 2: $m = 4$, $\ell = 1.3679$, $u = 30 + 40e^{-1} = 44.715$. Merge with $m' = 4$: $\beta_{old} = e^{-2} = 0.1353$, $\beta_{new} = 1$. So $\ell' = 0.1851 + 1.3679 = 1.5530$ and $u' = 2.349 + 44.715 = 47.064$.==
>
> $$
> \boxed{O = 47.064 / 1.5530 \approx 30.31}
> $$
>
> Check: $0.0871(10) + 0.0321(20) + 0.6439(30) + 0.2369(40) = 30.31$. ✓ Close to 30 because score 4 dominates.

> [!example]- Problem 5 — GQA dimensions and work
> $D = 4096$, $h = 32$, $h_{kv} = 8$. Per token, how many K numbers are cached per layer, how many query heads share each K/V head, and what is the concatenated output width?
>
> ==$d = 128$; K per token $= h_{kv}d = 1024$ (vs 4096 in MHA); group size $= h/h_{kv} = 4$; output $= 32 \times 128$.==
>
> $$
> \boxed{1024\ \text{K numbers/token},\ \ 4\ \text{heads per group},\ \ \text{output } 4096}
> $$

> [!example]- Problem 6 — Causal pairs
> For $n = 1000$, how many query-key pairs are allowed under a causal mask, as a fraction of $n^2$?
>
> ==$n(n+1)/2 = 500{,}500$, i.e. about $50.05\%$ of $10^6$.==
>
> $$
> \boxed{500{,}500\ (\approx 0.5\,n^2)}
> $$
>
> ==Still $O(n^2)$: masking halves the work at most.==

---

## Lecture 7 — Residual Connections and Normalization

*Theory: [[Lecture_07_Residuals_and_Normalization|Lecture 7]].*

> [!example]- Problem 1 — scalar residual gradient
> A block computes $F(x) = 0.5x^2$ at $x = 1$; the output feeds $L = \tfrac12(y - 4)^2$. Find $dL/dx$ with and without the residual.
>
> *Solution.* With the residual, ==$y = 1 + 0.5 = 1.5$, $dL/dy = y - 4 = -2.5$, $F'(1) = 1$, so $dL/dx = -2.5(1 + 1) = -5.0$== (direct $-2.5$, learned $-2.5$). ==Without it, $y = F(x) = 0.5$, $dL/dy = -3.5$, $dL/dx = -3.5 \times 1 = -3.5$.== Note the gradients differ partly because the forward outputs differ.
>
> $$
> \boxed{dL/dx = -5.0 \text{ (residual)}, \quad -3.5 \text{ (plain)}}
> $$

> [!example]- Problem 2 — depth
> Ten stacked blocks each have local derivative $F' = 0.5$. Compare the end-to-end gradient factor with and without residuals; repeat for $F' = -0.5$.
>
> *Solution.* ==Without residuals, $0.5^{10} \approx 9.8 \times 10^{-4}$, vanishing. With residuals, $(1 + 0.5)^{10} \approx 57.7$, now growing==, illustrating that residuals give a direct path but do not guarantee well-scaled gradients. ==With $F' = -0.5$, $(0.5)^{10}$ again: the contributions partially cancel==, as §1.7 warns.
>
> $$
> \boxed{9.8\times10^{-4} \text{ vs } 57.7; \quad F' = -0.5: 9.8\times10^{-4}}
> $$

> [!example]- Problem 3 — vector backprop
> $\mathbf{g} = [1, -2]^\top$ and $J_F = \begin{bmatrix} 0.1 & 0.3 \\ 0 & -0.2 \end{bmatrix}$. Compute $\nabla_{\mathbf{x}}L$.
>
> *Solution.* ==$J_F^\top\mathbf{g} = \begin{bmatrix} 0.1 & 0 \\ 0.3 & -0.2 \end{bmatrix}\begin{bmatrix} 1 \\ -2 \end{bmatrix} = \begin{bmatrix} 0.1 \\ 0.3 + 0.4 \end{bmatrix} = \begin{bmatrix} 0.1 \\ 0.7 \end{bmatrix}$, so $\nabla_{\mathbf{x}}L = \mathbf{g} + J_F^\top\mathbf{g} = [1.1, -1.3]^\top$.== Using $J_F$ instead of $J_F^\top$ would wrongly give $[0.1 - 0.6, 0.4] + \mathbf{g} = [0.5, -1.6]$.
>
> $$
> \boxed{\nabla_{\mathbf{x}}L = [1.1,\; -1.3]^\top}
> $$

> [!example]- Problem 4 — LayerNorm vs RMSNorm, offset invariance
> Normalize $[1,2,3]$ and $[11,12,13]$ with both (no $\epsilon$, $\gamma = 1$, $\beta = 0$).
>
> *Solution.* ==LayerNorm: both have $\sigma = \sqrt{2/3}$ after mean removal, so both give $[-1.225, 0, 1.225]$. RMSNorm: $[1,2,3]$ has RMS 2.160, giving $[0.463, 0.926, 1.389]$; $[11,12,13]$ has RMS $\sqrt{434/3} = 12.028$, giving $[0.915, 0.998, 1.081]$.== RMSNorm's output changes with the shared offset, and for a large offset almost all variation between features is squashed.
>
> $$
> \boxed{\text{LN: identical}; \quad \text{RMSNorm: } [0.463, 0.926, 1.389] \text{ vs } [0.915, 0.998, 1.081]}
> $$

> [!example]- Problem 5 — LayerNorm with $\gamma, \beta$
> Token $z = [4, -2, 0, 6]$, $\gamma = [1, 2, 1, 0.5]$, $\beta = [0, 0, 1, 0]$.
>
> *Solution.* ==$\mu = 8/4 = 2$; deviations $[2, -4, -2, 4]$; $\sigma^2 = (4 + 16 + 4 + 16)/4 = 10$, $\sigma = 3.162$; $\hat z = [0.632, -1.265, -0.632, 1.265]$. Applying $\gamma, \beta$: $[0.632, -2.530, 0.368, 0.632]$.== The output no longer has mean 0 or variance 1, as §2.4 notes.
>
> $$
> \boxed{\text{LN}(z) = [0.632,\; -2.530,\; 0.368,\; 0.632]}
> $$

> [!example]- Problem 6 — BatchNorm vs LayerNorm on the same matrix
> For $X = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$, compute both (no $\epsilon$, $\gamma = 1$, $\beta = 0$).
>
> *Solution.* LayerNorm per row: $[1,2]$ has $\mu = 1.5$, $\sigma = 0.5$, giving $[-1, 1]$; likewise $[3,4] \to [-1, 1]$. BatchNorm per column: $[1,3]$ has $\mu = 2$, $\sigma = 1$, giving $[-1, 1]$; $[2,4] \to [-1, 1]$. ==So LN gives $\begin{bmatrix} -1 & 1 \\ -1 & 1 \end{bmatrix}$ and BN gives $\begin{bmatrix} -1 & -1 \\ 1 & 1 \end{bmatrix}$: LN says "within each example, feature 2 is larger"; BN says "example 2 is larger on every feature".==
>
> $$
> \boxed{\text{LN} = \begin{bmatrix} -1 & 1 \\ -1 & 1 \end{bmatrix}, \quad \text{BN} = \begin{bmatrix} -1 & -1 \\ 1 & 1 \end{bmatrix}}
> $$

> [!example]- Problem 7 — attention scale and output-norm growth
> (a) A pre-softmax score of 2 between two tokens, with no QK control: what is it after the residual stream grows 3×? (b) An output-norm stack adds a unit-norm update in the same direction for 48 layers to $x_0$ of norm 1 (same direction). Final norm?
>
> *Solution.* ==(a) $Q$ and $K$ each scale by 3, so scores scale by 9: $2 \to 18$. (b) $\lVert x_L \rVert = 1 + 48 = 49$; normalized updates do not bound the sum== (§3.7).
>
> $$
> \boxed{18; \quad 49}
> $$

> [!example]- Problem 8 — dropout and warm-up
> (a) Inverted dropout with $p = 0.2$ on $a = [5, 10, 15, 20]$ drops the second entry. Output? (b) The original Transformer warmed up for 4,000 steps; with linear warm-up to $\eta_{\text{peak}} = 6 \times 10^{-4}$, what is $\eta$ at step 1,000, and how large is an update to a weight with gradient 50 then?
>
> *Solution.* ==(a) Survivors are divided by $1 - p = 0.8$: $[6.25, 0, 18.75, 25]$. (b) $\eta_{1000} = 6\times10^{-4} \times 1000/4000 = 1.5 \times 10^{-4}$; the update is $1.5\times10^{-4} \times 50 = 0.0075$, versus 0.03 at the peak rate.==
>
> $$
> \boxed{[6.25, 0, 18.75, 25]; \quad \eta = 1.5\times10^{-4}, \; \Delta w = -0.0075}
> $$

> [!example]- Problem 9 — DeepNorm
> Using the paper's encoder-only constants, compute $\alpha$ and $\beta$ for $N = 100$ layers, and the initial value of a value-projection weight that would have been 0.4.
>
> *Solution.* ==$\alpha = (200)^{1/4} = 3.761$, $\beta = (800)^{-1/4} = 0.188$; the weight starts at $0.188 \times 0.4 = 0.075$. Query/key weights would be left at their standard initialization.==
>
> $$
> \boxed{\alpha = 3.761, \; \beta = 0.188, \; w_0 = 0.075}
> $$

---

## Lecture 8 — Activations

*Theory: [[Lecture_08_Activations|Lecture 8]].*

> [!example]- Problem 1 — affine collapse
> A two-layer network with no activations has $W_1 = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$, $b_1 = [1, -1]$, $W_2 = \begin{bmatrix} 2 \\ -1 \end{bmatrix}$, $b_2 = 3$. Find the equivalent single affine layer and check it on $x = [1, 1]$.
>
> *Solution.* From §1.2, ==$W_{\text{eff}} = W_1W_2 = \begin{bmatrix} 1\cdot2 + 2\cdot(-1) \\ 0\cdot2 + 1\cdot(-1) \end{bmatrix} = \begin{bmatrix} 0 \\ -1 \end{bmatrix}$ and $b_{\text{eff}} = b_1W_2 + b_2 = (1)(2) + (-1)(-1) + 3 = 6$. So $y = -x_2 + 6$==: the network ignores $x_1$ entirely, which is impossible to see from the separate layers. Checking directly, $h = xW_1 + b_1 = [1, 3] + [1, -1] = [2, 2]$ and $y = 2(2) + 2(-1) + 3 = 5$; the collapsed form gives $-1 + 6 = 5$.
>
> $$
> \boxed{y = -x_2 + 6, \quad y([1,1]) = 5}
> $$

> [!example]- Problem 2 — sigmoid, log-odds, BCE
> (a) What logit gives $p = 0.9$? (b) For $z = -2$ and $y = 1$, compute $p$, the BCE gradient $\partial L/\partial z$, and the hidden-layer sigmoid derivative $\sigma'(z)$.
>
> *Solution.* ==(a) Using the log-odds of §3.2, $z = \ln\frac{0.9}{0.1} = \ln 9 = 2.197$. (b) $p = \sigma(-2) = 0.1192$. By §3.4, $\partial L / \partial z = p - y = -0.881$, a strong push upward. If the same sigmoid sat in a hidden layer, its local factor would be only $\sigma'(-2) = 0.1192 \times 0.8808 = 0.105$, an 8× weaker scaling; the BCE cancellation is what rescues the output case.==
>
> $$
> \boxed{z = 2.197; \quad \partial L/\partial z = -0.881; \quad \sigma'(-2) = 0.105}
> $$

> [!example]- Problem 3 — vanishing across depth
> Ignoring weights, multiply the activation derivatives along a 10-layer path where every preactivation equals (a) 0 with sigmoid, (b) 1 with sigmoid, (c) 1 with tanh, (d) any positive value with ReLU.
>
> *Solution.* ==(a) $0.25^{10} = 9.54 \times 10^{-7}$. (b) $\sigma'(1) = 0.731 \times 0.269 = 0.1966$, so $0.1966^{10} = 8.6 \times 10^{-8}$. (c) $\tanh'(1) = 1 - 0.762^2 = 0.420$, so $0.420^{10} = 1.7 \times 10^{-4}$, larger than sigmoid's but still vanishing. (d) $1^{10} = 1$.==
>
> $$
> \boxed{9.5\times10^{-7}, \quad 8.6\times10^{-8}, \quad 1.7\times10^{-4}, \quad 1}
> $$

> [!example]- Problem 4 — dead ReLU vs Leaky ReLU
> A neuron $z = 3x - 5$ sees inputs $x \in [0, 1]$. (a) Is it dead? (b) At $x = 0.5$ with upstream gradient $\partial L/\partial a = 2$, compute $\partial L / \partial w$ and $\partial L / \partial b$ under ReLU and under Leaky ReLU with $\alpha = 0.01$.
>
> *Solution.* ==(a) $z$ ranges over $[-5, -2]$, all negative, so a ReLU neuron outputs 0 on every input and is dead== (§4.5). ==(b) At $x = 0.5$, $z = -3.5$. ReLU: $\partial a/\partial z = 0$, so both gradients are 0. Leaky ReLU: $\partial a/\partial z = 0.01$, giving $\partial L / \partial w = 2 \times 0.01 \times 0.5 = 0.01$ and $\partial L / \partial b = 2 \times 0.01 \times 1 = 0.02$.== Small, but nonzero, so the bias can climb back.
>
> $$
> \boxed{\text{ReLU: } (0, 0); \quad \text{Leaky: } \partial L/\partial w = 0.01, \; \partial L/\partial b = 0.02}
> $$

> [!example]- Problem 5 — ELU mean and SELU values
> One neuron receives preactivations $\{-2, 1, 3\}$. (a) Compute the mean output under ReLU and under ELU ($\alpha = 1$). (b) Compute $\text{SELU}(-1)$ and $\text{SELU}(1)$.
>
> *Solution.* ==(a) ReLU gives $\{0, 1, 3\}$, mean $4/3 = 1.333$. ELU gives $e^{-2} - 1 = -0.865$ for the negative input, so $\{-0.865, 1, 3\}$, mean $3.135/3 = 1.045$.== The mean moves toward zero but, as §5.3 warns, ELU does not centre it. ==(b) $\text{SELU}(-1) = 1.0507 \times 1.6733 \times (e^{-1} - 1) = 1.7581 \times (-0.6321) = -1.111$; $\text{SELU}(1) = 1.0507$.==
>
> $$
> \boxed{\bar a_{\text{ReLU}} = 1.333, \; \bar a_{\text{ELU}} = 1.045; \quad \text{SELU}(-1) = -1.111, \; \text{SELU}(1) = 1.051}
> $$

> [!example]- Problem 6 — GELU vs SiLU at $z = 1.5$
> Given $\Phi(1.5) = 0.9332$ and $\phi(1.5) = 0.1295$, compute GELU, SiLU and their derivatives.
>
> *Solution.* ==$\text{GELU}(1.5) = 1.5 \times 0.9332 = 1.400$, and by §6.3, $\text{GELU}'(1.5) = 0.9332 + 1.5 \times 0.1295 = 1.127$. For SiLU, $\sigma(1.5) = 0.8176$, so $\text{SiLU}(1.5) = 1.226$ and $\text{SiLU}'(1.5) = 0.8176 + 1.5 \times 0.8176 \times 0.1824 = 1.041$.== Both derivatives exceed 1, for the reason in §6.6: increasing $z$ raises both the value and the fraction kept. ==GELU's gate is steeper (the normal CDF rises faster than the sigmoid), so it retains more at the same $z$.==
>
> $$
> \boxed{\text{GELU} = 1.400, \; \text{GELU}' = 1.127; \quad \text{SiLU} = 1.226, \; \text{SiLU}' = 1.041}
> $$

> [!example]- Problem 7 — GLU gradients and SwiGLU output
> One GLU pair has $u = -3$, $g = 1$, upstream gradient $\partial L/\partial h = 0.5$, and input $x_i = 2$ feeding both branches. Compute $\partial L / \partial w_{u,i}$ and $\partial L / \partial w_{g,i}$, then the SwiGLU output for the same $u, g$.
>
> *Solution.* $\sigma(1) = 0.7311$ and $\sigma(1)(1 - \sigma(1)) = 0.1966$. From §7.4, ==the content gradient is $0.5 \times 0.7311 \times 2 = 0.731$ and the gate gradient is $0.5 \times (-3)(0.1966) \times 2 = -0.590$. The gate gradient carries the sigmoid derivative and the content's sign; the content gradient does not. SwiGLU gives $h = u \cdot g \cdot \sigma(g) = -3 \times 1 \times 0.7311 = -2.193$==, whereas GLU would give $-3 \times 0.7311 = -2.193$ too, since $g = 1$ makes the extra factor $g$ equal to 1.
>
> $$
> \boxed{\partial L/\partial w_{u,i} = 0.731, \quad \partial L/\partial w_{g,i} = -0.590, \quad h_{\text{SwiGLU}} = -2.193}
> $$

> [!example]- Problem 8 — SwiGLU width matching
> A model has $d = 4096$ and a conventional FFN of width $4d$. (a) How many FFN weights per layer? (b) What SwiGLU width matches it? (c) LLaMA-7B uses $m = 11008$; what fraction of the conventional budget is that?
>
> *Solution.* ==(a) $P = 2dm = 2 \times 4096 \times 16384 = 134{,}217{,}728$. (b) From §7.7, $m_{\text{SwiGLU}} = \tfrac23 \times 16384 = 10922.7$. (c) $11008$ is $10922.7$ rounded up to a multiple of 256, giving $P = 3 \times 4096 \times 11008 = 135{,}266{,}304$, which is $1.0078\times$ the conventional budget, i.e. within 1%.==
>
> $$
> \boxed{134.2\text{M}; \quad m \approx 10923; \quad 135.3\text{M} \approx 1.008\times}
> $$

> [!example]- Problem 9 — dropout variance and SELU initialization
> (a) Inverted dropout with keep probability $q = 0.8$ acts on zero-mean, unit-variance activations. What is the output variance? (b) Under SELU's initialization, what standard deviation should weights have in a layer with $n = 512$ inputs?
>
> *Solution.* ==(a) From §5.4, $\operatorname{Var} = 1/0.8 = 1.25$, a 25% inflation, which is why SELU networks use AlphaDropout. (b) $\operatorname{Var}(w) = 1/512$, so $\text{std} = 1/\sqrt{512} = 0.0442$.==
>
> $$
> \boxed{\operatorname{Var} = 1.25; \quad \sigma_w = 0.0442}
> $$

---

## Lecture 9 — FFNs: Dense and Mixture-of-Experts

*Theory: [[Lecture_09_FFNs_Dense_and_MoE|Lecture 9]].*

> [!example]- Problem 1 — FFN size and cost
> A dense FFN has $d = 512$, $m = 2048$. Count its parameters and the FLOPs per token for the two matrix multiplies (count a multiply-add as 2 FLOPs).
>
> ==$W_1$: $512 \times 2048 = 1{,}048{,}576$; $b_1$: 2048; $W_2$: 1,048,576; $b_2$: 512. FLOPs: $2 \times (2 \cdot 512 \cdot 2048) = 4{,}194{,}304$.==
>
> $$\boxed{2{,}099{,}712 \text{ parameters},\ \approx 4.19 \text{ MFLOPs per token}}$$

> [!example]- Problem 2 — collapse without $\phi$
> Show that removing $\phi$ gives a single linear layer and name its weight and bias.
>
> ==$(xW_1 + b_1)W_2 + b_2 = x(W_1W_2) + (b_1W_2 + b_2)$, with $W_1W_2 \in \mathbb{R}^{d\times d}$.==
>
> $$\boxed{W = W_1W_2,\quad b = b_1W_2 + b_2}$$
>
> The $m$-wide hidden layer adds nothing.

> [!example]- Problem 3 — gradient conflict
> $\nabla_\theta L_{\text{math}} = (1, 2)$, $\nabla_\theta L_{\text{trans}} = (-3, 1)$. Do they conflict? With a step of size $\eta$ on math only, how does the translation loss change to first order?
>
> ==Dot product: $1\cdot(-3) + 2\cdot 1 = -1 < 0$, so they conflict. $\Delta L_{\text{trans}} \approx -\eta\,(-3,1)\cdot(1,2) = -\eta(-1)$.==
>
> $$\boxed{\text{conflict};\ \Delta L_{\text{trans}} \approx +\eta}$$
>
> The math step makes translation slightly worse.

> [!example]- Problem 4 — $|x|$ two ways
> Evaluate the ReLU form and the two-expert form at $x = -3$ and $x = 2$.
>
> ==ReLU form: $\text{ReLU}(-3) + \text{ReLU}(3) = 0 + 3 = 3$; $\text{ReLU}(2) + \text{ReLU}(-2) = 2$.== Experts: $x = -3 \Rightarrow p_1 = 0, p_2 = 1$, $y = E_2(-3) = 3$; $x = 2 \Rightarrow p_1 = 1$, $y = E_1(2) = 2$.
>
> $$\boxed{y(-3) = 3,\quad y(2) = 2 \text{ in both forms}}$$

> [!example]- Problem 5 — weighted combination
> $E_2(x) = (1, -2)$, $E_5(x) = (3, 0)$, weights 0.7 and 0.3. Find $y$.
>
> $0.7(1,-2) + 0.3(3,0) = (0.7 + 0.9,\ -1.4 + 0)$.
>
> $$\boxed{y = (1.6,\ -1.4)}$$

> [!example]- Problem 6 — softmax router
> Router logits for 4 experts are $(1.2, 0.3, -1.0, 0.8)$. Find the probabilities and the top-1 output. Then for top-2, renormalise the two chosen weights to sum to 1 (as Mixtral does, [[#5.5 How the router works score, select, process, combine|§5.5]]).
>
> $e^{1.2} = 3.320$, $e^{0.3} = 1.350$, $e^{-1} = 0.368$, $e^{0.8} = 2.226$; sum 7.264. ==Probabilities $\approx (0.457, 0.186, 0.051, 0.306)$==, close to the slide's figure. ==Top-1: Expert 1, $y = 0.457\,E_1(x)$. Top-2: Experts 1 and 4, $0.457/0.763 = 0.599$ and $0.306/0.763 = 0.401$.==
>
> $$\boxed{\text{top-1: } 0.457E_1(x);\quad \text{top-2: } 0.599E_1(x) + 0.401E_4(x)}$$

> [!example]- Problem 7 — capacity vs compute
> Replace the FFN of Problem 1 with 8 such experts and top-2 routing. Find total expert parameters, active expert parameters per token, and the router's weight count (no bias).
>
> ==Total: $8 \times 2{,}099{,}712 = 16{,}797{,}696$. Active: $2 \times 2{,}099{,}712 = 4{,}199{,}424$. Router: $512 \times 8 = 4096$.==
>
> $$\boxed{\approx 16.8\text{M total},\ \approx 4.2\text{M active }(25\%),\ 4096 \text{ router weights}}$$
>
> Capacity is 8× a dense FFN while per-token compute is 2×, and the router is tiny.
