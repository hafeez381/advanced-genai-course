## A. Power-law loss ([[Lecture_10_Neural_Scaling_Laws#1. Power-Law Loss|§1]], [[Lecture_10_Neural_Scaling_Laws#5. Properties of Power-Law Loss|§5–7]])

Training a large model is expensive, so we want to predict its loss before we spend the money. The power law describes measured losses well over many orders of magnitude, and this block shows what it costs to reduce the loss.

$$L(x)=Ax^{-\alpha},\qquad \log L=\log A-\alpha\log x$$

- **Reading:** The loss $L$ falls as a power of the resource $x>0$ (parameters, data or compute). $A>0$ is the scale, which is the loss at $x=1$, and $\alpha>0$ is the exponent. Taking logs turns the curve into a straight line with slope $-\alpha$, so **a larger $\alpha$ means the loss falls faster**.
- It is a straight line of slope $-\alpha$ on **log–log** axes only.
- **Scale invariance:** $L(kx)/L(x)=k^{-\alpha}$, independent of $x$. A fixed multiplier on the resource gives the same fractional cut at every scale. Absolute gains shrink, because $L$ is strictly decreasing and convex.
- **Cost of halving the loss:** $k^{-\alpha} = 1/2 \Rightarrow k=2^{1/\alpha}$. A small $\alpha$ (language models sit around 0.05–0.1) makes each halving very expensive as *increasingly large increments are needed*.
- **Floor:** $L(x)=L_\infty+Ax^{-\alpha}$ with $L_\infty\ge0$. The power law applies to the **excess** $L-L_\infty$, so plot that on log–log. Each multiplier removes a fixed fraction of the reducible loss, not of the total.
- **Power-law vs exponential decay** ($L=Ae^{-bx}$, $b>0$):
  - Power law: multiply the resource for a fixed fractional cut. Exponential: **add** to it ($L(x+\Delta)/L(x)=e^{-b\Delta}$), and **halving always costs** *the same increment*. (Exponential beats power law)
  - Power law is straight on log–log. Exponential is straight on **semi-log** (log loss, linear $x$).

**Beyond power-law scaling:**
  - Lower coefficient $A$: parallel shift down, same halving multiplier.
  - Larger exponent $\alpha$: steeper line, smaller halving multiplier.
  - Different functional form (exponential): leaves the power-law family.
  
**Selective Sampling**: 
- Choose informative examples instead of random ones and prune the rest. 
- In theory this **gives exponential scaling in the kept data**. The *gain is per kept example*, so the cost of scoring and selecting must be counted too.

## B. Zipf, Pareto and coverage ([[Lecture_10_Neural_Scaling_Laws#2. Power Laws in Language — Zipf's Law|§2–4]])

The same curve describes how often words occur. It explains why more random text adds little that is new, and why choosing the text carefully can help.

$$f(x)\approx Ax^{-\alpha},\ \alpha\approx1,\qquad N_{\text{tok}}=\sum_{x=1}^{V}f(x)=AH_V=Vf(V)H_V,\qquad H_V=\sum_{x=1}^{V}\tfrac1x\approx\ln V+0.5772$$

- **Reading:** $f(x)$ is how many times the word type at frequency rank $x\in\{1,\dots,V\}$ occurs, where $V$ is the number of word types. **The count falls as one over the rank**, from $A=f(1)$ for the most frequent type to $f(V)$ for the least frequent. Adding the counts over all ranks gives the corpus size $N_{\text{tok}}$ in tokens (not parameters). $H_V$ is the sum of $1/x$ over the ranks and grows like $\ln V$.
- Zipf's law has a few very common words and a long tail of rare ones. Doubling the rank halves the count. $f(2x)=0.5f(x)$.
- **Pareto-like concentration:** the top $m$ types hold a share $H_m/H_V$ of all tokens. This is Pareto-like, not exactly 80/20.

**Zipf, Pareto distribution and Pareto principle**
  - Same facts, Different axes
  - **Zipf**: frequency the word at rank $x$.
  - **Pareto distribution**: fraction of types that exceed a given frequency.
  - **Pareto principle**: large share of tokens comes from a few types.

**Selective Sampling:**
1. **PRUS** (Phonetically Rich Urdu Speech corpus): pick material by the contexts it adds, not at random. 
2. **Greedy set cover** picks words that add uncovered contexts (tri-phonemes), preferring frequent, familiar words.

## C. Vocabulary and the general law ([[Lecture_10_Neural_Scaling_Laws#8. Terminology and the General Scaling Law|§8]])

The resource $x$ of block A can be parameters, data or compute. This block fixes the symbols for them and adds the floor that no resource can remove.

| Symbol | Meaning                                           |
| ------ | ------------------------------------------------- |
| $N$    | **parameters** (state the counting convention)    |
| $D$    | **tokens shown to the model**, counting repeats           |
| $U$    | **unique** training tokens                        |
| $C$    | **compute** in FLOPs                              |
| $L$    | held-out next-token cross-entropy, nats per token |
| $E$    | fitted limiting loss                              |
| $I$    | total inference tokens over the deployment        |
| $k$    | candidate answers sampled per question            |

$$D=n_{\text{ep}}U,\qquad L(X)=E+aX^{-\alpha},\qquad \Delta L=L-E=aX^{-\alpha}$$

- **Reading:** The tokens shown to the model $D$ are the unique tokens $U$ times the number of epochs $n_{\text{ep}}>0$. The loss is a floor $E$ plus a part that shrinks as the scaled resource $X>0$ grows, with $a,\alpha>0$. **More of the resource reduces only the excess $\Delta L$ and never the floor.**

- A **learning curve** has 3 regions: near the 
	1. **best-guess error** with little data, then a
	2. **power-law region**, then a 
	3. **flat irreducible-error** floor. 

## D. Kaplan et al. 2020 ([[Lecture_10_Neural_Scaling_Laws#9. Kaplan et al. (2020)|§9]])

Kaplan et al. measured the power law for each resource and then asked how to split a compute budget. The power laws held up, but the advice on splitting did not.

**Setup:** 
Decoder-only Transformers trained on WebText2. $N$ counts **non-embedding** parameters.

**Finding 1: three single-resource power laws.** 
There is no floor term, and each holds only when the other two resources are not the bottleneck.

$$L(N)=\Big(\tfrac{N_c}{N}\Big)^{0.076},\quad L(D)=\Big(\tfrac{D_c}{D}\Big)^{0.095},\quad L(C)=\Big(\tfrac{C_c}{C}\Big)^{0.050}$$

- **Reading:** Each law gives the loss when only one resource limits it, which is the parameters $N$, the tokens $D$ or the compute $C$. $N_c,D_c,C_c>0$ are fitted constants. **The exponent is largest for data and smallest for compute**, so doubling $D$ reduces the loss more than doubling $N$ or $C$.

- Each law holds under these conditions:
  - $L(N)$ needs *enough data*, with the model trained to near convergence.
  - $L(D)$ needs a *large enough model*, with early stopping.
  - $L(C)$ needs the compute *split* optimally *between size and steps*.

**FLOPs:**
  - $1$ PF-day $=10^{15}\times86{,}400=8.64\times10^{19}$ FLOPs, a total amount of work.

**Compute rule:**
$$C_{\text{train}}\approx6ND,\qquad C_{\text{inference}}\approx2N\text{ per token}$$

- **Reading:** $N$ is the number of parameters and $D$ is the number of tokens shown in training. A forward pass costs about $2N$ FLOPs per token and a backward pass about $4N$. **Training therefore costs about three times as much per token as inference**, which needs only the forward pass.

Forward pass = $2ND$. 
- For a layer $\vec y=W\vec x$ with $W\in\mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ it is one multiply-accumulate per weight per token.

Backward pass = $4ND$, split into two parts:
  - The input gradient $W^\top\,\partial L/\partial\vec y$ costs $2ND$.
  - The weight gradient $(\partial L/\partial\vec y)\,\vec x^\top$ costs $2ND$.

**Combined law:**
$$L(N,D)=\Big[\Big(\tfrac{N_c}{N}\Big)^{\alpha_N/\alpha_D}+\tfrac{D_c}{D}\Big]^{\alpha_D}$$

- **Reading:** The first term is large when the model is too small and the second is large when there is too little data. $\alpha_N=0.076$ and $\alpha_D=0.095$ are the exponents from Finding 1. **With unlimited data the law becomes $L(N)$, and with an unlimited model it becomes $L(D)$.**

**Finding 2 (allocation):** 
$N_{\text{opt}}\propto C^{0.73}$ and $D_{\text{opt}}\propto C^{0.27}$, so put most of the budget into parameters. 
The exponents sum to 1, because $C\approx6ND$.

**Why the steeper data exponent does not mean spend on data:**
  - For a fixed cut, $k=(\text{ratio})^{-1/\alpha}$, so the slow (small-exponent) resource needs the larger multiplier.
  - The steep $L(D)$ was measured with a large model. A small model plateaus.

**Caveats:** Kaplan used a fixed warmup, one long cosine schedule read off at shorter lengths, and mostly small models. ==Finding 1 held up. Finding 2 did not==.

## E. Chinchilla and why Kaplan differed ([[Lecture_10_Neural_Scaling_Laws#10. Chinchilla (Hoffmann et al., 2022)|§10]], [[Lecture_10_Neural_Scaling_Laws#11. Why Kaplan Got a Different Answer (Porian et al., 2024)|§11]])

Chinchilla repeated the question with a better training setup and got a different answer. Model size and data should grow together.

- **Result:** matched the learning-rate schedule to each run's length. Grow $N$ and $D$ equally, about **20 tokens per parameter**. Chinchilla (70B, 1.4T tokens) beat Gopher (280B, 300B tokens) at the same compute and was 4× cheaper to serve. GPT-3-class models were undertrained.
- **Three approaches:** (1) the lowest loss at each budget across training lengths; (2) isoFLOP valleys, with many sizes at one budget; (3) a fitted parametric loss. All gave $\rho_N\approx\rho_D\approx0.5$, where $N_{\text{opt}}\propto C^{\rho_N}$ and $D_{\text{opt}}\propto C^{\rho_D}$, and $\rho_N+\rho_D=1$ because $ND\propto C$.
- **Parametric loss:**

$$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}},\qquad N,D>0,\ E\ge0,\ A,B,\alpha,\beta>0$$

- **Reading:** The loss is a floor $E$ plus a capacity penalty $A/N^\alpha$ for a model that is too small and a data penalty $B/D^\beta$ for too little data. $A,B$ set the size of each penalty, and $\alpha,\beta$ set how fast it shrinks. **More of one resource reduces only its own penalty.** This is the general law with one decaying term per resource, added.
- **Optimum:** substitute $D=C/(6N)$ and set $dL/dN=0$:

$$\alpha\frac{A}{N^{\alpha}}=\beta\frac{B}{D^{\beta}}\ \Rightarrow\ N_{\text{opt}}\propto C^{\beta/(\alpha+\beta)},\quad D_{\text{opt}}\propto C^{\alpha/(\alpha+\beta)}$$

- **Reading:** At the best split, the two penalties multiplied by their exponents are equal. $N_{\text{opt}}$ and $D_{\text{opt}}$ are the model size and token count with the lowest loss for the budget $C$. **The resource whose own penalty shrinks more slowly gets the larger share of a bigger budget.**
- The exponents sum to 1 and are equal exactly when $\alpha=\beta$. The minimum is unique.
- Equal growth only fixes the ratio $D/N$ as constant. The value 20 comes from the sizes of $A$ and $B$.
- **Doubling $N$ at fixed $C$:** $D$ halves. The capacity penalty falls and the data penalty rises.
- **Practical rule:**

$$D\approx20N,\qquad C\approx120N^2,\qquad N\approx\sqrt{C/120}$$

- **Reading:** Put $D=20N$ into $C=6ND$ to get $C=120N^2$, and solve for $N$. **The compute budget alone then fixes both the model size and the number of tokens.**
- Doubling the budget multiplies each of $N$ and $D$ by $\sqrt2$.

## F. When the data runs out ([[Lecture_10_Neural_Scaling_Laws#12. When the Data Runs Out (Muennighoff et al., 2023)|§12]])

The rule of block E needs a very large amount of text. This block says what repeated text is worth when there is not enough new text.

- Repeated data is almost as good as fresh data for about 4 epochs. Returns then fade, and by about 40 epochs extra compute is nearly worthless.
- **Effective data:**

$$D'=U+UR_D^{\star}\big(1-e^{-R_D/R_D^{\star}}\big),\qquad R_D=n_{\text{ep}}-1\ge0,\ R_D^{\star}\approx15.4$$

- **Reading:** $D'$ is the effective data, which is how many fresh tokens the whole run is worth. The $U$ unique tokens count in full. The $R_D$ passes beyond the first add less each time, and $R_D^{\star}$ sets how quickly their value fades. **Repeating data helps, but only up to a limit.**
- At $R_D=0$, $D'=U$. For small $R_D$, $D'\approx D$. As $R_D\to\infty$, $D'\to U(1+R_D^{\star})\approx16.4U$, which is a ceiling.
- **Marginal value of a repeated token:** $dD'/dD=e^{-R_D/R_D^{\star}}$, which decays smoothly.
- Parameters get the same discount with a smaller constant, $R_N^{\star}\approx5.3$. Excess parameters lose value faster. With scarce data, use a **smaller** model for **more** epochs.
- **Pruning:** with scarce data keep easy, typical examples. With abundant data keep hard ones.

## G. Transfer and pretraining worth ([[Lecture_10_Neural_Scaling_Laws#13. The Relative Worth of Pretraining (Hernandez et al., 2021)|§13]])

A pretrained model is another way to need less data. This block measures how much target data it is worth.

$$D_F+D_T=D_E,\qquad D_T=kD_F^{\alpha}N^{\beta}$$

- **Reading:** The total effective data $D_E$ is the fine-tuning data $D_F$ that we have plus the effective data transferred $D_T$. **$D_T$ is the amount of extra target data that the pretrained model is worth.** It grows with $D_F$ and with the number of non-embedding parameters $N$, where $k>0$, $0<\alpha<1$ and $\beta>0$. This holds in the low-data regime.
- **Absolute worth** is $D_T$. **Relative worth** is $D_T/D_F=kN^{\beta}/D_F^{1-\alpha}$.
- More fine-tuning data raises the absolute worth but lowers the relative worth, because the dataset grows faster than the head start.
- Pretraining gives a large head start when target data is scarce. With ample target data the advantage shrinks, and small pretrained models can be worse than scratch (**ossification**: the weights resist adapting).
- Fine-tuning an available pretrained model is cheaper at low data. This excludes pretraining compute.

## H. Multilinguality ([[Lecture_10_Neural_Scaling_Laws#14. The Curse of Multilinguality|§14]])

One model can also serve many languages, but they share its capacity. This block describes the cost and the ways to manage it.

**Curse of multilinguality** (XLM-R): at fixed capacity, adding languages first helps low-resource languages, then degrades all of them. More capacity eases it.

**Methods:**

1. **Temperature sampling:**
	Controls training time of each language. Instead of sampling from combined corpus, use:
$$q_i=\frac{n_i^{\alpha}}{\sum_{j=1}^{M}n_j^{\alpha}},\qquad M\ge2,\ n_j>0,\ 0<\alpha<1$$

- **Reading:** $q_i$ is the probability of sampling language $i$ out of $M\ge2$ languages, and $n_i$ is the size of its corpus. **$\alpha$ sets how much the corpus size matters.** $\alpha=1$ gives proportional sampling, so a large corpus gets more samples, and $\alpha\to0$ gives uniform (balanced) sampling.

2. **Tokenizer audits:** the same text takes more tokens in some languages than in others, so a tokens-per-parameter rule doesn't transfer.

3. **Language-aware curation** (FineWeb2) cleans the text separately for each language: it identifies the language, filters out bad text, and removes duplicates. *Contribution of each language:* 
	1. **curation** sets how much text exists, 
	2. **tokenization** sets how many tokens it costs, 
	3. **sampling** sets how often it is seen, and 
	4. **model capacity** sets how well it is learned.

**ATLAS:** doubling ($r=2$) the number of languages needs about 1.18× parameters and 1.66× tokens, so compute scales as $C_{\text{new}}/C_{\text{old}}\approx r^{0.97}$ (using $C=6ND$ and $2^a=1.18\times1.66=1.96$) for a language-coverage factor $r$.

With a **small budget**, **fine-tuning** from a multilingual checkpoint gives the best model. With a **large budget**, training **from scratch** on the target language can beat it.

## I. Lifetime cost: train-time vs test-time ([[Lecture_10_Neural_Scaling_Laws#15. Train-Time or Test-Time — Lifetime Cost|§15]])

So far only training was counted. A deployed model also pays for every token it reads and writes, which changes the best model size.

The total cost is training + inference:
$$C_{\text{life}}\approx6ND+2NI \qquad \frac{C_{\text{inference}}}{C_{\text{train}}} \approx \frac{I}{3D}$$
- **Reading:** Training costs about $6N$ FLOPs for each of the $D$ training tokens, and inference costs about $2N$ for each of the $I\ge0$ (input/output) tokens, where $N$ is the number of parameters. **Inference costs $I/(3D)$ times as much as training**, because $2NI/(6ND)=I/(3D)$.

- Inference token **costs** **less** than training token ($2N$ vs $6N$), but **costs** **more** than training when $I>3D$.
- Parameters are paid for twice, in training and on every request.
- **Chinchilla-optimal is cheapest for training cost only.** ($I=0$)

- **Break-even:** the smaller model pays off once $I>\Delta C_{\text{train}}/(2\Delta N)$. Here $\Delta C_{\text{train}}$ is its extra training cost and $\Delta N$ the parameters it saves.
- **Deployed models** train on hundreds to thousands of tokens ($D$) per parameter ($N$). The ratio $D/N$ measures how much training effort went in, not how good the model is.

- Parameter count does not capture serving cost on its own, since architecture, data mixture, quality and repetition matter as well.

- **Cautions:**
  - Loss is not task accuracy.
  - Evaluate at deployed precision. Longer-trained models lose more after quantization.
  - Measure on the real device.

## J. Test-time compute and risks ([[Lecture_10_Neural_Scaling_Laws#16. Answer-Time Compute|§16]], [[Lecture_10_Neural_Scaling_Laws#17. Risks of Scaling|§17]])

Compute can also be spent when a question is answered. This block gives the gain from several attempts and ends with the risks of scaling.

**Test-time compute** is more effort on a question with fixed weights: sample several answers, search over steps, or revise.

If each attempt succeeds with probability $p$ and the $k$ attempts are independent, the chance that at least one is correct is:
$$\mathbb P(\text{at least one correct})=1-(1-p)^k,\qquad p\in[0,1],\ k\in\mathbb Z_{\ge1},\ \text{independent attempts}$$

- **Reading:** All $k$ attempts fail with probability $(1-p)^k$, and the formula is one minus that. **The gain from each extra attempt gets smaller.** With $p=0.2$, the chance is 59% for 4 attempts and 97% for 16.
- If $p=0$, extra attempts never help.
- This measures coverage, not selection. Need a **verifier** or tests to choose the right one.

- **Adaptive strategy** matches best-of-$N$ at about **4×** less compute since the best mix of attempts, revisions and search depends on question difficulty.
	- A smaller model with several attempts can beat a much larger model that answers once, when the total $C$ (training plus inference) is the same. Harder questions and heavier use favour the larger model.

- **Risks:**
  - **Goodhart's law:** when a measure becomes a target it stops being reliable. Under RM training, the proxy reward keeps rising while the true reference reward peaks and falls.
  - Benign fine-tuning can erode safety (Qi et al.).
  - Narrow fine-tuning can cause broad misalignment (Betley et al.).