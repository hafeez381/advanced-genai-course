---
type: study-aid
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[RA3.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[03 - Learning/CS5326 Advanced GenAI/Reading Assignments/RA3_Actionable_MI]]
%% nav:end %%

# Locate, Steer, and Improve — Actionable Mechanistic Interpretability (Cheatsheet)

*Zhang et al., Findings of ACL 2026. Main text only (Abstract through Limitation); appendices excluded.*

## Topic Inventory

- 1. Abstract and Introduction
  - 1.1 Mechanistic interpretability as an observational science
  - 1.2 Two gaps in existing reviews
  - 1.3 The Locate, Steer, and Improve pipeline
- 2. Interpretable Objects of LLMs
  - 2.1 Token embedding and the residual stream
  - 2.2 Multi-head attention
  - 2.3 The FFN as a key–value memory, and neurons
  - 2.4 Sparse autoencoder features
  - 2.5 Notation summary
- 3. Localizing Methods
  - 3.1 Magnitude analysis
  - 3.2 Causal attribution
  - 3.3 Gradient detection
  - 3.4 Probing
  - 3.5 Vocabulary projection
  - 3.6 Circuit discovery
  - 3.7 The six methods side by side
- 4. Steering Methods
  - 4.1 Amplitude manipulation
  - 4.2 Targeted optimization
  - 4.3 Vector arithmetic
  - 4.4 The three methods side by side
- 5. Applications — Improve Alignment
  - 5.1 Safety and reliability
  - 5.2 Fairness and bias
  - 5.3 Persona and role
- 6. Applications — Improve Capability
  - 6.1 Multilingualism
  - 6.2 Knowledge management
  - 6.3 Logic and reasoning
- 7. Applications — Improve Efficiency
  - 7.1 Efficient training
  - 7.2 Efficient inference
- 8. Conclusion and Limitation
  - 8.1 Conclusion
  - 8.2 Limitation

---

## 1. Abstract and Introduction

### 1.1 Mechanistic interpretability as an observational science

- **MI** (Mechanistic Interpretability) = reverse-engineer a model into understandable components: *which* parts compute an output and *how*.
- Theory-focused reviews: MI as **observational science** (discovery). Newer reviews: begin to link understanding to use.

### 1.2 Two gaps in existing reviews

1. No sufficient **categorization and clear definition** of MI methods for practical use.
2. **Incomplete, overly general** application coverage → hard to turn insight into intervention.

Why now: external scaling (model, data, compute) is hitting bottlenecks ([[Lecture_10_Neural_Scaling_Laws#5.2 How expensive the next halving is|L10 §5.2]]) → improve the model from the "inside".

### 1.3 The Locate, Steer, and Improve pipeline

$$\text{interpretable objects (§2)} \to \text{Locate: 6 methods (§3)} \to \text{Steer: 3 methods (§4)} \to \text{Improve: alignment, capability, efficiency (§5–7)}$$

- Each method is described by **Methodological Formulation**, **Applicable Objects**, **Scope**.
- Applications are summarized as **MI paradigms** = recurring locate-then-steer pairs.
- Contributions: (1) pipeline framework, (2) application paradigms, (3) challenges + 200+ tagged papers.

![[02 - Attachments/RA3_fig1_overview.png|760]]

*The pipeline: objects (left) → six localizing methods feeding three steering methods (middle) → three themes, eight sub-areas (right).*

---

## 2. Interpretable Objects of LLMs

Decoder-only Transformer; normalization omitted.

### 2.1 Token embedding and the residual stream

$$x_i^0 = W_E[t_i] + p_i, \qquad W_E \in \mathbb R^{\lvert\mathcal V\rvert\times d_{\text{model}}}$$

$$x^{l,\text{mid}} = x^l + h^l_{\text{attn}}(x^l) \qquad\qquad\text{(1)}$$
^eq-1

$$x^{l+1} = x^{l,\text{mid}} + h^l_{\text{ffn}}(x^{l,\text{mid}}) \qquad\qquad\text{(2)}$$
^eq-2

$$\boxed{x^L = x^0 + \sum_l h^l_{\text{attn}} + \sum_l h^l_{\text{ffn}}}$$

- Additive → output decomposes into per-component contributions; each head/FFN studied by what it writes. Llama uses RoPE on Q, K instead of $p_i$ ([[Lecture_03_From_Sinusoidal_Limitations_to_RoPE|L3]]).

### 2.2 Multi-head attention

$$A^{l,h} = \operatorname{softmax}\!\left(\frac{(x^lW_Q^{l,h})(x^lW_K^{l,h})^\top}{\sqrt{d_{\text{head}}}}\right) \in \mathbb R^{N\times N} \qquad\qquad\text{(3)}$$
^eq-3

$$h^{l,h}_{\text{attn}} = A^{l,h}(x^lW_V^{l,h})W_O^{l,h}, \qquad h^l_{\text{attn}} = \sum_{h=1}^H h^{l,h}_{\text{attn}}$$

- $W_{Q,K,V} \in \mathbb R^{d_{\text{model}}\times d_{\text{head}}}$, $W_O \in \mathbb R^{d_{\text{head}}\times d_{\text{model}}}$. Sum over heads = concat + one $W_O$, split per head.

### 2.3 The FFN as a key–value memory, and neurons

$$h^l_{\text{ffn}} = \sigma(x^{l,\text{mid}}W_{\text{up}}^l)\,W_{\text{down}}^l = \sum_j s^l_j\, v^l_j, \qquad s^l_j = \sigma(x^{l,\text{mid}}\cdot k^l_j) \qquad\qquad\text{(4)}$$
^eq-4

| Part | What it is | Role |
|---|---|---|
| key $k_j^l$ | column $j$ of $W_{\text{up}} \in \mathbb R^{d_{\text{model}}\times d_{\text{ff}}}$ | pattern detector |
| activation $s^l$ | $\sigma(x^{l,\text{mid}}W_{\text{up}})$ | how strongly each key matches |
| value $v_j^l$ | row $j$ of $W_{\text{down}} \in \mathbb R^{d_{\text{ff}}\times d_{\text{model}}}$ | what neuron $j$ writes |

> [!warning] Possible source inconsistency
> The paper says key = "row" of $W_{\text{up}}$, value = "column" of $W_{\text{down}}$; with its shapes and row vectors it is the reverse. Meaning unchanged.

SwiGLU adds $W_{\text{gate}}$ ([[Lecture_08_Activations|L8]]); paper uses the plain FFN.

### 2.4 Sparse autoencoder features

- **Polysemantic** neuron ← **superposition**: more features than dimensions, stored as nearly orthogonal directions. SAE → **monosemantic** features. Trained layer-wise.

$$a = \sigma(x^lW_{\text{enc}} + b_{\text{enc}}), \qquad \hat x^l = aW_{\text{dec}} + b_{\text{dec}} \qquad\qquad\text{(5)}$$
^eq-5

$$\mathcal L = \lVert x^l - \hat x^l\rVert_2^2 + \lambda\lVert a\rVert_1, \qquad d_{\text{SAE}} \gg d_{\text{model}}$$

- Feature $f_j$ = row $j$ of $W_{\text{dec}}$ (a direction); activation $a_j$ = its strength. $\ell_1$ → few active → one concept each; reconstruction → features still explain $x^l$.

### 2.5 Notation summary

| Object | Notation | Static / dynamic |
|---|---|---|
| Token embedding | $W_E$; $x_i^0$ | static; dynamic |
| Residual stream | $x^l$, $x^{l,\text{mid}}$ | dynamic |
| Attention | $W_{Q,K,V,O}^{l,h}$; $A^{l,h}$, $h^{l,h}_{\text{attn}}$, $h^l_{\text{attn}}$ | static; dynamic |
| FFN | $W_{\text{up}}^l$, $W_{\text{down}}^l$; $h^l_{\text{ffn}}$ | static; dynamic |
| Neuron | $k_j^l$, $v_j^l$; $s^l$ | static; dynamic |
| SAE feature | $f_j$; $a_j$ | static; dynamic |
| Circuit | $(\mathcal O, \mathcal E)$ | graph of objects and edges |

---

## 3. Localizing Methods

Which objects are responsible for a behaviour?

### 3.1 Magnitude analysis

$$s_j = f(o_j) \in \{\lVert o_j\rVert_p,\ \max_k\lvert(o_j)_k\rvert\}, \qquad \text{keep } \arg\operatorname{top}k_j\, s_j$$

- Parameters: outliers (cf. quantization, [[ATML_Lecture_13 - Model Compression#4.9 When quantization struggles — the outlier problem|ATML L13 §4.9]]). Representations: neuron/SAE activation norms, $\lVert h^{l,h}_{\text{attn}}\rVert$ → influential heads.
- $\lVert x^l - x'^l\rVert$ (contrastive inputs) → where task info diverges; $\lVert x^l - x^{l+1}\rVert$ small → redundant layer.
- **Training-free, data-dependent.** = magnitude pruning idea ([[ATML_Lecture_13 - Model Compression#3.4 How to score groups|ATML L13 §3.4]]).

### 3.2 Causal attribution

$$\Delta F(o) = F\big(\mathrm{do}(o \leftarrow \tilde o)\big) - F(o)$$

- $\mathrm{do}$ = set, not observe. **Patching**: swap in counterfactual state → where info enters (Eiffel/Colosseum: flips Rome→Paris). **Ablation**: zero → is it **necessary**?
- Large $\lvert\Delta F\rvert$ → **critical mediator**. Targets $x^l$, $h^l_{\text{ffn}}$, $h^{l,h}_{\text{attn}}$, edges.
- Rigorous but **one forward pass per object** (linear cost).

### 3.3 Gradient detection

$$s_j = \lVert\nabla_{o_j}F\rVert \quad\text{or}\quad s_j = \nabla_{o_j}F^\top o_j, \qquad F(o_j + \Delta o_j) \approx F(o_j) + \nabla_{o_j}F^\top\Delta o_j$$

- $\Delta o_j = -o_j$ → $\Delta F \approx -\nabla F^\top o_j$: **one backward pass estimates every ablation effect**. Same as SNIP ([[ATML_Lecture_13 - Model Compression#3.4 How to score groups|ATML L13 §3.4]]).
- Any object: inputs/positions/layers, neurons, heads, parameter blocks. Data-dependent; screening step before causal attribution; contrastive gap $\lvert\text{logit}(x) - \text{logit}(x_{\text{cf}})\rvert$.

![[02 - Attachments/CS5326_RA3_causal_vs_gradient.svg|780]]

*(a) Patching measures $\Delta F$ exactly, one pass per object. (b) The gradient is the tangent-line estimate of the same ablation; the gap is the curvature it ignores.*

### 3.4 Probing

$$\hat y = g_\psi(z) = \operatorname{softmax}(W_Pz), \qquad D = \{(z, y)\}$$

- Train per candidate object; rank by decoding accuracy. Objects: $x^l$, $x^{l,\text{mid}}$, head/FFN outputs, $s^l$, $a_j$.
- **Supervised**: labels + training. **Decodable ≠ used** → validate with causal attribution (functional necessity).

### 3.5 Vocabulary projection

$$p = \operatorname{softmax}(zW_U), \qquad W_U \in \mathbb R^{d_{\text{model}}\times\lvert\mathcal V\rvert} \quad\text{(Logit Lens)}$$

- "What would it predict if it stopped here" — legitimate because the stream is one shared space decoded by $W_U$.
- On $x^l$: layer where traits emerge. On heads: **Name Mover** (copies name to output), **Copy Suppression** (lowers already-copied tokens). On $v_j^l$, $f_j$: tokens promoted.
- **Zero-shot**, no training.

| | Probing | Logit lens |
|---|---|---|
| Decoder | trained $W_P$ | frozen $W_U$ |
| Reads | any labelled concept | vocabulary tokens only |
| Cost | labels + training | free |

### 3.6 Circuit discovery

- Graph $(\mathcal O, \mathcal E)$, edge $e_{ij}$ = flow $o_i \to o_j$. Circuit $\mathcal C \subseteq \mathcal E$ is **faithful** if $F(x)$ is preserved when all other edges are patched/ablated.
- Three routes: (1) intervention search (patching/ablation), (2) attribution edge scoring (gradients), (3) feature replacement models (SAE, **transcoder** = SAE imitating an MLP's input→output) → attribution graphs.
- Scope: **minimal sufficient subgraph** across layers. = causal attribution + gradient at edge level.

### 3.7 The six methods side by side

| Method | Question | Training? | Cost | Objects |
|---|---|---|---|---|
| Magnitude | Which are large? | no (data-dependent) | lowest | weights, activations, layers |
| Causal attribution | Does changing it change output? | no | high, linear in #objects | $x^l$, head/FFN outputs, edges |
| Gradient | How sensitive is output? | no | 1 backward pass | inputs, activations, parameters |
| Probing | What info does it contain? | yes (probe) | labels + training | $x^l$, head/FFN outputs, $s^l$, $a_j$ |
| Vocab projection | Which tokens does it promote? | no (zero-shot) | low | $x^l$, heads, $v_j^l$, $f_j$ |
| Circuit discovery | Which pathway? | sometimes (SAE/transcoder) | high | edges |

![[02 - Attachments/CS5326_RA3_screen_confirm.svg|780]]

*Cheap methods propose, causal attribution confirms (circuit discovery at edge level), confirmed objects go to steering.*

---

## 4. Steering Methods

Change the localized objects to change outputs.

### 4.1 Amplitude manipulation

$$\tilde o \in \{0,\ \mathbb E[o],\ o_{\text{tgt}}\} \quad\text{(ablate / mean / patch)}, \qquad \tilde o = \alpha\cdot o \quad\text{(scale)}$$

- Same operations as §3.2; goal differs: **diagnose** vs **intervene** on pre-localized objects.
- Ablate/patch: outputs, $s^l$, $a_j$, edges (fix language/knowledge confusion, cut compute). Scale: $s^l$, $a_j$, steering vectors.
- **Inference-time, training-free, nothing stored.**

### 4.2 Targeted optimization

$$w_{\text{new}} \leftarrow w - \eta\cdot\nabla_w\mathcal L(D_{\text{steer}}), \qquad \theta\setminus w \text{ frozen (or } w \text{ gets higher } \eta)$$

- Fine-grained: $k_j^l$, $v_j^l$, $W_{\text{down}}^l$ (dense factual knowledge). Coarse: whole head/FFN/block (broad behaviours).
- **Persistent, surgical**; = selective fine-tuning ([[ATML_Lecture_10 - Fine-Tuning#7.2 Selective parameter tuning|ATML L10 §7.2]]) with $w$ from localization.

### 4.3 Vector arithmetic

$$\hat z = z + \alpha\cdot v \qquad (\text{linear representation hypothesis})$$

- Hidden states ($x^l$, $h^{l,h}_{\text{attn}}$): $v$ = contrastive activation mean (Rimsky et al. 2024) or SAE feature $f_j$.
- Parameters: **task vector** $v = \theta_{\text{ft}} - \theta_{\text{base}}$; add = transfer skill, subtract = remove.
- Scope: **additive directionality**; no further training, removable.

### 4.4 The three methods side by side

| | Amplitude | Targeted optimization | Vector arithmetic |
|---|---|---|---|
| Operation | $\tilde o \in \{0, \mathbb E[o], o_{\text{tgt}}\}$ or $\alpha o$ | $w \leftarrow w - \eta\nabla_w\mathcal L$ | $\hat z = z + \alpha v$ |
| Acts on | activations, outputs, edges | localized weight subset | hidden states or parameters |
| Training | none | gradient | none |
| Persistence | per forward pass | permanent | additive, removable |
| Scope | inference-time activation control | persistence + surgical precision | additive directionality |

![[02 - Attachments/CS5326_RA3_steering.svg|760]]

*(a) Rescale or replace $o$. (b) Shift $z$ along $v = \mu^+ - \mu^-$. (c) Update only the localized subset $w$.*

---

## 5. Applications — Improve Alignment

![[02 - Attachments/CS5326_RA3_app_matrix.svg|640]]

*Methods used by each application area (blue = localize, orange = steer). §5.1 names objects but no localizing method; in §7.2 layer skipping/token pruning counted as ablation.*

### 5.1 Safety and reliability

| Paradigm | Locate | Steer |
|---|---|---|
| Component-level | heads, neurons, SAE features for toxicity, harm, hallucination | ablate/downscale (amplitude); or persistent targeted optimization |
| Vector arithmetic | directions for truthfulness, refusal, instruction following | inject steering vectors |

### 5.2 Fairness and bias

$$\text{causal attribution + magnitude (screen → confirm)} \to \text{amplitude or targeted optimization}$$

- Bias (gender, demographic, cultural) traced via zero ablation / patching to heads, FFNs, residual states; edges scored by magnitude then validated causally.

### 5.3 Persona and role

| Paradigm | How |
|---|---|
| Vector arithmetic (primary) | opposing-persona counterfactuals → vectors added to stream; controls **sycophancy**, role-play, traits |
| Component-level | locate value/personality components → amplitude or targeted optimization |
| Evaluation | probing locates persona representations; similarity to persona vectors = alignment metric |

---

## 6. Applications — Improve Capability

### 6.1 Multilingualism

| Paradigm | Locate | Steer |
|---|---|---|
| Language-specific features | magnitude on neuron/SAE activations | zero or scale (amplitude) → output-language control |
| Residual stream | vocab projection + magnitude → **late layers** | steering vectors (parallel data, or from language neurons/features) → fix **language inconsistency** |

### 6.2 Knowledge management

| Paradigm | Locate | Steer |
|---|---|---|
| **Updating** (editing, unlearning) | causal attribution, probing (+ gradient, vocab proj.); magnitude for SAE features | targeted optimization (ROME/MEMIT FFN edits); amplitude (gated control, SAE unlearning) |
| **Retention** (continual updates) | circuit discovery, causal attribution; probing for side effects | head/FFN amplitude (pruning, controlled attention); restricted targeted optimization |
| **Consolidation** (merge skills) | probing → compatible subspaces | vector arithmetic (task vectors) |

### 6.3 Logic and reasoning

| Paradigm | Locate | Steer |
|---|---|---|
| Arithmetic | causal attribution, magnitude | targeted optimization on heads/FFNs/layers |
| Strategy steering | magnitude, cross-model feature discovery | strategy vectors (vector) or scale features (amplitude) |
| Reliability | probing / stepwise verification; gradient token influence on CoT | re-generate flagged steps |

---

## 7. Applications — Improve Efficiency

### 7.1 Efficient training

- **Sparse fine-tuning** (targeted optimization) on intrinsic subsets vs **PEFT** adding modules like LoRA ([[ATML_Lecture_10 - Fine-Tuning#7. Parameter-Efficient Fine-Tuning (PEFT)|ATML L10 §7]]). Locate by gradient/magnitude → update $k_j^l, v_j^l$; ~**0.1% of neurons** via causal attribution; heads via $A^{l,h}$; circuit subgraphs. Matches or beats full FT.
- **Training-dynamics monitoring** (magnitude): **induction-head** attention ("…A B … A → B") = ICL onset; weight norms, gradients, activations → phase transitions validation loss misses.

### 7.2 Efficient inference

| Paradigm | Level | How |
|---|---|---|
| Selective computation | data | gradient/magnitude prune tokens + **KV cache** ([[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#4. KV Cache\|L6 §4]]); circuit discovery keeps critical heads |
| Selective computation | model | magnitude/probing on stream or router → skip layers, **MoE experts** ([[Lecture_09_FFNs_Dense_and_MoE#4.1 Experts and the router\|L9 §4.1]]); run critical subnetworks |
| Adaptive quantization | layer | sensitivity via magnitude (outliers, $x^l$), gradient, vocab proj. → robust layers fewer bits ([[ATML_Lecture_13 - Model Compression#4.10 Mixed precision, combining methods, and architecture search\|ATML L13 §4.10]]) |

---

## 8. Conclusion and Limitation

### 8.1 Conclusion

- MI reframed from observational → actionable; advances most effective when grounded in explicit mechanistic intervention.

### 8.2 Limitation

- **Dense LLMs only**: MoE (routing, sparse experts) and vision (modality-specific representations) left to future work.
- **No standard evaluation of localization** → can't show components are **causally optimal**; applications often rely on one method. Partial fix: several methods converging on the same region.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Token embedding | $x_i^0 = W_E[t_i] + p_i$ | [[#2.1 Token embedding and the residual stream\|§2.1]] |
| Residual update ([[#^eq-1\|(1)]], [[#^eq-2\|(2)]]) | $x^{l,\text{mid}} = x^l + h^l_{\text{attn}}$, $x^{l+1} = x^{l,\text{mid}} + h^l_{\text{ffn}}$ | [[#2.1 Token embedding and the residual stream\|§2.1]], [[Lecture_05_Attention_and_Multi_Head_Attention#4. Residual Connections and Layer Normalization\|L5 §4]] |
| Unrolled stream | $x^L = x^0 + \sum_l h^l_{\text{attn}} + \sum_l h^l_{\text{ffn}}$ | [[#2.1 Token embedding and the residual stream\|§2.1]] |
| Attention score ([[#^eq-3\|(3)]]) | $A^{l,h} = \operatorname{softmax}\big((x^lW_Q)(x^lW_K)^\top/\sqrt{d_{\text{head}}}\big)$ | [[#2.2 Multi-head attention\|§2.2]], [[Lecture_05_Attention_and_Multi_Head_Attention#3. Multi-Head Attention: The First Pass\|L5 §3]] |
| Head / block output | $h^{l,h}_{\text{attn}} = A^{l,h}(x^lW_V)W_O$, $h^l_{\text{attn}} = \sum_h h^{l,h}_{\text{attn}}$ | [[#2.2 Multi-head attention\|§2.2]] |
| FFN as memory ([[#^eq-4\|(4)]]) | $h^l_{\text{ffn}} = \sigma(xW_{\text{up}})W_{\text{down}} = \sum_j s_j v_j$, $s_j = \sigma(x\cdot k_j)$ | [[#2.3 The FFN as a key–value memory, and neurons\|§2.3]], [[Lecture_09_FFNs_Dense_and_MoE#1.2 The FFN equations and shapes\|L9 §1.2]] |
| SAE ([[#^eq-5\|(5)]]) | $a = \sigma(x^lW_{\text{enc}} + b_{\text{enc}})$, $\hat x^l = aW_{\text{dec}} + b_{\text{dec}}$ | [[#2.4 Sparse autoencoder features\|§2.4]] |
| SAE loss | $\lVert x^l - \hat x^l\rVert_2^2 + \lambda\lVert a\rVert_1$ | [[#2.4 Sparse autoencoder features\|§2.4]] |
| Magnitude score | $s_j = \lVert o_j\rVert_p$ or $\max_k\lvert(o_j)_k\rvert$; layer distance $\lVert x^l - x^{l+1}\rVert$ | [[#3.1 Magnitude analysis\|§3.1]] |
| Causal effect | $\Delta F(o) = F(\mathrm{do}(o\leftarrow\tilde o)) - F(o)$ | [[#3.2 Causal attribution\|§3.2]] |
| Gradient score | $\lVert\nabla_{o_j}F\rVert$ or $\nabla_{o_j}F^\top o_j$ | [[#3.3 Gradient detection\|§3.3]], [[ATML_Lecture_13 - Model Compression#3.4 How to score groups\|ATML L13 §3.4]] |
| Linear probe | $\hat y = \operatorname{softmax}(W_Pz)$ | [[#3.4 Probing\|§3.4]] |
| Logit lens | $p = \operatorname{softmax}(zW_U)$ | [[#3.5 Vocabulary projection\|§3.5]] |
| Faithful circuit | $\mathcal C \subseteq \mathcal E$ preserves $F(x)$ with other edges ablated | [[#3.6 Circuit discovery\|§3.6]] |
| Amplitude manipulation | $\tilde o \in \{0, \mathbb E[o], o_{\text{tgt}}\}$ or $\alpha o$ | [[#4.1 Amplitude manipulation\|§4.1]] |
| Targeted optimization | $w \leftarrow w - \eta\nabla_w\mathcal L(D_{\text{steer}})$, $\theta\setminus w$ frozen | [[#4.2 Targeted optimization\|§4.2]] |
| Vector arithmetic | $\hat z = z + \alpha v$; task vector $\theta_{\text{ft}} - \theta_{\text{base}}$ | [[#4.3 Vector arithmetic\|§4.3]] |
| Contrastive vector | $v = \mu^+ - \mu^-$ (class means of $x^l$) | [[#4.3 Vector arithmetic\|§4.3]] |

---

## Summary

- **Pipeline ([[#1. Abstract and Introduction|§1]])**
  - Observational MI → actionable engineering: **Locate → Steer → Improve**.
  - Gaps fixed: no practical categorization of methods; application coverage too general.
  - Motivation: external scaling hits bottlenecks → improve from inside.
  - Each method = formulation + applicable objects + scope; applications = locate-then-steer paradigms.

- **Objects ([[#2. Interpretable Objects of LLMs|§2]])**
  - Residual stream is additive → $x^L$ = sum of every component's output → decomposable.
  - MHA = sum of heads, each writes $A(xW_V)W_O$.
  - FFN neuron: key (column of $W_{\text{up}}$) detects, value (row of $W_{\text{down}}$) writes; paper swaps row/column.
  - Superposition → polysemantic neurons; overcomplete SAE + $\ell_1$ → monosemantic $f_j$, activations $a_j$.
  - Static = parameters ($W$, $k_j$, $f_j$); dynamic = per-input ($x^l$, $A$, $s^l$, $a_j$).

- **Localizing ([[#3. Localizing Methods|§3]])**
  - Magnitude: norm/max scores; training-free, data-dependent; outliers, influential heads, redundant layers.
  - Causal attribution: $\Delta F$ under patching (where info enters) or ablation (necessary?); one pass per object.
  - Gradient: grad × value = first-order ablation estimate for all objects in one backward pass → screening.
  - Probing: trained decoder; decodable ≠ used → confirm causally.
  - Logit lens: frozen $W_U$, zero-shot, tokens only; name-mover vs copy-suppression heads.
  - Circuit: faithful minimal edge subgraph; intervention, attribution or SAE/transcoder.
  - Recurring pattern: cheap methods propose, causal attribution confirms.

- **Steering ([[#4. Steering Methods|§4]])**
  - Amplitude: zero/mean/target/scale at inference; same ops as attribution, different goal.
  - Targeted optimization: gradient-update only localized weights; persistent, surgical.
  - Vector arithmetic: $z + \alpha v$; $v$ from contrastive means, SAE features, or task vectors; assumes linear concepts; removable.

- **Alignment ([[#5. Applications — Improve Alignment|§5]])**
  - Safety: ablate/retrain toxicity & hallucination components; steer truthfulness, refusal, instruction-following directions.
  - Fairness: causal attribution + magnitude screening → amplitude or targeted optimization.
  - Persona: vector arithmetic first (sycophancy, traits), then component manipulation; probing/persona-vector similarity evaluates.

- **Capability ([[#6. Applications — Improve Capability|§6]])**
  - Multilingual: scale language neurons/features, or steer late layers to fix language inconsistency.
  - Knowledge: update (ROME/MEMIT, SAE unlearning), retain (suppress interference, restrict updates), consolidate (task vectors).
  - Reasoning: fine-tune arithmetic carriers, steer strategy features, probe steps → re-generate.

- **Efficiency ([[#7. Applications — Improve Efficiency|§7]])**
  - Sparse fine-tuning of intrinsic subsets (~0.1% neurons) instead of added PEFT modules.
  - Induction-head attention / weight norms catch phase transitions validation loss misses.
  - Inference: prune tokens/KV cache, skip layers & MoE experts, mixed-precision bits by layer sensitivity.

- **Limitation ([[#8. Conclusion and Limitation|§8]])**
  - Dense LLMs only (MoE, vision left out).
  - No localization benchmark → can't prove causal optimality; cross-method convergence is a partial check.
