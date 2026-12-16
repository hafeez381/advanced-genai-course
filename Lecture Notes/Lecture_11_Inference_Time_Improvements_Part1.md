---
type: lecture
course: "[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]"
source:
  - "[[008-Inference-timeImprovement-And-Reasoning-part1_2.pdf]]"
tags:
  - course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_10_Neural_Scaling_Laws]] · → [[Lecture_12_Evaluation_and_Benchmarks]] · Cheatsheet: [[Lecture_11_Inference_Time_Improvements_Part1_Cheatsheet]]
Concepts: [[Test-Time Compute]], [[Decoding]], [[In-Context Learning]], [[Chain of Thought]], [[Self-Consistency]], [[Best-of-N]], [[Tree of Thoughts]], [[Monte Carlo Tree Search]]
%% nav:end %%

> [!info] Study time: about 3 h 30 min
> Reading about 2 h 30 min and taking notes about 1 h . Estimated from the note's length (19,692 words) read at 130 words per minute (moderate maths: 25 formulas per 1,000 words), plus note-taking at 40% of the reading time. Blank-page recall and practice questions are extra.

# Inference-Time Improvements and Reasoning, Part 1 (CS5326, Lecture 11)

*[[Lecture_10_Neural_Scaling_Laws#16. Answer-Time Compute|Lecture 10 §16]] ended by asking how much more a trained model can achieve if we spend extra compute on each question instead of on a bigger model. This lecture answers that question in detail. With the weights frozen, it covers how tokens are read out, what goes into the context, how calls are organized, and how many candidate answers are combined into one.*

> [!info] Overlap with [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning|ATML Lecture 12]]
> About a third of this deck repeats material from [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning|ATML Lecture 12 (Test-Time Scaling)]]: chain of thought and Plan-and-Solve ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#2. Sequential Scaling — Think Longer|ATML L12 §2]]), self-consistency and best-of-N ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#3. Parallel Scaling — Think Wider|ATML L12 §3]]), coverage vs selection ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.1 Solution coverage vs selection accuracy|ATML L12 §4.1]]), and process reward models and tree search ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.3 Process verification|ATML L12 §4.3]], [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.4 From verification to search|§4.4]], [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#7.3 Tree search and MCTS|§7.3]]). Decoding repeats [[ATML_Lecture_7 - LLM Foundations#6. Decoding|ATML L7 §6]]. Most of the rest is new in this course: contrastive and constrained decoding, the two explanations of in-context learning, the controller view of test-time compute, the binomial analysis of voting, the three-verifier analysis of best-of-N, Tree of Thoughts, the bandit view of MCTS (Monte Carlo tree search), and RAP (Reasoning via Planning) and LATS (Language Agent Tree Search). Each overlapping section below links to its ATML counterpart.

The deck now covers parts 1–3 of the topic: it runs through best-of-N and its verifiers to search over reasoning ([[#7. Search over Reasoning|§7]]). Refinement loops, reasoning models and the later rows of the roadmap ([[#1.5 Roadmap|§1.5]]) come in the next part.

## Topic Inventory

- 1. Why Inference Time
  - 1.1 The gap between what a model can do and what it does
  - 1.2 Three reasons to work at this layer
  - 1.3 The four levers
  - 1.4 Fixed computation per token
  - 1.5 Roadmap
- 2. Decoding
  - 2.1 From logits to probabilities
  - 2.2 Greedy decoding and beam search
  - 2.3 Pure sampling and the long tail
  - 2.4 Temperature
  - 2.5 Truncation - top-k, nucleus and min-p
  - 2.6 Contrastive methods
  - 2.7 Three choices of weak predictor
  - 2.8 Classifier-free guidance and the cost of contrast
  - 2.9 Constrained decoding
  - 2.10 The gap that remains after decoding
- 3. In-Context Learning and Prompting
  - 3.1 In-context learning
  - 3.2 View one - the model infers which task it is in
  - 3.3 Worked example - capital or largest city
  - 3.4 How the transformer implements the Bayesian view
  - 3.5 View two - the forward pass runs a learning algorithm
  - 3.6 Worked example - learning y = 2x in one pass
  - 3.7 In-context learning is powerful but brittle
  - 3.8 Chain of thought
  - 3.9 Why chain of thought works
  - 3.10 Variants that add structure to the chain
  - 3.11 The cost of a chain
- 4. The System Around the Model
  - 4.1 The baseline - one prompt, one response
  - 4.2 The token-generation loop
  - 4.3 Model, decoder, controller and evaluator
  - 4.4 Who implements what
- 5. Test-Time Compute
  - 5.1 Six ways to allocate extra effort
  - 5.2 A fixed budget and a cost model
  - 5.3 Inference procedures and the controller
  - 5.4 What an adaptive controller uses
  - 5.5 Two levels of control
  - 5.6 Computation and latency are different
- 6. Sample and Aggregate
  - 6.1 How to sample and how to combine
  - 6.2 Self-consistency
  - 6.3 Worked example - five chains on the pen problem
  - 6.4 Majority of three chains
  - 6.5 Majority of five chains
  - 6.6 The general majority formula
  - 6.7 With two answers, voting cuts both ways
  - 6.8 Plurality - real questions have many wrong answers
  - 6.9 When voting helps, and what it costs
  - 6.10 Universal self-consistency
  - 6.11 Best-of-N - replace the vote with a scorer
  - 6.12 Coverage - is there a correct candidate at all
  - 6.13 Case 1 - a perfect verifier
  - 6.14 Case 2 - a noisy accept-or-reject verifier
  - 6.15 Case 3 - a scorer that can be fooled
  - 6.16 Best-of-N under three verifiers
  - 6.17 Ensembles across models
  - 6.18 When sampling pays off, and the gap that remains
- 7. Search over Reasoning
  - 7.1 Process reward models and PRM beam search
  - 7.2 From independent chains to a tree
  - 7.3 Three ingredients and Tree of Thoughts
  - 7.4 Worked example - the Game of 24
  - 7.5 Monte Carlo tree search - the motivation
  - 7.6 The multi-armed bandit problem
  - 7.7 The selection rule (UCT)
  - 7.8 Worked example - UCT over three iterations
  - 7.9 The four phases of MCTS
  - 7.10 From game trees to reasoning trees
  - 7.11 RAP - the model as agent and as world model
  - 7.12 LATS - search with a real environment
  - 7.13 When search pays off, and what it costs
  - 7.14 A map of the methods, and the gap that remains

---

## Concept Map

![[02 - Attachments/CS5326_L11_concept_map.svg|850]]

*The lecture is a ladder in which each method closes the gap left by the one before it (the roadmap of [[#1.5 Roadmap|§1.5]]). The frame on the left is the frozen model with its four levers ([[#1. Why Inference Time|§1]]), the system around it ([[#4. The System Around the Model|§4]]) and the compute budget it spends ([[#5. Test-Time Compute|§5]]). The ladder runs from decoding ([[#2. Decoding|§2]]) to prompting ([[#3. In-Context Learning and Prompting|§3]]), sample and aggregate ([[#6. Sample and Aggregate|§6]]) and search over reasoning ([[#7. Search over Reasoning|§7]]); the gap labelled on each arrow is the one the lecture names.*

**The lecture in one walk-through.**

1. With frozen weights there are four levers (readout, input, computation, system), and a single forward pass gives fixed compute per token, so more compute comes only from more tokens inside the model or more calls outside it: generate more, then select well ([[#1. Why Inference Time|§1]]).
2. The readout lever is decoding: softmax turns a logit gap $\Delta z$ into a probability ratio $e^{\Delta z}$, temperature $T > 0$ divides it by $T$, top-$k$, top-$p$ and min-$p$ cut the unreliable tail, contrastive scoring $\ln p_{\text{strong}} - \ln p_{\text{weak}}$ and classifier-free guidance reshape it, and constrained decoding masks illegal tokens; but it works one token at a time and cannot repair a wrong plan ([[#2. Decoding|§2]]).
3. The input lever is prompting. In-context learning is read either as a Bayesian posterior over hidden tasks or as one gradient step realised by linear attention, and chain of thought turns written steps into a scratchpad; yet a chain of $k$ steps each independently right with probability $q$ succeeds with $P(\text{chain correct}) = q^k$ ($0.95^{10} \approx 0.60$), and one chain is one unchecked sample ([[#3. In-Context Learning and Prompting|§3]]).
4. The frame names the parts that would run many chains, the model, decoder, controller and evaluator ([[#4. The System Around the Model|§4]]), and the six ways to allocate extra effort, with cost $C_{\text{total}} \approx C_{\text{prompt}} + N L c_g + N c_v + C_{\text{tools}}$ ([[#5. Test-Time Compute|§5]]).
5. Sample and aggregate draws many chains and combines them by agreement, by a scorer or by a judge: a majority of $N$ chains is a binomial tail (0.648, 0.683 and 0.903 for $N = 3, 5, 41$ at $p = 0.6$) and hurts when $p < 0.5$ with two answers ([[#6. Sample and Aggregate|§6]]).
6. Best-of-$N$ is capped by coverage $1 - (1-p)^N$, and the verifier decides how much is delivered: a perfect one delivers all of it, a noisy accept-or-reject one plateaus at $p a_{\text{TP}}/(p a_{\text{TP}} + (1-p)b_{\text{FP}})$, and a foolable scorer peaks and then falls ([[#6.12 Coverage - is there a correct candidate at all|§6.12]]–[[#6.16 Best-of-N under three verifiers|§6.16]]). Independent samples still pay full price for every failed chain ([[#6.18 When sampling pays off, and the gap that remains|§6.18]]).
7. Search over reasoning judges partial solutions and prunes early: process-reward-model (PRM) beam search keeps the best $b$ of $b \times k_{\text{br}}$ extensions, Tree of Thoughts lifts the Game of 24 from 4% to 74% with $b = 5$, and Monte Carlo tree search (MCTS) balances exploitation and exploration with the upper-confidence-bound-applied-to-trees rule $\operatorname{UCT}(s, a) = Q(s, a) + c\sqrt{\ln N(s)/N(s, a)}$ (for $N(s, a) \ge 1$) through select, expand, evaluate and backpropagate ([[#7. Search over Reasoning|§7]]).
8. RAP (Reasoning via Planning) lets the model act as agent and world model, and LATS (Language Agent Tree Search) executes actions in a real environment; search pays off when tasks decompose and partial states are scorable, but the evaluator is still the model that may have erred, which leads into the next part ([[#7.11 RAP - the model as agent and as world model|§7.11]]–[[#7.14 A map of the methods, and the gap that remains|§7.14]]).

---

## 1. Why Inference Time

### 1.1 The gap between what a model can do and what it does

The lecture's question is: **we already have a trained language model; can we obtain better answers from it without changing its parameters?**

The professor's analogy is a student sitting the same exam twice. The first time, every question must be answered instantly, in ink, with no scratch paper, no calculator and no textbook. The second time, the student may use scratch paper and a calculator, look things up, try a hard question several ways, and check the answer before handing it in. **The student's knowledge is identical on both days. The score is not.**

A trained model is in the same position. Its weights hold a fixed body of knowledge and skill, but how much of that skill shows up in the answer depends on the conditions under which we ask. ==**Inference-time methods** are everything we do after training to close the gap between what a model can do and what it does by default. The weights stay frozen; we change the conditions of the exam.==

The gap is not small. The same frozen model can score very differently on the same task depending on how it is used, and that difference is ==**often larger than the gap between one model generation and the next**==.

### 1.2 Three reasons to work at this layer

1. ==**The weights are often out of reach.** Most strong models sit behind an **API** (Application Programming Interface): we send text and receive text, nothing else.== Any improvement has to come from outside.
2. ==**Training is slow and expensive; inference-time changes are immediate and reversible.**== Fine-tuning needs data, compute and evaluation, and a bad fine-tune is costly to undo. A changed prompt, an added verification step or a different sampling setting takes effect on the next request and can be reverted on the one after.
3. ==**Some capabilities are easier to build around a model than into it.** Fresh knowledge changes daily, so it is better retrieved than memorized. Exact arithmetic is better delegated to a calculator. Long, deliberate reasoning needs working space that a single pass through the network does not provide.==

### 1.3 The four levers

If the weights cannot change, only four things can, and every method in this topic pulls one or more of them:

![[02 - Attachments/L11_four_levers.png|650]]

*The four levers around a frozen model. The input (lever 2) and the readout (lever 1) sit on either side of the model; the computation (lever 3) is the loop that feeds outputs back in; the system (lever 4) is everything around the model: tools, retrievers, tests and judges.*

| Lever               | What changes                                                               | Covered in                                                      |
| ------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------- |
| ==**The readout**==     | ==how tokens are chosen from the output distribution==                         | [[#2. Decoding\|§2]]                                            |
| ==**The input**==       | ==what the model sees in its context window==                                  | [[#3. In-Context Learning and Prompting\|§3]]                   |
| ==**The computation**== | ==how many tokens and calls are spent per answer, and how they are organized== | [[#5. Test-Time Compute\|§5]]–[[#7. Search over Reasoning\|§7]] |
| ==**The system**==      | ==what surrounds the model: tools, verifiers, caches, routers==                | [[#4. The System Around the Model\|§4]]                         |

### 1.4 Fixed computation per token

One observation explains most of the lecture. A transformer with $L_{\text{layers}} \in \mathbb{Z}_{\ge 1}$ layers pushes every token through the same $L_{\text{layers}}$ layers, whether the question is "what is 2 + 2" or a hard proof. So ==**a single forward pass gives a fixed amount of computation per token**, however difficult the problem==.

*Notation made precise:* the slides write $L$ for the transformer layer count; here it is $L_{\text{layers}}$ so that $L$ stays reserved for the average generated length in [[#5.2 A fixed budget and a cost model|§5.2]].

There are only two ways to give a hard problem more computation without touching the weights:

1. ==**Produce more tokens.** Every generated token is another forward pass through the decoder, and that pass can read everything written so far. Writing intermediate work is therefore a way of thinking longer. This happens **inside** the transformer.==
2. ==**Make more calls.** Ask the model several times, in parallel or in sequence, and combine the results. This happens **outside** the transformer.==

*(These are the "sequential" and "parallel" families of [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#1.4 Four families of test-time scaling|ATML L12 §1.4]].)*

![[02 - Attachments/ATML_L12_tts_taxonomy.svg|640]]

*Reused from [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#1.2 Four design questions|ATML L12 §1.2]]. (a) The four design questions of test-time scaling. (b) The four families: "more tokens" here is the sequential family, "more calls" is the parallel family, and adding a verifier to choose among calls is the hybrid family. Latent scaling (thinking in hidden states) is not covered in this lecture.*

Both create a new problem: once there are many candidate steps or answers, we must decide which to trust. So ==most methods come as a pair, a way to spend more computation in a structured form and a way to select among the results==. The professor's slogan is ==**generate more, then select well.**==

### 1.5 Roadmap

Each method closes a gap left by the one before it. The whole topic spans both parts of the lecture; this note covers the first four rows.

| Topic | The idea | The gap that remains |
|---|---|---|
| ==Decoding== | choose each token more wisely | ==works one token at a time, so it cannot repair a wrong plan== |
| ==Prompting== | change what the model is asked to do, and let it write its reasoning | ==one chain of reasoning is one sample, and nothing checks it== |
| ==Sample and aggregate== | draw many chains and vote or score | ==independent samples waste compute on chains that failed early== |
| ==Search== | evaluate partial solutions and expand only the promising ones | ==the evaluator is usually the same model that made the mistake== |
| ==Refinement loops== | improve one answer using feedback, ideally from outside the model | ==still scaffolding that we must design by hand== |
| ==Reasoning models== | train the model to do the scaffolding internally | ==no amount of thinking produces a fact the model never saw== |
| ==Context augmentation== | bring missing knowledge in through the context window | ==treats the model as a black box== |
| ==Activation steering== | intervene on internal activations (see [[03 - Learning/CS6304 ATML/ATML Project/RA3_Actionable_MI#4. Steering Methods\|RA3 §4]]) | ==every method so far costs more tokens== |
| ==Efficiency== | make each token cheaper | ==the frozen-weights definition has fuzzy edges== |
| Boundary cases and agents | test the definition, then run the levers in a loop | leads into the next unit on agents |

![[02 - Attachments/CS5326_L11_method_map.svg|760]]

*How the methods of this note relate. The four levers sit around the frozen model: the input ([[#3. In-Context Learning and Prompting|§3]]) and readout ([[#2. Decoding|§2]]) on either side, the system ([[#4. The System Around the Model|§4]]) that runs the loop above it, and the computation ([[#5. Test-Time Compute|§5]]) below it. Computation splits into more tokens inside the model (chain of thought) and more calls outside it (sampling). One chain is one unchecked sample, so the dashed arrow leads to the three ways of selecting among many samples ([[#6. Sample and Aggregate|§6]]): agreement, a scorer, or a judge. Independent samples waste compute on chains that failed early, which leads to search over partial solutions ([[#7. Search over Reasoning|§7]]).*

---

## 2. Decoding

The readout is the lever closest to the model, so the lecture starts there. Most of this section is revision of [[ATML_Lecture_7 - LLM Foundations#6. Decoding|ATML L7 §6]] and the next-token distribution of [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.2 Next-token distribution and the causal mask|Lecture 6 §2.2]]; contrastive and constrained decoding ([[#2.6 Contrastive methods|§2.6]]–[[#2.9 Constrained decoding|§2.9]]) are new.

### 2.1 From logits to probabilities

At every step the model produces one real number per token in the vocabulary $\mathcal{V}$ (of size $|\mathcal{V}| \in \mathbb{Z}_{\ge 1}$), ==the **logits** $\vec z = (z_1, z_2, \dots, z_{|\mathcal{V}|})^\top \in \mathbb{R}^{|\mathcal{V}|}$==. A larger logit means the model favours that token more. Logits can be negative and do not sum to anything in particular, so ==the **softmax** $\operatorname{softmax} : \mathbb{R}^{|\mathcal{V}|} \to \Delta^{|\mathcal{V}|-1}$ turns them into probabilities== $\vec p = (p_1, \dots, p_{|\mathcal{V}|})^\top$ on the probability simplex $\Delta^{|\mathcal{V}|-1} = \{\vec p \in \mathbb{R}^{|\mathcal{V}|} : p_i \ge 0,\ \sum_{i=1}^{|\mathcal{V}|} p_i = 1\}$:

$$p_i = \operatorname{softmax}(\vec z)_i = \frac{e^{z_i}}{\sum_{j=1}^{|\mathcal{V}|} e^{z_j}}, \qquad i \in \{1, \dots, |\mathcal{V}|\}. \qquad\qquad\text{(1)}$$
^eq-1

**Notation used throughout this note.** Every vector is a column vector with an over-arrow ($\vec z \in \mathbb{R}^{|\mathcal{V}|}$, $\vec x_i, \vec w \in \mathbb{R}^d$), matrices are plain capital letters, and scalars are plain. The vocabulary is $\mathcal{V}$ of size $|\mathcal{V}|$ so that $V$ remains reserved for the attention value matrix ([[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]]). Logarithms are natural ($\ln$, base $e$) unless another base is stated. To keep one meaning per symbol, this note separates layer count $L_{\text{layers}}$ ([[#1.4 Fixed computation per token|§1.4]]), squared-error loss $\mathcal{L}(\vec w)$ ([[#3.5 View two - the forward pass runs a learning algorithm|§3.5]]), and average generated length $L$ ([[#5.2 A fixed budget and a cost model|§5.2]]); temperature $T > 0$ ([[#2.4 Temperature|§2.4]]) and bandit horizon $H$ ([[#7.6 The multi-armed bandit problem|§7.6]]); hidden task $\theta \in \Theta$ ([[#3.2 View one - the model infers which task it is in|§3.2]]) and model parameters $\theta_{\text{model}}$ ([[#4.2 The token-generation loop|§4.2]]); demonstration count $m$ ([[#3.2 View one - the model infers which task it is in|§3.2]]) and arm-play count $n_i$ ([[#7.6 The multi-armed bandit problem|§7.6]]) from the course sequence length $n$; beam width $b$ ([[#2.2 Greedy decoding and beam search|§2.2]], [[#7.1 Process reward models and PRM beam search|§7.1]]) from verifier rates $a_{\text{TP}}, b_{\text{FP}}$ ([[#6.14 Case 2 - a noisy accept-or-reject verifier|§6.14]]); chain steps $k$ ([[#3.11 The cost of a chain|§3.11]]) from top-$k$ cutoff $k_{\text{top}}$ ([[#2.5 Truncation - top-k, nucleus and min-p|§2.5]]), nearest-neighbour count $k_{\text{nn}}$ ([[#3.7 In-context learning is powerful but brittle|§3.7]]), and search branching factor $k_{\text{br}}$ ([[#7.1 Process reward models and PRM beam search|§7.1]]); feature dimension $d$ ([[#3.5 View two - the forward pass runs a learning algorithm|§3.5]]) from search depth $d_{\text{depth}}$ ([[#7.13 When search pays off, and what it costs|§7.13]]); total bandit payout $R$ ([[#7.6 The multi-armed bandit problem|§7.6]]) from tree state $s$ ([[#7.7 The selection rule (UCT)|§7.7]]); and candidate count $N$ ([[#5.2 A fixed budget and a cost model|§5.2]]–[[#6. Sample and Aggregate|§6]]) from node and edge visit-count functions $N(s), N(s, a)$ ([[#7.7 The selection rule (UCT)|§7.7]]–[[#7.9 The four phases of MCTS|§7.9]]).

*Notation made precise:* the slides write $V$ for the vocabulary size and bare $z_1, \dots, z_V$; here the vocabulary is $\mathcal{V}$ of size $|\mathcal{V}|$ and the logits form the column vector $\vec z \in \mathbb{R}^{|\mathcal{V}|}$.

==The exponential makes every score positive and stretches the differences between scores; dividing by the sum makes the results add to 1, so they form a probability distribution.== ==**Decoding** is the rule that turns this distribution into one emitted token.== That token is appended to the input and the process repeats.

**Worked example.** ==Four tokens A, B, C, D have logit vector $\vec z = (2, 1, 0, -1)^\top \in \mathbb{R}^4$. Exponentiating gives $e^2 \approx 7.389$, $e^1 \approx 2.718$, $e^0 = 1$, $e^{-1} \approx 0.368$, which sum to $\approx 11.475$. Dividing, $p_A \approx 0.644$, $p_B \approx 0.237$, $p_C \approx 0.087$, $p_D \approx 0.032$.==

==Each drop of 1 in the logit divides the probability by $e \approx 2.72$. The reason is that for any two tokens $i, j \in \{1, \dots, |\mathcal{V}|\}$ (with $p_j > 0$ for finite logits), the shared denominator cancels:==

$$\frac{p_i}{p_j} = \frac{e^{z_i}}{e^{z_j}} = e^{z_i - z_j}, \qquad i, j \in \{1, \dots, |\mathcal{V}|\}. \qquad\qquad\text{(2)}$$
^eq-2

==So the ratio depends only on the gap $z_i - z_j$, not on the logits themselves or on the other tokens.== A gap of 1 gives a ratio of $e$, a gap of 2 gives $e^2 \approx 7.39$. ==**A fixed gap in logits is a fixed ratio in probabilities.**==

### 2.2 Greedy decoding and beam search

==**Greedy decoding** picks the highest-probability token $\arg\max_{i \in \{1, \dots, |\mathcal{V}|\}} p_i$ at every step.== ==**Beam search** keeps the $b \in \mathbb{Z}_{\ge 1}$ most probable partial sequences (the beam width $b$) and extends them all, which approximates the single most probable complete sequence.== Both chase likelihood ([[ATML_Lecture_7 - LLM Foundations#6.2 Greedy decoding|ATML L7 §6.2]], [[ATML_Lecture_7 - LLM Foundations#6.4 Beam search|§6.4]]).

This works when there is essentially one right output, as in translation. In open-ended generation it fails recognizably: ==**the text becomes bland and falls into loops.** The most probable continuation is the most generic one, and once a phrase has been repeated, repeating it again becomes even more probable. **Human text is not the most probable text**==; it contains a steady stream of mildly surprising choices.

### 2.3 Pure sampling and the long tail

**Sampling** restores that surprise by drawing the next token at random according to the probabilities. ==Pure sampling has the opposite problem. The vocabulary has tens of thousands of tokens, and the long tail of very unlikely tokens collectively carries a noticeable share of the probability. The model's estimates in that tail are unreliable, and one bad draw can derail the rest of the text.== The practical sampling methods below try to keep the tail under control.

### 2.4 Temperature

==**Temperature** $T > 0$ rescales the logits before the softmax:==

$$p_i(T) = \operatorname{softmax}(\vec z / T)_i = \frac{e^{z_i/T}}{\sum_{j=1}^{|\mathcal{V}|} e^{z_j/T}}, \qquad i \in \{1, \dots, |\mathcal{V}|\},\ T > 0. \qquad\qquad\text{(3)}$$
^eq-3

Comparing any two tokens $i, j \in \{1, \dots, |\mathcal{V}|\}$, the denominators cancel as in [[#^eq-2|eq. (2)]]:

$$\frac{p_i(T)}{p_j(T)} = e^{(z_i - z_j)/T}.$$

==The ratio depends only on the logit gap divided by $T$, so temperature stretches or shrinks every gap by the same factor:==

| $T$ | Effect on gaps | Distribution |
|---|---|---|
| ==$0 < T < 1$== | ==larger== | ==sharpens; the favourite pulls ahead. As $T \to 0^+$ this becomes greedy decoding== (placing mass $1$ on the unique maximizer, or uniform over tied maximizers) |
| ==$T = 1$== | ==unchanged== | ==the model's own distribution== |
| ==$T > 1$== | ==smaller== | ==flattens toward uniform ($p_i(T) \to 1/|\mathcal{V}|$ as $T \to +\infty$); output becomes more varied and more error-prone== |

**Worked example, continued.** With $\vec z = (2, 1, 0, -1)^\top$ the A–B gap is 1.
- ==At $T = 1$, $p_A/p_B = e^1 \approx 2.72$ and the distribution is $\vec p(1) \approx (0.644, 0.237, 0.087, 0.032)^\top$.==
- ==At $T = 0.5$ the gap doubles to 2, the ratio becomes $e^2 \approx 7.39$, and the distribution sharpens to $\vec p(0.5) \approx (0.865, 0.117, 0.016, 0.002)^\top$.==
- ==At $T = 2$ the gap halves to 0.5, the ratio becomes $e^{0.5} \approx 1.65$, and the distribution flattens to $\vec p(2) \approx (0.455, 0.276, 0.167, 0.102)^\top$.==

### 2.5 Truncation - top-k, nucleus and min-p

==Temperature reshapes the whole distribution but **never removes the tail**.== ==**Truncation** methods restrict sampling to a nonempty subset $\mathcal{S} \subseteq \{1, \dots, |\mathcal{V}|\}$, renormalize $\tilde p_i = p_i / \sum_{j \in \mathcal{S}} p_j$ for $i \in \mathcal{S}$ (and $\tilde p_i = 0$ for $i \notin \mathcal{S}$), and sample from $\tilde{\vec p}$.==

| Method                    | Keeps                                                                                                        | Behaviour                                                                                                                            |     |     |
| ------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | --- | --- |
| ==**Top-$k$**==           | ==the $k_{\text{top}} \in \{1, \dots,\mathcal{V}\}$ most probable tokens==                                   | ==simple but rigid: $k_{\text{top}} = 50$ is too many when the model is certain and too few when many continuations are reasonable== |     |     |
| ==**Nucleus (top-$p$)**== | ==the smallest prefix of sorted top tokens whose probabilities sum to at least $p_{\text{nuc}} \in (0, 1]$== | ==the set shrinks when the model is confident and grows when it is unsure==                                                          |     |     |
| ==**Min-$p$**==           | ==every token $i$ with $p_i \ge r \cdot \max_{1 \le j \le \mathcal{V}} p_j$, for ratio $r \in (0, 1]$==      | ==the threshold scales with the model's confidence==                                                                                 |     |     |

*Notation made precise:* the slides write $k$ and $p$ for the top-$k$ and top-$p$ parameters; here they are written $k_{\text{top}} \in \{1, \dots, |\mathcal{V}|\}$ and $p_{\text{nuc}} \in (0, 1]$ in formulas (and $r \in (0, 1]$ for the min-$p$ ratio) so they do not collide with chain length $k$ ([[#3.11 The cost of a chain|§3.11]]) or single-chain accuracy $p$ ([[#6.4 Majority of three chains|§6.4]]). Because $p_{\text{nuc}} > 0$ and $r \le 1$, the top token always survives and $\mathcal{S}$ is nonempty.

*(Expanding on this: ==top-$p$ adapts through the shape of the whole distribution, min-$p$ through the top token alone.== When one token dominates, min-$p$'s threshold rises and it cuts hard; when the distribution is flat, the threshold falls and many tokens survive. See also [[ATML_Lecture_7 - LLM Foundations#6.5 Top-$k$ sampling|ATML L7 §6.5]]–[[ATML_Lecture_7 - LLM Foundations#6.6 Top-$p$ (nucleus) sampling|§6.6]].)*

**Worked example.** ==Six tokens have probabilities $0.50, 0.25, 0.12, 0.08, 0.03, 0.02$.==
- ==**Top-$k$, $k_{\text{top}} = 3$:** keeps the first three, total $0.87$. Renormalized: $0.50/0.87 \approx 0.575$, $0.25/0.87 \approx 0.287$, $0.12/0.87 \approx 0.138$.==
- ==**Top-$p$, $p_{\text{nuc}} = 0.9$:** cumulative sums are $0.50, 0.75, 0.87, 0.95$. The total first reaches 0.9 at the fourth token, so **four** tokens are kept.==
- ==**Min-$p$, $r = 0.2$:** threshold $0.2 \times 0.50 = 0.10$. Tokens with probability at least 0.10 survive: the first three.==

![[02 - Attachments/L11_temperature_truncation.png|650]]

*Left: the same logits A–D at $T = 0.5, 1, 2$; lower temperature makes A taller and the rest shorter. Right: the six-token example, with the top-$k$ ($k=3$) and min-$p$ (0.2) cutoffs after $t_3$ and the top-$p$ ($p=0.9$) cutoff after $t_4$. Tokens right of a cutoff are removed before sampling.*

### 2.6 Contrastive methods

==Truncation removes tokens the model considers unlikely. It does nothing about tokens the model considers **likely for the wrong reasons**: the generic phrase, the repetition, the popular misconception.== We need a way to tell "likely because the model knows something" from "likely because it is the easy thing to say".

The idea has three parts:
1. ==Ask a **strong predictor** and a deliberately **weak predictor** for the next token, and prefer tokens that only the strong one favours.==
2. Both predictors share the same bad habits, and the weak one has little else.
3. ==Subtracting the weak one cancels the habits and leaves what the strong one specifically knows.==

==For each plausible candidate token $x \in \mathcal{V}_{\text{plaus}} \subseteq \mathcal{V}$ with $p_{\text{strong}}(x) > 0$ and $p_{\text{weak}}(x) > 0$, the **contrastive score** is==

$$\operatorname{score}(x) = \ln p_{\text{strong}}(x) - \ln p_{\text{weak}}(x) = \ln\frac{p_{\text{strong}}(x)}{p_{\text{weak}}(x)}, \qquad\qquad\text{(4)}$$
^eq-4

using the natural logarithm $\ln$ (any logarithm base $b_{\log} > 1$ divides every score by $\ln b_{\log} > 0$ and preserves the ranking), and we choose among the highest-scoring tokens. A difference of logarithms is the logarithm of a ratio, so the score asks one question: ==**how many times more likely is this token under the strong predictor than under the weak one?** A token both like equally scores zero, however likely it is.==

==**The plausibility safeguard.** A token the strong model gives one in a billion and the weak model one in a trillion would get a huge score, even though the strong model plainly does not want it. So the score is applied only to tokens the strong model already finds plausible, $\mathcal{V}_{\text{plaus}} = \{x \in \mathcal{V} : p_{\text{strong}}(x) \ge r \cdot \max_{v \in \mathcal{V}} p_{\text{strong}}(v)\}$, for example with $r = 0.1$ (at least one tenth of the top token's probability); everything else is discarded first.== *(This is ==a min-$p$ filter== from [[#2.5 Truncation - top-k, nucleus and min-p|§2.5]] ==with ratio $r = 0.1$, applied before the contrast==.)*

**Worked example (illustrative numbers).** The text so far is "Barack Obama was born in Honolulu, Hawaii. He was born in".

| Token | $p_{\text{strong}}$ | $p_{\text{weak}}$ | Score $\ln(p_{\text{strong}}/p_{\text{weak}})$ |
|---|---|---|---|
| Hawaii | 0.40 | 0.60 | ==$\ln(0.40/0.60) \approx -0.41$== |
| 1961 | 0.30 | 0.05 | ==$\ln(0.30/0.05) \approx +1.79$== |
| the | 0.20 | 0.10 | ==$\ln(0.20/0.10) \approx +0.69$== |

==Greedy decoding on the strong model alone would pick "Hawaii", a repetition. The weak model likes "Hawaii" even more, so it is penalized; only the strong model knows the year, so "1961" is rewarded. All three pass the plausibility check (threshold $0.1 \times 0.40 = 0.04$), and **the winner is 1961**.==

![[02 - Attachments/L11_contrastive_decoding.png|650]]

*Left: the weak model shares the strong model's pull toward repeating "Hawaii" but knows almost nothing about "1961". Right: subtracting log-probabilities gives Hawaii $-0.41$, 1961 $+1.79$, the $+0.69$, rewarding the token only the strong model supports.*

### 2.7 Three choices of weak predictor

The same recipe gives three well-known methods, depending on what plays the weak role:

| Method | The weak predictor | What the contrast isolates |
|---|---|---|
| ==**Contrastive decoding**== | ==a much smaller model== | ==what the large model knows beyond the small one== |
| ==**DoLa** (Decoding by cOntrasting LAyers)== | ==an earlier layer of the same model, read out through the output head== | ==what the later layers added, which is often the factual knowledge== |
| ==**Classifier-free guidance**== | ==the same model run without the prompt== | ==what the prompt contributed, so the output follows the prompt more closely== |

*(Expanding on this: "read out through the output head" is the **logit lens** of [[03 - Learning/CS6304 ATML/ATML Project/RA3_Actionable_MI#3.5 Vocabulary projection|RA3 §3.5]]: ==an intermediate [[Lecture_07_Residuals_and_Normalization#1. Residual Connections|residual-stream]] state is multiplied by the unembedding matrix to get a next-token distribution early. DoLa uses that early distribution as the weak predictor.==)*

### 2.8 Classifier-free guidance and the cost of contrast

==**Classifier-free guidance (CFG)** is usually written on the logit vectors $\vec z_{\text{without prompt}}, \vec z_{\text{with prompt}}, \vec z_{\text{guided}} \in \mathbb{R}^{|\mathcal{V}|}$, with a guidance strength $\gamma \in \mathbb{R}$ (typically $\gamma \ge 1$):==

$$\vec z_{\text{guided}} = \vec z_{\text{without prompt}} + \gamma\,\big(\vec z_{\text{with prompt}} - \vec z_{\text{without prompt}}\big). \qquad\qquad\text{(5)}$$
^eq-5

Read left to right: start from what the model would say with no prompt, then move in the direction the prompt pushes, $\gamma$ times as far. ==With $\gamma = 1$ the two unprompted terms cancel and we recover ordinary decoding. With $\gamma > 1$ we deliberately overshoot in the prompt's direction.== *(Expanding on this: ==CFG is the logit form of== [[#^eq-4|eq. (4)]]. Because $\ln p_i = z_i - \ln Z$ with normalizer $Z = \sum_{j=1}^{|\mathcal{V}|} e^{z_j}$, substituting $z_i = \ln p_i + \ln Z$ into [[#^eq-5|eq. (5)]] gives ==entrywise $\ln p_{\text{guided}, i} = \ln p_{\text{w/o}, i} + \gamma(\ln p_{\text{with}, i} - \ln p_{\text{w/o}, i}) + C$ up to an additive constant $C$ independent of $i$==, so $\operatorname{softmax}(\vec z_{\text{guided}})_i \propto p_{\text{w/o}, i}\,(p_{\text{with}, i}/p_{\text{w/o}, i})^\gamma$ and the contrastive score is the $\gamma$-weighted term. The name comes from diffusion models, where the same trick strengthens the effect of the text condition.)*

**Worked example.** ==For three tokens, the logit vectors are $\vec z_{\text{with}} = (2, 1, 0)^\top \in \mathbb{R}^3$ with the prompt and $\vec z_{\text{w/o}} = (1.5, 1.2, 0)^\top \in \mathbb{R}^3$ without it. The prompt raises the first token by 0.5 and lowers the second by 0.2. With $\gamma = 1.5$:==
- ==first token: $1.5 + 1.5 \times 0.5 = 2.25$;==
- ==second token: $1.2 + 1.5 \times (-0.2) = 0.9$;==
- ==third token: $0$.==

==After the softmax, the first token's probability rises from $\approx 0.665$ under ordinary decoding ($e^2/(e^2 + e^1 + 1) \approx 7.389/11.107$) to $\approx 0.733$ ($e^{2.25}/(e^{2.25} + e^{0.9} + 1) \approx 9.488/12.947$).== The prompt's preference has been amplified.

==**Cost and limits of all three contrastive methods.** They need access to logits, which most closed APIs do not expose. They usually need a second forward pass. Pushed too hard, the contrast damages fluency, because the result is no longer the distribution of any real model.==

### 2.9 Constrained decoding

The second extension addresses a different failure. Agents work by emitting **structured output**: a tool call, a ==**JSON** (JavaScript Object Notation)== object, a line of ==**SQL** (Structured Query Language)==. A single missing brace breaks the program that reads it. Asking politely in the prompt works most of the time, and "most of the time" is not good enough for software.

==**Constrained decoding** removes, before sampling each token, every token that would break the required format:==
1. ==A **grammar** or a **JSON schema** defines what valid output looks like.==
2. ==A small **parser** tracks the output so far and lists which tokens may legally come next.==
3. ==The logits of all other tokens are set to $-\infty$, so with the convention $e^{-\infty} = 0$== in [[#^eq-1|eq. (1)]] (assuming at least one legal token has a finite logit, so the denominator remains strictly positive), ==their probability becomes exactly zero. The model then samples from the legal tokens in the usual way.==

**Worked example: a two-option schema.** The schema allows exactly `{"sentiment": "pos"}` or `{"sentiment": "neg"}`. ==At the first step only the opening `{"` is legal, so it is forced whatever the model would have preferred.== The same holds for `sentiment` and the punctuation after it. Then the parser reaches the one place where the schema offers a choice: two tokens are legal, and the model's own probabilities decide between `pos` and `neg`. The closing characters are forced again. ==**Out of the whole output, the model made one real decision.**==

![[02 - Attachments/L11_constrained_decoding.png|650]]

*Grey boxes are forced because only one token is legal; the model's probabilities matter only at the green pos/neg choice. The red dashed tokens ("The", "I think", "maybe", "positive!", …) are what an unconstrained model might emit; the mask sets their probability to zero.*

==**What you get:** output that is **guaranteed to parse**.== This is the mechanism behind strict structured outputs and strict tool calling, and it is why tool calls in agents are reliable.

==**What you do not get:** correct content. The format is guaranteed and the values are not.== There is also a subtler cost: ==**a format that forces the answer first leaves the model no room to reason.** If the schema has a reasoning field, place it **before** the answer field, so the reasoning is generated first and the answer can depend on it.== *(This is chain of thought, [[#3.9 Why chain of thought works|§3.9]], applied inside a schema: ==tokens written earlier are context for tokens written later, never the other way round.==)*

**The two extensions side by side.** ==Contrastive decoding **re-weights tokens softly**; constrained decoding **forbids tokens outright**. Both operate on the logits at the moment of readout, and they can be combined.==

### 2.10 The gap that remains after decoding

==Decoding acts one token at a time. It can polish how an answer is expressed, but **it cannot repair a wrong plan**: if the model has set off toward the wrong answer, a better choice of the next word will not turn it around.== (The slide illustrates this with an animated GIF (Graphics Interchange Format image) of a cartoon character laying track in front of a moving train, which does not reproduce in a static note.) For that, we have to change what the model is asked to do.

---

## 3. In-Context Learning and Prompting

Decoding changed how we read the model's output. This section pulls the second lever of [[#1.3 The four levers|§1.3]] and changes the input.

### 3.1 In-context learning

With the right text in the context window, a frozen model behaves as if it had been trained for a new task. ==Place a few worked examples of a task in the prompt, and the model will often perform it on a new input, with no gradient update. This is **in-context learning (ICL)**.==

**Example prompt.**
- Review: "The battery died within a week." Label: negative
- Review: "Setup took two minutes and it just works." Label: positive
- Review: "The screen cracked on the first drop." Label:

The model continues with "negative". No one trained it on this labelling scheme; the examples alone told it what to do.

This looks strange because in classical machine learning, learning means changing parameters. Here nothing changes, yet behaviour adapts to the task. Two explanations have been proposed, and they are ==**complementary views of the same phenomenon**==.

### 3.2 View one - the model infers which task it is in

During pretraining the model has seen an enormous variety of tasks: translation, question answering, labelling, list completion. Think of each as a ==hidden task $\theta$ in a discrete task space $\Theta$ (here $\theta$ is a task label, not the model's parameters; if $\Theta$ is continuous, the sum becomes an integral)==. The examples in the prompt are evidence about which $\theta$ is in play. ==The model's prediction for a new input then behaves like a **weighted average over tasks**, each weighted by how well it explains the examples:==

$$p(y \mid x, D) = \sum_{\theta \in \Theta} p(y \mid x, \theta)\; p(\theta \mid D). \qquad\qquad\text{(6)}$$
^eq-6

==Here $D = \{(x_i, y_i)\}_{i=1}^{m}$ is the set of $m \in \mathbb{Z}_{\ge 1}$ examples, $x$ is the new input and $y$ the output.==

*Notation made precise:* the slides write $n$ for the number of in-context examples; here it is $m$ so that $n$ stays reserved for sequence length across the course.

The first factor asks "if the task were $\theta$, what would the answer be?"; the second asks "given the examples, how likely is it that the task is $\theta$?". ==Provided $p(D) > 0$, the second factor comes from **Bayes' rule**:==

$$p(\theta \mid D) = \frac{p(D \mid \theta)\,p(\theta)}{p(D)} = \frac{p(\theta)\prod_{i=1}^{m} p(y_i \mid x_i, \theta)\,\prod_{i=1}^{m} p(x_i)}{p(D)} \;\propto\; p(\theta)\prod_{i=1}^{m} p(y_i \mid x_i, \theta). \qquad\qquad\text{(7)}$$
^eq-7

Each example multiplies in one more term. ==A task that explains an example well keeps its weight; a task that explains it badly loses weight quickly, because the terms multiply.==

**Derivation of [[#^eq-7|eq. (7)]].** ==Bayes' rule with hypothesis $\theta$ and evidence $D$ (with $p(D) > 0$) gives $p(\theta \mid D) = p(D \mid \theta)p(\theta)/p(D)$. By the chain rule over the examples,==

$$p(D \mid \theta) = \prod_{i=1}^{m} p\big(x_i, y_i \mid \theta, (x_1, y_1), \dots, (x_{i-1}, y_{i-1})\big).$$

==Assumption **A1** is that, given the task $\theta$, the examples are conditionally independent of one another, so the history drops out and $p(D \mid \theta) = \prod_{i=1}^{m} p(x_i, y_i \mid \theta)$. The product rule inside each factor gives $p(x_i, y_i \mid \theta) = p(x_i \mid \theta)\,p(y_i \mid x_i, \theta)$. Assumption **A2** is that the inputs alone say nothing about the task, so $p(x_i \mid \theta) = p(x_i)$.== Collecting terms,

$$p(\theta \mid D) = p(\theta)\prod_{i=1}^{m} p(y_i \mid x_i, \theta)\;\times\;\underbrace{\frac{\prod_{i=1}^{m} p(x_i)}{p(D)}}_{\text{no } \theta \text{ in it}}.$$

==The bracket is the same for every $\theta$, which is what $\propto$ hides. Dividing by $\sum_{\theta' \in \Theta} p(\theta')\prod_{i=1}^{m} p(y_i \mid x_i, \theta')$ restores the equality;== that is the "multiply and renormalize" step, the "divide by 0.46" in the example of [[#3.3 Worked example - capital or largest city|§3.3]].

==The companion formula== [[#^eq-6|eq. (6)]] ==is the **sum rule** (law of total probability) over $\theta \in \Theta$, plus two more uses of the same assumptions: given $\theta$ and $x$, the answer does not depend on the examples ($p(y \mid x, D, \theta) = p(y \mid x, \theta)$), and the query input alone does not shift the posterior ($p(\theta \mid x, D) = p(\theta \mid D)$, from A2).==

In words: ==**start with the prior belief in each task, multiply by how well that task explains each example, then rescale so the weights sum to 1.** One caveat: real models only approximate this. For example, they are sensitive to the order of examples, while the formula is not (a product does not care about order).==

### 3.3 Worked example - capital or largest city

==Suppose only two tasks are plausible: $\theta_1$ = "name the capital of the country" and $\theta_2$ = "name the largest city of the country". Start with equal prior weight, 0.5 each. Assume a task produces its own correct answer with probability 0.9 and some other given city with probability 0.02.==

**Example 1: France → Paris.** ==Paris is both the capital and the largest city, so both tasks explain it equally well (0.9 each):==

$$p(\theta_1 \mid \text{Paris}) = \frac{0.9 \times 0.5}{0.9 \times 0.5 + 0.9 \times 0.5} = 0.5, \qquad p(\theta_2 \mid \text{Paris}) = 0.5.$$

==This example carried **no information** about which task we are in.==

**Example 2: Australia → Canberra.** ==Canberra is the capital but not the largest city, so the likelihood is 0.9 under $\theta_1$ and 0.02 under $\theta_2$.== Because Example 1 left the posterior unchanged at $0.5$ each, updating sequentially gives the posterior conditioned on both examples $D$:

$$p(\theta_1 \mid D) = \frac{0.9 \times 0.5}{0.9 \times 0.5 + 0.02 \times 0.5} = \frac{0.45}{0.46} = \frac{45}{46} \approx 0.978, \qquad p(\theta_2 \mid D) = \frac{0.01}{0.46} = \frac{1}{46} \approx 0.022.$$

**Query: Turkey → ?** ==For the query the formula is the **law of total probability**== ([[#^eq-6|eq. (6)]]), ==not Bayes' rule again. Bayes' rule gave the task weights ($45/46 \approx 0.978$ and $1/46 \approx 0.022$); this step averages each task's answer using those weights, with $D$ equal to the two examples.==

Ankara is the capital, so it is correct under $\theta_1$ and "some other city" under $\theta_2$:

$$P(\text{Ankara} \mid D) = 0.9 \times \frac{45}{46} + 0.02 \times \frac{1}{46} \approx 0.9 \times 0.978 + 0.02 \times 0.022 = 0.8802 + 0.00044 \approx 0.881.$$

Istanbul is the largest city, so it is correct under $\theta_2$ and "some other city" under $\theta_1$:

$$P(\text{Istanbul} \mid D) = 0.02 \times \frac{45}{46} + 0.9 \times \frac{1}{46} \approx 0.02 \times 0.978 + 0.9 \times 0.022 = 0.01956 + 0.0198 \approx 0.039.$$

(The two probabilities do not sum to 1 because Ankara and Istanbul are only two among all possible cities; using the exact posteriors gives $40.52/46 \approx 0.8809$ and $1.80/46 \approx 0.0391$.)

One well-chosen example moved the model from undecided to confident.

![[02 - Attachments/CS5326_L11_bayes_icl.svg|640]]

*The capital-or-largest-city example as bar charts. Left: the task posterior stays at 0.5/0.5 after Paris, which both tasks explain, and jumps to 0.978/0.022 after Canberra, which only the capital task explains. Right: averaging the two tasks' answers with those weights gives Ankara 0.881 and Istanbul 0.039.* The practical lesson: ==**examples consistent with several tasks teach nothing. Choose examples that tell tasks apart.**==

### 3.4 How the transformer implements the Bayesian view

==It does not implement it explicitly: there is no stored list of tasks, no prior and no Bayes step inside the network.== The formula describes what the output **must look like**, for one reason. The model is trained to predict the next token, and ==**the best possible next-token predictor on text generated by many hidden tasks is exactly "guess the task from the context, then answer under that guess, weighted by how sure you are."**== Training pushes the network toward that behaviour. ==Inside, attention gathers evidence from each example and the residual stream accumulates it, which is the "multiply in one more term per example" step done as a running sum of logs ($\log \prod = \sum \log$).==

### 3.5 View two - the forward pass runs a learning algorithm

In the second view, ==the examples in the prompt act as a small **training set** and the forward pass acts as the **learner**. The model does not look up a task it already knows; it fits the examples on the spot.==

- **How [[Lecture_05_Attention_and_Multi_Head_Attention#7. Scaled Dot-Product Attention, Derived|attention]] makes this possible.** ==The query position can look at every example, compare itself with each, and combine their labels.== That is the core move of many learning algorithms: predict for a new input from the labelled examples most relevant to it.
- **Layers act as iterations.** ==Each layer refines an internal estimate of the rule linking inputs to outputs; more layers allow more rounds of refinement, like more iterations of a training loop.==
- The weights stay frozen. ==**They store the learning procedure**, acquired during pretraining. The solution to the current task lives only in the activations and disappears when the prompt ends.==

This has been demonstrated for small transformers on simple tasks, where they behave like standard learning algorithms. The professor demonstrates it with linear regression.

==The examples are pairs $(\vec x_i, y_i)$ for $i = 1, \dots, m$, with input vectors $\vec x_i \in \mathbb{R}^d$ and scalar labels $y_i \in \mathbb{R}$, and we want a weight vector $\vec w \in \mathbb{R}^d$ with $\vec w^\top \vec x_i \approx y_i$. The squared-error loss $\mathcal{L} : \mathbb{R}^d \to [0, \infty)$ over $m$ examples is==

$$\mathcal{L}(\vec w) = \frac{1}{2m}\sum_{i=1}^{m}(\vec w^\top \vec x_i - y_i)^2.$$

*Notation made precise:* the slides write $L(w)$, $n$, and bare $w, x_i, x_q$; here the loss is $\mathcal{L}(\vec w)$ (keeping $L$ for average generated length in [[#5.2 A fixed budget and a cost model|§5.2]]), the example count is $m$, and every vector carries an over-arrow with inner product $\vec w^\top \vec x_i \in \mathbb{R}$.

Differentiating each squared term brings down a factor of 2, which cancels the $\tfrac12$, and the chain rule contributes $\vec x_i$, giving the gradient $\nabla \mathcal{L}(\vec w) \in \mathbb{R}^d$:

$$\nabla \mathcal{L}(\vec w) = \frac{1}{m}\sum_{i=1}^{m}(\vec w^\top \vec x_i - y_i)\,\vec x_i.$$

==Now take **one gradient step from zero**. At $\vec w_0 = \vec 0 \in \mathbb{R}^d$ every $\vec w_0^\top \vec x_i$ is zero and each bracket becomes $-y_i$, so with learning rate $\eta > 0$==

$$\vec w_1 = \vec w_0 - \eta\,\nabla \mathcal{L}(\vec w_0) = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,\vec x_i \in \mathbb{R}^d.$$

==After one step, the weight vector is a sum of the example inputs, each scaled by its label. Predicting for a new query $\vec x_q \in \mathbb{R}^d$ by an inner product,==

$$\hat y_q = \vec w_1^\top \vec x_q = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,(\vec x_i^\top \vec x_q) \in \mathbb{R}. \qquad\qquad\text{(8)}$$
^eq-8

**Recognize the shape.** ==The prediction is a weighted sum of the labels $y_i$, where the weight on each label is $\vec x_i^\top \vec x_q$, the similarity between that example's input and the query.== That is exactly what an attention layer computes ([[Lecture_05_Attention_and_Multi_Head_Attention#7.5 Step 4: retrieve, and the full formula|Lecture 5 §7.5]]): the query is compared with each key by a dot product, and the values are added in proportion. ==**Take the keys to be the example inputs and the values the example labels, and a single (linear) attention layer performs one step of gradient descent on the examples.**== *(Expanding on this: =="linear" means without the softmax; ordinary softmax attention normalizes the weights $\vec x_i^\top \vec x_q$, so the match is exact only for the linear variant.==)*

### 3.6 Worked example - learning y = 2x in one pass

==One-dimensional data ($d = 1$, $m = 3$) from the rule $y = 2x$: scalar examples $(1, 2), (2, 4), (3, 6)$ and query $x_q = 4$.==

- ==Similarities to the query: $1 \times 4 = 4$, $2 \times 4 = 8$, $3 \times 4 = 12$.== The most similar example gets the largest weight.
- ==Weighted sum of labels: $2 \times 4 + 4 \times 8 + 6 \times 12 = 8 + 32 + 72 = 112$.==
- ==Scale by $\eta/m$. Choosing $\eta = 3/14$ gives $\eta/m = 1/14$, so the prediction is $112/14 = 8$, the right answer for $y = 2x$.==

No parameter was updated; the "learning" happened in the arithmetic of one pass over the examples.

![[02 - Attachments/CS5326_L11_icl_gd_attention.svg|720]]

*The $y = 2x$ example read as attention (the figure uses the slides' $n = 3$ for $m = 3$, and scalar $w_1, x_i, x_q$ since $d = 1$). The query $x_q = 4$ is compared with each key (example input) by a dot product, giving scores 4, 8, 12. These weight the values (labels 2, 4, 6), the weighted sum is 112, and scaling by $\eta/m = 1/14$ gives the answer 8. This is exactly one gradient-descent step from $w_0 = 0$ followed by a prediction.* *(Expanding on this: $\eta$ was chosen to make the answer exact. ==One gradient step from zero only lands on the true $w = 2$ when $\eta/m = 1/\sum_{i=1}^{m} x_i^2 = 1/(1^2 + 2^2 + 3^2) = 1/14$; with another $\eta$ the prediction would have the right direction but the wrong scale, and more layers, like more steps, would correct it.==)*

**How far this goes.** For simple function classes such as linear regression, researchers have constructed transformer weights that implement this computation, and trained transformers behave similarly. ==For real language tasks the Bayesian view is usually the better description.== The professor's honest summary: ==**both mechanisms are established in controlled settings, and how they combine in large models is still being worked out.**==

### 3.7 In-context learning is powerful but brittle

Results shift with details that should not matter:
- ==**Which examples are chosen.** Different sets of examples for the same task can give very different accuracy.==
- ==**Their order.** The same examples in a different order can change the result; models tend to over-weight the most recent examples.== (This is the order sensitivity that [[#3.2 View one - the model infers which task it is in|§3.2]] noted the ideal formula lacks.)
- ==**Their format and label balance.** If most examples carry one label, the model leans toward that label.==

One improvement is reliable: instead of a fixed set of examples, ==**retrieve the examples most similar to the current query**. This is per-query demonstration selection, sometimes called **retrieval-based few-shot prompting**, as in **KATE** (k-nearest-neighbour-augmented in-context example selection)== (Liu et al.; *(expanding on this:)* ==KATE embeds the training examples and the query with a sentence encoder and puts the $k_{\text{nn}} \in \mathbb{Z}_{\ge 1}$ nearest neighbours in the prompt==). ==Both views of ICL predict that this helps: similar examples are stronger evidence about the right task, and they get large weights $\vec x_i^\top \vec x_q$== in [[#^eq-8|eq. (8)]].

### 3.8 Chain of thought

**Motivation.** Some questions need several steps. A forward pass does a fixed amount of computation per token ([[#1.4 Fixed computation per token|§1.4]]). If the model must emit the final answer immediately, all the steps have to fit inside the passes that produce those few answer tokens.

==**Chain of thought (CoT)** asks the model to write its intermediate steps before the answer, either by showing worked examples that include reasoning or simply by adding an instruction such as "think step by step".== (Same idea as [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#2.1 The reasoning trace as intermediate context|ATML L12 §2.1]] and [[ATML_Lecture_9 - RLVR, Reasoning LLMs, and Using LLMs#6.2 Prompting techniques|ATML L9 §6.2]].)

**Worked example: the pen problem.** "A shop sells pens at 3 for 20 rupees. Ali buys 12 pens and pays with a 100 rupee note. How much change does he get?"
- **Direct answer:** the model must produce a number at once. A common slip is 40 (from $100 - 3 \times 20$), using the numbers in the question without working out how many groups there are.
- **Chain of thought:** "12 pens is $12/3 = 4$ groups of three. Four groups cost $4 \times 20 = 80$ rupees. The change is $100 - 80 = 20$ rupees. The answer is 20."

Each line is easy. The difficulty was in holding them all at once.

### 3.9 Why chain of thought works

==Every token the model writes is appended to the context, and the next forward pass can read it through attention. Writing "4 groups" stores an intermediate result **outside the network**, where later passes can pick it up. The context becomes a **scratchpad**, and the amount of sequential computation grows with the number of tokens written instead of being fixed by the number of layers.==

![[02 - Attachments/L11_cot_scratchpad.png|650]]

*Top: a direct answer must be computed in one bounded pass, with no place to store intermediate results. Middle: with chain of thought, each written step (12/3 = 4, 4 × 20 = 80, 100 − 80 = 20) is read back by later passes. Bottom: zooming into step 1, one forward pass per token; the pass that emits "4" reads "12", "/" and "3" back through attention, so depth grows with the number of tokens.*

Theoretical work supports this picture: ==**there are problems that a fixed-depth transformer cannot solve in one pass but can solve when allowed to write intermediate steps.**== *(Expanding on this: the standard results, e.g. Feng et al. 2023 and Merrill & Sabharwal 2024, show that a constant-depth transformer answering immediately is limited to "shallow" parallel computations, while one that writes a number of CoT steps growing with input size can simulate any step-by-step algorithm of that length.)*

### 3.10 Variants that add structure to the chain

- ==**Least-to-most** prompting first asks the model to break the problem into easier subproblems, then solves them in order, feeding each answer into the next.== For the pen problem: "How many groups of three? What do they cost? What is the change?"
- ==**Plan-and-solve** separates planning from execution: first write a plan, then carry it out. This reduces skipped steps.== ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#2.3 Plan-and-Solve|ATML L12 §2.3]] adds the catch: ==a wrong plan contaminates the whole trajectory==.)
- ==**Step-back** prompting first asks for the general principle behind the question== ("what determines the total price when items are sold in groups?") ==and then applies it to the specific case.==

==All three keep a single chain and change only its structure; least-to-most and plan-and-solve both decompose before solving, while step-back abstracts before solving.==

### 3.11 The cost of a chain

A chain is only as strong as its weakest link. ==Suppose a problem needs $k \in \mathbb{Z}_{\ge 1}$ steps, each step succeeds independently with the same probability $q \in [0, 1]$, and any single error ruins the chain (no self-correction). Because independent probabilities multiply,==

$$P(\text{chain correct}) = q^{k}. \qquad\qquad\text{(9)}$$
^eq-9

==With $q = 0.95$ and $k = 10$ this is $0.95^{10} \approx 0.60$: **a model that is right 95% of the time per step fails four problems in ten at ten steps.**== This formula motivates every method that follows.

![[02 - Attachments/CS5326_L11_chain_reliability.svg|560]]

*Chain reliability $q^k$ against the number of steps. Even at 95% per step the chance of a fully correct chain falls to 0.60 at 10 steps and about 0.21 at 30; at 90% per step it is below 0.35 by step 10. Long chains need per-step accuracy very close to 1, or a way to check and recover, which is what [[#6. Sample and Aggregate|§6]] provides.*

**Limits, and the gap that remains.** In all of these methods the weights never move; only the text does. However good the prompt, ==**one chain of thought is one sample**. An early mistake propagates to the end== ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#2.2 Where a single chain fails|ATML L12 §2.2]]), [[#^eq-9|eq. (9)]] ==makes long chains fragile, and **nothing checks the result**==.

---

## 4. The System Around the Model

Before turning to multiple chains, the lecture names the parts of the system that would run them (the professor's "Other parts of the picture: the tools governing the LLM (large language model)"). This is the fourth lever of [[#1.3 The four levers|§1.3]], and it tells us where each later method intervenes.

### 4.1 The baseline - one prompt, one response

**Example:** "Three boxes contain twelve pencils each. Five students receive two pencils each. How many pencils remain?" The baseline prompt is "Answer the following question: …", and a possible response is **26** ($3 \times 12 - 5 \times 2 = 36 - 10$). At the application level this looks simple: construct a prompt, request one generated response, return it.

### 4.2 The token-generation loop

One generation usually involves many token-generation steps. For a standard ==**autoregressive** model (one that generates left to right, each token conditioned on all earlier ones), let $x \in \mathcal{V}^*$ be the prompt, $y_t \in \mathcal{V}$ the token generated at step $t \in \mathbb{Z}_{\ge 1}$, $y_{<t} = (y_1, \dots, y_{t-1}) \in \mathcal{V}^{t-1}$ all previously generated tokens, and $\theta_{\text{model}}$ the fixed model parameters. At each step the model computes==

$$\pi_{\theta_{\text{model}}}(y_t \mid x, y_{<t}),$$

which defines a probability distribution $\pi_{\theta_{\text{model}}}(\cdot \mid x, y_{<t}) \in \Delta^{|\mathcal{V}|-1}$ over the next token in $\mathcal{V}$ (the same object as [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.1 Probability of a continuation|Lecture 6 §2.1]]).

*Notation made precise:* the slides (and the method-map diagram in [[#1.5 Roadmap|§1.5]]) write $\theta$ for both the hidden task in [[#3.2 View one - the model infers which task it is in|§3.2]] and the model parameters here; we write $\theta_{\text{model}}$ here so $\theta$ carries only one meaning. A decoding procedure selects a token from it, and that token becomes available when generating later tokens.

![[02 - Attachments/L11_generation_loop.png|420]]

*One application-level generation contains an internal loop: the model with fixed parameters reads the prompt and generated prefix, the decoder selects the next token, and unless a stop condition is reached the token is appended to the prefix and the loop repeats.*

**How to extend this?** Asking for a longer response extends the loop; asking for several responses runs several generation trajectories. Three notes on the baseline:
- A direct answer still requires neural computation.
- ==A number such as "26" is not necessarily one token; tokenization determines that.==
- This is a deliberately simple baseline. A production service may perform additional computation behind one user-visible response.

Consequently, ==**the length of the displayed answer does not, by itself, reveal the computation used to obtain it.**== The model supplies next-token probabilities, but other components may decide how those probabilities become a complete answer.

### 4.3 Model, decoder, controller and evaluator

| Component | What it does | Example |
|---|---|---|
| ==**Language model**== | ==computes next-token probabilities from the current context== | assigns probabilities to possible continuations of a calculation |
| ==**Decoder**== | ==selects tokens and applies generation settings and stopping rules== | greedy selection or stochastic sampling |
| ==**Controller**== | ==organizes the overall answering procedure== | requests five attempts, stores them, and chooses what to do next |
| ==**Evaluator or tool**== | ==supplies judgments, checks, calculations or observations== | scores a solution, executes a test, or evaluates an arithmetic expression |

==Here **decoder** means the token-selection procedure of== [[#2. Decoding|§2]], ==**not** the transformer's decoder blocks.== The **controller** turns a language model into a larger problem-solving system. It can be a short script, an application backend, provider-operated software, or a person coordinating the steps by hand. ==The field also calls it a **scaffold**, a **harness** or an **orchestrator**.==

![[02 - Attachments/L11_controller_system.png|600]]

*The controller sits in the middle: it sends a prompt to the language model (fixed weights), gets generated text back through the decoder, sends candidates to the evaluator (votes, tests, scores) and requests to tools (code, search, calculator), and finally returns an answer.*

==The controller is ordinary software around the model, and **every method in this lecture is a different controller design**. The model only proposes text; the controller decides what happens next: another generation, an evaluation, a tool call, or returning the answer.==

![[02 - Attachments/L11_controller_sequence.png|650]]

*A possible sequence. The user submits a question; the controller sends the prompt and settings to the model + decoder and gets back a candidate or a proposed tool call. Optionally it executes the tool and continues with the result. Optionally it asks the evaluator to assess the candidate, and loops "revise and reassess if needed, within budget" before returning the selected answer to the user.*

### 4.4 Who implements what

- A **user** can implement simple prompting changes directly.
- An **application developer** usually implements repeatable multi-call procedures.
- A **provider** may implement some of these procedures inside its service.

For example, writing "use a calculator" in the prompt supplies an instruction. ==**Actual calculator use requires a connected tool and software that executes the operation and returns its result.**== Once these responsibilities are visible, we can identify exactly where to intervene.

---

## 5. Test-Time Compute

With the controller named, the lecture can say precisely what "spending more at inference" means and who decides how it is spent. ([[Lecture_10_Neural_Scaling_Laws#16.1 Spending compute per question|Lecture 10 §16.1]] introduced this as "answer-time compute"; [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#1.3 What counts as inference compute|ATML L12 §1.3]] lists the same forms.)

### 5.1 Six ways to allocate extra effort

==**Test-time compute** is computation spent on the current problem after training. It includes more than the tokens in the final answer.==

| Allocation | What the system does | What it might gain |
|---|---|---|
| ==**Depth**== | ==extends one reasoning trajectory== | more intermediate calculations, checking or reconsideration |
| ==**Breadth**== | ==generates several complete attempts== | alternative approaches |
| ==**Verification**== | ==evaluates answers or steps== | evidence about which attempts are trustworthy |
| ==**Revision**== | ==improves an existing attempt using feedback== | correction of identified weaknesses |
| ==**Search**== | ==explores alternative partial solutions== | a better route before completing an answer |
| ==**Tools**== | ==executes calculations, tests or retrieval== | external computation or new information |

### 5.2 A fixed budget and a cost model

==Suppose the generation allowance is 6,000 tokens. You could spend it on one 6,000-token attempt, three 2,000-token attempts, or six 1,000-token attempts. **None is universally best.**== Some problems require sustained sequential reasoning; others benefit more from trying another approach. ==Multiple attempts also create a selection problem: which one should you return?== *(This matches Snell et al.'s finding in [[Lecture_10_Neural_Scaling_Laws#16.3 How to spend the attempts (Snell et al.)|Lecture 10 §16.3]] that the best split depends on question difficulty.)*

==A simple cost approximation makes the components visible:==

$$C_{\text{total}} \approx C_{\text{prompt}} + N L c_g + N c_v + C_{\text{tools}} \qquad\qquad\text{(10)}$$
^eq-10

==Here $N \in \mathbb{Z}_{\ge 1}$ is the number of attempts, $L > 0$ their average generated length (tokens per attempt), $c_g \ge 0$ the average cost per generated token (in FLOPs, seconds, or dollars per token), and $c_v \ge 0$ the evaluation cost per attempt (same cost unit per attempt). $C_{\text{prompt}} \ge 0$ and $C_{\text{tools}} \ge 0$ account for processing inputs and running tools in the same cost unit.== This is only an approximation: context length, caching, hardware, batching and model size affect actual cost.

![[02 - Attachments/CS5326_L11_budget_split.svg|680]]

*Three ways to spend a 6,000-token budget. Width is the length of one attempt (depth); the number of stacked strips is the number of attempts (breadth). Generation cost $NL$ is the same in all three rows, but the rows differ in latency (attempts run in parallel, so latency follows the length of one attempt), in verification cost $Nc_v$, and in whether a selection step is needed.* *(==In the 6,000-token example, $NL = 6000$ in all three options, so generation cost is the same; they differ in $N c_v$, the cost of checking more attempts, and in latency==, [[#5.6 Computation and latency are different|§5.6]].)*

### 5.3 Inference procedures and the controller

==**Test-time compute is the resource; the inference procedure determines its use.** An **inference procedure** specifies how the system uses that computation==, for example:
- generate one answer and stop;
- generate five solutions and vote;
- generate a solution, run tests, and revise if a test fails;
- explore alternative partial solutions until a budget is exhausted.

The **controller** of [[#4.3 Model, decoder, controller and evaluator|§4.3]] manages the procedure. It keeps track of the current state and decides what happens next: another generation, an evaluation, a revision, a tool call, or termination. It need not be another neural network and need not make sophisticated decisions. Its behaviour can be fixed or adaptive:

| Allocation | Example | What the controller does |
|---|---|---|
| ==**Fixed in advance**== | generate five solutions, then vote | ==follows a predetermined sequence, regardless of intermediate results== |
| ==**Conditional**== | generate code; revise only if tests fail | ==chooses the next action using an explicit rule== |
| ==**Adaptive**== | decide whether to sample another solution, check a disputed step, or stop | ==uses available evidence and remaining budget to choose the next expenditure== |

### 5.4 What an adaptive controller uses

Suppose the system has generated three solutions; two agree and the third gives a different answer. The controller might have access to:
- the candidates and their intermediate work;
- agreement or disagreement among answers;
- evaluator scores or test results;
- tokens, time or money already spent;
- the remaining budget.

It then chooses an action: generate another candidate, run a check that distinguishes the answers, revise an identified error, or stop. ==**Crucially, the controller does not ordinarily know whether the current answer is correct.** It decides from imperfect evidence, so designing a good controller is part of the problem.==

### 5.5 Two levels of control

| Level | Who determines what happens |
|---|---|
| ==**Within one generated trajectory**== | ==the model generates the next tokens, which may express calculations, reconsideration, or a proposed tool call== |
| ==**Across generations and external operations**== | ==the surrounding controller manages calls, stored candidates, tool execution, search and stopping== |

The controller can consult the same model or another model when choosing actions. But ==generating the words "I should check this with Python" **does not run Python**. The surrounding system must recognize an actionable request, execute it, and return the result.==

### 5.6 Computation and latency are different

==Six attempts may run concurrently and finish much sooner than six sequential revisions, while consuming similar or greater total resources. Revision has **dependencies**: the next revision needs the previous answer and its feedback, so it cannot be parallelized.==

**Putting it together.** The model proposes or generates work. The inference procedure organizes that work. A controller executes the procedure and, in adaptive systems, chooses the next action from the available evidence. Test-time compute is the resource consumed by the complete process. The next big question is **how to choose the answer to be returned.**

---

## 6. Sample and Aggregate

[[#3.11 The cost of a chain|§3.11]] ended with a fragile object: a single chain of reasoning that may contain an undetected error. The simplest remedy needs no new machinery: draw many chains and combine them. This is the "breadth" allocation of [[#5.1 Six ways to allocate extra effort|§5.1]] (ATML's parallel scaling, [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#3. Parallel Scaling — Think Wider|ATML L12 §3]]).

### 6.1 How to sample and how to combine

Every method in this section makes two decisions:
1. ==**How to sample.** Draw $N$ candidates that differ from one another (temperature above zero==, [[#2.4 Temperature|§2.4]]).
2. **How to combine.** Reduce the $N$ candidates to one returned answer, in one of three ways:
   - ==**by agreement:** return the answer that appears most often. This is **self-consistency**== ([[#6.2 Self-consistency|§6.2]]–[[#6.9 When voting helps, and what it costs|§6.9]]);
   - ==**by a scorer:** score every candidate with a verifier and return the top one. This is **best-of-N**== ([[#6.11 Best-of-N - replace the vote with a scorer|§6.11]]);
   - ==**by a judge:** show all the candidates to a model and let it choose or merge. This covers **universal self-consistency**== ([[#6.10 Universal self-consistency|§6.10]]) ==and ensembles across models.==

For each, the question is the same: **when do more samples help, and when do they stop helping?**

![[02 - Attachments/ATML_L12_parallel.svg|600]]

*Reused from [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#3.1 Sampling K trajectories|ATML L12 §3.1]]. One model, $K$ samples made diverse by seeds, decoding settings and temperature $\tau$, then three ways to merge them: majority vote (self-consistency, [[#6.2 Self-consistency|§6.2]]), a verifier $V_\phi$ with arg max (best-of-N, [[#6.11 Best-of-N - replace the vote with a scorer|§6.11]]), or feeding them back to the LLM (close to USC, [[#6.10 Universal self-consistency|§6.10]]).*

### 6.2 Self-consistency

==**Self-consistency** samples $N$ reasoning chains for the same question at a temperature above zero, so that they differ, then ignores the reasoning, extracts the final answer from each chain, and returns the answer that appears most often.==

Why it should work: ==**there are usually few ways to be right and many ways to be wrong.** Correct chains, however differently worded, arrive at the same answer; chains with errors tend to scatter over many different wrong answers.== The correct answer therefore stands out as the most common one, even when it is far from certain in any single chain. *(ATML's view of the same rule is that the vote estimates the answer marginal $P(y \mid x)$ summed over reasoning traces; see [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#3.2 Self-consistency (majority voting)|ATML L12 §3.2]].)*

### 6.3 Worked example - five chains on the pen problem

The pen problem of [[#3.8 Chain of thought|§3.8]] (correct change: 20). Five chains at a temperature above zero:

| Chain | Reasoning | Answer |
|---|---|---|
| 1 | "12/3 = 4 groups. 4 × 20 = 80. 100 − 80 = 20." | 20 |
| 2 | "Each group of three costs 20. Four groups cost 80. The change is 20." | 20 |
| 3 | "3 × 20 = 60. 100 − 60 = 40." | 40 |
| 4 | "One pen costs 20/3 rupees, so 12 pens cost 80. The change is 20." | 20 |
| 5 | "12/3 = 4 groups. 4 × 20 = 80. 100 − 80 = 30." | 30 |

Ignore the reasoning and count: 20 appears three times, 40 once and 30 once. **Return 20.** The three correct chains are worded differently but land on the same answer; the two wrong chains land on different answers. (==Chain 5 also shows why only the final answer is counted: its reasoning is correct until an arithmetic slip in the last step.==)

### 6.4 Majority of three chains

==Suppose a question has only two possible answers and the $N = 3$ chains are independent and identically distributed (i.i.d.), each correct with probability $p \in [0, 1]$ (each chain's correctness is $\operatorname{Bernoulli}(p)$). The majority is correct when at least two of the three are correct, in two ways:==
- ==**all three correct:** probability $p \times p \times p = p^3$;==
- ==**exactly two correct:** one pattern such as correct, correct, wrong has probability $p \times p \times (1-p)$, and there are 3 patterns, because the wrong chain can be first, second or third. Total: $3p^2(1-p)$.==

Adding the cases,

$$P(\text{majority of 3 correct}) = p^3 + 3p^2(1-p).$$

==With $p = 0.6$ this is $0.216 + 0.432 = 0.648$. **Three mediocre chains beat one.**==

### 6.5 Majority of five chains

Take $N = 5$ i.i.d. chains with $p = 0.6$ (and two possible answers). A strict majority needs three, four or five correct.

==**Exactly three correct.** One pattern, such as ✓✓✓✗✗, has probability $0.6^3 \times 0.4^2 = 0.03456$.== The number of such patterns is the number of ways to choose which three of the five positions are correct:

$$\binom{5}{3} = \frac{5!}{3!\,2!} = \frac{5 \times 4}{2 \times 1} = 10,$$

for example ✓✓✓✗✗, ✓✓✗✓✗ and ✓✗✓✗✓. ==In general, for integers $0 \le k \le N$, the number of ways to choose which $k$ of $N$ chains are correct is $\binom{N}{k} = \frac{N!}{k!(N-k)!}$;== the three-chain case used $\binom{3}{2} = 3$. Ten patterns with the same probability give

$$P(\text{exactly 3 correct}) = 10 \times 0.6^3 \times 0.4^2 = 0.3456.$$

**Exactly four correct.** The single wrong chain can sit in any of five positions, $\binom{5}{4} = 5$:

$$P(\text{exactly 4 correct}) = 5 \times 0.6^4 \times 0.4 = 0.2592.$$

==**All five correct.** One pattern, $\binom{5}{5} = 1$: $P = 0.6^5 = 0.07776 \approx 0.0778$.==

Adding the three cases,

$$P(\text{majority of 5 correct}) = 0.3456 + 0.2592 + 0.07776 = 0.68256 \approx 0.683.$$

==Voting over five chains raises accuracy from 0.60 to about 0.68. Three chains gave 0.648 and five give 0.683: **each extra pair of chains helps, but by a little less.**==

![[02 - Attachments/CS5326_L11_binomial_vote.svg|640]]

*The five-chain vote as a binomial distribution. Left, $p = 0.6$: the green bars ($k \ge 3$ correct) are the cases where the majority is right, summing to 0.346 + 0.259 + 0.078 = 0.683. Right, $p = 0.4$: the same bars are the mirror image and sum to only 0.317, so with two possible answers voting makes a below-half model worse ([[#6.7 With two answers, voting cuts both ways|§6.7]]).*

### 6.6 The general majority formula

==For $N \in \mathbb{Z}_{\ge 1}$ i.i.d. $\operatorname{Bernoulli}(p)$ chains ($p \in [0, 1]$) on a two-answer question, counting every way in which strictly more than half of the $N$ chains are correct gives==

$$P(\text{majority of } N \text{ correct}) = \sum_{k = \lfloor N/2 \rfloor + 1}^{N} \binom{N}{k}\, p^{k}\,(1-p)^{N-k}, \qquad\qquad\text{(11)}$$
^eq-11

==where $p^k$ is the probability that a particular $k$ chains are correct, $(1-p)^{N-k}$ the probability that the other $N-k$ are wrong, and $\binom{N}{k}$ counts which $k$ chains are the correct ones. The sum runs over every integer $k$ strictly greater than $N/2$.== *(==This is the upper tail of $\operatorname{Binomial}(N, p)$; for odd $N$ there are no ties, whereas for even $N$ ties at $k = N/2$ are excluded.==)*

### 6.7 With two answers, voting cuts both ways

Evaluating [[#^eq-11|eq. (11)]] for two single-chain accuracies (rows 3 and 5 are the worked examples):

| Chains $N$ | Majority correct, $p = 0.6$ | Majority correct, $p = 0.4$ |
|---|---|---|
| 1 | 0.600 | 0.400 |
| 3 | 0.648 | 0.352 |
| 5 | 0.683 | 0.317 |
| 9 | 0.733 | 0.267 |
| 15 | 0.787 | 0.213 |
| 25 | 0.846 | 0.154 |
| ==41== | ==0.903== | ==0.097== |

==Above one half, more chains keep helping, but slowly: **it takes 41 chains to move from 0.60 to 0.90.** The right-hand column is the risk. With only two possible answers, all the wrong chains give the same wrong answer. Below one half, that wrong answer is the most common, so more chains make it win more often. **Voting amplifies the most common answer. It does not know which answer is true.**== *(For odd $N$, either strictly more than $N/2$ chains are correct or strictly more than $N/2$ are wrong, so $P(\text{majority correct};\, 1-p) = 1 - P(\text{majority correct};\, p)$, which is why the $p = 0.4$ column is $1$ minus the $p = 0.6$ column. By the law of large numbers, for odd $N \to \infty$ this probability converges to $1$ when $p > 1/2$, stays at $1/2$ when $p = 1/2$, and converges to $0$ when $p < 1/2$.)*

### 6.8 Plurality - real questions have many wrong answers

The table assumed only two possible answers; real questions have many ways to be wrong. ==**Majority** means more than half of the votes; **plurality** means more votes than any other answer. In practice, self-consistency returns the **plurality** answer.==

==Suppose 100 chains produce: correct answer A, 40 votes; wrong answers B, C and D, 20 votes each. **A wins, even though 60% of the chains are wrong**, because the wrong votes are split across different answers. So voting can help even below 50% single-chain accuracy, provided the correct answer is more likely than **each** individual wrong answer.==

The realistic case is kinder. ==Under i.i.d. multinomial draws with answer probabilities $(0.4, 0.2, 0.2, 0.2)$ (correct answer $p_0 = 0.4$, three wrong answers $p_1 = p_2 = p_3 = 0.2$), no single chain is likely to be right, yet plurality voting (ties broken uniformly at random) gives $\approx 0.51$ at $N = 5$, $\approx 0.69$ at $N = 15$ and $\approx 0.89$ at $N = 41$. If instead all the wrong chains agree on one answer at $0.6$, the same single-chain accuracy of $0.4$ is driven down.== In general, for i.i.d. multinomial chains with correct probability $p_0$ and wrong-answer probabilities $p_1, \dots, p_{M-1}$, the law of large numbers guarantees that plurality accuracy converges to $1$ as $N \to \infty$ whenever $p_0 > \max_{1 \le j \le M-1} p_j$.

![[02 - Attachments/L11_voting_curves.png|650]]

*Left: two possible answers; voting helps when a single chain is right more often than wrong ($p = 0.7, 0.6, 0.55$ rise toward 1) and hurts otherwise ($p = 0.4$ falls toward 0). Right: two cases with the same single-chain accuracy of 0.4. When the errors scatter over three wrong answers at 0.2 each (green), voting recovers the truth; when they agree on one wrong answer at 0.6 (red), voting amplifies the error.*

### 6.9 When voting helps, and what it costs

==**The condition:** voting helps exactly when **the correct answer is more common than any single wrong answer**. It does not need a probability above one half.==

**Two caveats:**
- ==The formula assumes the chains are **independent**. Chains sampled from one model are not: if the model holds a misconception, most chains will share it. Real gains are smaller than the formula suggests, and they level off.== (This is the red curve of the figure above: a shared misconception makes the errors agree.)
- ==The **temperature must be high enough** to produce different chains. At zero temperature every chain is identical and voting does nothing.==

==**The cost:** $N$ chains cost $N$ times the tokens of one chain== ($N L c_g$ in [[#^eq-10|eq. (10)]]). ==The chains can run in parallel, so the price is paid in compute more than in waiting time== ([[#5.6 Computation and latency are different|§5.6]]).

### 6.10 Universal self-consistency

==Voting needs answers that can be matched exactly: a number, a multiple-choice letter. Two summaries of the same article never match word for word, so there is nothing to count.==

==**Universal self-consistency (USC)** replaces the count with a judgment: sample $N$ candidate outputs as before, show all of them to a judge model in one prompt, and ask it to pick the candidate **most consistent with the others**. This extends voting to free-form outputs at the price of **trusting the model's judgment**.== *(USC is close to the self-aggregation of [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#3.4 Self-aggregation|ATML L12 §3.4]]; ==the difference is that USC asks the judge to select the most consistent existing candidate, while self-aggregation may write a new answer.==)*

### 6.11 Best-of-N - replace the vote with a scorer

A judge that can compare candidates can also score each one on its own merits. Voting uses only agreement; if we can score a candidate, we can do better. ==**Best-of-N (BoN)** generates $N$ candidates, scores each with a **verifier**, and returns the top one== ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#3.3 Best-of-N with a verifier|ATML L12 §3.3]]). The verifier can be:
- ==a set of **unit tests** that a candidate program must pass;==
- ==a trained **reward model** that outputs a score;==
- ==another model acting as a **judge**.==

Whether best-of-N works depends on **two separate events**:
1. ==**Coverage:** at least one of the $N$ candidates is correct.==
2. ==**Selection:** the verifier returns a correct candidate.==

![[02 - Attachments/ATML_L12_hybrid.svg|560]]

*Reused from [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.1 Solution coverage vs selection accuracy|ATML L12 §4.1]]. (a) Coverage is a property of the $K$ samples (is a correct one among them?); selection is a property of the verifier $V_\phi$ (does it pick it?). (b) A process verifier scores growing prefixes of one trajectory, which [[#7.1 Process reward models and PRM beam search|§7.1]] takes up.*

Coverage is computed first ([[#6.12 Coverage - is there a correct candidate at all|§6.12]]), and then three kinds of verifier are examined ([[#6.13 Case 1 - a perfect verifier|§6.13]]–[[#6.15 Case 3 - a scorer that can be fooled|§6.15]]).

### 6.12 Coverage - is there a correct candidate at all

==Suppose $N \in \mathbb{Z}_{\ge 1}$ i.i.d. candidates are each correct with probability $p \in [0, 1]$. The opposite of coverage is easier to compute: one candidate is wrong with probability $1 - p$, and all $N$ are wrong with probability $(1-p)^N$, since they are independent. So==

$$P(\text{at least one correct}) = 1 - (1-p)^N . \qquad\qquad\text{(12)}$$
^eq-12

==With $p = 0.2$: one candidate gives $0.20$, five give $1 - 0.8^5 \approx 0.67$, ten give $1 - 0.8^{10} \approx 0.89$ and twenty give $1 - 0.8^{20} \approx 0.99$. This number is **candidate coverage**, often reported as **pass@$N$**== (the same quantity as pass@k in [[Lecture_10_Neural_Scaling_Laws#16.2 Repeated sampling and pass@k|Lecture 10 §16.2]]). It is not yet the accuracy we deliver, because a correct candidate in the pool must also be picked; since returning a correct answer implies coverage ($\{\text{returned correct}\} \subseteq \{\text{coverage}\}$), the product rule gives

$$P(\text{returned answer correct}) = P(\text{coverage}) \times P(\text{a correct one is selected} \mid \text{coverage}) .$$

==**Coverage is the ceiling. The verifier decides how much of it we keep.**== The next three subsections take three verifiers in order of decreasing reliability.

### 6.13 Case 1 - a perfect verifier

==Suppose the verifier recognizes a correct candidate without fail (true-positive rate $a_{\text{TP}} = 1$) and never accepts a wrong one (false-positive rate $b_{\text{FP}} = 0$). Then selection always succeeds when coverage does, so the second factor is 1 and==

$$P(\text{returned answer correct}) = 1 - (1-p)^N .$$

With $p = 0.2$ the delivered accuracy is the coverage itself: 0.20, 0.67, 0.89 and 0.99 for $N = 1, 5, 10, 20$. ==**A model that solves a task one time in five becomes nearly reliable with twenty attempts, provided we can tell which attempt worked.** This is why code generation with tests benefits so much from sampling: unit tests come close to a perfect verifier, as long as the tests themselves are thorough.== *(==A test suite that misses a case accepts some wrong programs, which turns Case 1 into Case 2.==)*

### 6.14 Case 2 - a noisy accept-or-reject verifier

==Now suppose the verifier evaluates each of the $N$ i.i.d. candidates independently, accepting a correct candidate with probability $a_{\text{TP}} \in [0, 1]$ and mistakenly accepting a wrong candidate with probability $b_{\text{FP}} \in [0, 1]$, with overall acceptance rate $p_{\text{acc}} = p\,a_{\text{TP}} + (1-p)\,b_{\text{FP}} > 0$. If at least one candidate is accepted, we return one chosen uniformly at random from the accepted set (otherwise we fall back to a random candidate).==

*Notation made precise:* the slides (and the pool diagram below) write $a$ and $b$ for the verifier's true-positive and false-positive acceptance rates; here they are $a_{\text{TP}}$ and $b_{\text{FP}}$ so that $b$ stays reserved for beam width ([[#2.2 Greedy decoding and beam search|§2.2]], [[#7.1 Process reward models and PRM beam search|§7.1]]) and $a$ for actions in [[#7.7 The selection rule (UCT)|§7.7]].

With many candidates, what fraction of the accepted ones are actually correct? ==Out of a large pool, a fraction $p$ are correct and a share $a_{\text{TP}}$ of those are accepted, giving $p\,a_{\text{TP}}$; a fraction $1-p$ are wrong and a share $b_{\text{FP}}$ of those slip through, giving $(1-p)\,b_{\text{FP}}$. So, as $N \to \infty$,==

$$P(\text{selected answer correct}) \;\to\; \frac{p\,a_{\text{TP}}}{p\,a_{\text{TP}} + (1-p)\,b_{\text{FP}}} . \qquad\qquad\text{(13)}$$
^eq-13

*Proof of [[#^eq-13|eq. (13)]]:* at least one candidate is accepted with probability $1 - (1 - p_{\text{acc}})^N \to 1$ as $N \to \infty$; conditional on acceptance, by symmetry of the i.i.d. candidates and Bayes' rule, any uniformly chosen accepted candidate is correct with exact probability $P(\text{correct} \mid \text{accepted}) = \frac{p\,a_{\text{TP}}}{p_{\text{acc}}}$. ==This is **Bayes' rule** (the posterior probability of "correct" given "accepted"), and the quantity is the verifier's **precision**: the share of its acceptances that are right. With $p = 0.2$, $a_{\text{TP}} = 0.9$, $b_{\text{FP}} = 0.1$ it equals $0.18/(0.18 + 0.08) = 9/13 \approx 0.69$.==

![[02 - Attachments/CS5326_L11_verifier_pool.svg|700]]

*The candidate pool for Case 2, with area = probability (the figure writes $a, b$ for $a_{\text{TP}}, b_{\text{FP}}$). Correct candidates (left, 0.2) are accepted 90% of the time; wrong ones (right, 0.8) slip through 10% of the time. The accepted pool is $0.18 + 0.08 = 0.26$, of which only $0.18$ is correct: precision $\approx 0.69$. Because wrong candidates outnumber correct ones four to one, a small $b_{\text{FP}}$ still lets in almost half as much wrong mass as correct mass.*

==**No number of extra samples will lift accuracy above 69%, because the limit is set by the verifier and not by the generator.**== *(Expanding on why $N$ drops out: ==more samples add correct and wrong acceptances in the same 0.18 : 0.08 ratio, so the mix of the accepted pool never improves.== For small $N$ the accuracy is lower still, since sometimes no candidate is accepted or none is correct; that is why the blue curve in [[#6.16 Best-of-N under three verifiers|§6.16]] climbs to 0.69 rather than starting there.)*

### 6.15 Case 3 - a scorer that can be fooled

Now the verifier gives each candidate a score, and we return the highest-scoring one. ==**Taking the maximum over many candidates selects for extreme scores**, and some wrong answers earn very high scores, for instance fluent and confident answers that fool a judge model== (the judge biases of [[Lecture_12_Evaluation_and_Benchmarks#7.3 Judge biases and remedies|Lecture 12 §7.3]]). With $p = 0.2$, suppose 5% of the wrong candidates are misleading. Each candidate then falls into one of three categories:

| Candidate | Probability | Verifier score |
|---|---|---|
| Correct | ==0.20== | ==Medium== |
| Wrong and misleading | ==$0.80 \times 0.05 = 0.04$== | ==High== |
| Wrong and ordinary | ==$0.80 \times 0.95 = 0.76$== | ==Low== |

==**The returned answer is correct if and only if no candidate is misleading and at least one is correct**, since a single misleading candidate outscores every correct one. Counting the outcomes for $N$ i.i.d. candidates: in general, if $p_{\text{mis}}$ is the misleading probability and $p_{\text{ord}} = 1 - p - p_{\text{mis}}$ the ordinary-wrong probability, then $\{\text{all ordinary wrong}\} \subseteq \{\text{no misleading candidate}\}$, giving $(1 - p_{\text{mis}})^N - p_{\text{ord}}^N$. Here each candidate avoids the misleading category with probability $1 - 0.04 = 0.96$, so $P(\text{no misleading candidate}) = 0.96^N$, and $P(\text{all ordinary wrong}) = 0.76^N$. Subtracting leaves the outcomes with at least one correct candidate and nothing that outscores it:==

$$P(\text{returned answer correct}) = 0.96^N - 0.76^N . \qquad\qquad\text{(14)}$$
^eq-14

![[02 - Attachments/L11_bon_venn.png|520]]

*All outcomes of $N$ candidates. Green circle: at least one correct candidate. Red circle: at least one misleading candidate. Everything outside the red circle has probability $0.96^N$; the grey area outside both circles (all ordinary wrong) has $0.76^N$; subtracting leaves the green-only region, $0.96^N - 0.76^N$, where the correct answer is returned. The overlap is "lost in selection": a correct one exists, but a misleading one wins.*

In words, the two terms pull in opposite directions. ==**The second term vanishes quickly**: that is coverage improving, so accuracy rises at first. **The first term keeps shrinking**: the chance that a misleading candidate has appeared keeps growing.== Evaluating coverage $1 - 0.8^N$ and [[#^eq-14|eq. (14)]]:

| $N$ | Coverage | Delivered accuracy | Lost in selection |
|---|---|---|---|
| 1 | 0.200 | 0.200 | 0.000 |
| 3 | 0.488 | 0.446 | 0.042 |
| 5 | 0.672 | 0.562 | 0.110 |
| ==8== | ==0.832== | ==**0.610**== | ==0.222== |
| 12 | 0.931 | 0.576 | 0.356 |
| 20 | 0.988 | 0.438 | 0.551 |
| ==50== | ==1.000== | ==0.130== | ==0.870== |

==**Coverage** is the chance that at least one of the $N$ candidates is correct, whether or not we pick it; **delivered accuracy** is the chance that the returned answer is correct; **lost in selection** is coverage minus delivered accuracy, the chance that a correct candidate was in the pool but the verifier returned a wrong one.== Coverage only goes up, and by $N = 20$ a correct candidate is almost always in the pool. ==Delivered accuracy **peaks at $N = 8$** (differentiating $0.96^N - 0.76^N$ gives the continuous maximizer $N^* = \frac{\ln(\ln 0.76 / \ln 0.96)}{\ln(0.96/0.76)} \approx 8.16$, and $N = 8$ beats $N = 9$, $0.610$ versus $0.608$) **and then falls**: at $N = 50$ the pool almost surely holds a correct answer, yet we return one only 13% of the time. **More attempts raise the chance of finding a correct answer, and also the chance of finding a wrong answer that fools this verifier.**== *(Expanding on this: ==this is Goodhart's law in miniature, "when a measure becomes a target, it ceases to be a good measure". The arg max over more candidates optimizes harder against the scorer, and so finds its flaws; reward-model over-optimization in RLHF (reinforcement learning from human feedback, training on human preference ratings) is the training-time version of the same effect.==)*

### 6.16 Best-of-N under three verifiers

![[02 - Attachments/L11_bon_three_verifiers.png|680]]

*Best-of-N under the three verifiers, with each candidate correct with probability 0.2 (x-axis on a log scale). Green: a perfect verifier, where delivered accuracy equals coverage ([[#^eq-12|eq. (12)]]). Blue: an accept-or-reject verifier with $a_{\text{TP}} = 0.9$, $b_{\text{FP}} = 0.1$, which plateaus at its precision $\approx 0.69$ ([[#^eq-13|eq. (13)]]). Red: a scorer that 5% of wrong answers can fool, which peaks at $N = 8$ and then falls ([[#^eq-14|eq. (14)]]). Computed from the formulas with assumed parameters, not measured data; the red curve shows a possible failure, not an inevitable property of every verifier.*

The three curves are the same generator under three verifiers, so every difference between them is the verifier's doing: ==**the generator sets the ceiling (coverage), the verifier sets how much of it is delivered.**== *(Compare ATML's coverage/selection split, [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.1 Solution coverage vs selection accuracy|ATML L12 §4.1]].)*

### 6.17 Ensembles across models

Recall the first caveat of voting ([[#6.9 When voting helps, and what it costs|§6.9]]): chains from one model share that model's blind spots. ==Different models have different blind spots, so combining them adds real diversity.==
- ==**Mixture-of-agents.** Several models each propose an answer. An aggregator model reads all the proposals and writes a combined answer. This can be repeated in layers, each layer's aggregators reading the previous layer's outputs.== *(This is the "judge" way of combining from [[#6.1 How to sample and how to combine|§6.1]], with the candidates drawn from different models.)*
- ==**Multi-agent debate.** Several model instances answer, read each other's answers and reasoning, and revise over a few rounds. The final answer is taken by vote or by a judge.==

These methods can help, but they must be compared fairly. ==A debate with three agents and three rounds costs nine or more calls, so **the right baseline is self-consistency with the same number of calls**, and that baseline is often competitive.==

### 6.18 When sampling pays off, and the gap that remains

Two conditions summarize the section:
- **Voting helps only when the correct answer is more common than any single wrong answer** ([[#6.9 When voting helps, and what it costs|§6.9]]).
- **Best-of-N is capped by its verifier**: with a perfect one, such as passing tests, more samples keep helping, but with a noisy one the gains plateau and can reverse ([[#6.16 Best-of-N under three verifiers|§6.16]]).

==**The gap that remains.** The samples are independent, so compute is wasted. A chain that went wrong at step two is still run all the way to the end, and the chains that started well get no extra attention. **We pay full price for every failure.**==

---

## 7. Search over Reasoning

Sample-and-aggregate looks only at finished answers. The fix for paying full price on every failure is to ==**judge partial solutions, abandon the bad ones early, and spend the saved compute on the promising ones**==. This is the "search" allocation of [[#5.1 Six ways to allocate extra effort|§5.1]] and the fourth row of the roadmap ([[#1.5 Roadmap|§1.5]]); ATML covers the same idea as verification-guided search ([[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.4 From verification to search|ATML L12 §4.4]]).

### 7.1 Process reward models and PRM beam search

The weak point so far is the evaluator. Asking the same model "is this partial solution promising?" is slow and unreliable. ==A **process reward model (PRM)** is a separate, usually small, model trained specifically to score **intermediate reasoning steps** (as opposed to an outcome reward model, which scores only the final answer==; [[ATML_Lecture_8 - LLM Alignment#3.5 Sparse rewards, ORMs and PRMs|ATML L8 §3.5]], [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.3 Process verification|ATML L12 §4.3]]).
- ==Its training data are solutions in which each step is labeled as correct or incorrect.==
- ==The labels come from human annotators, or are estimated automatically by completing a solution from that step many times and counting how often the final answer is right.== *(Expanding on this: ==the automatic label is a Monte Carlo estimate of the step's value, the probability that a solution passing through it ends correctly; Math-Shepherd is a well-known example.==)*

A PRM makes a simple and effective search possible, a **beam search over reasoning steps** (the beam search of [[#2.2 Greedy decoding and beam search|§2.2]], but over whole steps scored by the PRM instead of tokens scored by likelihood):
1. ==Keep $b \in \mathbb{Z}_{\ge 1}$ partial solutions (the **beam**).==
2. ==For each, sample $k_{\text{br}} \in \mathbb{Z}_{\ge 1}$ candidate next steps, giving $b \times k_{\text{br}}$ candidates.==
3. ==Score every candidate with the PRM and keep the best $b$.==
4. ==Repeat until the solutions are complete, then return the highest-scoring one.==

*Notation made precise:* the slides write $k$ for the branching factor (candidate next steps per node) in this section; here it is $k_{\text{br}}$ so that $k$ stays reserved for chain length ([[#3.11 The cost of a chain|§3.11]]).

![[02 - Attachments/ATML_L12_beam_search.svg|640]]

*Reused from [[ATML_Lecture_12 - Test-Time Scaling and Multimodal Reasoning#4.4 From verification to search|ATML L12 §4.4]]. One partial solution $S_t = (x, r_1, \dots, r_t)$ is extended by $J$ candidate next steps (here $k_{\text{br}}$); the verifier $V_\phi$ (here the PRM) scores each extension and the top $K$ (here $b$) form the next beam $B_{t+1}$.*

**Worked example: one round of PRM beam search.** The pen problem again ([[#3.8 Chain of thought|§3.8]]), with $b = 2$ and $k_{\text{br}} = 3$. The beam holds two partial solutions, Beam 1: "12/3 = 4 groups of three." and Beam 2: "One pen costs $20/3 \approx 6.67$ rupees." Each is extended in three ways (illustrative scores):

| From | Candidate next step | PRM score | Kept |
|---|---|---|---|
| Beam 1 | Four groups cost 4 × 20 = 80 rupees. | 0.95 | Yes |
| Beam 1 | Four groups cost 4 × 3 = 12 rupees. | 0.10 | |
| Beam 1 | The cost is 12 × 20 = 240 rupees. | 0.05 | |
| Beam 2 | 12 pens cost 12 × 6.67, about 80 rupees. | 0.80 | Yes |
| Beam 2 | 12 pens cost 12 + 6.67 = 18.67 rupees. | 0.10 | |
| Beam 2 | The change is 100 − 6.67 = 93.33 rupees. | 0.05 | |

==Six candidates are scored and the best two are kept. Here one comes from each beam member, but **both could have come from the same one**: the beam keeps the best $b$ candidates overall, not the best per parent.== With $b = 4$ and $k_{\text{br}} = 4$, each round scores 16 candidates and keeps 4. Guided in this way, small models have matched much larger ones on math benchmarks. ==**The limitation: a PRM must be trained, and it works only in the domain it was trained for.**==

### 7.2 From independent chains to a tree

PRM beam search already treats reasoning as a branching structure. Made explicit, **reasoning is a tree**:
- ==The **root** is the problem.==
- ==Each **node** is a partial solution, meaning the steps taken so far.==
- ==Each **edge** is one candidate next thought.==
- ==A complete solution is a path from the root to a leaf.==

![[02 - Attachments/L11_chains_vs_tree.png|680]]

*Left: four independent chains, as in sample-and-aggregate. Two fail early (red) and are still run to the end. Right: search evaluates each partial solution, prunes the ones judged hopeless (dashed red), and expands the rest, so compute goes only to the promising branches and one of them reaches the solution.*

### 7.3 Three ingredients and Tree of Thoughts

Every search method needs three ingredients:
1. ==A **proposer** that generates candidate next thoughts from a node (the model).==
2. ==An **evaluator** that estimates how promising a partial solution is (the model itself, a trained scorer, or an external check).==
3. ==A **search strategy** that decides which node to expand next.==

==**Tree of Thoughts (ToT)** uses the model for both proposing and evaluating, and a classical search strategy to organize the work:==
- ==**Breadth-first:** keep the best $b$ nodes at each level ($b$ is the **beam width**); expand each of them into $k_{\text{br}}$ candidate next thoughts, evaluate the children, and again keep the best $b$.==
- ==**Depth-first:** follow the most promising branch as far as possible, and **backtrack** to the most recent alternative when the evaluator declares a dead end.==

==Breadth-first ToT is the beam search of== [[#7.1 Process reward models and PRM beam search|§7.1]] ==with the PRM replaced by the model's own judgment.==

**One model, two prompts.** ==In Tree of Thoughts the proposer and the evaluator are the same model, called with two different prompts. The **propose prompt** asks for candidate next steps from the current state; the **value prompt** asks whether a state can still reach the goal, answering **sure**, **likely** or **impossible**.== For the Game of 24 below (prompts shortened and paraphrased from the Tree of Thoughts paper):

```text
Input: 4 9 10 13
Possible next steps:
13 - 9 = 4 (left: 4 4 10)
10 + 13 = 23 (left: 4 9 23)
4 + 9 = 13 (left: 10 13 13)
13 + 4 = 17 (left: 9 10 17)
```

```text
Evaluate if the given numbers can reach 24 (sure / likely / impossible)
4 4 10
(10 - 4) * 4 = 24
sure
10 13 13
13 + 13 - 10 = 16, 13 * 13 - 10 = 159
impossible
```

### 7.4 Worked example - the Game of 24

Use the numbers 4, 9, 10, 13 once each, with addition, subtraction, multiplication and division, to make 24. Search breadth-first with beam width $b = 2$.

**Level 1.** The model proposes four first moves and rates what is left:
- A: $13 - 9 = 4$, leaving 4, 4, 10. Rated **sure**, since $(10 - 4) \times 4 = 24$.
- B: $10 + 13 = 23$, leaving 4, 9, 23. Rated **likely**, because 23 looks close to 24.
- C: $4 + 9 = 13$ and D: $13 + 4 = 17$. Both are rated **impossible**.

Keep the best two, A and B; C and D are pruned at once.

**Level 2.** Both survivors are expanded. From A, $10 - 4 = 6$, leaving 4, 6, is rated sure, while $4 + 4 = 8$, leaving 8, 10, is rated impossible. From B, $23 + 9 = 32$ and $9 - 4 = 5$ both lead to states rated impossible. **The evaluator's optimism about B is corrected one level later.**

**Level 3.** $4 \times 6 = 24$. The solution is $(10 - 4) \times (13 - 9) = 24$.

![[02 - Attachments/L11_game24_tree.png|720]]

*Breadth-first Tree of Thoughts with beam width 2 on 4, 9, 10, 13. Green: kept. Amber: kept on an optimistic rating (B, "likely"). Red, dashed: rated impossible and pruned. The ratings are illustrative, chosen to show the mechanics.*

**What the example shows.**
- ==**Early pruning saves work.**== A single chain that happened to start with move C or D would have been lost from its first step, and still run to the end ([[#7.2 From independent chains to a tree|§7.2]]).
- ==**The beam is insurance against a wrong rating.**== Move B was rated likely and led nowhere. With $b = 2$ this cost a few calls; with $b = 1$ and an evaluator that preferred B, the search would have failed. The original paper reports the same effect: ==Tree of Thoughts solved about 45% of instances with $b = 1$ and about 74% with $b = 5$, against about 4% for chain of thought.==
- ==**The price is model calls.** This small tree used 4 propose calls (one at the root, one each for A and B, one for the final step) and 9 value calls (4 + 4 + 1 states rated): **13 calls where a single chain uses one.**==

==**Search trades compute for the chance to abandon bad beginnings, and it is only as good as its evaluator.**==

### 7.5 Monte Carlo tree search - the motivation

==Tree of Thoughts trusts the evaluator's first impression: a branch that is rated poorly is discarded for good.== But early estimates are noisy; in the Game of 24, move B was rated likely and led nowhere, and the mirror-image error (a good move rated poorly) would have lost the answer for good. A principled search should **keep refining its estimates**, and balance two pulls:
- ==**Exploitation:** spend effort on branches that have looked good so far.==
- ==**Exploration:** occasionally try branches that have been tried little, in case their poor showing was bad luck.==

==**Monte Carlo tree search (MCTS)** does this by keeping two numbers at every node and updating them again and again: the **visit count** (how many times the search has passed through this node) and the **average value** (the mean of all the evaluations collected beneath this node).== How to trade the two pulls off is the classic **multi-armed bandit** problem, which comes first.

### 7.6 The multi-armed bandit problem

Stand in front of $K \in \mathbb{Z}_{\ge 2}$ slot machines (arms). A slot machine is nicknamed a "one-armed bandit", which gives the problem its name. Each machine $i \in \{1, \dots, K\}$ pays out rewards in $[0, 1]$ from its own unknown distribution with expected reward $\mu_i \in [0, 1]$. In every round $t \in \{1, \dots, H\}$ we play one machine $A_t \in \{1, \dots, K\}$ and observe the reward for that machine only. The goal is to collect as much total reward as possible over the horizon of $H \in \mathbb{Z}_{\ge 1}$ plays. Every play serves two competing purposes:
- **Exploit:** play the machine with the best average so far, to earn now.
- **Explore:** play a less-tried machine, to learn whether it is actually better.

*Notation made precise:* the slides write $T$ for the total number of plays, $n$ for one arm's play count, and $s$ for its total payout; here they are $H$, $n_i$, and $R$ so that $T$ stays decoding temperature ([[#2.4 Temperature|§2.4]]), $n$ stays sequence length, and $s$ stays a search state ([[#7.7 The selection rule (UCT)|§7.7]]).

==Performance is measured by **regret**: writing $\mu^* = \max_{1 \le i \le K} \mu_i$, expected cumulative regret is $\operatorname{Regret}(H) = H\mu^* - \sum_{t=1}^{H} \mathbb{E}[\mu_{A_t}]$, the reward we would have earned by always playing the truly best machine minus what we actually earned. A strategy that never explores can lock onto a bad machine forever, so its regret grows **linearly** with $H$. Good strategies achieve regret that grows only **logarithmically** with $H$, which is the best possible in general.== *(Expanding on this: the logarithmic lower bound is Lai and Robbins, 1985, for distributions with positive suboptimality gaps $\mu^* - \mu_i > 0$. Intuitively, a good strategy still has to test each worse machine occasionally to stay sure it is worse, but it needs exponentially more evidence for each extra test, so the tests become rarer and rarer.)*

**Three strategies.** Example: machine A has paid an average of 0.7 over 15 plays, machine B 0.5 over 4 plays, and machine C 0.4 on its single play. Which one do we play next?
- ==**Epsilon-greedy:** play the best machine so far, except with a small probability $\epsilon \in (0, 1)$ play a random one.== *(==It explores blindly: a random play is as likely to go to a machine already known to be bad as to an untried one.==)*
- ==**UCB (upper confidence bound):** give each machine its average plus a bonus that shrinks as it is played more, then play the highest total. This is **optimism in proportion to our ignorance**.==
- ==**Thompson sampling:** keep a belief distribution over each machine's payout rate, draw one sample from each belief, and play the machine with the highest sample.== C has been played once, so its belief is wide (a larger standard deviation) and its sample will sometimes land above A's, and then C gets played. A has been played 15 times, so its belief is narrow and its samples stay near 0.7. ==**In effect, each machine is played with the probability that it is the best one, given the evidence so far.**==

**What the belief is.** In Thompson sampling the belief is a whole probability distribution over what the machine's true payout rate might be: a curve saying how plausible each possible rate is, given the plays seen so far (in Bayesian terms, the **posterior**). Its **mean** is our best single guess, close to the observed average; ==its **standard deviation** is how unsure we are, which is what "wide" and "narrow" refer to, and it shrinks roughly like $1/\sqrt{n_i}$ after $n_i$ plays.== With a uniform starting belief and a **Beta distribution**, the standard choice for rates between 0 and 1:
- A after 15 plays: centered near 0.68 with a standard deviation of about 0.11, so its samples mostly fall between 0.5 and 0.9.
- C after 1 play: centered near 0.47 with a standard deviation of about 0.25, so its samples range over almost the whole interval from 0 to 1.

*(Expanding on where the numbers come from: ==a uniform prior on $(0, 1)$ is $\operatorname{Beta}(1, 1)$; after $n_i \in \mathbb{Z}_{\ge 1}$ plays with cumulative payout $R \in [0, n_i]$, the updated belief is $\operatorname{Beta}(1 + R, 1 + n_i - R)$, with mean $\frac{1+R}{2+n_i}$.== For binary $\operatorname{Bernoulli}(\mu_i)$ rewards with integer $R \in \{0, \dots, n_i\}$ this is the exact conjugate Bayesian posterior; for continuous rewards in $[0, 1]$ it is the standard fractional pseudo-count Beta update. A has $R = 0.7 \times 15 = 10.5$, giving $\operatorname{Beta}(11.5, 5.5)$ with mean $11.5/17 \approx 0.68$; C has $R = 0.4$, giving $\operatorname{Beta}(1.4, 1.6)$ with mean $1.4/3 \approx 0.47$. For any $\alpha, \beta > 0$, the standard deviation of $\operatorname{Beta}(\alpha, \beta)$ is $\sqrt{\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}}$, which gives $\approx 0.11$ for A and $\approx 0.25$ for C, scaling as $\Theta(1/\sqrt{n_i})$ as $n_i \to \infty$ for fixed empirical mean $R/n_i \in (0, 1)$.)*

![[02 - Attachments/CS5326_L11_bandit_beliefs.svg|640]]

*Thompson-sampling beliefs for the three machines, computed as Beta posteriors. A (15 plays) is a narrow peak near 0.68; C (1 play) is almost flat, so a single draw from it lands above most of A's draws a fair share of the time (the region on the right where C's curve is above A's). B sits in between. Thompson sampling draws one number from each curve and plays the highest.*

**Choosing a child in the search tree is the same problem: each child is a machine, and each evaluation is a play.**

### 7.7 The selection rule (UCT)

The standard rule for choosing a child is ==**UCT**, for **upper confidence bound applied to trees**==: UCB from [[#7.6 The multi-armed bandit problem|§7.6]], applied at every node. For a visited child reached from state $s$ (with parent visit count $N(s) \in \mathbb{Z}_{\ge 1}$) by action $a$ (with edge visit count $N(s, a) \in \mathbb{Z}_{\ge 1}$), and exploration constant $c > 0$,

$$\operatorname{UCT}(s, a) = Q(s, a) + c\sqrt{\frac{\ln N(s)}{N(s, a)}}. \qquad\qquad\text{(15)}$$
^eq-15

(Any unvisited child with $N(s, a) = 0$ is assigned $\operatorname{UCT}(s, a) = +\infty$ by convention so that every expanded child is evaluated at least once before [[#^eq-15|eq. (15)]] compares visited children; note that the visit-count functions $N(s), N(s, a)$ are distinct from the scalar candidate count $N$ of [[#5.2 A fixed budget and a cost model|§5.2]]–[[#6. Sample and Aggregate|§6]].)

- ==The **exploitation term** $Q(s, a) \in [0, 1]$ (for rewards in $[0, 1]$) is the average value observed so far when taking this branch: branches that have paid off score high.==
- ==The **exploration bonus** uses two counts: $N(s) \ge 1$, how many times the parent has been visited, and $N(s, a) \ge 1$, how many times this child has been tried.== The fraction is large when the child has been tried rarely relative to its parent. ==The **logarithm** lets the bonus of a neglected child keep growing as the parent is visited, but slowly (with $\ln N(s) \ge 0$). The **denominator** grows every time the child is tried, so the bonus shrinks as soon as we look at it. The **square root** comes from the statistics of averages: the standard error of an average of $n_i$ i.i.d. samples with finite variance shrinks like $1/\sqrt{n_i}$.==
- ==The constant $c > 0$ sets the balance: **a larger $c$ explores more.**== *(==In the classic UCB1 rule $c = \sqrt 2$, derived from Hoeffding's inequality for independent rewards in $[0, 1]$, which gives the logarithmic regret of [[#7.6 The multi-armed bandit problem|§7.6]]==; in practice $c$ is tuned.)*

### 7.8 Worked example - UCT over three iterations

The three slot machines are now the three children of one node. ==The parent has been visited $N(s) = 20$ times ($15 + 4 + 1 = 20$), so $\ln 20 \approx 3.00$, and $c = 1$.==
- ==Child A: average $0.7$, tried $15$ times. Bonus $\sqrt{\ln 20 / 15} \approx 0.45$. Score $\approx 0.7 + 0.45 = 1.15$.==
- ==Child B: average $0.5$, tried $4$ times. Bonus $\sqrt{\ln 20 / 4} \approx 0.87$. Score $\approx 0.5 + 0.87 = 1.37$.==
- ==Child C: average $0.4$, tried once. Bonus $\sqrt{\ln 20 / 1} \approx 1.73$. Score $\approx 0.4 + 1.73 = 2.13$.==

==**The search selects C, even though its average is the lowest.**== The reasoning is sound: one try is too little evidence to give up on it.

**What happens if C disappoints?** C was evaluated and returned a value of 0. Before selecting again, backpropagate ([[#7.9 The four phases of MCTS|§7.9]]): ==C's average becomes $(0.4 + 0)/2 = 0.20$ over 2 tries, and the parent has now been visited 21 times, so $\ln 21 \approx 3.04$.== Recomputing, A scores $0.7 + \sqrt{\ln 21 / 15} \approx 0.7 + 0.45 = 1.15$, B scores $0.5 + \sqrt{\ln 21 / 4} \approx 0.5 + 0.87 = 1.37$, and ==C scores $0.20 + \sqrt{\ln 21 / 2} \approx 0.20 + 1.23 = 1.43$. **The search selects C again, but only just.**== Its average halved and its bonus fell from $\approx 1.73$ to $\approx 1.23$, yet two tries are still little evidence. ==If C returns 0 once more, its average becomes $0.4/3 \approx 0.13$ and its score drops to $\approx 1.15$, so B takes over with $\approx 1.38$.== Following this for three iterations (each value is between 0, a dead end, and 1, a solved problem, and scores are recomputed before every selection):

| Iteration | Parent visits | Score A | Score B | Score C | Selected | Value returned | Update |
|---|---|---|---|---|---|---|---|
| 1 | 20 | 1.15 | 1.37 | **2.13** | C | 0 | C: average 0.20 over 2 tries |
| 2 | 21 | 1.15 | 1.37 | **1.43** | C | 0 | C: average 0.13 over 3 tries |
| 3 | 22 | 1.15 | **1.38** | 1.15 | B | 0.9 | B: average 0.58 over 5 tries |

![[02 - Attachments/CS5326_L11_uct_trace.svg|760]]

*Each UCT score split into its average (blue) and exploration bonus (orange), for the three iterations of the table and the fourth that follows. C's huge bonus at iteration 1 comes from a single try; each zero lowers both its average and its bonus, until at iteration 3 B's total is highest. B's 0.9 raises its average to 0.58, so at iteration 4 it leads with 1.37 against 1.16 for both A and C.*

What the trace shows:
- **One bad result did not end C.** At iteration 2 it still had the highest score, $0.20 + 1.23 = 1.43$.
- After two bad results both its average and its bonus had dropped, and attention moved to B.
- B's good result raised its average to $(0.5 \times 4 + 0.9)/5 = 0.58$, so B is selected again at iteration 4, with 1.37 against 1.16 for A and for C.

==**No branch is ever pruned.** A poor branch simply stops being chosen, and can return if the others disappoint.== This is the fix for ToT's weakness in [[#7.5 Monte Carlo tree search - the motivation|§7.5]].

### 7.9 The four phases of MCTS

Every node $u$ stores a visit count $N(u) \in \mathbb{Z}_{\ge 0}$ and an average value $Q(u) \in [0, 1]$. MCTS repeats four phases, and each repetition is one **iteration**:

1. ==**Select.** Start at the root. At each node, compute the UCT score of every child== ([[#^eq-15|eq. (15)]]) ==and move to the child with the highest score. Stop at the first node that has fewer than $k_{\text{br}}$ children, where $k_{\text{br}}$ is the number of next thoughts allowed per node.== *(In the example: C has the highest score, $\approx 2.13$, so the search moves to C. C has no children yet, so selection stops there.)*
2. ==**Expand.** Ask the model for one next thought from that node, and add it to the tree as a new child $u$ initialized with $N(u) = 0$ and $Q(u) = 0$.== *(C gets its first child.)*
3. ==**Evaluate.** Give the new child a value $v \in [0, 1]$. Either ask the model to rate it, or let the model finish the solution quickly from there and check the final answer.== *(The new child turns out to be a dead end, so $v = 0$.)*
4. ==**Backpropagate.** For every node $u$ on the path from the new child back up to the root, increment its visit count first and then fold $v$ into the running average:==

$$N(u) \leftarrow N(u) + 1, \qquad Q(u) \leftarrow Q(u) + \frac{v - Q(u)}{N(u)} . \qquad\qquad\text{(16)}$$
^eq-16

==The second rule is a **running mean**: after the update, $Q(u)$ is the average of all $N(u)$ values seen beneath node $u$==, where $v \in [0, 1]$ is the value the Evaluate phase gave the newly added child (0 for a dead end, 1 for solved). Why this form? ==Because $Q_{\text{old}}$ is already the average of the earlier $N_{\text{new}} - 1$ values (where $N_{\text{new}} = N_{\text{old}} + 1 \ge 1$ is the post-increment count), so recovering the old sum and averaging in $v$ gives==

$$Q_{\text{new}} = \frac{Q_{\text{old}}\, (N_{\text{new}} - 1) + v}{N_{\text{new}}} = \frac{Q_{\text{old}}\,N_{\text{new}} - Q_{\text{old}} + v}{N_{\text{new}}} = Q_{\text{old}} + \frac{v - Q_{\text{old}}}{N_{\text{new}}} ,$$

which also holds on a node's very first visit ($N_{\text{new}} = 1$, giving $Q_{\text{new}} = v$). In the example, C goes from $N(\text{C}) = 1$, $Q(\text{C}) = 0.4$ to $N(\text{C}) = 2$, $Q(\text{C}) = 0.4 + (0 - 0.4)/2 = 0.20$, and the parent goes from 20 visits to 21. *(=="Backpropagate" here means passing a value up the tree; it has nothing to do with gradients.==)*

![[02 - Attachments/L11_mcts_iteration.png|720]]

*One iteration of Monte Carlo tree search. (1) The highlighted path is selected by following the highest UCT score. (2) A new thought is added below the selected node. (3) It is evaluated, here with value 0.8. (4) The value updates $Q$ and the visit counts of every node on the path up to the root.*

**The budget.** The loop stops after a fixed number of iterations, or a fixed number of model calls. ==Each iteration costs one call to propose and at least one call to evaluate.==

==**The final answer.** A common choice is to walk down from the root through the **most visited** child at each level until a complete solution is reached. Visit counts are more trustworthy than averages here, because a high average may rest on a single lucky evaluation== (as C's 0.4 did).

==**Nothing is ever deleted from the tree. The four phases only decide where the next model call is spent.**==

### 7.10 From game trees to reasoning trees

MCTS was designed for board games (it is the search inside AlphaGo). To use it for reasoning, each piece must be given a meaning:

| MCTS concept | In a board game | In language model reasoning |
|---|---|---|
| State (a node) | A board position | ==The question plus the thoughts written so far== |
| Action (an edge) | A legal move | ==One candidate next thought, sampled from the model== |
| Expansion | List the legal moves | ==Sample a few candidate next thoughts== |
| Evaluation | Play random moves to the end and see who wins | ==Ask the model to rate the state, or complete the solution quickly and check it== |
| Reward | Win or loss, given by the rules | ==A self-rating, a verifier's score, or feedback from an environment== |

==**In a game, the rules supply the moves and the winner. In reasoning, the model usually supplies both.** That is why the choice of evaluator matters more than the choice of search strategy.== The next two methods differ exactly in where the evaluation comes from.

### 7.11 RAP - the model as agent and as world model

==**RAP (Reasoning via Planning)** runs MCTS with the model playing two roles at every step:==
- ==**Agent:** given the current state, propose a few candidate actions.==
- ==**World model:** given a state and an action, write out the state that results.==

**Why the second role matters.** In a plain chain of thought the model never writes down where things stand: it has to work out the current situation from the whole transcript, and it loses track. ==With a world model, every node of the tree holds an **explicit state**, and each new step is reasoned from that state alone.==

==A **world model** is a predictor of consequences: given the current state and an action, it tells you the next state, without actually performing the action.== It lets you try actions "in your head" and plan ahead before committing to anything real; a chess player who thinks "if I move the knight there, the board will look like this" is using one. In RAP the language model plays this role: given "yellow is on red, the hand is empty" and "unstack yellow from red", it writes "the hand is holding yellow, red is clear". ==**The catch: its predictions can be wrong, and nothing checks them.**==

**Example: Blocksworld**, a classic planning puzzle. A few colored blocks sit on a table, some stacked on others; a hand can hold one block at a time; only a block with nothing on top of it can be moved; the task is to reach a target arrangement, such as "the red block is on the blue block". One step of the search:
- **State (a node):** "The red block is on the table. The yellow block is on the red block. The blue block is on the table. The hand is empty."
- **The agent proposes actions (edges):** "Pick up the blue block." and "Unstack the yellow block from the red block."
- **The world model writes the next state** for the second action: "The red block is on the table. The blue block is on the table. The hand is holding the yellow block."
- **The reward** scores each action without leaving the model: how likely the model finds the action, given the state, and how well the predicted state matches the goal.

MCTS then runs its four phases ([[#7.9 The four phases of MCTS|§7.9]]) on this tree. The second action is the right one: red cannot be moved until yellow is off it.

![[02 - Attachments/L11_rap_blocksworld.png|560]]

*RAP on Blocksworld. Top: from the current state (yellow on red, blue on the table; goal red on blue), the agent proposes two actions and the world model predicts each resulting state: picking up blue leaves red still under yellow, while unstacking yellow leaves red clear. Bottom: the full plan, unstack yellow from red, put down yellow, pick up red, stack red on blue.*

==**RAP searches inside the model's imagination. Nothing is checked against the real world.**==

### 7.12 LATS - search with a real environment

==**LATS (Language Agent Tree Search)** is MCTS in which the actions are carried out for real. RAP asks the model to imagine what an action does; **LATS asks the world**.== The **environment** is whatever answers back when the model acts: a code interpreter that runs a program and its tests, or a search tool or a website that returns a page. Three things change compared with RAP:
1. ==Actions are **executed**, and the result comes back as an **observation**.==
2. ==The observation enters the **evaluation**, next to the model's own rating.==
3. ==When an attempt fails, the model writes a short **reflection** on why, and later attempts see it.== *(This is the Reflexion idea of verbal self-feedback stored in memory, built into the search.)*

==**One requirement: the search must be able to return to an earlier state.** This is easy when an action only reads, or when the environment can be reset, as when code is run again. It is not possible when an action cannot be undone, such as sending an email.== *(MCTS keeps returning to old nodes, [[#7.8 Worked example - UCT over three iterations|§7.8]], so an irreversible action breaks it.)*

![[02 - Attachments/L11_rap_vs_lats.png|560]]

*RAP vs LATS. RAP imagines the action: the world model predicts "if I poke it, it will wake up angry", and nothing actually happens. LATS executes it: it pokes the tiger and reads the observation, with real feedback, real consequences and no undo. LATS then reflects on the failure ("Note to self: never wake a sleeping tiger") so that the next attempt sees the note.*

**Example: LATS on a coding task.** Task: write a function that returns the median of a list of numbers.
- **Act.** The model writes a candidate program. It becomes a new child node.
- **Execute.** The environment runs the tests and returns an observation: "3 of 5 tests pass. The 2 failures are lists of even length."
- **Evaluate.** The value combines the fraction of tests passed, 0.6, with the model's own rating of the attempt, and it is backpropagated exactly as before.
- **Reflect.** Because the attempt failed, the model writes a note: "The function returns the middle element only. For an even length it must average the two middle elements." The next candidate is written with this note in view.

==**LATS is the first method in this lecture where the evaluation is not purely the model's own opinion.** Proposing an action, executing it and reading the feedback is **the loop of an agent**==, which is where the course goes next. *(The unit tests here play the near-perfect verifier of [[#6.13 Case 1 - a perfect verifier|§6.13]], now applied to partial attempts.)*

|                     | RAP                                                    | LATS                                                     |
| ------------------- | ------------------------------------------------------ | -------------------------------------------------------- |
| Search              | ==MCTS==                                               | ==MCTS==                                                 |
| What an action does | ==imagined by the model (world model)==                | ==executed in a real environment==                       |
| Evaluation          | ==model's likelihood + predicted-state match to goal== | ==observation (e.g. tests passed) + model's rating==     |
| After a failure     | ==nothing==                                            | ==written reflection, seen by later attempts==           |
| Requirement         | ==none beyond the model==                              | ==environment must allow returning to an earlier state== |

### 7.13 When search pays off, and what it costs

Search pays off under three conditions:
1. ==**The task decomposes into steps**, so that there are meaningful partial solutions.==
2. ==**Partial states can be evaluated reliably.** Otherwise search is expensive random wandering.==
3. ==**Mistakes are detectable before the end.**==

==Puzzles, mathematics and code satisfy all three. Open-ended writing does not: half an essay cannot easily be scored as "on track to be a good essay".==

**The cost is real.** ==A breadth-first search with beam width $b \in \mathbb{Z}_{\ge 1}$, $k_{\text{br}} \in \mathbb{Z}_{\ge 1}$ candidates per kept node and depth $d_{\text{depth}} \in \mathbb{Z}_{\ge 1}$ makes at most $b \times k_{\text{br}} \times d_{\text{depth}}$ generation calls and a similar number of evaluation calls (starting from a single root, level 1 makes $k_{\text{br}}$ calls and each of the remaining $d_{\text{depth}} - 1$ levels makes $b k_{\text{br}}$, giving $k_{\text{br}} + (d_{\text{depth}} - 1)b k_{\text{br}} \le b k_{\text{br}} d_{\text{depth}}$). With $b = 5$, $k_{\text{br}} = 5$ and $d_{\text{depth}} = 3$ that is up to 75 generations and 75 evaluations== (55 from a single root if level 1 proposes only $k_{\text{br}} = 5$ children), for a question that a direct answer handles in one call.

*Notation made precise:* the slides write $k$ and $d$; here they are $k_{\text{br}}$ and $d_{\text{depth}}$ to avoid colliding with chain length $k$ ([[#3.11 The cost of a chain|§3.11]]) and feature dimension $d$ ([[#3.5 View two - the forward pass runs a learning algorithm|§3.5]]). ==**Search should be justified by measurement at equal budget**: on many tasks plain best-of-N with a good verifier is competitive with elaborate search that uses the same number of tokens== (the same equal-budget rule as for ensembles in [[#6.17 Ensembles across models|§6.17]]).

### 7.14 A map of the methods, and the gap that remains

Each method in this section is a choice of search strategy (columns) and a choice of evaluator (rows):

| Evaluator | Breadth-first or depth-first | Beam search | Monte Carlo tree search |
|---|---|---|---|
| The model's own judgment | ==Tree of Thoughts== | | ==RAP== |
| A trained scorer (PRM) | | ==PRM beam search== | |
| Feedback from an environment | | | ==LATS (with the model's own rating)== |

==**The gap that remains.** In the top row, the evaluator is the same model that made the mistake. A model that believes a wrong step is right will both propose it and rate it highly. **Search organizes the model's judgment more efficiently but does not make that judgment more trustworthy.**== The next row of the roadmap, refinement loops with feedback from outside the model ([[#1.5 Roadmap|§1.5]]), takes this up.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Softmax | ==$p_i = e^{z_i}/\sum_{j=1}^{|\mathcal{V}|} e^{z_j}$==, $\vec z \in \mathbb{R}^{|\mathcal{V}|}$ | [[#2.1 From logits to probabilities\|§2.1]], [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention#2.2 Next-token distribution and the causal mask\|L6 §2.2]] |
| Logit gap = probability ratio | ==$p_i/p_j = e^{z_i - z_j}$== | [[#2.1 From logits to probabilities\|§2.1]] |
| Temperature | ==$p_i(T) = e^{z_i/T}/\sum_{j=1}^{|\mathcal{V}|} e^{z_j/T}$ ($T > 0$); ratio $e^{(z_i - z_j)/T}$== | [[#2.4 Temperature\|§2.4]], [[ATML_Lecture_7 - LLM Foundations#6.3 Sampling with temperature\|ATML L7 §6.3]] |
| Min-$p$ threshold | ==keep $i$ if $p_i \ge r \cdot \max_{1 \le j \le |\mathcal{V}|} p_j$, $r \in (0, 1]$== | [[#2.5 Truncation - top-k, nucleus and min-p\|§2.5]], [[#2.6 Contrastive methods\|§2.6]] |
| Contrastive score | ==$\ln p_{\text{strong}}(x) - \ln p_{\text{weak}}(x)$==, $x \in \mathcal{V}_{\text{plaus}}$ | [[#2.6 Contrastive methods\|§2.6]], [[#2.7 Three choices of weak predictor\|§2.7]] |
| Classifier-free guidance | ==$\vec z_{\text{guided}} = \vec z_{\text{w/o}} + \gamma(\vec z_{\text{with}} - \vec z_{\text{w/o}})$==, $\vec z \in \mathbb{R}^{|\mathcal{V}|}$ | [[#2.8 Classifier-free guidance and the cost of contrast\|§2.8]] |
| ICL as task inference | ==$p(y \mid x, D) = \sum_{\theta \in \Theta} p(y \mid x, \theta)\,p(\theta \mid D)$== | [[#3.2 View one - the model infers which task it is in\|§3.2]], [[#3.3 Worked example - capital or largest city\|§3.3]] |
| Task posterior | ==$p(\theta \mid D) \propto p(\theta)\prod_{i=1}^{m} p(y_i \mid x_i, \theta)$== | [[#3.2 View one - the model infers which task it is in\|§3.2]] |
| One gradient-descent (GD) step = linear attention | ==$\hat y_q = \frac{\eta}{m}\sum_{i=1}^{m} y_i\,(\vec x_i^\top \vec x_q)$==, $\vec x_i, \vec x_q \in \mathbb{R}^d$, $\eta > 0$ | [[#3.5 View two - the forward pass runs a learning algorithm\|§3.5]], [[#3.6 Worked example - learning y = 2x in one pass\|§3.6]] |
| Chain reliability | ==$P(\text{chain correct}) = q^k$== ($k$ independent steps, $q \in [0, 1]$) | [[#3.11 The cost of a chain\|§3.11]] |
| Test-time cost | ==$C_{\text{total}} \approx C_{\text{prompt}} + NLc_g + Nc_v + C_{\text{tools}}$== | [[#5.2 A fixed budget and a cost model\|§5.2]], [[#6.9 When voting helps, and what it costs\|§6.9]] |
| Majority of 3 | ==$p^3 + 3p^2(1-p)$== (i.i.d., binary answer) | [[#6.4 Majority of three chains\|§6.4]] |
| Binomial coefficient | ==$\binom{N}{k} = \frac{N!}{k!(N-k)!}$== ($0 \le k \le N$) | [[#6.5 Majority of five chains\|§6.5]] |
| Majority of $N$ | ==$\sum_{k = \lfloor N/2 \rfloor + 1}^{N}\binom{N}{k}p^k(1-p)^{N-k}$== (i.i.d., binary answer) | [[#6.6 The general majority formula\|§6.6]], [[#6.7 With two answers, voting cuts both ways\|§6.7]] |
| Coverage (pass@N), [[#^eq-12\|eq. (12)]] | ==$1 - (1-p)^N$ (i.i.d.); equals delivered accuracy with a perfect verifier== | [[#6.12 Coverage - is there a correct candidate at all\|§6.12]], [[#6.13 Case 1 - a perfect verifier\|§6.13]], [[Lecture_10_Neural_Scaling_Laws#16.2 Repeated sampling and pass@k\|L10 §16.2]] |
| Delivered accuracy | ==$P(\text{coverage}) \times P(\text{correct selected} \mid \text{coverage})$== | [[#6.12 Coverage - is there a correct candidate at all\|§6.12]] |
| Verifier precision, [[#^eq-13\|eq. (13)]] | ==$\frac{p\,a_{\text{TP}}}{p\,a_{\text{TP}} + (1-p)b_{\text{FP}}}$ ($\approx 0.69$ for $p=0.2, a_{\text{TP}}=0.9, b_{\text{FP}}=0.1$)== | [[#6.14 Case 2 - a noisy accept-or-reject verifier\|§6.14]], [[#6.16 Best-of-N under three verifiers\|§6.16]] |
| Foolable scorer, [[#^eq-14\|eq. (14)]] | ==$0.96^N - 0.76^N$ (peak $\approx 0.61$ at $N = 8$)== | [[#6.15 Case 3 - a scorer that can be fooled\|§6.15]], [[#6.16 Best-of-N under three verifiers\|§6.16]] |
| Beta belief (Thompson) | ==$\operatorname{Beta}(1+R, 1+n_i-R)$, mean $\frac{1+R}{2+n_i}$== ($R \in [0, n_i]$) | [[#7.6 The multi-armed bandit problem\|§7.6]] |
| UCT, [[#^eq-15\|eq. (15)]] | ==$Q(s,a) + c\sqrt{\ln N(s)/N(s,a)}$== ($N(s), N(s,a) \ge 1$, $c > 0$) | [[#7.7 The selection rule (UCT)\|§7.7]], [[#7.8 Worked example - UCT over three iterations\|§7.8]] |
| Backpropagation (running mean), [[#^eq-16\|eq. (16)]] | ==$N(u) \leftarrow N(u)+1$, $Q(u) \leftarrow Q(u) + (v - Q(u))/N(u)$== | [[#7.9 The four phases of MCTS\|§7.9]] |
| Search cost | ==$\le b \times k_{\text{br}} \times d_{\text{depth}}$ generations plus as many evaluations== | [[#7.13 When search pays off, and what it costs\|§7.13]] |

---

## Summary

- **Why inference time ([[#1. Why Inference Time|§1]])**
  - Weights frozen; we change the "conditions of the exam". The same model can vary more across usage than across model generations.
  - Reasons: weights behind APIs; inference changes are immediate and reversible; facts, arithmetic and long reasoning are easier to build around a model.
  - Four levers: readout, input, computation, system.
  - One forward pass = fixed compute per token. More compute comes only from more tokens (inside) or more calls (outside), so: generate more, then select well.
- **Decoding ([[#2. Decoding|§2]])**
  - Softmax turns a logit gap into a probability ratio $e^{\Delta z}$; temperature $T > 0$ divides every gap by $T$ ($T \to 0^+$ gives greedy decoding).
  - Greedy decoding and beam search chase likelihood: fine for translation, bland and loopy for open text. Pure sampling risks the unreliable tail.
  - Top-$k$ keeps a fixed count $k_{\text{top}}$; top-$p$ keeps the smallest set reaching mass $p_{\text{nuc}}$; min-$p$ sets the threshold to $r$ times the top probability.
  - Contrastive score $\ln p_{\text{strong}} - \ln p_{\text{weak}}$ rewards what only the strong predictor knows; it needs a plausibility filter. The weak predictor is a small model (contrastive decoding), an early layer (DoLa), or the model without the prompt (CFG).
  - CFG computes $\vec z_{\text{guided}} = \vec z_{\text{w/o}} + \gamma(\vec z_{\text{with}} - \vec z_{\text{w/o}})$; $\gamma > 1$ amplifies the prompt. All contrast needs logits and a second pass, and can hurt fluency.
  - Constrained decoding masks illegal tokens to $-\infty$: guaranteed format, not correct content. Put the reasoning field before the answer field.
  - Decoding cannot repair a wrong plan.
- **In-context learning ([[#3.1 In-context learning|§3.1]]–[[#3.7 In-context learning is powerful but brittle|§3.7]])**
  - Bayesian view: the posterior over hidden tasks multiplies in one likelihood per example; the prediction averages over tasks. Examples that fit several tasks teach nothing (Paris vs Canberra).
  - It is not implemented explicitly; the optimal next-token predictor must behave this way.
  - Learning-algorithm view: one gradient-descent step from zero on linear regression gives $\frac{\eta}{m}\sum_{i=1}^{m} y_i(\vec x_i^\top \vec x_q)$, which is linear attention with keys equal to the inputs and values equal to the labels.
  - Brittle to example choice, order and label balance; retrieving similar examples (KATE) is a reliable fix.
- **Chain of thought ([[#3.8 Chain of thought|§3.8]]–[[#3.11 The cost of a chain|§3.11]])**
  - Written steps are a scratchpad read back by attention, so sequential compute grows with tokens, not layers.
  - Variants: least-to-most (decompose), plan-and-solve (plan then execute), step-back (principle first).
  - $P(\text{chain correct}) = q^k$: $0.95^{10} \approx 0.60$ over 10 independent steps. One chain is one unchecked sample.
- **The system and test-time compute ([[#4. The System Around the Model|§4]], [[#5. Test-Time Compute|§5]])**
  - Four components: model, decoder (token selection, not decoder blocks), controller (scaffold/harness/orchestrator), evaluator or tool.
  - The answer's length does not reveal the compute behind it; writing "use Python" does not run Python.
  - Allocations: depth, breadth, verification, revision, search, tools. Cost is $C_{\text{total}} \approx C_{\text{prompt}} + NLc_g + Nc_v + C_{\text{tools}}$.
  - Controllers are fixed, conditional or adaptive, and decide without knowing whether the answer is correct.
  - Parallel attempts save latency; revisions are sequential.
- **Sample and aggregate ([[#6. Sample and Aggregate|§6]])**
  - Combine by agreement (self-consistency), scorer (best-of-N) or judge (USC).
  - Self-consistency: few ways to be right, many to be wrong; the vote uses final answers only.
  - Majority of $N$ is a binomial tail: $p = 0.6$ gives 0.648 (3), 0.683 (5), 0.903 (41). With $p < 0.5$ and two answers, voting makes things worse.
  - Plurality helps whenever the correct answer beats each single wrong answer (0.4 vs 0.2 ×3 gives 0.89 at $N = 41$); errors that agree get amplified.
  - Caveats: chains from one model are correlated, so real gains are smaller; temperature must be above 0. Cost is $N\times$ tokens, but parallel.
  - USC lets a judge pick the most consistent free-form candidate. Best-of-N needs both coverage and selection.
- **Best-of-N and its verifiers ([[#6.12 Coverage - is there a correct candidate at all|§6.12]]–[[#6.16 Best-of-N under three verifiers|§6.16]])**
  - Coverage $1-(1-p)^N$ is the ceiling (rising from 0.20 at $N = 1$ to about 0.99 at $N = 20$); the verifier decides how much is delivered.
  - Perfect verifier (unit tests): delivered accuracy equals coverage, so sampling keeps helping.
  - Noisy accept/reject: accuracy plateaus at precision $p\,a_{\text{TP}}/(p\,a_{\text{TP}} + (1-p)b_{\text{FP}}) \approx 0.69$, whatever $N$; the limit is the verifier, not the generator.
  - Foolable scorer: $0.96^N - 0.76^N$ peaks at $N = 8$ ($\approx 0.61$) and falls to $\approx 0.13$ at $N = 50$, because $\arg\max$ selects for extreme scores.
- **Ensembles and the sampling gap ([[#6.17 Ensembles across models|§6.17]], [[#6.18 When sampling pays off, and the gap that remains|§6.18]])**
  - Mixture-of-agents and multi-agent debate add cross-model diversity; compare with self-consistency at the same number of calls.
  - Independent samples run failed chains to the end: full price for every failure.
- **Search over reasoning ([[#7. Search over Reasoning|§7]])**
  - Judge partial solutions, prune early, spend saved compute on promising branches; reasoning is a tree (root = problem, node = partial solution, edge = next thought).
  - PRM: small model trained on step labels (human or Monte Carlo); PRM beam search keeps the best $b$ of $b \times k_{\text{br}}$ extensions; domain-bound.
  - Three ingredients: proposer, evaluator, search strategy. Tree of Thoughts uses the same model to propose and rate (sure, likely, or impossible) under BFS (breadth-first search) or DFS (depth-first search).
  - Game of 24: pruning saves work, the beam insures against an optimistic rating, and the small tree takes 13 calls instead of 1; accuracy rises from 4% (CoT) to 45% ($b=1$) and 74% ($b=5$).
- **MCTS ([[#7.5 Monte Carlo tree search - the motivation|§7.5]]–[[#7.10 From game trees to reasoning trees|§7.10]])**
  - Fixes ToT's one-shot pruning: keep refining estimates; balance exploitation and exploration (a bandit problem; good regret grows logarithmically with horizon $H$).
  - Epsilon-greedy explores blindly; UCB applies optimism in proportion to ignorance; Thompson samples from Beta beliefs (each arm is played with its posterior probability of being best).
  - $\operatorname{UCT}(s, a) = Q(s, a) + c\sqrt{\ln N(s)/N(s,a)}$ (for $N(s, a) \ge 1$, $c > 0$): C (average 0.4, 1 try) scores $\approx 2.13$ and is chosen over A (0.7, 15 tries); two zeros later B takes over.
  - Each iteration runs select, expand, evaluate, and backpropagate ($N(u) \leftarrow N(u) + 1$, $Q(u) \leftarrow Q(u) + (v - Q(u))/N(u)$); the final answer follows most-visited children and nothing is pruned.
  - In games the rules give moves and winner; in reasoning the model gives both, so the evaluator matters more than the strategy.
- **RAP, LATS and the limits of search ([[#7.11 RAP - the model as agent and as world model|§7.11]]–[[#7.14 A map of the methods, and the gap that remains|§7.14]])**
  - RAP: model = agent + world model (explicit state per node), searched in imagination; predictions go unchecked.
  - LATS: actions executed in an environment; observation enters the value; reflections after failures; needs resettable actions. The agent loop.
  - Search pays off when tasks decompose, partial states are reliably scorable and mistakes show early; cost is up to $b k_{\text{br}} d_{\text{depth}}$ generations plus evaluations (up to 75 + 75).
  - Justify search at equal budget; best-of-N with a good verifier is often competitive.
  - With the model as its own evaluator, search organizes its judgment but does not make it more trustworthy.
