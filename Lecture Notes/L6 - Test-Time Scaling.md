## A. Why inference time, and the system around the model ([[Lecture_11_Inference_Time_Improvements_Part1#1.1 The gap between what a model can do and what it does|§1]], [[Lecture_11_Inference_Time_Improvements_Part1#4.1 The baseline - one prompt, one response|§4]])

A trained model often does worse than it could, because of how we use it. This block lists what can be changed without touching the weights.

- **Inference-time methods** close the gap between what a frozen model can do and what it does by default. The weights stay fixed; only how we use the model changes.
- **Three reasons for test-time scaling (TTS):**
  1. Closed-weight models behind an API.
  2. Training is slow and expensive, while TTS changes are immediate and reversible.
  3. Access to Fresh knowledge, tools, and long deliberate reasoning.

- **Four levers:**

| Lever          | What changes                              |
| -------------- | ----------------------------------------- |
| Decoding       | sampling the next token from distribution |
| Prompting      | model context at input                    |
| Computation    | \# of tokens and tool-calls per prompt    |
| Harness/System | tools, verifiers, caches, routers         |

- **Two ways to add compute with frozen weights:** 
	1. produce more tokens, 
	2. sample independent responses and then select the best one.
	
- **Four components:**

| Component         | Role                                                             |
| ----------------- | ---------------------------------------------------------------- |
| Language model    | computes next-token probabilities $\pi_\theta(y_t\mid x,y_{<t})$ |
| Decoding strategy | the rule for picking each next token and when to stop            |
| Controller        | ordinary software that runs the answering procedure              |
| Evaluator or tool | supplies scores, tests, calculations or observations             |

- **Every method in this lecture is a different controller design.**

## B. Decoding ([[Lecture_11_Inference_Time_Improvements_Part1#2.1 From logits to probabilities|§2]])

The smallest change is the rule that picks each next token. This block goes from plain sampling to rules that cut unlikely tokens, compare two models or enforce a format.

$$p_i(T)=\frac{e^{z_i/T}}{\sum_{j=1}^{|\mathcal V|}e^{z_j/T}},\qquad \frac{p_i(T)}{p_j(T)}=e^{(z_i-z_j)/T}$$

- **Reading:** The logits $\vec z\in\mathbb R^{|\mathcal V|}$ hold one score for each token in the vocabulary $\mathcal V$. The softmax divides them by the temperature $T>0$ and turns them into probabilities. The second formula shows that **$T$ changes how far apart two tokens are but never their order**. $T=1$ is the *model's own distribution*.
  - $T<1$ sharpens, $T\to0^+$ gives greedy decoding.
  - $T>1$ flattens, $T\to\infty$ gives the uniform distribution.

- **Greedy** keep the most probable token, while **beam search** keeps $b$ most probable partial sequences at each step and extends all of them. 
	- Both give bland, repetitive text on open-ended writing.
- **Pure (Random) sampling** draws from the unreliable long tail.
- **Truncation** keeps a set $\mathcal S$, renormalizes $\tilde p_i=p_i/\sum_{j\in\mathcal S}p_j$, and samples from that:

| Method            | Kept set                                                                                  | Behaviour                                                   |
| ----------------- | ----------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Top-$k$           | the $k$ most probable tokens                                                              | rigid: too many when the model is sure, too few when unsure |
| Nucleus (top-$p$) | the smallest top set whose prob add up to at least $p_{\text{nuc}}$                       | shrinks when the model is confident and grows when unsure               |
| Min-$p$           | $\{i:p_i\ge r\max_j p_j\}$, keeps tok whose $p_i$ is at least $r\times$ the top tok $p_i$ | threshold scales with the model's confidence                   |

- **Contrastive scoring:**
	Compares strong model with weak one. Token scores higher when a strong model finds it more likely. 
$$\operatorname{score}(x)=\ln\frac{p_{\text{strong}}(x)}{p_{\text{weak}}(x)}$$

- **Reading:** $p_{\text{strong}}(x)$ and $p_{\text{weak}}(x)$ are the probabilities that the two models give to the next token $x$. The score is positive when the strong model finds the token more likely than the weak one does. **It rewards what the strong model knows and the weak model does not.**
- **Plausibility filter:** Only score tokens the strong model finds plausible $x\in\mathcal V_{\text{plaus}}=\{v:p_{\text{strong}}(v)\ge r\max_u p_{\text{strong}}(u)\}$ (min-$p$ filter applied before contrast). Without it, tokens the strong model rejects could score high on the ratio.
- **Three choices of weak predictor:**
  - A small model (contrastive decoding) isolates what the large model knows beyond it.
  - An earlier layer read through the output head (DoLa, Decoding by Contrasting Layers) isolates what later layers added.
  - **Classifier-free guidance (CFG):** The same model without the prompt isolates what the prompt contributed.
$$\vec z_{\text{guided}}=\vec z_{\text{w/o}}+\gamma(\vec z_{\text{with}}-\vec z_{\text{w/o}})$$

- **Reading:** Run the model with the prompt ($\vec z_{\text{with}}\in\mathbb R^{|\mathcal V|}$) and without it ($\vec z_{\text{w/o}}\in\mathbb R^{|\mathcal V|}$). The difference between the two logits is what the prompt contributed, and $\gamma$ multiplies it. $\gamma=1$ gives ordinary prompted decoding, and **$\gamma>1$ amplifies the prompt's effect**.

- **Costs of contrastive methods:** they need logit access and usually a second forward pass, and pushed too hard they hurt fluency.

- **Constrained decoding:** 
	1. grammar or JSON schema define valid output, 
	2. parser tracks outputs and lists valid next tokens and then 
	3. sets illegal token logits to $-\infty$ ($e^{-\infty} = 0$, probability $0$) before sampling. 

- It **guarantees format, not correct content**. *Schema ordering:* put the reasoning field before the answer field, context in autoregressive generation (CoT inside schema).
- **Contrastive vs constrained:** contrastive re-weights tokens softly, while constrained forbids tokens outright.
- **Gap that remains:** decoding works one token at a time, so it cannot repair a wrong plan.

## C. In-context learning and prompting ([[Lecture_11_Inference_Time_Improvements_Part1#3.1 In-context learning|§3]])

Decoding changes how tokens are picked, and prompting changes what the model reads first. This block explains why examples and written steps in the prompt help.

**In-context learning (ICL):** worked examples $D=\{(x_i,y_i)\}_{i=1}^m$ in the prompt let a frozen model do a new task with no gradient update.

**View 1, Bayesian task inference:**
Model's prediction for a new task $p(y\mid x,D)$ behaves like a weighted average over tasks $\in \Theta$ (task space):
$$p(y\mid x,D)=\sum_{\theta\in\Theta}p(y\mid x,\theta)\,p(\theta\mid D),\qquad p(\theta\mid D)\propto p(\theta)\prod_{i=1}^{m}p(y_i\mid x_i,\theta)$$

- **Reading:** $\theta\in\Theta$ is the hidden **task** that the examples come from. The model predicts under every possible task and averages the predictions, and the weight of each task is its probability $p(\theta\mid D)$ given the $m$ examples. This weight is the prior $p(\theta)$ times how well the task explains the label of each example. **Examples that fit only one task move the weight to that task.**
- **Rule:** an example that is equally likely under several tasks tells you nothing about which one is right. Choose examples that tell the tasks apart.
- The transformer does this implicitly, because the optimal next-token predictor on multi-task text must.

**View 2, the forward pass as gradient descent:** 
**Examples** in prompt act as a small **training** set $\rightarrow$ **forward** pass through the frozen **weights act as the learning**, and **deeper** **layers** act as additional optimization iterations. $\rightarrow$ **task** solution lives in activations and disappears when prompt ends

- **ICL is brittle.** It depends on 
	1. which examples are chosen, (diff ex give diff accuracy)
	2. their order (recent examples weigh more) and 
	3. label balance (prevent bias).
	
	**Improvement:** KATE retrieves the nearest-neighbour (similar) examples of current query. (Retrieval-based few-shot prompting).

**Chain of thought (CoT)** has the model write intermediate steps before the final answer. It works because each written token becomes context that later passes read, a **scratchpad**. Sequential computation then grows with the tokens written.

- **Structured variants:**
  - **Least-to-most:** **decompose** $\rightarrow$ solves easier **subproblems** **in order**.
  - **Plan-and-solve:** writes a **plan** first $\rightarrow$ **executes**. wrong plan contaminates trajectory.
  - **Step-back:** states the **general principle** first, and apply to **specific case**.

- **Chain reliability:** $P(\text{chain correct})=q^k$ for $k$ independent steps with per-step success $q$, when any error ruins the chain. One chain is one unchecked sample.

## D. Test-time compute ([[Lecture_11_Inference_Time_Improvements_Part1#5.1 Six ways to allocate extra effort|§5]])

One prompt gives one unchecked answer. This block treats extra computation as a budget and lists the ways to spend it.

- **Test-time compute** is all the computation spent on the current problem after training. It is the ==resource==; the ==inference procedure== decides how it is used.
- **Six allocations:**
  - **Depth:** extend one trajectory.
  - **Breadth:** generate several attempts.
  - **Verification:** evaluate answers or steps.
  - **Revision:** improve an attempt with feedback.
  - **Search:** explore partial solutions.
  - **Tools:** run calculations, tests or retrieval.
- **Cost model:**

$$C_{\text{total}}\approx C_{\text{prompt}}+NLc_g+Nc_v+C_{\text{tools}}$$

- **Reading:** The total cost adds up reading the prompt, generating $N$ attempts of $L$ tokens on average at $c_g$ per token, evaluating each attempt at $c_v$, and using tools. All costs are in one unit. **The generation cost depends on the product $NL$**, so more attempts and longer attempts use the same budget.
- **A fixed budget can be split many ways** (one long attempt, or several short ones), and none is universally best.
- **Equal compute is not equal latency.** Parallel attempts finish fast, while sequential revisions cannot be parallelized.

- **Controller** executes the inference procedure (new generation, evaluation, revision, tool, call, termination).
- **Controller types:**
  - **Fixed** follows a set sequence.
  - **Conditional** follows an explicit rule, for example revising only if tests fail.
  - **Adaptive** uses the evidence so far (agreement, scores, budget) to choose the next step.

- **Two levels of control:** inside one trajectory (the model's tokens), and across calls (the controller's choices).

## E. Sample and aggregate ([[Lecture_11_Inference_Time_Improvements_Part1#6.1 How to sample and how to combine|§6]])

The simplest way to spend the budget is to sample several full answers and combine them. The gain depends on how the final answer is chosen.

- **Two decisions:** how to **sample** (many candidates at $T>0$), and how to **combine** them: by ==agreement (SC/majority-voting), a scorer (Best-of-N) or a judge (universal SC).==
- **Self-consistency:** sample $N$ chains, ignore reasoning, extract final answers, and return the most frequent one. 
- **Majority vote**, for $N$ i.i.d. chains on a two-answer question with accuracy $p$:

$$P(\text{majority of N correct})=\sum_{k=\lfloor N/2\rfloor+1}^{N}\binom{N}{k}p^k(1-p)^{N-k}$$

- **Reading:** The sum adds the probabilities of exactly $k$ correct chains, for every $k$ that is more than half of $N$. $\binom Nk$ counts which $k$ chains are correct. **With $p=0.6$, three chains give $0.648$ and five give $0.683$**, so each added pair of chains helps less.
- **How this behaves:**
  - With $p>0.5$, accuracy rises toward 1 with diminishing returns.
  - With $p<0.5$ it falls toward 0, so voting amplifies the wrong answer.
  - With $p=0.5$ and odd $N$ it stays at 0.5.
- **Plurality** (the most votes among all answers) is what self-consistency actually uses. It helps when the correct answer is the single most likely one, that is $p_{\text{correct}}>\max_j p_{\text{wrong},j}$, where $p_{\text{correct}}$ is the chance of sampling the correct answer and $p_{\text{wrong},j}$ the chance of sampling wrong answer $j$. So $p_{\text{correct}}$ need not exceed 0.5.
- **Caveats and cost:**
  - Chains from one model share misconceptions, so the gains level off.
  - $T=0$ makes all chains identical.
  - The cost is $N\times$ tokens, paid in compute but not latency, since chains run in parallel.
- **Voting doesn't know the truth.** It only amplifies the most common answer.
- **Universal self-consistency (USC):** for free-form outputs, a judge model picks the candidate most consistent with the others.
- **Best-of-$N$** uses a ==verifier== to score the $N$ candidates and returns the best one. $P(\text{coverage})$ = $1-(1-p)^N$, also called pass@$N$:

$$P(\text{returned correct})=P(\text{coverage})\times P(\text{correct selected}\mid\text{coverage})$$

- **Reading:** Coverage is the event that at least one of the $N$ candidates is correct. The second factor is the chance that the verifier then picks a correct one. **Both must be high, because a good verifier cannot return an answer that was never generated.**
- **The generator sets the ceiling; the verifier sets how much of it you get.**
- **Three verifier cases:**

| Verifier | Large-$N$ result |
|---|---|
| Perfect ($a_{\text{TP}}=1,b_{\text{FP}}=0$, e.g. thorough tests) | equals coverage, tends to 1 |
| Noisy accept/reject | plateaus at precision $\dfrac{p\,a_{\text{TP}}}{p\,a_{\text{TP}}+(1-p)\,b_{\text{FP}}}$ |
| Foolable scorer | $(1-p_{\text{mis}})^N-p_{\text{ord}}^N$: peaks, then falls to 0 |

- **Reading:** $p$ is the probability that a candidate is correct. A noisy verifier accepts a correct answer with probability $a_{\text{TP}}$ (true-positive rate) and a wrong one with probability $b_{\text{FP}}$ (false-positive rate). With a foolable scorer, a candidate is wrong but scores high with probability $p_{\text{mis}}$, and is wrong and scores low with probability $p_{\text{ord}}=1-p-p_{\text{mis}}$. **One wrong candidate that scores high is enough to be returned**, so a very large $N$ makes the result worse when $p_{\text{mis}}>0$.
- **Lost in selection** is coverage minus delivered accuracy.
- Incomplete unit tests turn a perfect verifier into a noisy one.
- **Cross-model ensembles:**
  - In **mixture-of-agents**, an aggregator combines several models' answers.
  - In **debate**, models read each other's answers and revise.
  - Compare them against self-consistency with the **same number of calls**.
- **Gap that remains:** independent samples run failed chains to the end, so you pay full price for every failure.

## F. Search over reasoning ([[Lecture_11_Inference_Time_Improvements_Part1#7.1 Process reward models and PRM beam search|§7]])

Sampling full answers also pays for attempts that failed early. Search scores partial answers, so it can stop a bad attempt and spend more on a good one.

- **Search judges partial solutions**, drops bad branches early and spends the savings on promising ones.
- **The reasoning tree:**
  - The root is the problem.
  - A node is a partial solution.
  - An edge is one next thought.
  - A root-to-leaf path is a full solution.
- **Three ingredients:** 
	1. a **proposer** (model), 
	2. an **evaluator** (model/scorer/external checker) and 
	3. a **search strategy** (which node to expand).

- **A PRM** (process reward model) scores intermediate steps, while an ORM scores only final answers. Step labels come from humans or from automatic rollouts (completing the solution from that step many times). A PRM needs training and works only in its domain.
- **PRM beam search:** keep $b$ partial solutions and sample $k_{\text{br}}$ next steps from each. Score all $b\,k_{\text{br}}$ with the PRM, keep the best $b$ **overall** (not per parent), and repeat.
- **Tree of Thoughts (ToT)** uses the same model as proposer and evaluator to rate states (sure, likely, impossible), with beam search or depth-first search (DFS) with backtracking.
  - A wider beam guards against wrong ratings.
  - Its weakness is that it trusts first impressions and prunes for good.
- **Multi-armed bandit:** trade exploitation against exploration.
  - **Regret** over $H$ rounds is $H\mu^*-\sum_{t=1}^{H}\mathbb E[\mu_{A_t}]$, where $\mu_a$ is arm $a$'s mean reward, $\mu^*=\max_a\mu_a$, and $A_t$ is the arm played at round $t$. ==Never exploring gives linear regret; the best strategies get logarithmic regret.==
  - **Epsilon-greedy** explores blindly; random arm with prob $\epsilon \in (0, 1)$
  - **UCB** (Upper Confidence Bound): mean + an optimism bonus that shrinks with plays.
  - **Thompson sampling** draws one sample from each arm's belief and plays the best draw.
- **UCT selection rule** (Upper Confidence bounds applied to Trees), which applies UCB at every node of the tree:

$$\operatorname{UCT}(s,a)=Q(s,a)+c\sqrt{\frac{\ln N(s)}{N(s,a)}}$$

- **Reading:** From state $s$, follow the branch $a$ with the highest score. $Q(s,a)$ is the average value of the branch. The second term is a bonus for branches that were tried rarely, where $N(s)$ counts visits to the parent and $N(s,a)$ visits to the child. **The bonus of a neglected child rises slowly with $\ln N(s)$, and each visit to the child shrinks it.** A larger $c>0$ explores more. Unvisited children score $+\infty$.
- **Four phases of Monte Carlo tree search (MCTS):**
  1. **Select:** follow the highest-UCT child until reaching a node that isn't fully expanded.
  2. **Expand:** add one new child.
  3. **Evaluate:** get $v\in[0,1]$ from a model rating or a rollout.
  4. **Backpropagate:** along the path, update $N(u)\leftarrow N(u)+1$, then $Q(u)\leftarrow Q(u)+\dfrac{v-Q(u)}{N(u)}$, which keeps a running mean.

- **Reasoning trees vs game trees:** in reasoning the model supplies both moves and values, so **the evaluator matters more than the search strategy**. Search organizes a flawed self-evaluator; it doesn't fix it.
- **RAP vs LATS:**
**Agent** proposes candidate actions given current state
**World model** writes out the ==resulting state== given $(s,a)$ pair
**Reward:** likelihood of $a\mid s$ and how well the predicted state matches goal.

|                       | RAP (Reasoning Via Planning)                                             | LATS (Language Agent Tree Search)                                             |
| --------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| Search                | MCTS                                                                     | MCTS                                                                          |
| Action effect         | **imagined** by the model ==as a world model== (explicit state per node) | executed in a **real environment** returning an **observation**               |
| Evaluation/<br>Reward | Model's action likelihood + predicted-state match to goal                | environment feedback (e.g. tests passed) + a model rating                     |
| After failure         | nothing                                                                  | a written reflection on failure for later attempts                            |
| Needs                 | only the model                                                           | an environment that can return to earlier states (so no irreversible actions) |

- **Search pays off when** 
	1. the task splits into steps, 
	2. partial states can be reliably evaluated, and 
	3. mistakes show before the end. 
	Math, code and puzzles meet all three; open-ended writing does not.
- **Search cost:** breadth-first search (BFS) uses at most $b\,k_{\text{br}}\,d$ generations, and a similar number of evaluations, at depth $d$.
- Justify search at an **equal token budget**, since Best-of-$N$ with a good verifier is often competitive.
- **Methods by evaluator and strategy:**
  - Model's own judgment: ToT (BFS/DFS) and RAP (MCTS).
  - A PRM: PRM beam search.
  - Environment feedback: LATS (MCTS).
