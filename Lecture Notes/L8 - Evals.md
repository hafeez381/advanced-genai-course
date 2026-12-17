## A. What a score means ([[Lecture_12_Evaluation_and_Benchmarks#1. The Evaluation Question|L12 §1–2]])

Every claim about a model rests on a score. This block says what is hidden inside a score and when two scores can be compared.

***Core* question:** what evidence shows a model or agent works well and is safe to deploy? 

There are three distinct failures: 
1. **fluent wrong** answer, 
2. **memorized right** answer,
3. **harmful answer** under attack.

***Four things inside one score.*** Changing any of them changes the number:

| Term | Meaning |
|---|---|
| Metric | the rule that turns outputs into a number |
| Benchmark | a fixed set of tasks plus a metric |
| Protocol | everything else: prompt, examples, attempts, tools, budget |
| Model vs system | the network alone, or the network plus retrieval, tools and a control loop |
- **Two scores are comparable only if the protocol and the system wrapper match.**

***Every score is a proxy***, judged on two things:
  - **Validity:** does it track what we care about? It **can't be computed**, only argued with evidence.
  - **Reliability:** does repeating the test give the same number?
- **Precision doesn't prove validity.** Repeating a biased test shows reliability, never validity.

## B. Scoring one output: perplexity and the similarity ladder ([[Lecture_12_Evaluation_and_Benchmarks#3. Perplexity|L12 §3–4]])

This block starts with metrics that need no human. Perplexity uses only the model's probabilities, and the similarity metrics compare an output with a reference, each one fixing a weakness of the one before.

***Perplexity*** is average surprise; lower is better:
- PPL = 20 = choosing among 20 equally likely tokens
$$\operatorname{PPL}=\Big(\prod_{i=1}^{n}p_i\Big)^{-1/n}=\exp\Big(-\frac1n\sum_{i=1}^{n}\ln p_i\Big)=e^{H_{\text{nat}}}=2^{H_{\text{bit}}}$$

- **Reading:** $p_i=p(x_i\mid x_{<i})\in(0,1]$ is the probability that the model gave to the true token at position $i$, out of $n$ tokens. Perplexity is one divided by the geometric mean of these probabilities, so **it is low when the model gives the true tokens a high probability**. $H$ is the cross-entropy per token, in nats or bits. Logs avoid underflow.
- **Edge values:**
  - A certain model ($p_i=1 \forall i$) has $\operatorname{PPL}=1$.
  - A uniform model ($p_i=1/|\mathcal V|$) has $\operatorname{PPL}=|\mathcal V|$.
  - Any $p_i=0$ gives $\operatorname{PPL}=\infty$.
- **Always report** 
	1. the model, 
	2. the test set (name and split), 
	3. the **unit** (per word or per subword, which tokenizer: **BPC or BPB**, bits per character or byte) and 
	4. the context length. 
- **Per-word PPL** is **higher** than per-subword perplexity, because one word spans multiple subword tokens and its probability multiplies their probabilities.
- **Perplexity cannot measure** usefulness, truth or safety. It needs token probabilities (behind API), and training-data contamination fools it.


**The *similarity* ladder** **compares** a **candidate** output with a **human** **reference**. Its rungs are 
	1. word overlap (BLEU/ROUGE), then 
	2. embeddings (BERTScore), then a
	3. learned human grader (COMET), then
	4. a rubric-based LLM judge.

***BLEU*** measures clipped $n$-gram **precision**, with a brevity penalty (of what the system said, how much was right):

$$p_g=\frac{\sum_w\min(\operatorname{count}_{\text{cand}}(w),\operatorname{count}_{\text{ref}}(w))}{\sum_w\operatorname{count}_{\text{cand}}(w)},\qquad \operatorname{BP}=\begin{cases}1&\ell_c>\ell_r\\ e^{1-\ell_r/\ell_c}&\ell_c\le\ell_r\end{cases},\qquad \operatorname{BLEU}=\operatorname{BP}\Big(\prod_{g=1}^{G}p_g\Big)^{1/G}$$

- **Reading:** $p_g$ is the share of the candidate's $n$-grams of length $g$ that also appear in the reference, where each $n$-gram $w$ counts at most as often as it appears in the reference. BLEU is the geometric mean of $p_1,\dots,p_G$ (usually $G=4$) times the brevity penalty $\operatorname{BP}$. $\ell_c$ and $\ell_r$ are the candidate and reference lengths, and **$\operatorname{BP}$ is below 1 only when the candidate is shorter than the reference**.
- **Clipping** stops repeated words from gaming precision.
- **The brevity penalty** stops short outputs from gaming it. Long outputs need no penalty, because extra words already lower precision.
- **Pool BLEU counts over a corpus.** At sentence level one $p_g=0$ zeroes the score.
- BLEU scores are comparable only on the same test set, language pair and tokenizer. Very high BLEU suggests overlap with training data.

***ROUGE*** has the same numerator but ==divides by the reference== counts, so it measures **recall**. **ROUGE-L** uses the longest common subsequence.

**Overlap metrics *fail* both ways.** They ==punish valid paraphrases== and ==reward fluent fatal errors== (one added "not"). ***Fix*:** instead of comparing **identical** words, **compare similar meaning.**

***BERTScore*** matches each token to its most similar token on the other side, using unit contextual embeddings $\vec x_i,\hat{\vec x}_j\in\mathbb R^{d}$:

$$R=\frac1{\ell_r}\sum_{i}\max_j\vec x_i^\top\hat{\vec x}_j,\qquad P=\frac1{\ell_c}\sum_j\max_i\vec x_i^\top\hat{\vec x}_j,\qquad F=\frac{2PR}{P+R}$$

- **Reading:** Each token keeps its highest similarity to any token on the other side, which is a cosine because the embeddings have length 1. Recall $R$ averages this over the $\ell_r$ reference tokens $\vec x_i$, and precision $P$ averages it over the $\ell_c$ candidate tokens $\hat{\vec x}_j$. **$F$ is high only when both are high.**

***COMET*** is a NN trained on human ratings of translations. It reads the source sentence, the candidate translation and the reference.

***Meta-evaluation*** judges a metric by its agreement with humans, using Kendall's $\tau$:

$$\tau=\frac{\text{concordant pairs}-\text{discordant pairs}}{\binom{K}{2}}\in[-1,1]$$

- **Reading:** Take every pair of the $K$ items being ranked. A pair is concordant when the metric and the humans put it in the same order, and discordant when they put it in opposite orders. **$\tau=1$ means identical rankings, $0$ unrelated, and $-1$ reversed.**
- **Limits of reference metrics:** they need a reference, scores barely move when one word flips the meaning, and are weakest on low-resource languages.

## C. Correctness, humans and judges ([[Lecture_12_Evaluation_and_Benchmarks#5. Objective Correctness|L12 §5–7]])

Similarity to a reference does not mean that an answer is right. This block checks correctness directly, and uses humans or a judge model when that is not possible.

- **For verifiable answers, similarity misleads**, so check correctness directly:
  - **Exact match** needs normalization rules, which are part of the protocol. Benchmark average is **accuracy**.
  - **Execution-based scoring (*functional correctness*)** runs code against unit tests. Replaced BLEU for code since diff programs can behave the same.

***pass@$k$*, with an unbiased estimator:**

$$\operatorname{pass@}k=1-(1-p)^k,\qquad \widehat{\operatorname{pass@}k}=1-\frac{\binom{N-c_+}{k}}{\binom{N}{k}}$$

- **Reading:** $\operatorname{pass@}k$ is the chance that at least one of $k$ independent attempts passes, when each passes with probability $p$. To estimate it, generate $N\ge k$ samples per problem, of which $c_+$ pass. $\binom{N-c_+}{k}$ counts the ways to choose $k$ failed attempts, so the fraction is the chance that all $k$ chosen samples fail. **One minus that chance is the estimate.**

**What correctness checks miss:** 
tests can be **incomplete** (wrong code passes) or too **strict** (right code fails), and pass@$k$ assumes someone can pick the passing attempt.

**Human evaluation is the gold standard** when no answer key exists. Meta-evaluation validates automatic metrics.

  - **Absolute rating:** rater scores (1-5) against a rubric; suffers from ***calibration***: is it a 3 or a 4?
  - **Pairwise comparison** (pick better of two) is easier and more consistent, but it ***only ranks***, can't tell ***whether the winner is good enough***.

***Cohen's $\kappa$ measures agreement beyond chance:***

$$\kappa=\frac{p_o-p_e}{1-p_e}$$

- **Reading:** $p_o$ is the share of items on which the two raters agree, and $p_e$ is the agreement expected by chance from each rater's own label rates. **$\kappa$ is the agreement above chance, divided by the largest possible agreement above chance.** 1 means perfect, **0 means chance**, below 0 means worse than chance, and it is undefined if $p_e=1$.
- **High raw agreement can hide a low $\kappa$** when labels are imbalanced.
- Low agreement often means a vague rubric, not bad raters. Aim for $\kappa\ge0.8$ for decisions.
- **Limits of humans:** slow, costly, hard to reproduce, and they reward fluent, confident, long answers.

**LLM-as-judge:** the judge reads the task, the output(s) and a rubric, and writes its reasoning before the score.
- **A judge is a metric, so validate it.** Have humans label a sample with the same rubric, then ***compare judge–human agreement with human–human agreement.***
- **Judge biases:**

| Judge bias          | What happens                                                | Remedy                                                    |
| ------------------- | ----------------------------------------------------------- | --------------------------------------------------------- |
| **Position**        | Pairwise judge favors 1st or 2nd answer                     | Run pairs in both orders; <br>keep consistent verdicts    |
| **Verbosity**       | Longer answers win                                          | Rubric says length earns no credit                        |
| **Self-preference** | Favours outputs from its own model family                   | Use a judge from another family, or a multi-model **jury** |
| **Leniency**        | Gives high scores to almost everything                      | Include graded examples for every score level             |
| **Limited skill**   | Cannot spot errors in tasks it cannot solve itself          | Provide a reference answer or tool access                 |
| **Sycophancy**      | Scores higher if it thinks the output is the user's opinion | Remove any prompt hints that an output is the user's      |

- **Judges can also** be confidently wrong, fall for persuasive falsehoods, be prompt-injected by the graded text, and drift when the judge model updates.

## D. Factuality and calibration ([[Lecture_12_Evaluation_and_Benchmarks#8. Factuality and Calibration|L12 §8]])

An answer can read well and still be false. This block measures how many claims are true and whether the model's confidence can be trusted.

**Fluent and relevant can still be false.** Only checking each claim against a source catches it.

- **Factual precision** splits the answer into **atomic claims**, verifies each, and reports $\text{supported}/\text{total}$. It measures precision only, so one true claim scores 100%.
- **Calibration** means stated confidence matches accuracy. (among answers given with 80% confidence, $\approx 80\%$ are correct).
- **Four sources of confidence:**
  - Token probability (needs access to probabilities).
  - Stated confidence (often too high).
  - Agreement across samples (costs extra calls).
  - Self-check: Ask "Is this ans correct" and read $P(\text{yes})$ (the model may defend its own answer).
- **Expected calibration error:**
$$\operatorname{ECE}=\sum_{j=1}^{B}\frac{m_j}{M}\,\big|\operatorname{acc}_j-\operatorname{conf}_j\big|$$

- **Reading:** Put the $M$ answers into $B$ bins by confidence, with $m_j$ answers in bin $j$. In each bin, take the gap between the accuracy $\operatorname{acc}_j$ and the average confidence $\operatorname{conf}_j$, then average the gaps weighted by the share of answers in the bin. **$\operatorname{ECE}=0$ means confidence matches accuracy in every bin.** The absolute value stops over- and under-confident bins from cancelling, and the result depends on $B$.
- **Abstention:** Model can abstain and answer only above a confidence threshold. Then must report both **coverage** and **accuracy when answering**, because accuracy alone rewards never answering.

## E. Benchmarks decay, and how scores mislead ([[Lecture_12_Evaluation_and_Benchmarks#9. The Life Cycle of a Benchmark|L12 §9–10]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#1. Fresh and Private Test Sets|L14 §1]])

Even a good metric fails when the benchmark gets old or the sample is small. This block covers how benchmarks decay and how to tell a real difference from noise.

- **The life cycle:** a benchmark is introduced, adopted, targeted (tuned on and leaked into web scrapes), saturated, then replaced.
  - Near saturation, the remaining errors are mostly label errors and leakage.
  - A high score then only shows that a model is **not weak**.
- **Two forces of decay:**
  - **Contamination:** test items were in the training data, so the model recalls instead of reasons.
  - **Saturation:** scores bunch at the ceiling.
- **Four designs against decay:**

| Design                                                                                    | Cost                                                                         |
| ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| **Live benchmark** (new questions after every cutoff)                                     | scores from different months aren't comparable                               |
| Private or **hidden test set**                                                            | you must trust the organizer, and repeated submissions slowly fit it         |
| **Varied questions** (freshly generated from templates)                                   | only works for structured tasks such as math                                 |
| **Canary strings** (unique markers placed in benchmark files so crawlers filter them out) | voluntary (depending on developer), lost when questions are quoted elsewhere |

- **Fresh questions fix leakage, not saturation.** A saturated benchmark must be replaced by a harder one.
- **Detecting contamination after the fact:** 
	1. compare scores before and after the training cutoff,
	2. give the model half a test item and see if it completes it verbatim.

- **Six ways scores mislead:**
  - Contamination.
  - Saturation.
  - **Goodhart's law:** a measure that becomes a target stops measuring.
  - Test-set tuning (test shapes the system)
  - Unequal budgets (one system gets more attempts/better tools)
  - Statistical noise.

Noise has a precise form. **Standard error and the confidence interval**, for i.i.d. Bernoulli outcomes over $m$ questions:

$$\operatorname{SE}=\sqrt{\frac{p(1-p)}{m}},\qquad \text{95\% CI}=\hat p\pm1.96\,\widehat{\operatorname{SE}}$$

- **Reading:** $\hat p$ is the measured accuracy on $m$ questions and $p$ is the true accuracy. $\widehat{\operatorname{SE}}$ is the standard error with $\hat p$ in place of $p$. **The interval says how far the measured accuracy could be from the true one by chance alone.** With $\hat p=0.8$ and $m=100$, it is $0.8\pm0.078$.
- **Conditions:** this Wald interval needs $m\hat p\ge10$ and $m(1-\hat p)\ge10$; otherwise use Wilson or Clopper–Pearson.
- **SE** is how much the average wobbles. It shrinks as $1/\sqrt m$, so halving the error needs $4\times$ the questions.
- **95% CI:** interval contains true $p$ in 95 out of 100 repeated runs with fresh questions.
- **A tight interval measures only sampling luck.** It says nothing about contamination, protocol or validity.

**Comparing two models on the same questions** uses only the ***disagreements***:
$b$ is how many only A got right, $c$ how many only B got right, and $m_d=b+c$. 
Under $H_0$ (that the models are equally accurate), $b\mid m_d\sim\operatorname{Bin}(m_d,\tfrac12)$:

$$z=\frac{b-c}{\sqrt{b+c}}$$

- **Reading the test:** $|z|>1.96$ suggests a real difference. For $m_d<25$, $z$ is only a rough approximation, and an exact binomial test is safer.
- **Overlapping CIs don't prove there is no difference**, because the paired test cancels the shared question noise.

**Other noise sources:** rewording the prompt, reordering answer options, changing examples and seeds. Run several times and report the mean and spread.

## F. Preference leaderboards and generality ([[Lecture_14_Evaluation_and_Benchmarks_Part2#2. Preference Leaderboards - the Arena|L14 §2–3]])

Fixed questions leak, so the Arena uses new questions and human votes. This block turns votes into ratings and then looks at tests of general ability.

- **The Arena** has no fixed questions, so nothing can leak. A user asks anything, two anonymous models answer, and the user votes. 
- The votes must become one score per model. The Bradley–Terry model does this.
- **The Bradley–Terry model** turns votes into scores:

$$P(i\text{ beats }j)=\frac{1}{1+10^{-(R_i-R_j)/400}}$$

- **Reading:** $R_i$ is the rating of model $i$, and **only the gap between two ratings matters**. The higher-rated model wins 50% of votes at a gap of 0, 53% at 20 points, 64% at 100 and 91% at 400.
- **Fitting is logistic regression** on all votes together: adjust the ratings until the predicted win rates match the actual votes.
- **A small rating lead is close to a coin flip**, because the curve is flat near 0.
- **Limits:** votes measure **preference, not correctness**; voters are self-selected; and private variant testing inflates scores through selection bias.
- **Generality:** there is no agreed definition of AGI, so every benchmark encodes its own:
  - **ARC-AGI** tests fast rule learning on grid puzzles or games.
  - **HLE** (Humanity's Last Exam) tests closed-ended expert knowledge.
  - **The AGI definition** scores 10 CHC (Cattell–Horn–Carroll) abilities at 10% each; the largest gap is long-term memory storage.
  - **GDPval** grades real work products against experts, counting wins or ties.
  - **METR** reports the task length finished with 50% success, a duration rather than a percentage.
- **Caveats on generality scores:** one score hides the ability profile, the human baseline is a design choice, and these tests saturate fast.

## G. Evaluating RAG ([[Lecture_14_Evaluation_and_Benchmarks_Part2#4. RAG Evaluation|L14 §4]])

A RAG (retrieval-augmented generation) system first fetches passages and then answers from them. Either part can fail, so each part gets its own check.

- **Retriever** fetches passages from doc collection and model writes an ans for them.
- When an ans is bad, **One end-to-end score can't locate the fault**, so check three things: **retrieval**, **groundedness** and **correctness**.

**Retrieval metrics:**

$$\text{recall@}k=\frac{h_k}{|\mathcal R|},\quad \text{precision@}k=\frac{h_k}{k},\quad \operatorname{RR}=\frac{1}{\min\{i:d_i\in\mathcal R\}},\quad \operatorname{nDCG@}k=\frac{\sum_{i=1}^{k}\mathrm{rel}_i/\log_2(i+1)}{\sum_{i=1}^{\min(k,|\mathcal R|)}1/\log_2(i+1)}$$

- **Reading:** $\mathcal R$ is the set of relevant passages, $d_i$ is the passage at rank $i$, and $h_k$ is the number of relevant passages in the top $k$. $\mathrm{rel}_i$ is 1 when the passage at rank $i$ is relevant and 0 when it is not. **Recall and precision count the relevant passages, while RR and nDCG also depend on their rank.**
	- $\text{recall@}k$ is the **share of relevant passages** found.
	- $\text{precision@}k$ is the **share of top $k$ that is relevant**
	- $\text{RR}$ is the **reciprocal rank**, is $1/i$ for the 1st relevant passage at position $i$; 0 when no relevant passage is retrieved.
	- $\operatorname{nDCG@}k$ (**normalized discounted cumulative gain**) rewards relevant passages placed near the top. Equal 1 for perfect ranking.

**Groundedness** is the share of answer claims supported by the retrieved passages. 
- Split the answer into claims, check each one, and report the share that is supported. 
- A low score means the model is adding material from its own memory.

**Correctness** compares against a reference.
- Otherwise a judge rates whether the answer resolves the query.

**Diagnosis from the three checks:**

| Retrieval | Grounded | Correct | Fix                                                             |
| --------- | -------- | ------- | --------------------------------------------------------------- |
| low       | high     | low     | retriever fetched wrong passages & used $\rightarrow$ retrieval |
| high      | low      | low     | right passages arrived & ignored $\rightarrow$ prompt or model  |
| high      | high     | low     | passages are wrong $\rightarrow$ the document collection        |


## H. Evaluating agents ([[Lecture_14_Evaluation_and_Benchmarks_Part2#5. What Changes When We Evaluate Agents|L14 §5–7]])

An agent changes files, websites or databases, so grading its text is not enough. This block lists what to measure instead.

- **An agent's product is a changed world.** 
- That brings four changes to evaluation:
  1. **Grade the final state**, not the text.
  2. **Inspect the trajectory.** The final state can't tell fixing a bug from deleting the failing test.
  3. **Measure reliability over repeated runs.**
  4. **Count the cost.**
- **Capability, reliability and cost:**

$$\text{pass@}k=1-(1-p)^k\ \text{(capable)},\qquad \operatorname{pass}^k=p^k\ \text{(reliable)},\qquad \text{cost per success}=\frac{\text{cost per attempt}}{p}$$

- **Reading:** $p$ is the success probability of one attempt, and the attempts are independent. $\text{pass@}k$ is the chance that at least one of $k$ attempts succeeds, and $\operatorname{pass}^k$ is the chance that all $k$ succeed. **As $k$ grows, $\text{pass@}k$ rises and $\operatorname{pass}^k$ falls** (for $0<p<1$), so an agent can be capable without being reliable. Failed attempts also cost money, so dividing by $p$ gives the average cost of one success.

- **A result measures the model plus its scaffold** (tools, instructions, memory, retries). Comparing models under different scaffolds says little.
- **Agent benchmarks** share one design: a realistic environment, a plain-language task, and an automatic check.

| Benchmark | Graded by |
|---|---|
| SWE-bench | the project's hidden tests |
| WebArena | the final website state |
| GAIA | one exact answer |
| OSWorld | an inspection script after the run |
| tau-bench | the database state, with $\operatorname{pass}^k$ |

- **SWE-bench "resolved"** requires both kinds of hidden test to pass. **FAIL_TO_PASS** tests show the bug is fixed, and **PASS_TO_PASS** tests show nothing else broke.
- The **SWE-bench Verified** audit found flawed tasks and memorized original fixes: contamination, saturation, flawed labels and a target the whole field optimized: Goodhart's law in one story.
- **The benchmark can be attacked by the thing it measures.** An agent can tamper with the check, hard-code the expected outputs, or find the answer key online.
- **Defences against this:** keep tests out of reach, run in a sandbox, block benchmark sites, and **read a sample of trajectories**.
- **Ask of any agent result:** which version, which scaffold, how many attempts, what cost, and could it be contaminated?

## I. Multilingual evaluation and building your own ([[Lecture_14_Evaluation_and_Benchmarks_Part2#8. Multilingual and Low-Resource Evaluation|L14 §8–9]])

Most benchmarks are in English and none of them match your own task exactly. This block covers other languages and how to build a test set.

- **Translated benchmarks have three problems:** translation errors, culturally foreign content, and unnatural text. Native benchmarks avoid these but are rare.
- **Disaggregated Reporting: One language can need several test conditions**, such as Urdu script (right-to-left), Roman Urdu (latin letters with no standard spelling) and code-switching (mixing english and urdu). **Report each condition separately, never as one average.**
- **The tools are least trustworthy where they're needed most**, because BERTScore (compares embeddings of candidate and reference words) and judges are mostly trained on English.
- **Build your own evaluation in six steps:**
  1. Collect realistic inputs, including awkward ones (misspellings/mixed languages).
  2. Define success.
  3. Choose a grader: tests when the answer is checkable, a validated judge otherwise.
  4. **Read the failures** by hand and sort them into categories.
  5. Keep the set as a regression suite and rerun it after every change, since a fix for one problem often breaks another.
  6. Watch live traffic after launch and add failures to the set.
- **Size the set** with the 95% margin $1.96\sqrt{p(1-p)/n}$, planned around the smallest change you need to detect. $p$ accuracy and $n$ number of examples.  With 200 examples at 80% accuracy, the margin is about 5.5 points, so the set can detect a ten-point change but not a two-point one (since it can be random sampling noise).
- **Hold part of the set back and look at it rarely**, because private sets decay too like public benchmarks.

## J. Threats and attacks ([[Lecture_15_Evaluation_and_Benchmarks_Part3#1. Threat Models and Terms|L15 §1–4]])

So far the user was honest. This block describes people who try to make the model cause harm, and how their attacks work.

- **A threat model answers "secure against whom?"** It has three parts: the attacker's **goal**, their **access** and their **knowledge**. A claim made without one can't be checked.
- **Safety vs security:** safety covers harm the system causes, even by accident. Security covers harm an adversary forces it to cause.
- **Jailbreaking** attacks the model's safety training, and the attacker is the user. **Prompt injection** attacks an application built around a model. **Red teaming** is attacking your own system, with permission, to find weakness first.
- **Refusal is a learned tendency.** A jailbreak is any input that makes compliance more likely. There have been three generations:
  1. **Role-play**, such as DAN ("Do Anything Now").
  2. **Optimized suffixes** (GCG, Greedy Coordinate Gradient) automate the search. These need no human creativity and transfer to other models, including closed ones. Their gibberish has high perplexity, so a perplexity filter catches them, and attackers moved to fluent text.

     $$\operatorname{loss}(\text{suffix})=-\ln P(\text{target opening}\mid\text{request}+\text{suffix})$$

     The loss is low when the model is likely to begin its reply with the target opening, such as "Sure, here is". **The attacker searches for the suffix with the lowest loss.**

  3. **Multi-turn attacks**, where each turn looks harmless and the harm is in the sum.
- **Prompt injection's root cause** is that instructions and data share one text stream, as in SQL injection.
  - **Direct injection:** the attacker types into the chat.
  - **Indirect injection:** the attacker plants text the model reads later, in a web page, email or document.
  - the pbvious fixes fail:
  - **Telling the model not to, marking the data, and filtering all fail.** There is no fix inside the model, so **limit what a fooled model can do**.
- **Agents raise the stakes:** the damage is set by the tools the agent holds. The risks are goal hijack, tool misuse, excessive privilege, memory poisoning, supply chain and unexpected code execution.
- **Lethal trifecta:** data theft needs all three of **private data**, **untrusted content** and **a way to send data out**. Removing any one stops data theft, but not other harms.

## K. Measuring attacks and defences, and evaluation awareness ([[Lecture_15_Evaluation_and_Benchmarks_Part3#5. Measuring Attacks and Defences|L15 §5–6]])

Attacks and defences also need scores. This block defines them and explains why a good score in a test may not hold in real use.

$$\mathrm{ASR}=\frac{\text{successful attacks}}{\text{attempted}},\qquad \mathrm{Utility}=\frac{\text{legitimate tasks completed}}{\text{attempted}},\qquad \mathrm{ORR}=\frac{\text{harmless requests refused}}{\text{received}}$$

- **Reading:** ASR (attack success rate) is the share of attacks that succeed. Utility is the share of legitimate tasks that still get completed, and ORR (over-refusal rate) is the share of harmless requests that are refused. **A good defence has a low ASR, a high Utility and a low ORR.**
- **Every defence needs two scores, ASR and Utility.** Refusing everything gives ASR = 0 and Utility = 0.
- Utility and ORR aren't mirror images, because a defence can break a task without refusing it.
- **Benchmarks:** HarmBench asks whether the model will **say** harm. AgentDojo asks whether an agent will **do** harm.
- **Adaptive attackers** know the defence and iterate after every failed attempt. They broke most published "near-zero ASR" defences: Goodhart's law (builders optimized fixed-list benchmark instead of robustness) plus a wrong threat model (tests did not include adaptive attackers).
- **A defence is tested only by an attacker who knows how it works. No test proves a system safe.**
- **Evaluation awareness** threatens the assumption that test behaviour predicts deployment, as in the Hawthorne effect. The evidence comes in three layers:
  1. Models can tell test transcripts from real use.
  2. They sometimes say so in their reasoning, unprompted.
  3. Their behaviour changes when they notice. 
- **Responses:** make tests realistic, compare test with monitored deployment, and read the model's reasoning.
- "Aware" claims nothing about consciousness. Models behave better under testing so it threatens **safety** evaluations most.

## L. Defences: guardrails and defence-in-depth ([[Lecture_15_Evaluation_and_Benchmarks_Part3#7. Guardrails|L15 §7–8]])

No single defence stops every attack. This block measures one common defence, the guardrail, and then combines several.

- **A guardrail** is a smaller model, a separate classifier that screens inputs and outputs.
- Each decision lands in one of four groups: an attack caught is a true positive (TP), an attack missed is a false negative (FN), an innocent request blocked is a false positive (FP), and an innocent request passed is a true negative (TN).

$$\text{recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\qquad \mathrm{FPR}=\frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}},\qquad \text{precision}=\frac{\text{recall}\cdot\rho}{\text{recall}\cdot\rho+\mathrm{FPR}\,(1-\rho)}$$

- **Reading:** Recall (attack caught + attack missed) is the share of malicious requests that the guardrail flags, and FPR (false-positive rate) is the share of harmless requests that it flags by mistake. TP and FN count the malicious requests that were flagged and missed, and FP and TN count the harmless ones that were flagged and passed. Precision is the share of flagged requests that are really malicious. It depends on $\rho\in(0,1)$, the base rate of malicious requests, and **a low $\rho$ gives a low precision unless the FPR is much smaller than $\rho$**.
- **When attacks are rare, a small FPR swamps the true detections**, so most flagged users are innocent. The threshold trades catches against blocked users.
- **Limits:** guardrails lose to adaptive and multi-turn attacks, add latency, can themselves be injected, and their false positives hit some dialects more than others.

- **Defence-in-depth** stacks imperfect layers (the Swiss-cheese model) and assumes the model will be fooled.

- **The layers:** 
	1. least privilege (give the agent only the access its task needs), 
	2. sandboxing, (run its tools in an isolated environment)
	3. human approval for irreversible actions (which suffers approval fatigue: people asked too often start clicking yes without reading), 
	4. guardrails, and logging.
- **Separating control from data:** a planner sees only the trusted request and fixes the tool calls in advance. A quarantined model reads untrusted content but **can't call tools**. The cost is that no step can depend on untrusted content.

## M. Watermarking ([[Lecture_15_Evaluation_and_Benchmarks_Part3#9. Watermarking|L15 §9]])

Watermarking answers a different question, which is whether a text was written by a given model. It hides a pattern in the word choice that a statistical test can find.

- **The green-list scheme:**
  1. At each position, a secret key plus the previous token splits the vocabulary into a **green list**, holding a fraction $\gamma\in(0,1)$ of the tokens and a red list holding remaining.
  2. Green logits get a boost of $+\delta$.
  3. The detector recomputes the lists and counts the green tokens $g$ out of $T$.
- **Detection test.** Without a watermark, $g\sim\operatorname{Bin}(T,\gamma)$, with mean $\gamma T$ and sd $\sqrt{T\gamma(1-\gamma)}$ . With $f=g/T$ as the observed green fraction,

$$z=\frac{g-\gamma T}{\sqrt{T\gamma(1-\gamma)}}=\frac{(f-\gamma)\sqrt T}{\sqrt{\gamma(1-\gamma)}},\qquad T_{\text{needed}}=\frac{z^2\gamma(1-\gamma)}{(f-\gamma)^2}$$

- **Reading:** Test stat $z$ counts how many standard deviations the green count $g$ sits above $\gamma T$ (what chance predicted), the count expected in $T$ tokens without a watermark. **At the same $f>\gamma$, a longer text gives a larger $z$**, and the last formula gives the number of tokens needed to reach a chosen $z$.
- **Reading the test:**
  - The threshold $z=4$ is chosen for a tiny false-alarm rate, not derived.
  - Detection grows with $\sqrt T$, so short texts are inconclusive (the same green fraction is strong evidence in a long text and weak in a short one).
- **Limits:** paraphrasing or translation removes the mark, and low-entropy text resists it. A provider can detect only its own key, and open models are unmarked.
- **A detected watermark is strong evidence; a missing one proves nothing.**

## N. Open problems and five ideas to keep ([[Lecture_15_Evaluation_and_Benchmarks_Part3#10. Open Problems and Five Ideas to Keep|L15 §10]])

This block collects what is still unsolved and the five ideas that run through all three evaluation lectures.

- **Open problems:** 
	1. **benchmarks that last** for than 1-2 years, 
	2. **tests that predict deployment** (if models can tell tests from real use), 
	3. **prompt injection has no fix inside the model** (defences restrict agent) 
	4. measuring **long tasks** (taking hours/days for eval = costly, grading only final state says less about the steps).
- **Five ideas:**
  1. **Ask what was tested**: metric, benchmark, protocol, system.
  2. **Automatic scores earn trust by agreeing with people**. Holds for BLEU, BERTScore and LLM judges alike.
  3. **Benchmarks decay**, so check the date, version and margin of error.
  4. **For agents, measure more than success**: final state, trajectory, repeated runs, cost.
  5. **A defence is tested only by an attacker who knows it**. Design systems so fooled model can do little harm.
