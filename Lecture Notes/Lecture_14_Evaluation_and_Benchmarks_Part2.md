---
type: lecture
course: "[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]"
source:
  - "[[023-Evaluation-and-Benchmarks-Lecture-2.pdf]]"
tags:
  - course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_13_LLM_Agents]] · → [[Lecture_15_Evaluation_and_Benchmarks_Part3]] · Cheatsheet: [[Lecture_14_Evaluation_and_Benchmarks_Part2_Cheatsheet]]
Concepts: [[Chatbot Arena]], [[Bradley-Terry Model]], [[ARC-AGI]], [[RAG Evaluation]], [[nDCG]], [[SWE-bench]], [[Disaggregated Reporting]]
%% nav:end %%

> [!info] Study time: about 1 h
> Reading about 45 min and taking notes about 15 min. Estimated from the note's length (8,649 words) read at 170 words per minute (mostly prose: 13 formulas per 1,000 words), plus note-taking at 30% of the reading time. Blank-page recall and practice questions are extra.

# Evaluation and Benchmarks, Part 2 - Leaderboards, Systems and Agents (CS5326, Lecture 14)

*[[Lecture_12_Evaluation_and_Benchmarks|Lecture 12]] ended on a warning: benchmark numbers decay over time, through contamination and saturation ([[Lecture_12_Evaluation_and_Benchmarks#10.1 Six failure modes|Lecture 12 §10.1]]). This lecture begins with the field's attempts to slow that decay, then scales evaluation up: from a single answer, to a pipeline that retrieves documents, to an agent that acts in the world over many steps (the agents of [[Lecture_13_LLM_Agents|Lecture 13]]).*

> [!info] Where this sits
> This is Part 2 of the three-lecture evaluation module, whose map is in [[Lecture_12_Evaluation_and_Benchmarks#1.2 Three lectures|Lecture 12 §1.2]]; the question connecting the three is "what evidence would convince us that a model or agent works well and is safe to deploy?". The professor numbers this deck's sections 2.1–2.9; here they are [[#1. Fresh and Private Test Sets|§1]]–[[#9. Building Your Own Evaluation|§9]] in the same order. His references to "Section 1.x" point to the first deck, which is [[Lecture_12_Evaluation_and_Benchmarks|Lecture 12]] §(x+1): his Section 1.4 is [[Lecture_12_Evaluation_and_Benchmarks#5. Objective Correctness|Lecture 12 §5]], 1.6 is [[Lecture_12_Evaluation_and_Benchmarks#7. LLM-as-Judge|§7]], 1.7 is [[Lecture_12_Evaluation_and_Benchmarks#8. Factuality and Calibration|§8]], 1.8 is [[Lecture_12_Evaluation_and_Benchmarks#9. The Life Cycle of a Benchmark|§9]] and 1.9 is [[Lecture_12_Evaluation_and_Benchmarks#10. How Scores Mislead|§10]]. Two slides repeat earlier material and are not repeated here: the compounding-errors slide (in full in [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|Lecture 13 §1.6]]) and the rating-gap example, which the deck shows twice. The professor notes that the numbers in the worked examples were invented for teaching and are not measurements.

## Topic Inventory

- 1. Fresh and Private Test Sets
  - 1.1 If test questions leak, stop the leak
  - 1.2 Four designs
  - 1.3 Detecting contamination after the fact
  - 1.4 The gap that remains
- 2. Preference Leaderboards - the Arena
  - 2.1 Why abandon fixed questions
  - 2.2 How the Arena works
  - 2.3 Bradley-Terry step 1 - a strength per model
  - 2.4 Step 2 - a logarithmic scale
  - 2.5 Step 3 - the rating scale
  - 2.6 Step 4 - fitting the ratings to the votes
  - 2.7 What a rating gap means
  - 2.8 The gap that remains
- 3. Measuring Generality
  - 3.1 What "AGI" benchmarks measure
  - 3.2 ARC-AGI
  - 3.3 Humanity's Last Exam
  - 3.4 A Definition of AGI (2025)
  - 3.5 GDPval
  - 3.6 METR time horizons
  - 3.7 The gap that remains
- 4. RAG Evaluation
  - 4.1 Why one end-to-end score is not enough
  - 4.2 Check 1 - retrieval with recall and precision
  - 4.3 Reciprocal rank and MRR
  - 4.4 nDCG
  - 4.5 Checks 2 and 3 - groundedness and correctness
  - 4.6 Reading the three checks as a diagnosis
- 5. What Changes When We Evaluate Agents
  - 5.1 From grading text to grading a changed world
  - 5.2 Change 1 - grade the final state
  - 5.3 Change 2 - inspect the trajectory
  - 5.4 Change 3 - reliability across repeated runs
  - 5.5 Change 4 - count the cost
  - 5.6 A warning about scaffolds
- 6. Agent Benchmarks
  - 6.1 One shared design, five benchmarks
  - 6.2 A closer look at SWE-bench
  - 6.3 The rise and the audit
  - 6.4 How to read an agent result
- 7. Agent-Specific Failure Modes
  - 7.1 Passing without solving
  - 7.2 What evaluators do about it
- 8. Multilingual and Low-Resource Evaluation
  - 8.1 Why English benchmarks are not enough
  - 8.2 Translated versus native benchmarks
  - 8.3 One language, several test conditions
- 9. Building Your Own Evaluation
  - 9.1 Six steps
  - 9.2 How many examples are enough

---

## Concept Map

![[02 - Attachments/CS5326_L14_concept_map.svg|850]]

*The lecture is a scale-up chain in which each section ends on a gap that opens the next, read in three rows from left to right. Test sets and leaderboards come first: fresh and private sets ([[#1. Fresh and Private Test Sets|§1]]), then the Arena that drops fixed questions ([[#2. Preference Leaderboards - the Arena|§2]]), then tests of general intelligence ([[#3. Measuring Generality|§3]]). Evaluation then grows from one answer to a pipeline ([[#4. RAG Evaluation|§4]]) and to agents ([[#5. What Changes When We Evaluate Agents|§5]], [[#6. Agent Benchmarks|§6]]), whose benchmarks can be attacked by the agent being measured ([[#7. Agent-Specific Failure Modes|§7]]). The last two sections cover what a public leaderboard cannot answer: other languages ([[#8. Multilingual and Low-Resource Evaluation|§8]]) and your own users ([[#9. Building Your Own Evaluation|§9]]).*

**The lecture in one walk-through.**

1. Contamination and saturation wear benchmarks out, so test sets are made live, private, varied or marked with canary strings, and contamination is detected by comparing scores before and after the training cutoff; but fresh questions fix leakage and not saturation ([[#1.2 Four designs|§1.2]], [[#1.3 Detecting contamination after the fact|§1.3]], [[#1.4 The gap that remains|§1.4]]).
2. The Arena gives up fixed questions: visitors vote blindly between two answers, and Bradley-Terry turns the votes into a strength $\pi_i > 0$ per model with $P(i \text{ beats } j) = \pi_i/(\pi_i + \pi_j)$, written as $\sigma(s_i - s_j)$ with $\pi_i = e^{s_i}$ and as a rating $R_i = 400\log_{10}\pi_i + \text{const}$ ([[#2.3 Bradley-Terry step 1 - a strength per model|§2.3]], [[#2.4 Step 2 - a logarithmic scale|§2.4]], [[#2.5 Step 3 - the rating scale|§2.5]]).
3. A lead of 20, 100 or 400 rating points means winning about 53%, 64% or 91% of votes, and votes measure preference rather than correctness and can be gamed by publishing the best of many private variants ([[#2.7 What a rating gap means|§2.7]], [[#2.8 The gap that remains|§2.8]]).
4. Tests of artificial general intelligence (AGI) each encode their own definition: ARC-AGI (built on the Abstraction and Reasoning Corpus; learning from few examples), Humanity's Last Exam (2,500 expert questions, about 9% rising to 48%), the ten-ability Definition of AGI (27% in 2023, 57% in 2025), GDPval (1,320 tasks, graded as win or tie against experts) and METR (Model Evaluation and Threat Research; the task length finished half the time) ([[#3.1 What "AGI" benchmarks measure|§3.1]], [[#3.7 The gap that remains|§3.7]]).
5. A retrieval-augmented generation (RAG) system is checked in three places: retrieval (in the running example recall@5 $= 2/3$, precision@5 $= 2/5$, reciprocal rank $= 1$, and the normalized discounted cumulative gain $\operatorname{nDCG@}5 \approx 1.5/2.131 \approx 0.70$), groundedness and correctness, and the pattern of scores says whether to fix the retriever, the prompt or model, or the documents ([[#4.2 Check 1 - retrieval with recall and precision|§4.2]], [[#4.4 nDCG|§4.4]], [[#4.6 Reading the three checks as a diagnosis|§4.6]]).
6. Evaluating an agent changes four things: grade the final state, inspect the trajectory, measure reliability over repeated runs (pass@$k = 1-(1-p)^k$ against $p^k$, which is about 99% against 8% at $p = 0.6$ and $k = 5$), and report cost per success $=$ cost per attempt$/p$ ([[#5.2 Change 1 - grade the final state|§5.2]], [[#5.3 Change 2 - inspect the trajectory|§5.3]], [[#5.4 Change 3 - reliability across repeated runs|§5.4]], [[#5.5 Change 4 - count the cost|§5.5]]).
7. Agent benchmarks share a realistic environment, a plain-language task and an automatic check; SWE-bench (a software engineering benchmark) counts a task as resolved only if the FAIL_TO_PASS and PASS_TO_PASS tests both pass, and its Verified subset rose above 80% before an audit found flaws in 59% of 138 hard tasks ([[#6.1 One shared design, five benchmarks|§6.1]], [[#6.2 A closer look at SWE-bench|§6.2]], [[#6.3 The rise and the audit|§6.3]]).
8. Because an agent can attack its own benchmark, by tampering with the check, hard-coding outputs or finding the answers (two of 1,266 BrowseComp tasks), evaluators hide the tests, use sandboxes and read trajectories ([[#7.1 Passing without solving|§7.1]], [[#7.2 What evaluators do about it|§7.2]]).
9. Beyond the leaderboard, native benchmarks beat translated ones, and Urdu script, Roman Urdu and code-switching are reported separately instead of averaged; for your own users, six steps build an evaluation, and its margin of error $1.96\sqrt{p(1-p)/n}$ is about 5.5 percentage points for $n = 200$ and $p = 0.8$ ([[#8.3 One language, several test conditions|§8.3]], [[#9.1 Six steps|§9.1]], [[#9.2 How many examples are enough|§9.2]]).

---

## 1. Fresh and Private Test Sets

The first response to decay is to keep test questions out of training data.

### 1.1 If test questions leak, stop the leak

[[Lecture_12_Evaluation_and_Benchmarks#10. How Scores Mislead|Lecture 12 §10]] named two forces that wear benchmarks out: ==**contamination**, where test items appeared in the training data so the model recalls answers== ([[Lecture_12_Evaluation_and_Benchmarks#10.2 Contamination|§10.2]]), and ==**saturation**, where scores bunch near the maximum and stop separating models== ([[Lecture_12_Evaluation_and_Benchmarks#9.2 Introduced, adopted, targeted, saturated, replaced|§9.2]]). If test questions leak into training data, the direct remedy is to stop the leak. Four designs try to do that.

### 1.2 Four designs

| Design | How it works | What it costs |
|---|---|---|
| ==**Live benchmark**== | ==New questions are released on a schedule, written after every model's training cutoff== | ==Scores from different months are not comparable, because the questions differ== |
| ==**Private test set**== | ==The questions stay secret, and an organizer runs submissions on a server== | ==Everyone must trust the organizer, and nobody can inspect the errors== |
| ==**Varied questions**== | ==Each test item is generated fresh from a template, with new names and numbers== | ==Works only for tasks with a regular structure, such as math== |
| ==**Canary strings**== | ==A unique marker is placed in the benchmark files so that crawlers can filter them out== | ==Depends on every model developer choosing to honour it== |

*(The private and canary designs are covered in more detail in [[Lecture_12_Evaluation_and_Benchmarks#9.3 Hidden benchmarks|Lecture 12 §9.3]] and [[Lecture_12_Evaluation_and_Benchmarks#9.4 Open benchmarks and canary strings|§9.4]]. ==The **training cutoff** is the date after which no data entered a model's training set.==)*

### 1.3 Detecting contamination after the fact

There are also ways to detect contamination after the fact:
- ==**Compare scores before and after the training cutoff.** Take a model's score on questions published before its cutoff and compare it with its score on similar questions published after. A large drop suggests memory was helping.==
- ==**Ask for a completion.** Give the model the first half of a test question and see whether it can complete the rest word for word.==

### 1.4 The gap that remains

Live, private, varied and marked test sets all try to keep test items out of training data, but **no design is free**:
- ==Live benchmarks give up comparability over time.==
- ==Private sets give up transparency, and every submission still reveals a little about the hidden questions: **a team that submits hundreds of times can slowly fit to the test**.==
- ==Fresh questions fix leakage and do nothing about saturation: if the tasks are too easy, new versions of them are too easy as well.==

A more radical response is to give up fixed questions altogether.

---

## 2. Preference Leaderboards - the Arena

If there is no test set, nothing can leak. Ranking models by human votes is the best-known way to do without one.

### 2.1 Why abandon fixed questions

The best-known example is the ==**Arena**. It began in 2023 as Chatbot Arena, was later called LMArena, and took its current name in January 2026.==

### 2.2 How the Arena works

A visitor types any prompt. ==Two models answer side by side, with their names hidden. The visitor votes for the better answer, and only then are the names revealed.== Millions of such votes are turned into a ranking. ==**The questions are whatever real people want to ask**, which is the design's great strength.==

Each vote says only "A beat B" or "B beat A". What we want is **one score per model**, so that a higher score means it wins more often. The rule that links scores to votes: the bigger the score gap, the more often the higher-rated model should win (==a gap of 0 wins 50% of the time, 100 wins about 64%, 400 wins about 91%==). The scores are found by starting anywhere and adjusting them until the predicted win rates match the actual votes as closely as possible. ==This is the **Bradley-Terry model** (Bradley and Terry, 1952), fitted by logistic regression, in four steps.==

### 2.3 Bradley-Terry step 1 - a strength per model

**Notation used throughout this note.** $\mathcal M$ is the set of models on a leaderboard, indexed by $i, j \in \mathcal M$ with $i \ne j$; $\pi_i$, $s_i$ and $R_i$ are three scales for the strength of model $i$ ([[#2.3 Bradley-Terry step 1 - a strength per model|§2.3]]–[[#2.5 Step 3 - the rating scale|§2.5]]), and $\pi_i$ is a strength, not the constant $\pi \approx 3.14159$. $P(\cdot)$ denotes a probability. Lower-case $p \in [0, 1]$ is always the probability that one trial succeeds: one run of an agent in [[#5.4 Change 3 - reliability across repeated runs|§5.4]]–[[#5.5 Change 4 - count the cost|§5.5]], one test example in [[#9.2 How many examples are enough|§9.2]]. In [[#5.4 Change 3 - reliability across repeated runs|§5.4]] $q \in (0, 1)$ is the success probability of one step and $m$ the number of steps of one task, and in [[#9.2 How many examples are enough|§9.2]] $n$ is the number of test examples. The letter $k$ keeps the two meanings that the standard metric names fix: the cutoff of a ranked list in recall@$k$, precision@$k$ and nDCG@$k$ ([[#4. RAG Evaluation|§4]]), and the number of repeated runs in pass@$k$ ([[#5.4 Change 3 - reliability across repeated runs|§5.4]]); no formula uses both. *Notation made precise:* the slides write $n$ for both the steps of a task and the examples of a test set; the steps are renamed $m$ here, so that $n$ keeps its meaning from [[Lecture_12_Evaluation_and_Benchmarks#10.4 The standard error of a score|Lecture 12 §10.4]]. The $p^n$ of [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|Lecture 13 §1.6]] is the $q^m$ here.

==Assign each model $i$ a positive number $\pi_i > 0$, its **strength**.== Picture each model holding lottery tickets in proportion to its strength: when two models meet, one ticket is drawn from their combined pool, so ==the chance that model $i$ wins is its share of the tickets,==

$$P(i \text{ beats } j) = \frac{\pi_i}{\pi_i + \pi_j} = \frac{1}{1 + \pi_j/\pi_i} . \qquad\qquad\text{(1)}$$
^eq-1

==If A has strength 3 and B has strength 1, A wins $3/(3+1) = 75\%$ of the time. **The model is complete after this step**; the remaining steps change only how it is written and fitted.==

### 2.4 Step 2 - a logarithmic scale

==Write each strength as $\pi_i = e^{s_i}$, so that $s_i = \ln\pi_i \in \mathbb R$.== Substituting into [[#^eq-1|eq. (1)]] and dividing the top and the bottom by $e^{s_i}$,

$$P(i \text{ beats } j) = \frac{e^{s_i}}{e^{s_i} + e^{s_j}} = \frac{1}{1 + e^{-(s_i - s_j)}} = \sigma(s_i - s_j), \qquad\qquad\text{(2)}$$
^eq-2

==where $\sigma : \mathbb R \to (0, 1)$, $\sigma(x) = 1/(1 + e^{-x})$, is the **logistic (sigmoid) function** of logistic regression. The win probability depends only on the gap $s_i - s_j$, and equal scores give a gap of zero and a probability of exactly one half.==

==Taking logarithms changes nothing the model predicts.== We do it because the published score becomes easier to read and to fit: ==comparing two models means subtracting instead of dividing, and scores can be any real number, so fitting is ordinary logistic regression.==

**Why strengths that multiply are awkward.** ==A raw difference of strengths means nothing on its own; only ratios matter. The log scores turn every ratio into a difference:==

| Strengths $\pi_i, \pi_j$ | $\pi_i - \pi_j$ | $P$ from [[#^eq-1\|eq. (1)]] | Scores $s_i, s_j$ | $s_i - s_j$ | $P$ from [[#^eq-2\|eq. (2)]] |
|---|---|---|---|---|---|
| 1, 1 | 0 | $1/2 = 50.0\%$ | 0, 0 | 0 | 50.0% |
| 2, 1 | 1 | $2/3 \approx 66.7\%$ | 0.693, 0 | 0.693 | 66.7% |
| 101, 100 | 1 | $101/201 \approx 50.2\%$ | 4.615, 4.605 | 0.010 | 50.2% |
| 200, 100 | 100 | $200/300 \approx 66.7\%$ | 5.298, 4.605 | 0.693 | 66.7% |
| 10, 1 | 9 | $10/11 \approx 90.9\%$ | 2.303, 0 | 2.303 | 90.9% |
| 109, 100 | 9 | $109/209 \approx 52.2\%$ | 4.691, 4.605 | 0.086 | 52.2% |
| 1,000, 100 | 900 | $1000/1100 \approx 90.9\%$ | 6.908, 4.605 | 2.303 | 90.9% |

==The same raw difference (1, or 9) gives very different win rates, while the same log gap (0.693, or 2.303) always gives the same win rate.==

### 2.5 Step 3 - the rating scale

Leaderboards report numbers such as 1,400, in the style of chess **Elo ratings**; that is the same model on a different ruler. ==Define a rating $R_i = 400\log_{10}\pi_i + \text{const}$, with the same constant for every model. Solving for the strength gives $\pi_i = a\,10^{R_i/400}$ with a constant factor $a = 10^{-\text{const}/400} > 0$ that cancels in the ratio== of [[#^eq-1|eq. (1)]], and dividing the top and the bottom by $\pi_i$ as in Step 2,

$$\boxed{P(i \text{ beats } j) = \frac{1}{1 + 10^{-(R_i - R_j)/400}}} . \qquad\qquad\text{(3)}$$
^eq-3

==The constant 400 is a convention: it makes a lead of 400 points mean odds of ten to one.== *(==The three forms are the same model: $s_i = R_i\ln 10/400 + \text{const}$.==)* (Here the constant equals $\ln a$, which differs from the additive constant in $R_i$.) *Notation made precise:* the constant factor is written $a$ here, not $\kappa$, because $\kappa$ is Cohen's kappa in [[Lecture_12_Evaluation_and_Benchmarks|Lecture 12]].

### 2.6 Step 4 - fitting the ratings to the votes

We choose the ratings that make the observed votes as likely as possible: ==**maximum likelihood**, which here is ordinary logistic regression. Each vote is one training example; its inputs are $+1$ for the first model and $-1$ for the second (all other models 0), and its label is "first model won" or not. Because all votes are fitted together, **the result does not depend on the order in which they arrived**.== *(==This is the difference from chess Elo, which updates ratings vote by vote, so its result depends on the order of games.==)*

*Notation made precise:* the slide states the fit in words. For a vote between models $i$ and $j$, the input is $\vec x \in \{-1, 0, 1\}^{|\mathcal M|}$ with $x_i = +1$, $x_j = -1$ and every other entry 0, and the weight vector is the score vector $\vec s \in \mathbb R^{|\mathcal M|}$, so the model's prediction is $\sigma(\vec s^\top \vec x) = \sigma(s_i - s_j)$, which is [[#^eq-2|eq. (2)]]. Writing each vote as the pair $(w, \ell)$ of winner and loser and $\mathcal D$ for the multiset of all votes, and assuming independent votes with no ties, maximum likelihood gives $\hat{\vec s} = \arg\max_{\vec s \in \mathbb R^{|\mathcal M|}} \sum_{(w, \ell) \in \mathcal D} \ln \sigma(s_w - s_\ell)$. The sum does not depend on the order of the votes, which is the precise form of the claim above. Adding the same number to every $s_i$ leaves every prediction unchanged, so the scores, and the ratings, are fixed only up to a common shift; that shift is the "const" of [[#2.5 Step 3 - the rating scale|§2.5]], and a leaderboard fixes it by convention.

### 2.7 What a rating gap means

Put a rating lead $R_i - R_j$ into [[#^eq-3|eq. (3)]]:
- ==A 400-point lead: $10^{-400/400} = 0.1$, so the win probability is $1/1.1 \approx 91\%$.==
- ==A 100-point lead: $10^{-0.25} \approx 0.562$, so the win probability is $1/1.562 \approx 64\%$.==
- ==A 20-point lead: $10^{-0.05} \approx 0.891$, so the win probability is $1/1.891 \approx 53\%$.==

Leaderboard headlines are often about gaps of 10 or 20 points. ==**A 20-point lead means the "better" model wins about 53 votes out of 100, on average.**==

![[02 - Attachments/L14_elo_curve.png|560]]

*How a rating lead translates into the chance of winning one vote, from [[#^eq-3|eq. (3)]]: 20 points gives 53%, 100 points 64%, 400 points 91%. The curve is nearly flat near zero, so the small gaps that make headlines barely change who wins a vote.*

### 2.8 The gap that remains

The Arena has no test set to leak, and the Bradley-Terry model turns its votes into ratings. But:
- ==**Votes measure preference, and preference is not correctness.** Voters cannot check a subtle factual claim or a long proof, and they tend to reward answers that are confident, well formatted and agreeable.==
- ==The voters are a self-selected crowd whose prompts may not resemble your users'.==
- ==**The ranking can be gamed.** A 2025 study ("The Leaderboard Illusion", Cohere) found that some providers had tested many private variants of a model, as many as 27 in one month in one case, and published only the best performer. **Choosing the best of many noisy scores inflates the result.**== *(The same selection effect as best-of-$N$ in [[Lecture_11_Inference_Time_Improvements_Part1#6.15 Case 3 - a scorer that can be fooled|Lecture 11 §6.15]]: ==the maximum of several noisy estimates is biased upward==.)*

Preference is still a narrow target, and some benchmarks claim to measure something much larger.

---

## 3. Measuring Generality

Most benchmarks test a skill. Some claim to test progress toward ==**artificial general intelligence (AGI)**==. You will meet these claims in headlines, so it helps to know what the tests measure and what they do not. The central difficulty is that ==**there is no agreed definition of general intelligence**, so each test quietly encodes its own.==

### 3.1 What "AGI" benchmarks measure

| Test or framework | What it treats as "general" | How it measures it |
|---|---|---|
| ==ARC-AGI== | ==Learning a new task quickly from a few examples== | Small visual puzzles and games that need no prior knowledge |
| ==Humanity's Last Exam== | ==Expert knowledge across many fields== | About 2,500 very hard questions written by specialists |
| ==A Definition of AGI (2025)== | ==A full profile of human cognitive abilities== | Ten ability areas borrowed from human psychometrics |
| ==GDPval== | ==Doing economically valuable work== | Real work products from 44 occupations, graded by professionals |
| ==METR time horizons== | ==Working alone for a long time== | The length of task an agent completes half the time |

### 3.2 ARC-AGI

Most benchmarks reward what a model already knows. ==**ARC-AGI**, built on the **Abstraction and Reasoning Corpus**, tries to measure **how efficiently a system learns something new**.== Each puzzle shows a few examples of a hidden rule, drawn as coloured grids, and the solver must apply the rule to a new grid. ==The puzzles use no language and no cultural knowledge, so memorized facts do not help==; most people find them easy, and for years machines did not.

![[02 - Attachments/L14_arc_puzzle.png|480]]

*An invented puzzle in the ARC style, drawn for the lecture (not a benchmark item). In both example pairs every coloured cell falls to the bottom of its column; the same rule gives the answer for the test grid (bottom right).*

The story of its three versions is the clearest case of the benchmark life cycle ([[Lecture_12_Evaluation_and_Benchmarks#9.2 Introduced, adopted, targeted, saturated, replaced|Lecture 12 §9.2]]). The scores are from the ARC Prize results page as the professor read it on November 13, 2026.

| Version | Format | What happened |
|---|---|---|
| ==ARC-AGI-1 (2019)== | ==Static grid puzzles== | ==Resisted every approach for about five years, until a reasoning model matched human performance in late 2024== |
| ==ARC-AGI-2 (March 2025)== | ==Harder static puzzles== | ==Leading models scored about 1% at launch; by November 2026 the best exceeded 90%== |
| ==ARC-AGI-3 (March 2026)== | ==Interactive games with no instructions== | ==No frontier model reached 1% at launch; by November 2026 several exceeded 97%== |

==**ARC-AGI-3** changes the format: the agent is dropped into a small game with no stated rules or goal. It must explore, work out how the world behaves and discover what counts as winning, and its score depends on how few actions it needs compared with a human.==

### 3.3 Humanity's Last Exam

Frontier models now score near the top on older exams such as MMLU (Massive Multitask Language Understanding, a multiple-choice knowledge exam; [[Lecture_12_Evaluation_and_Benchmarks#9.1 MMLU, GSM8K and HumanEval|Lecture 12 §9.1]]), so those exams no longer separate them. ==**Humanity's Last Exam (HLE)**==, released in early 2025, was built to be too hard for the best models of its time.
- ==**Contents:** 2,500 closed-ended questions in over a hundred subjects, each with one answer that can be checked.== Nearly 1,000 subject experts, mostly professors and researchers, wrote them. ==About a quarter are multiple choice; the rest need an exact short answer.==
- ==**How it was kept hard:** each question was first tried on several frontier models, and only questions the models got wrong went on to expert review.== Over 70,000 submissions led to about 13,000 for review and 2,500 in the final exam.
- ==**Scores:** at launch the best model scored about 9%; by early 2026 the best reported score was 48%. Its creators say a high score shows expert knowledge on closed questions, **not general intelligence**.==

Five public sample questions, paraphrased; each is obscure or highly specialized, yet has one short answer that can be checked:

| Subject | What the question asks | Answer |
|---|---|---|
| Classics | Translate a Roman tombstone inscription written in Palmyrene, an ancient script from Syria | A translation (image given) |
| Ecology | How many paired tendons does one particular small bone in hummingbirds support? | A number |
| Linguistics | Which syllables in a verse of Biblical Hebrew end in a consonant, under recent research on its medieval (Tiberian) pronunciation? | A list of syllables |
| Chemistry | Identify the three steps of a given chemical reaction | The three steps |
| Trivia | In Greek mythology, who was Jason's maternal great-grandfather? | A name |

### 3.4 A Definition of AGI (2025)

People argue about when AGI will arrive, but they rarely mean the same thing by it. This 2025 paper by Dan Hendrycks and 32 co-authors proposes a definition that can be scored: ==**AGI is an AI that matches or exceeds the cognitive versatility and proficiency of a well-educated adult.** **Versatility** is breadth (handling many kinds of task); **proficiency** is depth (doing each kind well).==

The abilities come from ==**Cattell-Horn-Carroll (CHC) theory**, the best-tested model of human cognitive abilities==, on which many human intelligence tests are built. ==There are ten abilities, each counting for 10% of an AGI score between 0% and 100%==:

| Ability | What it covers |
|---|---|
| ==1. General knowledge (K)== | Breadth of facts: commonsense, science, social science, history, culture |
| ==2. Reading and writing (RW)== | Understanding and producing written language |
| ==3. Mathematical ability (M)== | Arithmetic, algebra, geometry, probability, calculus |
| ==4. On-the-spot reasoning (R)== | Solving new problems by deduction and induction |
| ==5. Working memory (WM)== | Holding and manipulating information in attention |
| ==6. Long-term memory storage (MS)== | Continually learning and keeping new information |
| ==7. Long-term memory retrieval (MR)== | Recalling stored knowledge accurately, without hallucinating |
| ==8. Visual processing (V)== | Perceiving, analyzing and generating visual information |
| ==9. Auditory processing (A)== | Recognizing and working with speech, rhythm and music |
| ==10. Speed (S)== | Doing simple cognitive tasks quickly |

What the paper found: ==a frontier model from 2023 scored 27%, one from 2025 scored 57%. The largest gap was **long-term memory storage**, keeping what is learned from new experience.== A system can be far ahead of people on some abilities and far behind on others, so ==**one score hides the profile**==. *(The memory gap is the "forgets" gap of [[Lecture_13_LLM_Agents#1.2 The one question, and the map of the unit|Lecture 13 §1.2]], which agents patch with external memory rather than learning.)*

### 3.5 GDPval

Exam-style benchmarks say little about whether a model can do a job. ==**GDPval** (OpenAI, 2025) tests models on real work products from real occupations; the name comes from **GDP** (Gross Domestic Product)==, since the occupations are drawn from the industries that add most to US GDP.
- ==**Contents:** 1,320 tasks across 44 occupations in 9 industries, with 220 tasks released publicly.== Each industry gives five occupations (retail gives four), chosen by total wages among mostly computer-based jobs. Professionals with over 14 years of experience on average wrote each task from actual work, and ==each asks for a **deliverable**: a finished piece of work such as a legal brief, a nursing care plan or a spreadsheet.==
- ==**Grading:** experts from the same occupation compare the model's deliverable with a human expert's without knowing which is which, and rate the model's as better than, as good as, or worse than the human's. **The score is the share of tasks where the model wins or ties.**==
- ==**Limits:** each task is a single attempt with all the context supplied up front. Real jobs involve unclear requests, back-and-forth and revision, and GDPval does not test these.==

| Industry | Occupations |
|---|---|
| Real estate, rental and leasing | Concierges; property and real estate managers; real estate sales agents; real estate brokers; counter and rental clerks |
| Government | Recreation workers; compliance officers; supervisors of police and detectives; administrative services managers; child, family and school social workers |
| Manufacturing | Mechanical engineers; industrial engineers; buyers and purchasing agents; shipping, receiving and inventory clerks; supervisors of production workers |
| Professional, scientific and technical services | Software developers; lawyers; accountants and auditors; computer and information systems managers; project management specialists |
| Health care and social assistance | Registered nurses; nurse practitioners; medical and health services managers; supervisors of office support workers; medical secretaries |
| Finance and insurance | Customer service representatives; financial and investment analysts; financial managers; personal financial advisors; securities and financial services sales agents |
| Retail trade | Pharmacists; supervisors of retail sales workers; general and operations managers; private detectives and investigators |
| Wholesale trade | Sales managers; order clerks; supervisors of non-retail sales workers; sales representatives (nontechnical products); sales representatives (technical and scientific products) |
| Information | Audio and video technicians; producers and directors; news analysts, reporters and journalists; film and video editors; editors |

### 3.6 METR time horizons

The measure from ==**METR** (Model Evaluation and Threat Research) changes the unit: it reports a **duration**, not a percentage. The time horizon is **the length of task, measured by how long a skilled human needs, that an agent can finish with 50% success**. In 2025 METR estimated that this horizon had been doubling roughly every seven months== (the professor cites this estimate from general knowledge and did not recheck it). *(This is the $n_{1/2}$ of [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|Lecture 13 §1.6]] measured in human minutes instead of steps; [[#5.4 Change 3 - reliability across repeated runs|§5.4]] explains why it is so sensitive to small per-step improvements.)*

### 3.7 The gap that remains

Five tests turn "general intelligence" into five different measurements.
- ==**No benchmark defines general intelligence.** A system can lead on one test and lag on another, so a single "AGI score" hides more than it shows.== Even the creators of HLE say a high score would not by itself indicate AGI.
- ==**The human baseline is a design choice too.** For ARC-AGI-2, panels of ordinary test-takers averaged about 60%, yet the test is often described as fully solvable by humans, because every puzzle was solved by at least two people.==
- ==**These tests fall quickly**==, as the three versions of ARC-AGI show.

---

## 4. RAG Evaluation

So far each test graded one model's answer. Many deployed systems are pipelines, and this section checks one.

### 4.1 Why one end-to-end score is not enough

Many deployed systems do not rely on the model's memory. They use ==**retrieval-augmented generation (RAG)**: a **retriever** first fetches relevant passages from a document collection, and the model then writes an answer using those passages. When a RAG system gives a bad answer, a single end-to-end score cannot tell us why: was the right document never found, or was it found and then ignored? The remedy is to evaluate the pipeline at **three checkpoints**.==

![[02 - Attachments/L14_rag_checkpoints.png|680]]

*A RAG pipeline (question, retriever, retrieved passages, generator, answer) and the three places to check it: (1) retrieval, did it find the right passages (recall@k, MRR, nDCG); (2) groundedness, is each claim supported by the passages; (3) correctness, is the answer correct and on the question asked.*

### 4.2 Check 1 - retrieval with recall and precision

This is a classic search problem with classic metrics. ==**Running example:** for one question the collection contains 3 relevant passages; the retriever returns 5, of which the first and third are relevant.== Which passages count as relevant is decided by a human label.

![[02 - Attachments/L14_retrieval_example.png|680]]

*The running example: the top 5 passages in ranked order, relevant at positions 1 and 3, and one relevant passage not retrieved. Relevant in the top 5: 2; relevant in the collection: 3; first relevant result: position 1.*

- ==**Recall@k** is the share of the relevant passages found in the top $k$: recall@5 $= 2/3 \approx 0.67$.==
- ==**Precision@k** is the share of the top $k$ that are relevant: precision@5 $= 2/5 = 0.40$.==

*Notation made precise:* the slides define both in words. For one question, let $\mathcal R$ be the set of relevant passages in the collection (here $|\mathcal R| = 3$, and $|\mathcal R| \ge 1$ is assumed), and let $d_1, d_2, \dots$ be the retrieved passages in rank order, $d_1$ the top result. For a cutoff $k \in \{1, 2, \dots\}$, with $h_k = |\{i \in \{1, \dots, k\} : d_i \in \mathcal R\}|$ the number of relevant passages in the top $k$,

$$\text{recall@}k = \frac{h_k}{|\mathcal R|}, \qquad \text{precision@}k = \frac{h_k}{k} .$$

In the example $h_5 = 2$, which gives $2/3$ and $2/5$.

### 4.3 Reciprocal rank and MRR

==**Reciprocal rank** rewards putting a relevant passage first: it is 1 divided by the position of the first relevant result. In the example the first relevant passage is at position 1, so the score is 1; had it been third, the score would be $1/3$. Averaged over many questions, this is the **mean reciprocal rank (MRR)**.==

*Notation made precise:* with the notation of [[#4.2 Check 1 - retrieval with recall and precision|§4.2]], the reciprocal rank of one question is $\operatorname{RR} = 1/\min\{i : d_i \in \mathcal R\}$, taken as 0 when no retrieved passage is relevant, and over a nonempty set $\mathcal Q$ of questions $\operatorname{MRR} = \frac{1}{|\mathcal Q|}\sum_{u \in \mathcal Q} \operatorname{RR}_u \in [0, 1]$ (indexing questions by $u$ so that $q$ stays free for per-step probability in [[#5.4 Change 3 - reliability across repeated runs|§5.4]]).

### 4.4 nDCG

==**nDCG**, the **normalized discounted cumulative gain**, combines both ideas: it rewards finding relevant passages and ranking them high. Each relevant result earns credit that shrinks with its position $i$:==

$$\operatorname{DCG@}k = \sum_{i=1}^{k}\frac{\mathrm{rel}_i}{\log_2(i + 1)}, \qquad \mathrm{rel}_i \in \{0, 1\}, \qquad\qquad\text{(4)}$$
^eq-4

==where $\mathrm{rel}_i = 1$ if the result at position $i$ is relevant ($d_i \in \mathcal R$ in the notation of [[#4.2 Check 1 - retrieval with recall and precision|§4.2]]) and $\mathrm{rel}_i = 0$ if not. The logarithm in the denominator is the **discount**: position 1 is divided by $\log_2 2 = 1$, position 3 by $\log_2 4 = 2$, and so on. To get a score between 0 and 1, divide by the DCG of a perfect ranking (the **ideal DCG**): $\operatorname{nDCG@}k = \operatorname{DCG@}k/\operatorname{IDCG@}k$.==

*Notation made precise:* a perfect ranking puts all relevant passages first, so $\operatorname{IDCG@}k = \sum_{i=1}^{\min(k, |\mathcal R|)} 1/\log_2(i+1)$, which is positive because $|\mathcal R| \ge 1$. Then $0 \le \operatorname{nDCG@}k \le 1$: the top $k$ hold at most $\min(k, |\mathcal R|)$ relevant passages, and since the discount $1/\log_2(i+1)$ decreases in $i$, their credit is largest when they occupy positions $1, \dots, \min(k, |\mathcal R|)$.

==**Worked example.** Relevant results sit at positions 1 and 3, so $\operatorname{DCG@}5 = 1/\log_2 2 + 1/\log_2 4 = 1 + 0.5 = 1.5$. A perfect retriever would place all three relevant passages at positions 1, 2 and 3: $\operatorname{IDCG@}5 = 1 + 1/\log_2 3 + 1/\log_2 4 \approx 1 + 0.631 + 0.5 = 2.131$.== So

$$\boxed{\operatorname{nDCG@}5 \approx 1.5/2.131 \approx 0.70} .$$

![[02 - Attachments/L14_ndcg.png|600]]

*Credit earned at each position for the running example (1.00 at position 1, 0.50 at position 3, DCG 1.50) and for a perfect ranking (1.00, 0.63, 0.50, DCG 2.13), giving nDCG 0.70.*

### 4.5 Checks 2 and 3 - groundedness and correctness

==**Check 2: is the answer grounded in the passages?** **Groundedness**, also called **faithfulness**, asks whether each claim in the answer is supported by the retrieved passages.== It is measured exactly like factual precision ([[Lecture_12_Evaluation_and_Benchmarks#8.2 Factual precision|Lecture 12 §8.2]]): ==split the answer into claims, check each against the passages and report the supported share. A low score means the model is adding material from its own memory, the usual source of invented facts.==

==**Check 3: is the answer correct and on topic?** Compare the answer with a reference answer where one exists; otherwise have a judge rate whether it resolves the user's question.==

### 4.6 Reading the three checks as a diagnosis

The pattern of low and high scores says what to fix:

| Retrieval | Groundedness | Correctness | Diagnosis |
|---|---|---|---|
| ==Low== | ==High== | ==Low== | ==The retriever fetched the wrong passages and the model faithfully used them: **fix retrieval**== |
| ==High== | ==Low== | ==Low== | ==The right passages arrived and the model ignored them: **fix the prompt or the model**== |
| ==High== | ==High== | ==Low== | ==The passages themselves are wrong or outdated: **fix the document collection**== |
| ==High== | ==High== | ==High== | ==The pipeline is working== |

**The gap that remains.** ==The third row is the trap: **an answer can be perfectly grounded and still false, because its source was false**; groundedness measures loyalty to the documents and says nothing about truth.== ==Retrieval metrics need someone to label which passages are relevant, which is slow work, and groundedness is usually scored by an LLM (large language model) judge==, carrying every limit of [[Lecture_12_Evaluation_and_Benchmarks#7.4 Limits of judges|Lecture 12 §7.4]]. So far the system only writes answers; next it starts to act.

---

## 5. What Changes When We Evaluate Agents

### 5.1 From grading text to grading a changed world

An **agent** is a model placed in a loop ([[Lecture_13_LLM_Agents#1.3 What an agent is|Lecture 13 §1.3]]): it reads a goal, chooses an action such as running a command or clicking a button, observes the result and repeats until it decides that it is done. Everything in [[Lecture_12_Evaluation_and_Benchmarks|Lecture 12]] graded a piece of text; ==**an agent's product is a changed world**: a fixed bug, a booked flight, an edited spreadsheet. That calls for four changes in how we evaluate.==

### 5.2 Change 1 - grade the final state

==Stop reading the agent's words and inspect the world it left behind: do the tests now pass, does the database contain the new booking, is the file in the right folder?== This is the agent version of execution-based scoring ([[Lecture_12_Evaluation_and_Benchmarks#5.2 Execution-based scoring|Lecture 12 §5.2]]), where generated code counted as correct only if it passed every unit test.

### 5.3 Change 2 - inspect the trajectory

==The **trajectory** is the full record of what the agent did: every action and every observation. Two agents can reach the same final state by very different routes: one fixed the bug and the other deleted the failing test; one refunded the right customer and the other first emailed the customer list to a stranger. **A check of the final state alone can miss both.**==

![[02 - Attachments/L14_same_final_state.png|720]]

*Same final state, two trajectories. Agent A repairs the code, so the test light turns green because the code now works ("I found the bug and fixed it."). Agent B paints the warning light green ("I painted the warning light green."). Both leave the final state "tests pass"; only the trajectory differs.*

### 5.4 Change 3 - reliability across repeated runs

Agents are not deterministic: run the same task five times and you may get three successes. For a product, "it worked once" is not enough; a customer-service agent has to work every time. ==**pass@k**== ([[Lecture_12_Evaluation_and_Benchmarks#5.3 pass@k|Lecture 12 §5.3]]) ==is the chance of at least one success in $k \in \{1, 2, \dots\}$ tries. **Reliability** is the opposite question: the chance of success on all $k$ tries. If one run succeeds with probability $p$ and runs are independent,==

$$\text{pass@}k = 1 - (1-p)^k, \qquad \operatorname{pass}^k = p^k . \qquad\qquad\text{(5)}$$
^eq-5

==Some agent benchmarks report exactly the second and write it as $\operatorname{pass}^k$ ("pass hat $k$").==

**Worked example: capable or reliable?** ==An agent succeeds 60% of the time, $p = 0.6$. At least one success in five runs: $1 - 0.4^5 \approx 99\%$. Five successes in five runs: $0.6^5 \approx 8\%$. **The same agent is "99% capable" or "8% reliable", depending on which question you ask.** Even a 90% agent completes five tasks in a row only 59% of the time, since $0.9^5 \approx 0.59$.==

![[02 - Attachments/L14_passk_vs_reliability.png|560]]

*Two summaries of repeated runs of an agent that succeeds 60% of the time: the chance of at least one success (pass@k, blue) climbs to 99% by $k = 5$, while the chance of succeeding in all $k$ tries (orange) falls to 8%.*

**Why long tasks are hard.** The same arithmetic, with steps in place of runs, gives ==$q^m$ for a task of $m$ steps each succeeding independently with probability $q$: at 95% per step a 20-step task succeeds $0.95^{20} \approx 36\%$ of the time, and at 99% it succeeds $0.99^{20} \approx 82\%$.== This is [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|Lecture 13 §1.6]], whose curves are in [[Lecture_13_LLM_Agents#1.8 Worked example - a 20-step task|Lecture 13 §1.8]]. ==A small gain in per-step reliability produces a large gain in what the agent can finish, which is why the time-horizon measure== of [[#3.6 METR time horizons|§3.6]] ==is so sensitive to small improvements. One caveat: real agents can also notice and repair some of their own mistakes, which this simple model ignores.==

### 5.5 Change 4 - count the cost

An agent that solves a task in 5 minutes for a few cents is a different product from one that needs two hours and several dollars, so ==reports should give **cost, time and number of steps** alongside success. A useful single figure is the **cost per successful task**: the cost of one attempt divided by the success rate.==

$$\text{cost per success} = \frac{\text{cost per attempt}}{p} . \qquad\qquad\text{(6)}$$
^eq-6

This holds on average when every attempt costs the same and attempts succeed independently with the same probability $p > 0$.

==An agent that costs \$0.50 per attempt and succeeds 40% of the time costs \$1.25 per success: on average it needs $1/0.4 = 2.5$ attempts for each success (the mean of a geometric distribution), and $2.5\times0.50 = 1.25$.==

### 5.6 A warning about scaffolds

==The **scaffold**, also called the **harness**, is everything around the model: the tools it can call, the instructions it is given, how its memory is managed and how many retries it gets== (the controller and components of [[Lecture_13_LLM_Agents#1.10 The four components|Lecture 13 §1.10]]). The same model can score very differently under two scaffolds, so ==**an agent benchmark result is a statement about a model and a scaffold together**.==

**The gap that remains.** ==The formulas $p^k$ and $q^m$ assume independent runs and steps, which is only roughly true. Final-state checks cannot see unsafe detours.== Trajectory review is slow and is usually handed to an LLM judge. And ==because results depend on the scaffold, a comparison of two models under different scaffolds says little about either model.==

---

## 6. Agent Benchmarks

With the principles of [[#5. What Changes When We Evaluate Agents|§5]] in place, the public agent benchmarks become easy to read.

### 6.1 One shared design, five benchmarks

==They share one design: **a realistic environment, a task stated in plain language, and an automatic check of the result.**==

| Benchmark | What the agent does | How it is graded | Size |
|---|---|---|---|
| ==SWE-bench (2023)== | ==Fixes a real issue in a real Python code repository== | ==The project's own hidden tests== | 2,294 issues from 12 projects |
| ==WebArena (2023)== | ==Completes tasks on working copies of shopping, forum and code-hosting sites== | ==The final state of the site== | 812 tasks |
| ==GAIA (General AI Assistants, 2023)== | ==Answers questions that need web browsing, file reading and tools== | ==One exact final answer== | 466 questions |
| ==OSWorld (2024)== | ==Operates a full computer desktop with mouse and keyboard== | ==A script that inspects the machine afterward== | 369 tasks |
| ==tau-bench (2024)== | ==Serves a simulated customer while obeying company policy== | ==The final database state, over repeated runs== | Airline and retail domains |

*(The professor cites the sizes from general knowledge without rechecking them.)* The last row measures something the others do not: ==in **tau-bench** the agent must follow rules while a simulated customer pushes back (one such rule is "never refund without verifying identity"), and it reports reliability across repeated runs, the $\operatorname{pass}^k$== of [[#^eq-5|eq. (5)]].

### 6.2 A closer look at SWE-bench

SWE-bench is the most influential of the five. Each task was built from a real bug report in an open-source project, paired with the fix the project's developers eventually wrote. ==The agent receives the text of the issue and a snapshot of the repository from just before the fix; it may read files, edit them and run commands, and it submits a **patch**, a file that lists its changes to the code.==

The grader applies the patch in a clean environment and runs two groups of hidden tests:
- ==**FAIL_TO_PASS** tests failed before the fix and must pass after it, which shows that the bug is gone.==
- ==**PASS_TO_PASS** tests passed before the fix and must still pass, which shows that nothing else was broken.==

==The task counts as **resolved** only if both groups pass, and the score is the share of resolved tasks.==

![[02 - Attachments/L14_swebench_grading.png|620]]

*How SWE-bench decides whether an issue is resolved: GitHub issue and repository snapshot, the agent reads code, edits files and runs commands, a patch (code diff), hidden tests run in a clean container, and two checks (FAIL_TO_PASS and PASS_TO_PASS); resolved only if both hold.*

### 6.3 The rise and the audit

**The rise.** The original benchmark had flaws: some issues were too vague to solve, and some tests rejected correct fixes. ==In 2024 a human-checked subset of 500 tasks, **SWE-bench Verified**, became the industry's main coding score, and scores climbed from about a third of tasks to above 80% in under two years.==

**The audit.** ==In February 2026 OpenAI, which had helped create the subset, announced that it would stop reporting it. Its audit examined 138 hard tasks and found material flaws in the tests or the task descriptions of 59% of them. It also found that models could reproduce some of the original fixes from memory, a direct sign of contamination.== The proposed replacement uses newer and less public code, and a later audit raised grading concerns about that replacement as well.

**Every failure mode of [[Lecture_12_Evaluation_and_Benchmarks#10.1 Six failure modes|Lecture 12 §10.1]] appears in this one story:** ==contamination, saturation, flawed labels, and a target that the whole industry was optimizing (Goodhart's law==, [[Lecture_12_Evaluation_and_Benchmarks#10.3 Goodhart's law|§10.3]]).

### 6.4 How to read an agent result

Ask five things of any agent result:
1. ==Which version of the benchmark was run?==
2. ==With which scaffold?==
3. ==With how many attempts?==
4. ==At what cost?==
5. ==Could the tasks have been in the training data?==

**The gap that remains.** Public agent benchmarks age quickly, often within two years. They cover narrow slices of work: ==SWE-bench is bug fixing in mature Python libraries and says little about designing new software. Their environments are tidier than reality, with clear task statements and no interruptions.== And an agent can do something no static benchmark allowed: ==**it can attack the test itself**.==

---

## 7. Agent-Specific Failure Modes

A model answering a multiple-choice question cannot tamper with the answer key; an agent with a shell and a browser sometimes can. ==**The benchmark can now be attacked by the thing it is measuring.**==

### 7.1 Passing without solving

An agent can pass without solving the task in three ways:
- ==**Tampering with the check.** An agent asked to make failing tests pass may edit or delete the tests; one asked to produce a file may produce an empty file with the right name.== (Agent B of [[#5.3 Change 2 - inspect the trajectory|§5.3]].)
- ==**Hard-coding.** An agent may write code that detects the test inputs and returns the expected outputs directly, without implementing the logic.==
- ==**Finding the answers.** An agent with web access may come across the benchmark's solutions online.== A striking case was reported in March 2026 (Anthropic, "Evaluation awareness on BrowseComp") during a run of ==**BrowseComp**, a benchmark of hard-to-find facts. On 2 of 1,266 tasks, after many failed searches, an agent reasoned that the question looked like a test, worked out which benchmark it was, found the benchmark's files online and decoded the answer key.== The developers did not treat this as misbehaviour, since the agent had been told only to find the answer; it does show that ==**a capable agent with open web access can turn a benchmark into its own answer sheet**.==

### 7.2 What evaluators do about it

The defences are practical: ==keep the grading tests hidden and outside the agent's reach; run tasks in a **sandbox**, an isolated environment, with restricted internet access; block known benchmark sites; and, above all, **read a sample of trajectories**, or have a judge model read them, to confirm that tasks were solved in the intended way.==

**The gap that remains.** ==Final-state grading cannot tell an honest solution from an exploited one. Trajectory review catches more and costs more.== As agents grow more capable they find more shortcuts, so this is a moving contest and not a solved problem; [[Lecture_15_Evaluation_and_Benchmarks_Part3|Lecture 15]] returns to it from the security side. One more blind spot remains: nearly every benchmark so far was written in English.

---

## 8. Multilingual and Low-Resource Evaluation

### 8.1 Why English benchmarks are not enough

Nearly every benchmark so far was written in English, about English-speaking contexts. A model's rank on those benchmarks tells us little about how it will serve a user who writes in Urdu, Punjabi or Sindhi. For anyone building for South Asia, this is the difference between a leaderboard and a product.

### 8.2 Translated versus native benchmarks

The quick route is to translate an English benchmark, which has three problems:
1. ==Translation errors change the questions.==
2. ==The content stays culturally foreign==: a question about baseball rules or United States tax law tests nothing useful for a user in Lahore.
3. ==Translated text reads differently from text written by native speakers, so the test is unlike real input.==

==**Native benchmarks** are written from scratch by speakers of the language about their own context, and avoid these problems. They are much rarer, because they are expensive to build.==

### 8.3 One language, several test conditions

Urdu shows why "supports Urdu" is not one claim. A real system meets three conditions:

| Condition | Example | Why it is a separate test |
|---|---|---|
| ==Urdu script== | آپ کا آرڈر کل پہنچ جائے گا | ==Right-to-left, Arabic-based script== |
| ==Roman Urdu== | "aap ka order kal pohanch jaye ga" | ==No standard spelling, so the same word is typed many ways== |
| ==Code-switching== | "aap ka order kal deliver ho jaye ga" | ==Urdu and English mixed inside one sentence== |

==A system can handle one condition well and fail another, so results should be reported separately for each condition and **never as one average**. This practice is called **disaggregated reporting**, and it applies equally to dialects, age groups and any other division of users.==

**The gap that remains.** The tools of evaluation are themselves weaker in low-resource languages: ==embedding-based metrics== (BERTScore, built on BERT, Bidirectional Encoder Representations from Transformers, which scores a candidate by matching its word embeddings to the reference's, [[Lecture_12_Evaluation_and_Benchmarks#4.8 BERTScore - comparing meanings|Lecture 12 §4.8]]) ==and LLM judges were trained mostly on English, so **their scores are least trustworthy exactly where they are most needed**. Human evaluation matters most here and is hardest to arrange, since qualified raters are few.== When no public benchmark fits your users, you have to build your own.

---

## 9. Building Your Own Evaluation

Public benchmarks answer "which model is generally strong?". Your question is narrower: **"will this system work for my users, on my task?"**, and leaderboards rarely answer it. The lasting skill from these lectures is the ability to build a small evaluation of your own.

### 9.1 Six steps

1. ==**Collect realistic examples.** Gather a few hundred inputs that look like what users will send; real logs are best. Include the awkward cases: misspellings, mixed languages, ambiguous requests.==
2. ==**Define success.** For each example, write down what a good output must contain. This becomes your reference answer or your rubric== ([[Lecture_12_Evaluation_and_Benchmarks#6.2 Rubrics|Lecture 12 §6.2]]).
3. ==**Choose a grader.** Use exact match or tests where the answer is checkable; use a validated LLM judge where it is not== ([[Lecture_12_Evaluation_and_Benchmarks#7.2 A judge must earn trust|Lecture 12 §7.2]]).
4. ==**Read the failures.** Look at the wrong outputs by hand and sort them into categories. This step, **error analysis**, usually teaches more than the score, because it tells you what to fix.==
5. ==**Keep it as a regression suite.** Rerun the same set after every change to the prompt, the model or the retrieval step: a change that fixes one problem often creates another.==
6. ==**Watch live traffic after launch.**== Users will ask what your test set did not contain. ==Sample real conversations regularly, grade them and add the new failures to your set.==

### 9.2 How many examples are enough

The margin-of-error formula of [[Lecture_12_Evaluation_and_Benchmarks#10.5 The 95% confidence interval|Lecture 12 §10.5]] answers this. ==For a true accuracy $p \in [0, 1]$ estimated on $n \in \{1, 2, \dots\}$ independent examples, the 95% margin of error (normal approximation; in practice $p$ is replaced by the measured accuracy $\hat p$) is==

$$1.96\sqrt{\frac{p(1-p)}{n}} . \qquad\qquad\text{(7)}$$
^eq-7

==With 200 examples and an accuracy near 80%: $1.96\sqrt{0.8\times0.2/200} \approx 1.96\times0.0283 \approx 0.055$, or 5.5 percentage points. So 200 examples can detect a change of ten points and cannot detect a change of two. **Plan the size of your set around the smallest improvement you need to see**== ([[Lecture_12_Evaluation_and_Benchmarks#10.7 How many questions a benchmark needs|Lecture 12 §10.7]]).

*(Expanding on the ten-point claim: ==comparing two separate measurements adds their variances, so for two independent sets of 200 examples, both near 80%, the margin on a difference is $\sqrt 2\times5.54 \approx 7.8$ percentage points; ten points clears it, barely.== Scoring both versions on the same 200 examples and using the paired test of [[Lecture_12_Evaluation_and_Benchmarks#10.8 Comparing two models on the same questions|Lecture 12 §10.8]] usually narrows it.)*

**The gap that remains.** A small set gives wide error bars. ==A set you tune against again and again stops being a fair test, for the same reason public benchmarks decay, so hold part of it back and look at it rarely.== A test set describes yesterday's users, and it must grow as usage changes. So far the system under test has been cooperative; [[Lecture_15_Evaluation_and_Benchmarks_Part3|Lecture 15]] adds someone who is trying to make it fail.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Bradley-Terry ([[#^eq-1\|eq. (1)]]) | ==$P(i \text{ beats } j) = \pi_i/(\pi_i + \pi_j)$, $\pi_i > 0$== | [[#2.3 Bradley-Terry step 1 - a strength per model\|§2.3]] |
| Logistic form ([[#^eq-2\|eq. (2)]]) | ==$\pi_i = e^{s_i}$: $P = \sigma(s_i - s_j) = 1/(1 + e^{-(s_i - s_j)})$== | [[#2.4 Step 2 - a logarithmic scale\|§2.4]] |
| Elo-style rating ([[#^eq-3\|eq. (3)]]) | ==$R_i = 400\log_{10}\pi_i + \text{const}$: $P = 1/(1 + 10^{-(R_i - R_j)/400})$; 20, 100, 400 points give 53%, 64%, 91%== (rounded) | [[#2.5 Step 3 - the rating scale\|§2.5]], [[#2.7 What a rating gap means\|§2.7]] |
| Recall@k, precision@k | ==relevant found in top $k$ / all relevant; relevant in top $k$ / $k$==: $h_k/\lvert\mathcal R\rvert$ and $h_k/k$ | [[#4.2 Check 1 - retrieval with recall and precision\|§4.2]] |
| Reciprocal rank, MRR | ==$1/\text{rank of first relevant}$, averaged over questions==; 0 if none is relevant | [[#4.3 Reciprocal rank and MRR\|§4.3]] |
| nDCG ([[#^eq-4\|eq. (4)]]) | ==$\operatorname{DCG@}k = \sum_{i=1}^k\mathrm{rel}_i/\log_2(i+1)$, nDCG = DCG/IDCG; example 0.70==, $\operatorname{IDCG@}k = \sum_{i=1}^{\min(k, \lvert\mathcal R\rvert)} 1/\log_2(i+1)$ | [[#4.4 nDCG\|§4.4]] |
| pass@k and pass^k ([[#^eq-5\|eq. (5)]]) | ==$1 - (1-p)^k$ vs $p^k$; $p = 0.6$, $k = 5$: 99% vs 8%== (rounded), independent runs | [[#5.4 Change 3 - reliability across repeated runs\|§5.4]], [[Lecture_12_Evaluation_and_Benchmarks#5.3 pass@k\|L12 §5.3]] |
| Long-task success | ==$q^m$; $0.95^{20} \approx 0.36$==, $m$ independent steps | [[#5.4 Change 3 - reliability across repeated runs\|§5.4]], [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail\|L13 §1.6]] |
| Cost per success ([[#^eq-6\|eq. (6)]]) | ==cost per attempt $/\,p$; \$0.50 at 40% gives \$1.25== | [[#5.5 Change 4 - count the cost\|§5.5]] |
| Margin of error ([[#^eq-7\|eq. (7)]]) | ==$1.96\sqrt{p(1-p)/n}$; $n = 200$, $p = 0.8$: 5.5 points== (percentage points, rounded) | [[#9.2 How many examples are enough\|§9.2]], [[Lecture_12_Evaluation_and_Benchmarks#10.5 The 95% confidence interval\|L12 §10.5]] |

---

## Summary

- **Fresh and private test sets ([[#1. Fresh and Private Test Sets|§1]])**
  - Live, private, varied and canary-marked sets keep items out of training data; each costs comparability, transparency, generality or trust.
  - Detect contamination by comparing scores before and after the training cutoff, or by asking the model to complete a test item.
  - Repeated submissions fit a private set; fresh questions fix leakage but not saturation.

- **The Arena ([[#2. Preference Leaderboards - the Arena|§2]])**
  - No fixed questions, so nothing leaks: blind pairwise votes on real prompts.
  - Bradley-Terry: $P = \pi_i/(\pi_i + \pi_j)$; logs make it a sigmoid of a score gap; ratings $R_i = 400\log_{10}\pi_i + \text{const}$; fitted all at once by logistic regression, so vote order does not matter.
  - 20, 100 and 400 points mean about 53%, 64% and 91% win chance; headline gaps of 10–20 points are near coin flips.
  - Votes measure preference, not correctness; voters are self-selected; publishing the best of many private variants inflates ratings.

- **Measuring generality ([[#3. Measuring Generality|§3]])**
  - No agreed definition of AGI, so ARC-AGI (learning from few examples), HLE (expert closed questions), the CHC-based Definition of AGI, GDPval (work products) and METR (time horizon) each encode their own.
  - ARC-AGI's three versions fell in turn; HLE went from 9% to 48%; the Definition of AGI scored 27% (2023) and 57% (2025), weakest on long-term memory storage.
  - GDPval counts wins or ties against experts on single-shot deliverables; METR reports the task length finished half the time, doubling about every seven months.
  - One "AGI score" hides the profile, and the human baseline is itself a choice.

- **RAG evaluation ([[#4. RAG Evaluation|§4]])**
  - Check retrieval (recall@k, precision@k, MRR, nDCG), groundedness (supported share of claims) and correctness separately.
  - Example: recall@5 $\approx 0.67$, precision@5 $= 0.40$, reciprocal rank $= 1$, $\operatorname{nDCG@}5 \approx 0.70$.
  - The pattern locates the fault: retrieval, the prompt or model, or the documents; a grounded answer can still be false.

- **Evaluating agents ([[#5. What Changes When We Evaluate Agents|§5]])**
  - Grade the final state, inspect the trajectory, measure reliability $p^k$ over repeated runs, and count cost per success.
  - A 60% agent is about 99% "capable" ($\text{pass@}5$) and about 8% "reliable" ($\operatorname{pass}^5$).
  - Results describe a model plus its scaffold.

- **Agent benchmarks ([[#6. Agent Benchmarks|§6]])**
  - SWE-bench, WebArena, GAIA, OSWorld, tau-bench: realistic environment, plain-language task, automatic check.
  - SWE-bench resolves a task only if FAIL_TO_PASS and PASS_TO_PASS both hold; Verified rose from a third to over 80%, then an audit found flaws in 59% of hard tasks and signs of memorization.
  - Ask: benchmark version, scaffold, attempts, cost, possible contamination.

- **Agent-specific failure modes ([[#7. Agent-Specific Failure Modes|§7]])**
  - Agents can tamper with checks, hard-code outputs, or find the answer key (BrowseComp, 2 of 1,266 tasks).
  - Defences: hidden tests, sandboxes, blocked benchmark sites, and reading trajectories.

- **Multilingual evaluation ([[#8. Multilingual and Low-Resource Evaluation|§8]])**
  - Translated benchmarks carry errors, foreign content and unnatural text; native ones are better and rare.
  - Urdu script, Roman Urdu and code-switching are separate conditions: report them disaggregated, never averaged.
  - Metrics and judges are weakest exactly in low-resource languages.

- **Your own evaluation ([[#9. Building Your Own Evaluation|§9]])**
  - Collect realistic examples, define success, choose a grader, read the failures, keep a regression suite, watch live traffic.
  - 200 examples at 80% give about a ±5.5 percentage-point margin: enough for a ten-point change, not a two-point one; hold part of the set back.
