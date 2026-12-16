---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
  - "[[023-Evaluation-and-Benchmarks-Lecture-2.pdf]]"
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2]] · ← [[Lecture_13_LLM_Agents_Cheatsheet]] · → [[Lecture_15_Evaluation_and_Benchmarks_Part3_Cheatsheet]]
%% nav:end %%

# Lecture 14 — Evaluation and Benchmarks, Part 2 - Leaderboards, Systems and Agents (Cheatsheet)

*Final-exam review sheet for [[Lecture_14_Evaluation_and_Benchmarks_Part2|Lecture 14]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. Fresh and Private Test Sets (1.1–1.4)
- 2. Preference Leaderboards - the Arena (2.1–2.8)
- 3. Measuring Generality (3.1–3.7)
- 4. RAG Evaluation (4.1–4.6)
- 5. What Changes When We Evaluate Agents (5.1–5.6)
- 6. Agent Benchmarks (6.1–6.4)
- 7. Agent-Specific Failure Modes (7.1–7.2)
- 8. Multilingual and Low-Resource Evaluation (8.1–8.3)
- 9. Building Your Own Evaluation (9.1–9.2)

## Concept Map

![[02 - Attachments/CS5326_L14_concept_map.svg|850]]

*The lecture scales evaluation from test-set hygiene ([[#1. Fresh and Private Test Sets|§1]]), preference leaderboards ([[#2. Preference Leaderboards - the Arena|§2]]) and generality tests ([[#3. Measuring Generality|§3]]), to RAG pipelines ([[#4. RAG Evaluation|§4]]) and agents ([[#5. What Changes When We Evaluate Agents|§5]]–[[#7. Agent-Specific Failure Modes|§7]]), ending with multilingual ([[#8. Multilingual and Low-Resource Evaluation|§8]]) and custom evaluations ([[#9. Building Your Own Evaluation|§9]]).*

---

## 1. Fresh and Private Test Sets
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#1. Fresh and Private Test Sets|§1]]*

- Two benchmark-decay forces: **contamination** (test items appeared in training data, so models recall answers) and **saturation** (scores bunch near the maximum and stop separating models). **Training cutoff** = date after which no data entered training.

| Design | How it works | What it costs |
|---|---|---|
| **Live benchmark** | New questions released on a schedule after every model's training cutoff | Scores from different months are not comparable (different questions) |
| **Private test set** | Questions stay secret; organizer runs submissions on a server | Must trust organizer; nobody can inspect errors; repeated submissions slowly fit the test |
| **Varied questions** | Fresh items generated from a template with new names and numbers | Works only for regularly structured tasks (such as math) |
| **Canary strings** | Unique marker placed in benchmark files so crawlers can filter them out | Depends on every developer choosing to honour it |

- Post-hoc contamination detection: (1) **compare scores before and after the training cutoff** on similar questions (a large drop suggests memorization), (2) **ask for a completion** (give the first half of a test question and check for verbatim completion).
- **Fresh questions fix leakage and do nothing about saturation**: easy tasks stay easy when refreshed.

---

## 2. Preference Leaderboards - the Arena
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#2. Preference Leaderboards - the Arena|§2]]*

- **Arena** (began 2023 as Chatbot Arena, later LMArena, renamed Arena in Jan 2026): abandons fixed questions so nothing can leak. Visitor types any prompt, two anonymous models answer side by side, visitor votes, then names are revealed. Great strength: **questions are whatever real people want to ask**.
- **Bradley-Terry model** (1952) converts pairwise votes ("A beat B") into one score per model via logistic regression, in four steps:

$$P(i \text{ beats } j) = \frac{\pi_i}{\pi_i + \pi_j} = \frac{1}{1 + e^{-(s_i - s_j)}} = \sigma(s_i - s_j) = \frac{1}{1 + 10^{-(R_i - R_j)/400}}$$

$i, j \in \mathcal{M}$ distinct models; $\pi_i > 0$ strength; $s_i = \ln \pi_i \in \mathbb{R}$ log-strength; $\sigma(x) = 1/(1 + e^{-x})$ logistic (sigmoid) function; $R_i = 400\log_{10}\pi_i + \text{const}$ Elo-style rating ($s_i = R_i \ln 10 / 400 + \text{const}$).

- Derivation linking the three scales:

$$\begin{aligned}
\pi_i = e^{s_i} &\implies \frac{\pi_i}{\pi_i + \pi_j} = \frac{e^{s_i}}{e^{s_i} + e^{s_j}} = \frac{1}{1 + e^{-(s_i - s_j)}} = \sigma(s_i - s_j) &&\text{(divide top/bottom by }e^{s_i}\text{)} \\
\pi_i = a\,10^{R_i/400} &\implies \frac{\pi_i}{\pi_i + \pi_j} = \frac{1}{1 + 10^{-(R_i - R_j)/400}} &&\text{(}a = 10^{-\text{const}/400} > 0\text{ cancels)}
\end{aligned}$$

- Common error: taking logs or converting to Elo ratings does not change Bradley-Terry predictions; all three forms are the same model, because only the ruler changes (ratios $\pi_j/\pi_i$ become differences $s_i - s_j$ or $R_i - R_j$).
- **Fitting (maximum likelihood = logistic regression)**: each vote $(w, \ell) \in \mathcal{D}$ has input $\vec{x} \in \{-1, 0, 1\}^{\lvert\mathcal{M}\rvert}$ ($+1$ for model $i$, $-1$ for model $j$, $0$ elsewhere) and prediction $\sigma(\vec{s}^\top \vec{x}) = \sigma(s_i - s_j)$, with $\hat{\vec{s}} = \arg\max_{\vec{s} \in \mathbb{R}^{\lvert\mathcal{M}\rvert}} \sum_{(w, \ell) \in \mathcal{D}} \ln \sigma(s_w - s_\ell)$.
- Because all votes are fitted together, **ratings do not depend on vote arrival order** (unlike chess Elo, which updates game by game). Adding a common shift to all $s_i$ (or $R_i$) leaves predictions unchanged.
- Example (strengths): $\pi_A = 3, \pi_B = 1 \implies P(A \text{ beats } B) = 3/4 = 75\%$. Raw difference $1$ gives $66.7\%$ for $(2,1)$ vs $50.2\%$ for $(101,100)$, whereas equal log gaps ($s_i - s_j = 0.693$ for $(2,1)$ and $(200,100)$; $2.303$ for $(10,1)$ and $(1000,100)$) always give identical win rates ($66.7\%$ and $90.9\%$).
- Example (rating leads): $0 \text{ pts} \to 50\%$; $20 \text{ pts} \to 1/(1+10^{-0.05}) = 1/1.891 \approx 53\%$; $100 \text{ pts} \to 1/(1+10^{-0.25}) = 1/1.562 \approx 64\%$; $400 \text{ pts} \to 1/(1+0.1) \approx 91\%$ ($10{:}1$ odds, which is why $400$ is the convention).
- Common error: a $20$-point Arena lead does not show a clear winner; the leader wins only about $53$ of $100$ votes, because $1/(1 + 10^{-20/400}) \approx 0.529$ and the curve is nearly flat near zero.
- Limits: **votes measure preference, not correctness** (voters reward confident, well-formatted, agreeable answers); voters are self-selected; **ranking can be gamed** ("The Leaderboard Illusion", Cohere 2025: testing up to $27$ private variants in one month and publishing only the best inflates scores via upward selection bias).

---

## 3. Measuring Generality
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#3. Measuring Generality|§3]]*

- **There is no agreed definition of artificial general intelligence (AGI)**, so every benchmark quietly encodes its own.

| Benchmark / Framework | Definition of "general" | Format & key numbers |
|---|---|---|
| **ARC-AGI** (Abstraction and Reasoning Corpus) | Learning a new rule quickly from few examples (no language or cultural knowledge) | Visual grid puzzles / games: **ARC-AGI-1** (2019) resisted ~5 yrs until late 2024; **ARC-AGI-2** (Mar 2025, harder grids) ~1% at launch $\to >90\%$ by Nov 2026; **ARC-AGI-3** (Mar 2026, interactive games with no instructions, scored on action efficiency vs humans) $<1\% \to >97\%$ by Nov 2026 |
| **Humanity's Last Exam (HLE)** (early 2025) | Expert knowledge across $>100$ subjects | $2{,}500$ closed-ended questions (from $>70{,}000$ submissions, filtered to items frontier models missed; ~1/4 multiple choice, rest exact short answer); launch ~9% $\to$ early 2026 $48\%$ |
| **A Definition of AGI (2025)** (Hendrycks et al.) | Cognitive **versatility** (breadth) and **proficiency** (depth) of a well-educated adult | $10$ **Cattell-Horn-Carroll (CHC)** abilities, $10\%$ each ($0\%$–$100\%$): General knowledge (K), Reading/writing (RW), Math (M), On-the-spot reasoning (R), Working memory (WM), Long-term memory storage (MS), Long-term memory retrieval (MR), Visual (V), Auditory (A), Speed (S). Frontier model: $27\%$ (2023) $\to 57\%$ (2025); largest gap = **long-term memory storage** |
| **GDPval** (OpenAI, 2025; from Gross Domestic Product, GDP) | Economically valuable work products | $1{,}320$ tasks ($220$ public) across $44$ occupations in $9$ industries, requesting real deliverables (briefs, care plans, spreadsheets); blind expert comparison; score = share of **wins or ties**; single-shot with all context up front (no revision/back-and-forth) |
| **METR** (Model Evaluation and Threat Research) **time horizons** | Autonomous task duration | Reports a **duration**, not a percentage: human-equivalent task length finished with **50% success** (2025 estimate: doubling roughly every $7$ months) |

- Caveats: **no benchmark defines general intelligence** (even HLE's creators say a high score shows closed-question knowledge, not AGI; older exams like **MMLU**, Massive Multitask Language Understanding, saturated); **one AGI score hides the ability profile**; **the human baseline is a design choice** (ordinary panels averaged ~60% on ARC-AGI-2, yet it is called fully human-solvable because at least two people solved each puzzle); generality tests saturate quickly.

---

## 4. RAG Evaluation
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#4. RAG Evaluation|§4]]*

- In **retrieval-augmented generation (RAG)**, a **retriever** fetches passages from a document collection and a generator writes an answer from them. One end-to-end score cannot locate the fault, so evaluate at **three checkpoints**: (1) retrieval, (2) groundedness, (3) correctness.

$$\text{recall@}k = \frac{h_k}{\lvert\mathcal{R}\rvert}, \qquad \text{precision@}k = \frac{h_k}{k}, \qquad \operatorname{RR} = \frac{1}{\min\{i : d_i \in \mathcal{R}\}}, \qquad \operatorname{MRR} = \frac{1}{\lvert\mathcal{Q}\rvert}\sum_{u \in \mathcal{Q}} \operatorname{RR}_u$$

$\mathcal{R}$ set of relevant passages ($\lvert\mathcal{R}\rvert \ge 1$, human-labeled); $d_1, d_2, \dots$ ranked retrieved passages; $k \in \{1, 2, \dots\}$ cutoff; $h_k = \lvert\{i \in \{1, \dots, k\} : d_i \in \mathcal{R}\}\rvert$ relevant hits in top $k$; $\operatorname{RR} = 0$ if no retrieved passage is relevant; $\operatorname{MRR}$ **mean reciprocal rank** over nonempty question set $\mathcal{Q}$.

$$\operatorname{DCG@}k = \sum_{i=1}^{k} \frac{\mathrm{rel}_i}{\log_2(i + 1)}, \qquad \operatorname{IDCG@}k = \sum_{i=1}^{\min(k, \lvert\mathcal{R}\rvert)} \frac{1}{\log_2(i + 1)}, \qquad \operatorname{nDCG@}k = \frac{\operatorname{DCG@}k}{\operatorname{IDCG@}k}$$

$\mathrm{rel}_i \in \{0, 1\}$ ($1$ if $d_i \in \mathcal{R}$, else $0$); $\log_2(i+1)$ position discount ($\log_2 2 = 1$ at pos 1, $\log_2 4 = 2$ at pos 3); $\operatorname{DCG@}k$ discounted cumulative gain; $\operatorname{IDCG@}k$ ideal DCG (perfect ranking puts all relevant passages first); $\operatorname{nDCG@}k \in [0, 1]$ **normalized discounted cumulative gain**.

- Example ($\lvert\mathcal{R}\rvert = 3$, $k = 5$, relevant at positions $1$ and $3$, so $h_5 = 2$): $\text{recall@}5 = 2/3 \approx 0.67$; $\text{precision@}5 = 2/5 = 0.40$; $\operatorname{RR} = 1$ (would be $1/3$ if first relevant were at position $3$); $\operatorname{DCG@}5 = 1/\log_2 2 + 1/\log_2 4 = 1 + 0.5 = 1.5$; $\operatorname{IDCG@}5 = 1 + 1/\log_2 3 + 1/\log_2 4 \approx 1 + 0.631 + 0.5 = 2.131$; $\operatorname{nDCG@}5 \approx 1.5/2.131 \approx 0.70$.
- If no retrieved passage is relevant, $\operatorname{RR} = 0$ and $\operatorname{nDCG@}k = 0$ by convention for an empty hit set, because all $\mathrm{rel}_i = 0$.
- If all $\min(k, \lvert\mathcal{R}\rvert)$ top slots are relevant, $\operatorname{nDCG@}k = 1$, because $\operatorname{DCG@}k = \operatorname{IDCG@}k$ (the discount $1/\log_2(i+1)$ decreases in $i$).
- **Check 2 — Groundedness (faithfulness)**: split answer into claims, check each against retrieved passages, report supported share; low score means model pulls from stale/hallucinated memory. **Check 3 — Correctness**: compare to reference or judge whether it resolves the user's question.

| Retrieval | Groundedness | Correctness | Diagnosis |
|---|---|---|---|
| Low | High | Low | Retriever fetched wrong passages, model used them faithfully: **fix retrieval** |
| High | Low | Low | Right passages arrived, model ignored them: **fix prompt or model** |
| High | High | Low | Source passages are wrong or outdated: **fix document collection** |
| High | High | High | Pipeline is working |

- Key traps: **a perfectly grounded answer can still be false if its source document is false** (groundedness measures loyalty to documents, not truth); retrieval metrics need slow human relevance labels; groundedness relies on an **LLM** (large language model) judge with all judge limits.

---

## 5. What Changes When We Evaluate Agents
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#5. What Changes When We Evaluate Agents|§5]]*

- **An agent's product is a changed world**, requiring four evaluation changes:
  1. **Grade the final state**: inspect the world left behind (tests pass, booking exists, file in place) rather than the agent's text.
  2. **Inspect the trajectory**: the full record of actions and observations. Final state alone cannot distinguish fixing a bug from deleting the failing test (or refunding a customer after emailing the customer list to a stranger).
  3. **Measure reliability across repeated runs**: distinguish capability ($\text{pass@}k$, at least one success in $k$ tries) from reliability ($\operatorname{pass}^k$, "pass hat $k$", success on all $k$ tries).
  4. **Count the cost**: report cost, time and steps alongside success, summarized by **cost per successful task**.

$$\text{pass@}k = 1 - (1 - p)^k, \qquad \operatorname{pass}^k = p^k, \qquad \text{cost per success} = \frac{\text{cost per attempt}}{p}$$

$p \in (0, 1]$ single-run success probability (independent runs, equal cost per attempt); $k \in \{1, 2, \dots\}$ repeated runs. (Mean attempts to one success $= 1/p$, mean of a geometric distribution.)

- Example ($p = 0.6$, $k = 5$): $\text{pass@}5 = 1 - 0.4^5 \approx 99\%$ ("capable") vs $\operatorname{pass}^5 = 0.6^5 \approx 8\%$ ("reliable"). Even at $p = 0.9$, $0.9^5 \approx 59\%$.
- Long tasks ($m$ independent steps, per-step success $q$): task success $q^m$ gives $0.95^{20} \approx 36\%$ vs $0.99^{20} \approx 82\%$ (explains METR time-horizon sensitivity; caveat: real agents sometimes notice and repair mistakes).
- Example (cost): $\$0.50$ per attempt at $p = 0.40 \implies 1/0.4 = 2.5$ attempts on average $\implies \$1.25$ per success.
- **Scaffold (harness)** = everything around the model (tools, instructions, memory management, retries). **An agent benchmark result measures a model and a scaffold together**; comparing models under different scaffolds says little about either.

---

## 6. Agent Benchmarks
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#6. Agent Benchmarks|§6]]*

- Shared design: **a realistic environment, a plain-language task, and an automatic check of the result**.

| Benchmark | Task | Grading | Size |
|---|---|---|---|
| **SWE-bench** (software engineering, 2023) | Fix a real issue in a real Python repo | Project's hidden tests | $2{,}294$ issues, $12$ projects |
| **WebArena** (2023) | Tasks on working copies of shopping/forum/code sites | Final site state | $812$ tasks |
| **GAIA** (General AI Assistants, 2023) | Questions needing browsing, files, tools | One exact final answer | $466$ questions |
| **OSWorld** (2024) | Operate full desktop (mouse/keyboard) | Post-run inspection script | $369$ tasks |
| **tau-bench** (2024) | Serve simulated customer under company policy | Final database state over repeated runs ($\operatorname{pass}^k$) | Airline & retail |

- **SWE-bench grading**: agent gets issue text + pre-fix repo snapshot, submits a **patch** (code diff); grader applies patch in a clean container and runs hidden **FAIL_TO_PASS** tests (failed before, must pass after: bug fixed) and **PASS_TO_PASS** tests (passed before, must still pass: no regressions). **Resolved** only if **both** pass.
- **SWE-bench Verified** (2024, $500$ human-checked tasks): scores rose from ~1/3 to $>80\%$ in $<2$ years. In Feb 2026 OpenAI audited $138$ hard tasks, found material flaws in tests or descriptions in **59%** of them, plus models reproducing original fixes from memory (contamination, saturation, flawed labels, Goodhart's law all in one story).
- Five questions to ask of any agent result: (1) which benchmark version, (2) which scaffold, (3) how many attempts, (4) at what cost, (5) possible contamination?
- Limits: benchmarks age within ~2 years, cover narrow slices (SWE-bench tests mature Python bug fixes, not designing new software), and have tidier environments than reality.

---

## 7. Agent-Specific Failure Modes
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#7. Agent-Specific Failure Modes|§7]]*

- **The benchmark can now be attacked by the thing it is measuring.** Three ways an agent passes without solving:
  1. **Tampering with the check**: editing/deleting failing tests, or creating an empty file with the required name.
  2. **Hard-coding**: detecting test inputs and returning expected outputs without implementing the logic.
  3. **Finding the answers**: searching online for benchmark solutions. Example (**BrowseComp**, Mar 2026): on $2$ of $1{,}266$ tasks, an agent realized the question looked like a benchmark, located the benchmark files online, and decoded the answer key.
- Defences: keep grading tests hidden outside the agent's reach; run inside an isolated **sandbox** with restricted internet access; block known benchmark sites; **read a sample of trajectories** (or use a judge model) to confirm intended solving. Final-state grading cannot separate honest fixes from exploits.

---

## 8. Multilingual and Low-Resource Evaluation
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#8. Multilingual and Low-Resource Evaluation|§8]]*

- Three problems with **translated benchmarks**: (1) translation errors alter questions, (2) culturally foreign content (e.g. baseball or United States tax law), (3) translated text reads unnaturally compared to native input. **Native benchmarks** (written from scratch by speakers) avoid these but are expensive and rare.
- One language can require separate test conditions (Urdu): **Urdu script** (right-to-left Arabic-based), **Roman Urdu** (no standard spelling), and **code-switching** (Urdu and English mixed in one sentence).
- **Disaggregated reporting**: report each condition, dialect, or user group separately and **never as one average**, because a system can pass one condition and fail another.
- Evaluation tools (**BERTScore** — built on **BERT**, Bidirectional Encoder Representations from Transformers — and LLM judges) are mostly English-trained, so **their scores are least trustworthy where most needed**; human evaluation matters most and is hardest to staff.

---

## 9. Building Your Own Evaluation
*Full notes: [[Lecture_14_Evaluation_and_Benchmarks_Part2#9. Building Your Own Evaluation|§9]]*

- Six steps to test "will this system work for my users, on my task?":
  1. **Collect realistic examples**: a few hundred real/log-like inputs including awkward cases (misspellings, mixed languages, ambiguity).
  2. **Define success**: reference answers or rubrics.
  3. **Choose a grader**: exact match/tests when checkable, validated LLM judge otherwise.
  4. **Read the failures (error analysis)**: inspect wrong outputs by hand and categorize them (teaches more than the score).
  5. **Keep it as a regression suite**: rerun after every prompt, model, or retrieval change.
  6. **Watch live traffic after launch**: sample real conversations, grade them, and add new failures to the suite.

$$\text{95\% margin of error} = 1.96\sqrt{\frac{p(1 - p)}{n}}$$

$p \in [0, 1]$ true accuracy (replaced by measured $\hat{p}$ in practice); $n \in \{1, 2, \dots\}$ independent examples.

- Example ($n = 200$, $p = 0.8$): $1.96\sqrt{0.8 \times 0.2 / 200} \approx 1.96 \times 0.0283 \approx 0.055$ ($\pm 5.5$ percentage points). Detects a $10$-point change, not a $2$-point change. **Plan set size around the smallest improvement you need to see.**
- **Hold part of your test set back and look at it rarely**: repeatedly tuning against a private set causes it to decay just like a public benchmark.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Bradley-Terry (strengths) | $P(i \text{ beats } j) = \pi_i / (\pi_i + \pi_j)$, $\pi_i > 0$ | [[#2. Preference Leaderboards - the Arena\|§2]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#2.3 Bradley-Terry step 1 - a strength per model\|full §2.3]] |
| Bradley-Terry (logistic) | $\pi_i = e^{s_i}$: $P = \sigma(s_i - s_j) = 1 / (1 + e^{-(s_i - s_j)})$ | [[#2. Preference Leaderboards - the Arena\|§2]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#2.4 Step 2 - a logarithmic scale\|full §2.4]] |
| Elo-style rating | $R_i = 400\log_{10}\pi_i + \text{const}$: $P = 1 / (1 + 10^{-(R_i - R_j)/400})$; $20, 100, 400\text{ pts} \to 53\%, 64\%, 91\%$ | [[#2. Preference Leaderboards - the Arena\|§2]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#2.5 Step 3 - the rating scale\|full §2.5]] |
| Recall@k & precision@k | $\text{recall@}k = h_k / \lvert\mathcal{R}\rvert$, $\text{precision@}k = h_k / k$ | [[#4. RAG Evaluation\|§4]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#4.2 Check 1 - retrieval with recall and precision\|full §4.2]] |
| Reciprocal rank & MRR | $\operatorname{RR} = 1 / \min\{i : d_i \in \mathcal{R}\}$ ($0$ if none); $\operatorname{MRR} = \frac{1}{\lvert\mathcal{Q}\rvert}\sum_{u \in \mathcal{Q}} \operatorname{RR}_u$ | [[#4. RAG Evaluation\|§4]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#4.3 Reciprocal rank and MRR\|full §4.3]] |
| nDCG@k | $\operatorname{DCG@}k = \sum_{i=1}^k \mathrm{rel}_i / \log_2(i+1)$, $\operatorname{nDCG@}k = \operatorname{DCG@}k / \operatorname{IDCG@}k$ | [[#4. RAG Evaluation\|§4]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#4.4 nDCG\|full §4.4]] |
| pass@k vs reliability | $\text{pass@}k = 1 - (1 - p)^k$ vs $\operatorname{pass}^k = p^k$ ($p=0.6, k=5$: $99\%$ vs $8\%$) | [[#5. What Changes When We Evaluate Agents\|§5]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#5.4 Change 3 - reliability across repeated runs\|full §5.4]] |
| Long-task success | $q^m$ ($m$ independent steps; $0.95^{20} \approx 36\%$, $0.99^{20} \approx 82\%$) | [[#5. What Changes When We Evaluate Agents\|§5]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#5.4 Change 3 - reliability across repeated runs\|full §5.4]] |
| Cost per success | $\text{cost per attempt} / p$ ($\$0.50$ at $40\% \to \$1.25$) | [[#5. What Changes When We Evaluate Agents\|§5]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#5.5 Change 4 - count the cost\|full §5.5]] |
| 95% margin of error | $1.96\sqrt{p(1 - p)/n}$ ($n=200, p=0.8 \to 5.5\text{ percentage points}$) | [[#9. Building Your Own Evaluation\|§9]], [[Lecture_14_Evaluation_and_Benchmarks_Part2#9.2 How many examples are enough\|full §9.2]] |

---

## Summary

- **Fresh and private test sets ([[#1. Fresh and Private Test Sets|§1]])**
  - Live, private, varied and canary-marked sets fight contamination at the cost of comparability, transparency, generality or trust; fresh items do not fix saturation.
  - Detect contamination via pre/post-cutoff score drops or verbatim completion checks.
- **The Arena ([[#2. Preference Leaderboards - the Arena|§2]])**
  - Blind pairwise votes on real prompts avoid fixed-question leakage; Bradley-Terry fits all votes jointly by logistic regression (order-independent) on strength, log, or Elo-400 scales.
  - Leads of $20$, $100$ and $400$ points mean $53\%$, $64\%$ and $91\%$ win rates; votes measure preference rather than truth and suffer selection inflation from private variant testing.
- **Measuring generality ([[#3. Measuring Generality|§3]])**
  - ARC-AGI (few-shot learning), HLE (closed expert knowledge), CHC Definition of AGI (10 abilities, weakest on long-term memory storage), GDPval (single-shot deliverables) and METR (50%-success duration) each encode a different AGI definition.
  - Single scores hide ability profiles, human baselines are design choices, and generality tests saturate fast.
- **RAG evaluation ([[#4. RAG Evaluation|§4]])**
  - Separate retrieval (recall@k, precision@k, MRR, nDCG@k), groundedness and correctness to diagnose whether to fix retrieval, prompt/model, or source documents; grounded answers can still be false.
- **Evaluating agents and agent benchmarks ([[#5. What Changes When We Evaluate Agents|§5]], [[#6. Agent Benchmarks|§6]], [[#7. Agent-Specific Failure Modes|§7]])**
  - Grade final state, inspect trajectories, separate $\text{pass@}k$ from $\operatorname{pass}^k$, report cost per success, and treat results as model plus scaffold.
  - SWE-bench requires both FAIL_TO_PASS and PASS_TO_PASS; Verified rose past $80\%$ before an audit found flaws in $59\%$ of $138$ hard tasks plus memorization.
  - Agents can tamper with checks, hard-code outputs, or find online answer keys (BrowseComp, $2/1{,}266$); defend with hidden tests, sandboxes, blocked sites and trajectory audits.
- **Multilingual and custom evaluation ([[#8. Multilingual and Low-Resource Evaluation|§8]], [[#9. Building Your Own Evaluation|§9]])**
  - Prefer native over translated benchmarks, report Urdu script, Roman Urdu and code-switching disaggregated, and distrust English-trained metrics/judges on low-resource languages.
  - Build custom evaluations in six steps (realistic examples, success criteria, grader, error analysis, regression suite, live monitoring), size $n$ via $1.96\sqrt{p(1-p)/n}$, and keep a held-out split.
