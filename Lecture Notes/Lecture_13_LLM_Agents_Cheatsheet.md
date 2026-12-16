---
type: cheatsheet
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
  - "[[009-LLM-Agents-Lecture-Slides-v3-part.pdf]]"
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[Lecture_13_LLM_Agents]] · ← [[Lecture_12_Evaluation_and_Benchmarks_Cheatsheet]] · → [[Lecture_14_Evaluation_and_Benchmarks_Part2_Cheatsheet]]
%% nav:end %%

# Lecture 13 — LLM Agents, Part 1 - The Loop, ReAct and Reflexion (Cheatsheet)

*Final-exam review sheet for [[Lecture_13_LLM_Agents|Lecture 13]]. Formulas, distinctions, edge cases and claims to correct only; the explanations and full derivations are in the full note, linked from every section.*

## Topic Inventory

- 1. The Agent Loop
  - 1.1–1.3 Gaps in chat, unit map, and what an agent is
  - 1.4–1.5 Chatbot, workflow or agent; four questions and six verdicts
  - 1.6–1.9 Compounding reliability, retries, worked example, and formula limits
  - 1.10–1.11 The four components and the remaining gap
- 2. ReAct and Reflexion
  - 2.1–2.4 Before ReAct, Thought–Action–Observation, controller loop, and K2 example
  - 2.5–2.6 Loop exits, status reporting, and step vs run vs attempt
  - 2.7 Context growth, quadratic token cost, and prompt caching
  - 2.8–2.9 Strengths and limits of ReAct, and Reflexion

## Concept Map

![[02 - Attachments/CS5326_L13_concept_map.svg|850]]

*The lecture moves sequentially from defining an agent, testing agency, pricing reliability and listing the four components ([[#1. The Agent Loop|§1]]) to writing one step with ReAct, computing quadratic token cost and fixing cross-attempt forgetting with Reflexion ([[#2. ReAct and Reflexion|§2]]).*

---

## 1. The Agent Loop
*Full notes: [[Lecture_13_LLM_Agents#1. The Agent Loop|§1]]*

- In chat, **the user is the loop** (writes prompt, judges answer, picks next step). Three gaps of pure-LLM (large language model) methods: cannot look things up (stale training memory), cannot change anything (user executes advice), never sees results (cannot correct course).
- An **agent** closes all three gaps: a **frozen model** (fixed weights, no retraining) running in a loop with feedback:
  1. Model chooses an action.
  2. **Controller** (ordinary program outside the model) executes it in the **environment** (files, databases, websites, other programs).
  3. Result returns as text.
  4. Model reads it and chooses again until the goal is met or a limit is reached.
- Unit map (each addition fixes one failure): 1A loop ("answers only once"), 1B tools (function calling, MCP; "cannot act"), 2A memory (RAG, MemGPT; "forgets"), 2B planning (decompose, reflect, simulate; "acts greedily"), 2C teams (manager, debate, negotiation; "one context").

### 1.1 Chatbot, workflow, agent, and verdicts
*Full notes: [[Lecture_13_LLM_Agents#1.4 Chatbot, workflow or agent - who decides the next step|§1.4]], [[Lecture_13_LLM_Agents#1.5 Four questions and six verdicts|§1.5]]*

- Defining split: **who decides what happens next?**

| System | Who decides next step | Example |
|---|---|---|
| **Chatbot** | Nobody (one step) | Answer from memory |
| **Workflow** | Programmer, in code | Always translate, summarize, email |
| **Agent** | Model, at run time | Decide whether to search, compute, or ask |

- Four diagnostic questions: (1) **Goal** (outcome and checkability), (2) **Hands** (actions beyond text), (3) **Driver** (model chooses order vs programmer fixes it), (4) **Feedback** (action result changes next step). Goal and Hands set up the task; **Driver and Feedback decide agency**.
- Six verdicts: no actions = *Non-agentic: only writes* (fails Hands); acts in code-fixed order = *Non-agentic: workflow* (fails Driver); model plans without reading results = *Non-agentic: plan run blind* (passes Driver, fails Feedback); model picks each step from last result = *Agentic*; fixed process with one agentic step = *Hybrid: name the agentic step*; cannot see actions = *Insufficient evidence*.
- Verdict rules: read the pattern, not a count (three yeses is not 75% agent); waiting for human approval limits authority, not agency; judge from the record of actions, not product labels.
- Tested systems: "Rewrite politely" (✗Hands, Non-agentic); meeting bot transcript/summary/email (✓Hands, ✗Driver, ✗Feedback because email sends regardless of summary, Non-agentic); travel agent waiting for OK to buy (✓✓✓, Agentic with approval); product page "AI agent" with output only (???, Insufficient evidence); search/code/research/coding loops (✓✓✓, Agentic).

### 1.2 Compounding reliability and retries
*Full notes: [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|§1.6]], [[Lecture_13_LLM_Agents#1.7 What a task needs, and what a retry buys|§1.7]], [[Lecture_13_LLM_Agents#1.8 Worked example - a 20-step task|§1.8]], [[Lecture_13_LLM_Agents#1.9 How per-step reliability compounds, and the limits of the formula|§1.9]]*

- Freedom costs reliability: a single bad step (such as a misread result) can spoil everything after it.

$$P = p^n, \qquad n_{1/2} = \frac{\ln 0.5}{\ln p}, \qquad n = \frac{\ln P}{\ln p}, \qquad p = P^{1/n}$$

$n \in \{1, 2, \dots\}$ steps; $p \in (0, 1)$ per-step success (independent, all must succeed); $P \in (0, 1)$ task success; $n_{1/2} > 0$ break-even length where $P = 0.5$ (both logs negative).

$$\begin{aligned}
p^n \ge P &\iff n \ln p \ge \ln P &&\text{(take }\ln\text{, increasing)} \\
&\iff n \le \frac{\ln P}{\ln p} &&\text{(divide by }\ln p < 0\text{, flips sign)} \\
&\iff p \ge P^{1/n} &&\text{(}x \mapsto x^n\text{ increasing on }(0,1)\text{)}
\end{aligned}$$

- Up to $k \ge 1$ independent attempts per step (detect failure, retry):

$$p_k = 1 - (1 - p)^k, \qquad P_k = \big(1 - (1 - p)^k\big)^n$$

$k \in \{1, 2, \dots\}$ total attempts per step ($k = 1$ means no retry); $p_k$ repaired per-step success; $P_k$ task success.

$$\begin{aligned}
\Pr(\text{all } k \text{ fail}) &= (1 - p)^k &&\text{(independent attempts)} \\
p_k &= 1 - (1 - p)^k &&\text{(complement: at least one succeeds)} \\
P_k &= p_k^n = \big(1 - (1 - p)^k\big)^n &&\text{(independent steps)}
\end{aligned}$$

- Example ($p = 0.95$, $n = 20$): $P = 0.95^{20} \approx 0.358$; $n_{1/2} \approx 13.5$ ($0.95^{13} \approx 0.513$, $0.95^{14} \approx 0.488$); target $P = 0.90$ needs $p = 0.90^{1/20} \approx 0.99475$ (slide rounds up to $0.9948$, giving $0.9948^{20} \approx 0.901$, vs $0.9947^{20} \approx 0.899$); one retry ($k = 2$) gives $p_2 = 1 - 0.05^2 = 0.9975$ and $P_2 = 0.9975^{20} \approx 0.951$.
- Example ($p = 0.95$): $P = 0.9 \implies 2.1$ steps (only $2$ whole steps); $P = 0.8 \implies 4.4$; $P = 0.5 \implies 13.5$.
- The largest whole number of steps for target $P$ is $\lfloor \ln P / \ln p \rfloor$, because dividing by $\ln p < 0$ flips $p^n \ge P$ to $n \le \ln P / \ln p$.
- Reference table: $p = 0.99$ gives $p^{20} = 0.818$, $p^{50} = 0.605$, $n_{1/2} = 69.0$; $p = 0.95$ gives $0.358$, $0.077$, $13.5$; $p = 0.90$ gives $0.122$, $0.005$, $6.6$.
- **Detecting and repairing a failed step beats a slightly better model**; judge every component by whether it raises $p$ or lets the agent detect and repair failures.
- Retry caveats: (i) failure is noticed, (ii) retry is a fresh independent attempt (validating $(1-p)^k$), (iii) correct attempt is recognizable (verifier's job).
- Formula limits: assumes independent failures (wrong early assumptions spoil later steps), fatal single failures (agents sometimes recover), and perfect failure detection (the hardest part). When a fixed sequence works, a workflow is cheaper and more predictable.

### 1.3 Four components and claims to correct
*Full notes: [[Lecture_13_LLM_Agents#1.10 The four components|§1.10]], [[Lecture_13_LLM_Agents#1.11 The gap that remains|§1.11]]*

- **Context**: all text given to the model on one turn (instructions, conversation, tool results); **context window**: maximum tokens accepted. **Augmented LLM**: model with tools, retrieval and memory attached.
- Four components (wrapped by a controller): **LLM** (decision-maker; without it, no agent), **Tools** (read/change environment; without it, can only talk), **Memory** (holds what outlives prompt/conversation; without it, repeats and forgets), **Planning** (breaks goal into steps and revises on failure; without it, wanders).
- The four boxes are a **teaching map, not an architecture** (retrieval is both tool and memory; reasoning models plan inside hidden thinking). Remaining gap: they say what an agent has, not how one step is written or how failures are noticed.

---

## 2. ReAct and Reflexion
*Full notes: [[Lecture_13_LLM_Agents#2. ReAct and Reflexion|§2]]*

### 2.1 ReAct format, controller loop, and exits
*Full notes: [[Lecture_13_LLM_Agents#2.1 Before ReAct - two half-solutions|§2.1]], [[Lecture_13_LLM_Agents#2.2 ReAct - Thought, Action, Observation|§2.2]], [[Lecture_13_LLM_Agents#2.3 How ReAct is implemented|§2.3]], [[Lecture_13_LLM_Agents#2.4 Worked example - K2 or Nanga Parbat|§2.4]], [[Lecture_13_LLM_Agents#2.5 How a loop ends, and how to report it|§2.5]], [[Lecture_13_LLM_Agents#2.6 Step, run and attempt|§2.6]]*

- Pre-2022 half-solutions: **chain-of-thought prompting** thinks from memory only (early wrong facts persist); **action-only agents** call tools without reasoning (lose track of goal).
- **ReAct** (**reason plus act**, Yao et al., 2022) interleaves **Thought** (free text, changes nothing, records state/intent), **Action** (tool request), and **Observation** (tool's real reply, **inserted by the controller, never generated by the model**).
- Implementation: a **prompt** with tool list and 1–2 example traces (**in-context learning**, no training) plus a **controller loop**:
  1. **Start:** set $C_1$ to instructions, examples and question.
  2. **Ask:** generate $y_i = M(C_i)$ with stop string `"Observation:"` to cut off right after an Action.
  3. **Check:** if $y_i$ contains `"Answer:"`, return it and stop.
  4. **Act:** parse the last `"Action:"` line $a_i$ and run it in the environment to get $o_i$.
  5. **Append:** set $C_{i+1} = C_i \,\Vert\, y_i \,\Vert\, \text{"Observation: "} \,\Vert\, o_i$; repeat up to `max_steps`, else return `"stopped: step limit reached"`.

$C_i \in \mathcal{V}^*$ context at call $i \in \{1, 2, \dots\}$ over token vocabulary $\mathcal{V}$; $M : \mathcal{V}^* \to \mathcal{V}^*$ model map; $y_i, a_i, o_i \in \mathcal{V}^*$ generated text, parsed action, observation; $\Vert$ concatenation.

- Two safeguards sit **in the controller, not the model**: the `"Observation:"` cut-off (prevents invented replies) and the **step limit**. **The model only writes text; the controller does everything else.**
- Example (K2 vs Nanga Parbat): Call 1 searches K2 ($8{,}611\text{ m}$), Call 2 searches Nanga Parbat ($8{,}126\text{ m}$), Call 3 computes $8{,}611 - 8{,}126 = 485\text{ m}$ and answers; nothing is removed from context.
- Three loop exits: (1) **model finishes** (verify answer via rule, test, or LLM judge), (2) **limit hit** (steps, time, spend — enforced in controller; **a limit in the prompt is only a request**), (3) **needs a person** (missing info, permission, conflict).
- Three reporting statuses: **Complete** (all requirements checked, unknowns stated), **Partial** (stopped before finishing, e.g. step limit), **Blocked** (cannot continue, e.g. tool unavailable).
- **Step** = one Thought–Action–Observation trip; **Run** = full sequence of steps sharing one growing context; **Attempt** = one run at a task (a new attempt starts a fresh context). Retrying a step stays inside a run; Reflexion works across attempts.

### 2.2 Context growth, quadratic cost, and prompt caching
*Full notes: [[Lecture_13_LLM_Agents#2.7 What a long run costs|§2.7]]*

- Context **only grows** and **the model keeps nothing between calls**, so every call re-reads the full history. Context at one call grows linearly (window limit); total input tokens read grow quadratically (token bill and time).

$$\text{prompt}_i = c + (i - 1)t, \qquad \text{total} = nc + t\,\frac{n(n - 1)}{2}$$

$c \ge 0$ starting prompt tokens; $t \ge 0$ tokens added per step (exact for constant steps; approximate for total if $t$ is an average); $i \in \{1, \dots, n\}$ call index; $n \in \{1, 2, \dots\}$ calls (one per step).

$$\begin{aligned}
\text{total} &= \sum_{i=1}^{n} \big(c + (i - 1)t\big) = nc + t\sum_{i=1}^{n}(i - 1) &&\text{(split sum)} \\
&= nc + t\,\frac{n(n - 1)}{2} &&\text{(}0 + 1 + \cdots + (n-1) = n(n-1)/2\text{)}
\end{aligned}$$

- At $i = 1$, $\text{prompt}_1 = c$, because no prior steps have been appended yet.
- At $n = 1$, $\text{total} = c$, because the quadratic term $t\,n(n-1)/2 = 0$.
- Call $n$ reads $c + (n-1)t$ tokens while the final transcript is $c + nt$, because call $n$'s own $t$ tokens append after call $n$.
- Example ($c = 1{,}000$, $t = 300$, $n = 20$): first three prompts $1{,}000$, $1{,}300$, $1{,}600$ (running total $3{,}900$); call $20$ reads $6{,}700$ tokens; final transcript is $7{,}000$ tokens; total read $= 20 \times 1{,}000 + 300 \times 190 = 77{,}000$ tokens ($11\times$ final transcript). At $n = 40$: total $= 40{,}000 + 300 \times 780 = 274{,}000$ ($\approx 3.56\times$, nearly quadrupled).
- Common error: $77{,}000$ is not the context window size; the window needs only $6{,}700$ (or $7{,}000$), because $77{,}000$ is the sum read across all $20$ calls.
- **The context window is the agent's scarcest resource.** **Prompt caching** saves the **KV** (key-value) cache on the unchanged **prefix** and lowers price on reuse (ReAct only appends, so almost all is reused), but **caching lowers price, not context length**.

### 2.3 Strengths, limits, and Reflexion
*Full notes: [[Lecture_13_LLM_Agents#2.8 Strengths and limits of ReAct|§2.8]], [[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt|§2.9]]*

- ReAct results (1–2 prompt examples): beat baselines by **34 points** of **success rate** (tasks completed / tasks attempted; 1 point = 1 percentage point) on **ALFWorld** (household tasks), **10 points** on **WebShop** (online shopping), and reduced hallucination on question answering via lookups.
- Four ReAct limits: (1) **greedy** (cannot backtrack; **LATS**, Language Agent Tree Search, is one remedy), (2) **context overflow** (everything stays in prompt), (3) **brittle free-text parsing** (rephrasing or missing bracket loses the step; fixed by structured function calling), (4) **forgets across attempts** (failed run teaches next run nothing).
- **Reflexion** (Shinn et al., 2023) fixes limit 4 with a **note to self**: after a failed attempt, the agent stores a plain-language lesson in episodic memory and prepends it to the next attempt's prompt.
- **Verbal reinforcement learning**: classical reinforcement learning sends a numeric reward and updates weights; Reflexion sends a sentence and changes the next prompt while **weights never change**. Requires failure detection.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Task success | $P = p^n$ (independent steps, all must succeed) | [[#1.2 Compounding reliability and retries\|§1.2]], [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail\|full §1.6]] |
| Half-life & max length | $n_{1/2} = \ln 0.5 / \ln p$; general $n = \ln P / \ln p$ (at most $\lfloor \ln P / \ln p \rfloor$ steps) | [[#1.2 Compounding reliability and retries\|§1.2]], [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail\|full §1.6]] |
| Required per-step success | $p = P^{1/n}$ (minimum for $p^n \ge P$) | [[#1.2 Compounding reliability and retries\|§1.2]], [[Lecture_13_LLM_Agents#1.7 What a task needs, and what a retry buys\|full §1.7]] |
| Per-step retry ($k$ attempts) | $p_k = 1 - (1 - p)^k$, $P_k = \big(1 - (1 - p)^k\big)^n$ | [[#1.2 Compounding reliability and retries\|§1.2]], [[Lecture_13_LLM_Agents#1.7 What a task needs, and what a retry buys\|full §1.7]] |
| Context at call $i$ | $\text{prompt}_i = c + (i - 1)t$, $i \in \{1, \dots, n\}$ | [[#2.2 Context growth, quadratic cost, and prompt caching\|§2.2]], [[Lecture_13_LLM_Agents#2.7 What a long run costs\|full §2.7]] |
| Total input tokens read | $\text{total} = nc + t\,n(n - 1)/2$ over $n$ calls | [[#2.2 Context growth, quadratic cost, and prompt caching\|§2.2]], [[Lecture_13_LLM_Agents#2.7 What a long run costs\|full §2.7]] |

---

## Summary

- **The agent loop ([[#1. The Agent Loop|§1]])**
  - Chat leaves the user as the loop (no lookup, no action, no feedback); an agent is a frozen model in a feedback loop driven by a controller.
  - Who decides next separates chatbot (nobody), workflow (programmer) and agent (model); among Goal, Hands, Driver and Feedback, only Driver and Feedback decide agency.
  - $P = p^n$ gives $n_{1/2} = \ln 0.5 / \ln p$ and $p = P^{1/n}$: at $p = 0.95$, $20$ steps succeed $35.8\%$ of the time ($n_{1/2} \approx 13.5$; $P = 0.9$ allows $2$ steps).
  - One retry per step ($p_2 = 0.9975$) lifts $20$-step success to $95.1\%$, beating a slightly better model if failures are detected, retries are independent, and correct attempts are recognizable.
  - LLM, tools, memory and planning form a teaching map around the controller; judge components by raising $p$ or repairing failures.
- **ReAct and Reflexion ([[#2. ReAct and Reflexion|§2]])**
  - ReAct interleaves Thought, Action and controller-inserted Observation; stopping at `"Observation:"` prevents invented replies, and controller limits (not prompt text) enforce exits (Complete, Partial, Blocked).
  - Retrying a step keeps the current run's context; a new attempt starts a fresh run.
  - Context grows linearly ($c + (i-1)t$, $6{,}700$ at call $20$) while total input tokens grow quadratically ($nc + t\,n(n-1)/2$, $77{,}000$ at $n = 20$, $274{,}000$ at $n = 40$); prompt caching cuts price, not length.
  - ReAct gained $34$ points on ALFWorld and $10$ on WebShop, but is greedy, overflows context, breaks on rephrased actions, and forgets across attempts.
  - Reflexion fixes cross-attempt forgetting via verbal reinforcement learning: storing plain-language lessons after detected failures and prepending them to the next prompt without changing weights.
