---
type: lecture
course: "[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]"
source:
  - "[[009-LLM-Agents-Lecture-Slides-v3-part.pdf]]"
tags:
  - course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[Lecture_12_Evaluation_and_Benchmarks]] · → [[Lecture_14_Evaluation_and_Benchmarks_Part2]] · Cheatsheet: [[Lecture_13_LLM_Agents_Cheatsheet]]
Concepts: [[LLM Agent]], [[Agent Loop]], [[ReAct]], [[Reflexion]], [[Context Window]], [[Prompt Caching]]
%% nav:end %%

> [!info] Study time: about 45 min
> Reading about 30 min and taking notes about 15 min. Estimated from the note's length (5,981 words) read at 170 words per minute (mostly prose: 16 formulas per 1,000 words), plus note-taking at 30% of the reading time. Blank-page recall and practice questions are extra.

# LLM Agents, Part 1 - The Loop, ReAct and Reflexion (CS5326, Lecture 13)

*[[Lecture_11_Inference_Time_Improvements_Part1|Lecture 11]] improved a single answer by voting, search and refinement, but every one of those methods ends the same way: the model emits text and stops, and the user closes the loop. This lecture builds what goes around a frozen model so that it can act, see the result and decide again.*

> [!info] Where this sits
> The deck is the first part of a two-lecture unit on agents ("LLM Agents: Tools, Memory, Planning & Teams"; an LLM is a large language model). The professor's map ([[#1.2 The one question, and the map of the unit|§1.2]]) splits the unit into a first lecture (1A the loop, 1B tools) and a second (2A memory, 2B planning, 2C teams). This deck covers the agent loop and the format of one step (ReAct, Reflexion); tools, memory, planning and teams follow in later decks. PA4 (programming assignment 4) builds exactly this loop ([[CS5326_PA4_Working_Document|PA4 working document]], its section on the agent loop).

## Topic Inventory

- 1. The Agent Loop
  - 1.1 Where the last unit stopped
  - 1.2 The one question, and the map of the unit
  - 1.3 What an agent is
  - 1.4 Chatbot, workflow or agent - who decides the next step
  - 1.5 Four questions and six verdicts
  - 1.6 The price of freedom - why long tasks fail
  - 1.7 What a task needs, and what a retry buys
  - 1.8 Worked example - a 20-step task
  - 1.9 How per-step reliability compounds, and the limits of the formula
  - 1.10 The four components
  - 1.11 The gap that remains
- 2. ReAct and Reflexion
  - 2.1 Before ReAct - two half-solutions
  - 2.2 ReAct - Thought, Action, Observation
  - 2.3 How ReAct is implemented
  - 2.4 Worked example - K2 or Nanga Parbat
  - 2.5 How a loop ends, and how to report it
  - 2.6 Step, run and attempt
  - 2.7 What a long run costs
  - 2.8 Strengths and limits of ReAct
  - 2.9 Reflexion - learning from a failed attempt

---

## Concept Map

![[02 - Attachments/CS5326_L13_concept_map.svg|850]]

*The lecture is one sequence that snakes along the map. Part 1 ([[#1. The Agent Loop|§1]]) defines an agent ([[#1.3 What an agent is|§1.3]]), tests whether a system is one ([[#1.5 Four questions and six verdicts|§1.5]]), prices its freedom in reliability ([[#1.6 The price of freedom - why long tasks fail|§1.6]]) and names its four components ([[#1.10 The four components|§1.10]]); the gap left there, how to write one step, opens Part 2 ([[#2. ReAct and Reflexion|§2]]), where ReAct ([[#2.2 ReAct - Thought, Action, Observation|§2.2]]) is run by a controller ([[#2.3 How ReAct is implemented|§2.3]]), costs quadratically in tokens ([[#2.7 What a long run costs|§2.7]]), has limits ([[#2.8 Strengths and limits of ReAct|§2.8]]), and its last limit is fixed by Reflexion ([[#2.9 Reflexion - learning from a failed attempt|§2.9]]).*

**The lecture in one walk-through.**

1. A chat leaves the user as the loop, with three gaps (the model cannot look things up, cannot change anything and never sees the result); an agent is a model in a loop with feedback, in which the model chooses an action, the controller executes it and the result returns as text ([[#1.1 Where the last unit stopped|§1.1]], [[#1.3 What an agent is|§1.3]]).
2. A system is a chatbot, a workflow or an agent according to who decides the next step (nobody, the programmer, the model); the four questions goal, hands, driver and feedback separate them, and only driver and feedback decide agency, so a plan run blind is not an agent ([[#1.4 Chatbot, workflow or agent - who decides the next step|§1.4]], [[#1.5 Four questions and six verdicts|§1.5]]).
3. Freedom costs reliability: if each of $n$ independent steps succeeds with probability $p$ then $P = p^n$, so at $p = 0.95$ and $n = 20$ the task succeeds with probability only $0.95^{20} \approx 0.358$, and $n_{1/2} = \ln 0.5/\ln p \approx 13.5$ ([[#1.6 The price of freedom - why long tasks fail|§1.6]], [[#1.8 Worked example - a 20-step task|§1.8]]).
4. The task needs $p = P^{1/n}$ per step, and one retry per step gives $p_k = 1-(1-p)^k$ (here $P_2 \approx 0.951$), so detecting and repairing a failed step beats a slightly better model, provided failures are noticed, retries are independent and the right attempt can be recognized ([[#1.7 What a task needs, and what a retry buys|§1.7]], [[#1.9 How per-step reliability compounds, and the limits of the formula|§1.9]]).
5. Every component is judged by whether it raises $p$ or lets a failure be repaired: the LLM decides, tools act, memory holds what the prompt cannot, planning orders the steps, and a controller wraps them; but this says what an agent has, not how one step is written ([[#1.10 The four components|§1.10]], [[#1.11 The gap that remains|§1.11]]).
6. ReAct writes one step as a Thought, an Action and an Observation that the controller inserts; the controller asks, checks, acts and appends, stops generation at "Observation:", enforces a step limit, and a loop ends by finishing, hitting a limit or needing a person and reports Complete, Partial or Blocked ([[#2.2 ReAct - Thought, Action, Observation|§2.2]], [[#2.3 How ReAct is implemented|§2.3]], [[#2.5 How a loop ends, and how to report it|§2.5]], [[#2.6 Step, run and attempt|§2.6]]).
7. Because the context only grows, the context at call $i$ is $c+(i-1)t$ but the total read is $nc + t\,n(n-1)/2$, which is $77{,}000$ input tokens at $n = 20$ and $274{,}000$ at $n = 40$ for $c = 1{,}000$ and $t = 300$ ([[#2.7 What a long run costs|§2.7]]).
8. ReAct beat baselines by 34 points on ALFWorld and 10 on WebShop, but it is greedy, overflows the context, breaks when an action is rephrased and teaches the next run nothing; Reflexion repairs the last limit by storing a plain-language lesson after a failed attempt and starting the next prompt with it, without changing the weights ([[#2.8 Strengths and limits of ReAct|§2.8]], [[#2.9 Reflexion - learning from a failed attempt|§2.9]]).

---

## 1. The Agent Loop

The first part moves from a model that answers once to a model that acts, observes and decides again.

### 1.1 Where the last unit stopped

The pure-LLM methods of [[Lecture_11_Inference_Time_Improvements_Part1|Lecture 11]] (voting, [[Lecture_11_Inference_Time_Improvements_Part1#6.2 Self-consistency|§6.2]]; search, [[Lecture_11_Inference_Time_Improvements_Part1#7. Search over Reasoning|§7]]; refinement) all end the same way: the model emits text and stops. In a chat, ==**the user is the loop**: the user writes the prompt, judges the answer and decides the next step==. Three things were missing:
- ==**The model cannot look anything up**, so it answers from stale memory (its training data)==.
- ==**It cannot change anything**, so the user must carry out its advice==.
- ==**It never sees the result of its advice**, so it cannot correct course==.

==An **agent** is what we get when we close all three gaps==.

### 1.2 The one question, and the map of the unit

The question that drives both lectures of the unit: **what must we build around a frozen model so it can finish a long task in the world without small errors compounding?** A ==**frozen model** is one whose weights are fixed: nothing in these two lectures retrains it==. Each part adds one thing the model lacks, and each addition is motivated by a failure of what came before.

![[02 - Attachments/L13_agent_map.png|720]]

*The map of the two lectures. First lecture: 1A the loop (act, observe, decide again) closes the gap "answers only once"; 1B tools (function calling, MCP) closes "cannot act". Second lecture: 2A memory (RAG, MemGPT) closes "forgets"; 2B planning (decompose, reflect, simulate) closes "acts greedily"; 2C teams (manager, debate, negotiation) closes "one context". This deck covers 1A and the format of one step.*

*(Expanding on the acronyms on the map, which later decks cover: ==**MCP** is the Model Context Protocol, a standard interface through which a model is offered tools==; ==**RAG** is retrieval-augmented generation, fetching relevant documents into the prompt==; ==**MemGPT** manages a model's memory like an operating system pages data between fast and slow storage==.)*

### 1.3 What an agent is

**Idea.** Think of two cooks. The first follows a recipe with a blindfold on; the second tastes the dish after each step and adjusts. The second cook is not smarter, only better informed: the second cook has **feedback**.

==An **agent** is a model that runs in a loop with feedback==:
1. ==The model chooses an action==.
2. ==A program outside the model, the **controller**, executes it==.
3. ==The result comes back as text==.
4. ==The model reads it and chooses again, until the goal is met or a limit is reached==.

==The **environment** is everything outside the model that an action can touch: files, databases, websites and other programs==. The controller is the same ordinary program that [[Lecture_11_Inference_Time_Improvements_Part1#4.3 Model, decoder, controller and evaluator|Lecture 11 §4.3]] placed around the model; here it also runs actions in the environment.

### 1.4 Chatbot, workflow or agent - who decides the next step

One question separates three kinds of system: ==**who decides what happens next?**==

| System | Who decides the next step | Example |
|---|---|---|
| ==Chatbot== | ==Nobody: there is one step== | Answer a question from memory |
| ==Workflow== | ==The programmer, in code== | Always translate, then summarize, then email |
| ==Agent== | ==The model, at run time== | Decide whether to search, compute, or ask the user |

==A **workflow** fixes the sequence of steps in code, and the model only fills in each step. In an **agent**, the model chooses the path.== That freedom is what makes agents useful, and it is also what makes them fragile ([[#1.6 The price of freedom - why long tasks fail|§1.6]]). The split between workflows and agents follows Anthropic (2024), "Building effective agents".

### 1.5 Four questions and six verdicts

A product's label proves little, so ask four questions about what the system actually did:
1. ==**Goal:** what outcome is it working toward, and can we check when it is reached?==
2. ==**Hands:** can it take actions beyond writing text?==
3. ==**Driver:** does the model choose the next action, or did a programmer fix the order?==
4. ==**Feedback:** does the result of an action change what it does next?==

==The first two only set up the task; **the last two decide whether it is an agent**.== ==The chatbot fails Hands, the workflow fails Driver, and the agent passes all four.== ==Driver and Feedback are different tests: a model that writes a whole plan, which then runs without anyone reading a result, passes Driver and fails Feedback. That is a **plan run blind**==, which the professor returns to in the planning part of the unit (his Section 6, in a later deck).

The four questions turn into a verdict:

| What we find | Verdict |
|---|---|
| ==It takes no actions== | ==Non-agentic: it only writes== |
| ==It acts, but code fixes the order== | ==Non-agentic: a workflow== |
| ==The model picks the steps but never reads a result== | ==Non-agentic: a plan run blind== |
| ==The model picks each step from the last result== | ==Agentic== |
| ==A fixed process with one agentic step inside== | ==Hybrid: name the agentic step== |
| ==We cannot see what it did== | ==Insufficient evidence== |

![[02 - Attachments/CS5326_L13_verdicts.svg|560]]

*The table as a decision path. Without a record of actions the verdict is "insufficient evidence"; otherwise the first "no" among Hands, Driver and Feedback names the non-agentic kind, and only a system that passes all three is agentic. A workflow with one model-driven step inside is a hybrid.*

Three rules for reading it:
- ==**Read the pattern, not a count:** three yeses do not make a system 75 percent agent.==
- ==**Waiting for a person's approval does not make a system non-agentic:** it limits authority, not agency.==
- ==**Judge what the system did, from its record of actions,** not what it is called.==

**Apply the test.** Every system below has a goal (Q1), so the table shows Q2 to Q4 (✓ yes, ✗ no, • not needed once an earlier question fails, ? cannot tell).

| System | Q2 Hands | Q3 Driver | Q4 Feedback | Verdict |
|---|---|---|---|---|
| "Rewrite politely" button in email | ==✗== | • | • | ==Non-agentic== |
| Chat that searches, reads, searches again | ✓ | ✓ | ✓ | ==Agentic== |
| Chat that writes code, runs it, fixes the error | ✓ | ✓ | ✓ | ==Agentic== |
| Meeting bot: transcript, then summary, then email | ==✓== | ==✗== | ==✗== | ==Non-agentic== |
| Research mode: plans, many searches, report | ✓ | ✓ | ✓ | ==Agentic== |
| Coding agent: edits, runs tests, fixes failures | ✓ | ✓ | ✓ | ==Agentic== |
| Travel agent: finds flights, waits for your OK to buy | ==✓== | ==✓== | ==✓== | ==Agentic (approval)== |
| Product page: "AI agent", output only | ==?== | ==?== | ==?== | ==Insufficient evidence== |

*(==Why the meeting bot fails Feedback as well as Driver: its order is fixed in code, and no result changes what it does next; the email is sent whatever the summary says.==)*

### 1.6 The price of freedom - why long tasks fail

An agent's freedom has a price: it takes many steps, and every step can go wrong. A chatbot has one chance to make a mistake, and ==an agent has one at every step; a single bad step, such as a misread result, can spoil everything after it==.

**Predict:** an agent gets each step right 95 percent of the time. How often does it finish a task of 20 steps? One short calculation answers four practical questions: how fast success falls as a task gets longer, how long a task can be before failure is more likely than success, how reliable each step must be for a task of a given length, and how much a single retry buys.

**Multiply the steps.** ==Let each step succeed with probability $p \in (0, 1)$, let steps fail independently, and let all $n$ steps have to succeed. The chance of a run of independent successes is the product of their chances:==

$$P = \underbrace{p\times p\times\cdots\times p}_{n} = p^n . \qquad\qquad\text{(1)}$$
^eq-1

**Notation used throughout this note.** $n \in \{1, 2, \dots\}$ is the number of steps in a task, and in [[#2.7 What a long run costs|§2.7]] the number of model calls in a run (one call per step). Lower-case $p \in (0, 1)$ is the probability that one step succeeds, and capital $P \in (0, 1)$ the probability that the whole task succeeds; capital $P$ here is a probability, not the permutation matrix of [[Lecture_01_Position_and_Ordering#3.4 Permutation invariance vs. permutation equivariance|Lecture 1 §3.4]]. $k \in \{1, 2, \dots\}$ counts attempts at one step, and $c \ge 0$ and $t \ge 0$ in [[#2.7 What a long run costs|§2.7]] are token counts (nonnegative integers when every step has the same length, with $t$ a nonnegative average otherwise). *Notation made precise:* the slides write $n$ for the number of steps, and it is kept; it is not the sequence length $n$ of [[Lecture_01_Position_and_Ordering#3.2 Self-attention and permutation equivariance|Lecture 1 §3.2]], which this note never needs.

==**How long can a task be?** Set $P = 0.5$ and take logarithms to bring the exponent down:==

$$n\ln p = \ln 0.5 \quad\Longrightarrow\quad n_{1/2} = \frac{\ln 0.5}{\ln p} . \qquad\qquad\text{(2)}$$
^eq-2

In words, ==$n_{1/2}$ is the number of steps at which success falls to one half. (Both logarithms are negative, so $n_{1/2} > 0$.)==

==**Why 0.5?** It is the break-even point: beyond it, the task is more likely to fail than to succeed.== That makes it a natural single number for "how long a task can this agent handle?", in the same way that a half-life summarizes radioactive decay; the subscript in $n_{1/2}$ is borrowed from that convention. Any target works: ==the same algebra with a general target $P \in (0, 1)$ gives==

$$n = \frac{\ln P}{\ln p} .$$

This $n$ is a real number. Since $\ln p < 0$, dividing $n \ln p \ge \ln P$ by $\ln p$ flips the inequality, so $p^n \ge P$ holds exactly when $n \le \ln P/\ln p$: the formula is the longest task that meets the target, and a task in whole steps may have at most $\lfloor \ln P/\ln p \rfloor$ steps.

For $p = 0.95$:

| Target success $P$ | Steps the task can have, $\ln P/\ln 0.95$ |
|---|---|
| ==0.9== | ==2.1== |
| ==0.8== | ==4.4== |
| ==0.5== | ==13.5== |

So 0.5 is the generous choice. ==A deployed system usually needs 0.9 or more, and at that standard a 95 percent step supports only a two-step task.==

### 1.7 What a task needs, and what a retry buys

==**The per-step reliability a task needs.** Fix the target $P$ and the length $n$== in [[#^eq-1|eq. (1)]] ==and take the $n$th root:==

$$p = P^{1/n} . \qquad\qquad\text{(3)}$$
^eq-3

For $P \in (0, 1)$ and $n \in \{1, 2, \dots\}$, the map $x \mapsto x^n$ is strictly increasing on $(0, 1)$, so $p^n \ge P$ holds if and only if $p \ge P^{1/n}$: [[#^eq-3|eq. (3)]] is the minimum per-step reliability needed.

**Allow a failed step to be retried.** ==Suppose the agent detects a failed step and tries again, up to $k \ge 1$ attempts in total. The step fails only if all $k$ attempts fail, which has probability $(1-p)^k$ when the attempts are independent and each succeeds with probability $p$, so the repaired per-step success is one minus that==, and the task success follows from [[#^eq-1|eq. (1)]] with $p_k$ in place of $p$:

$$p_k = 1 - (1-p)^k, \qquad P_k = \big(1 - (1-p)^k\big)^n . \qquad\qquad\text{(4)}$$
^eq-4

==Here $k$ counts attempts, so $k = 1$ means no retry and gives back $p_1 = p$ and $P_1 = p^n$.==

==**Caveats.** A retry only helps if (i) the failure is noticed, (ii) a retry is a fresh, independent attempt, and (iii) the correct attempt can be recognized.== *(These are the same conditions under which best-of-$N$ works in [[Lecture_11_Inference_Time_Improvements_Part1#6.13 Case 1 - a perfect verifier|Lecture 11 §6.13]]: ==independence makes $(1-p)^k$ valid, and recognizing the correct attempt is the verifier's job==.)*

### 1.8 Worked example - a 20-step task

==Take $p = 0.95$ and $n = 20$.== Find $P$, $n_{1/2}$, the $p$ needed for $P = 0.90$, and $p_2$ and $P_2$.
- By [[#^eq-1|eq. (1)]], ==$P = 0.95^{20} \approx 0.358$, so the task fails almost two times in three==.
- By [[#^eq-2|eq. (2)]], ==$n_{1/2} = \ln 0.5/\ln 0.95 \approx 13.5$, so a task of 14 or more steps fails more often than it succeeds ($0.95^{13} \approx 0.513$, $0.95^{14} \approx 0.488$)==.
- By [[#^eq-3|eq. (3)]], ==a target of $P = 0.90$ needs $p = 0.90^{1/20} \approx 0.9947$== (more precisely $0.99475$; the slide writes $0.9948$, rounding up so that $0.9948^{20} \approx 0.901 \ge 0.90$, whereas $0.9947^{20} \approx 0.899$).
- By [[#^eq-4|eq. (4)]] ==with one retry ($k = 2$), $p_2 = 1 - 0.05^2 = 0.9975$ and $P_2 = 0.9975^{20} \approx 0.951$==.

$$\boxed{P \approx 0.358 \;\longrightarrow\; P_2 \approx 0.951}$$

==One retry per step lifts the task from 36 percent to 95 percent. **Detecting and repairing a failed step is worth far more than a slightly better model.**==

![[02 - Attachments/L13_reliability_curves.png|640]]

*Task success against task length for per-step success 99 percent (grey), 95 percent (blue) and 90 percent (orange), and (dashed green) the 95 percent agent with one retry per step. At 20 steps the 95 percent agent succeeds 36 percent of the time; with one retry, 95 percent. Computed from [[#^eq-1|eqs. (1)]] and [[#^eq-4|(4)]]; the rates are illustrative.*

### 1.9 How per-step reliability compounds, and the limits of the formula

The same formulas for three values of $p$:

| Per-step success $p$ | Task success at 20 steps, $p^{20}$ | At 50 steps, $p^{50}$ | Steps until success falls to 50%, $n_{1/2}$ |
|---|---|---|---|
| ==0.99== | ==0.818== | ==0.605== | ==69.0== |
| ==0.95== | ==0.358== | ==0.077== | ==13.5== |
| ==0.90== | ==0.122== | ==0.005== | ==6.6== |

==The difference between 0.99 and 0.95 per step is the difference between a 69-step task and a 14-step task: **reliability multiplies across steps**.== So ==judge every component of an agent by one of two effects: **it raises the per-step success $p$**, or **it lets the agent detect and repair a failed step**.==

**Limits of the formula.** It is a sketch for intuition, not a prediction:
- ==It assumes that **steps fail independently**, but a wrong early assumption spoils every later step.==
- ==It assumes that **one failure is fatal**, but real agents recover from some errors without an explicit retry.==
- ==The retry formula assumes **every failure is detected**, and that is exactly what is hard.==

==An agent also costs more than a workflow: when a fixed sequence can do the job, the workflow is cheaper and more predictable.== The next question is what the loop needs in order to work.

### 1.10 The four components

**Idea.** Picture a new employee on the first day: the employee has a brain, and also needs a phone, a notebook and a to-do list. An agent has the same four parts (after Weng, 2023, "LLM Powered Autonomous Agents"):
- ==The **LLM** (large language model) is the decision-maker: it reads everything in its context and picks the next step.== ==The **context** is all the text the model is given on one turn (instructions, the conversation and tool results), and the **context window** is the most text it can be given, counted in tokens.==
- ==**Tools** are functions it can call to read or change the environment.==
- ==**Memory** holds what does not fit in the prompt or must survive the conversation.==
- ==**Planning** breaks a goal into steps and revises them when a step fails.==

==The **controller** is the ordinary program around all four: it calls the model, runs the chosen action and returns the result.== ==A model with tools, retrieval and memory attached is called an **augmented LLM**== (Anthropic, 2024).

![[02 - Attachments/L13_four_components.png|720]]

*The agent loop and its four components. The goal from the user enters the LLM, which sits in the middle of three exchanges: steps and progress with planning, action and observation with tools, and store and recall with memory.*

Remove one component and something breaks:

| Component | The question it answers | Without it |
|---|---|---|
| ==LLM== | What should happen next? | ==There is no agent== |
| ==Tools== | How do I act on the world? | ==The agent can only talk== |
| ==Memory== | What do I know beyond this prompt? | ==The agent repeats itself and forgets what has happened so far== |
| ==Planning== | In what order, and what if it fails? | ==The agent wanders== |

==The four boxes are a **teaching map, not an architecture**: retrieval is both a tool and a memory; a reasoning model plans inside its own hidden thinking, with no separate planner==; and a controller may be wrapped around one or more LLMs to execute everything.

### 1.11 The gap that remains

So far: an agent is a model in a loop with feedback, reliability multiplies across its steps, and the loop needs four components (an LLM, tools, memory and planning). Two things are still missing. The four components say **what an agent has, not how one step of the loop is written**, and the formula says that retries help, but **not how an agent notices a failure**. For that, we need a format for a single step.

---

## 2. ReAct and Reflexion

This part fixes how one step is written, and how a failed attempt can teach the next.

### 2.1 Before ReAct - two half-solutions

Before 2022 there were two partial answers:
- ==**Chain-of-thought prompting**== (Wei et al., 2022; [[Lecture_11_Inference_Time_Improvements_Part1#3.8 Chain of thought|Lecture 11 §3.8]]) ==let a model reason step by step, but only from memory. A wrong fact early in the chain was never corrected.==
- ==**Action-only agents** called tools, but wrote no reasoning between calls. They lost track of the goal.==

Each had half of what the cook who tastes ([[#1.3 What an agent is|§1.3]]) needs: one could think but not look, the other could look but not think. What if the model did both, one after the other?

### 2.2 ReAct - Thought, Action, Observation

A model that only reasons cannot check a fact, and a model that only acts loses track of the goal, so **one step of the loop should do both: think, act, then read what came back.**

**Idea.** A car mechanic says what he suspects, runs a test and looks at the result. The talking keeps the diagnosis on track, and the tests keep it honest. ==**ReAct**== (Yao et al., 2022; ==short for **reason plus act**==) ==makes the model work the same way, by interleaving three kinds of activity==:
- ==A **Thought** is free text that changes nothing in the world. It records what the model has learned and what it intends to do.==
- ==An **Action** is a request to use a tool, such as a search.==
- ==An **Observation** is the tool's real reply. **The controller inserts it; the model itself never generates it**, because a model would just invent it.==

### 2.3 How ReAct is implemented

Two pieces make this work:
- ==**The prompt** lists the tools and shows one or two complete example traces, which the model imitates with no training (**in-context learning**==, [[Lecture_11_Inference_Time_Improvements_Part1#3.1 In-context learning|Lecture 11 §3.1]]).
- **A controller program** around the model runs this loop:

```
context = instructions + examples + question
repeat at most max_steps times:
    text = model.generate(context, stop_at="Observation:")
    if text contains "Answer:": return the answer
    result = run the tool named in the last "Action:" line
    context = context + text + "Observation: " + result
return "stopped: step limit reached"
```

==**The stop instruction matters:** without it the model would write its own Observation, which means inventing the tool's reply.==

In plain words, the controller does the same things on every trip around the loop. **Start:** put the instructions, the examples and the question into the context. Then:
1. ==**Ask:** send the context to the model, and cut it off as soon as it finishes writing an Action.==
2. ==**Check:** if the model wrote an Answer instead, return it and stop.==
3. ==**Act:** run the tool the model asked for.==
4. ==**Append:** add the model's text and the tool's real result to the context, then go back to step 1.==

==Two safeguards sit **in the controller, not in the model**: the cut-off in step 1 stops the model from inventing the tool's reply, and a **step limit** ends the loop if no answer comes, so the run stops and says so. **The model only ever writes text; the controller does everything else.**==

*Notation made precise:* the slide gives the loop as pseudocode; as a recurrence it reads as follows. Let $\mathcal V$ be the model's token vocabulary and $\mathcal V^*$ the set of finite token strings. The context sent at call $i \in \{1, 2, \dots\}$ (at most `max_steps` calls) is $C_i \in \mathcal V^*$, with $C_1$ the instructions, examples and question. The model is a map $M : \mathcal V^* \to \mathcal V^*$ (with sampling it returns a random draw, so strictly it is a distribution over strings for each context) that returns the text $y_i = M(C_i)$, cut at the stop string "Observation:". If $y_i$ contains "Answer:", the run ends. Otherwise the controller reads the last Action line $a_i \in \mathcal V^*$ of $y_i$, the environment runs it and returns the observation $o_i \in \mathcal V^*$ (running it may also change the environment, which is why $o_i$ is not a fixed function of $a_i$ alone), and $C_{i+1} = C_i \,\Vert\, y_i \,\Vert\, \text{"Observation: "} \,\Vert\, o_i$, where $\Vert$ joins two strings. In the language of [[#1.3 What an agent is|§1.3]], $a_i$ is the action, $o_i$ the observation, and $M$ acts as the policy: it maps everything seen so far, $C_i$, to the next step. The model never sees the environment's state directly, only the observations in its context.

> [!note] Unclear in source
> The slide titles this "the same five things" but lists four numbered steps after the Start; the Start step is presumably the fifth. Also, the safeguard bullet says "the cut-off in step 2", while the cut-off is described in step 1 (Ask). Read here as the cut-off in the Ask step.

### 2.4 Worked example - K2 or Nanga Parbat

Which is taller, K2 or Nanga Parbat, and by how much? The only tool is a search function. ==Within one run, each step appends to the context, and nothing is removed.==

![[02 - Attachments/L13_react_k2.png|780]]

*One ReAct run in five frames. Frame 1: the model thinks ("I need both heights") and acts (search K2 height). Frame 2: the environment replies 8,611 m. Frame 3: the model acts again (search Nanga Parbat height). Frame 4: the environment replies 8,126 m. Frame 5: the model computes $8{,}611 - 8{,}126 = 485$ and answers "K2, by 485 m". Blue rows (Thought, Action) are written by the model, orange rows (Observation) by the environment; heavy outlines mark what is new in each frame, and the context only grows.*

### 2.5 How a loop ends, and how to report it

A loop needs an exit, and there are three:
- ==**The model decides it is done.** Its answer should then be checked against the goal: by a rule, a test, or a second model acting as judge== (the LLM-as-judge of [[Lecture_12_Evaluation_and_Benchmarks#7.1 How a judge works|Lecture 12 §7.1]]).
- ==**A limit is hit:** a number of steps, a time budget or a spending cap. The controller enforces it==, as in the line that repeats at most `max_steps` times.
- ==**It needs a person:** missing information, a permission, or a conflict it cannot settle. Stopping to ask can be exactly the right move.==

==**A limit written only in the prompt is a request; a limit in the controller is enforced.**== In the example, the K2 run ended the first way, and the answer can be checked against the two observations.

Because a loop can end in three ways, a good agent says which:

| Status | Meaning | In the K2 example |
|---|---|---|
| ==Complete== | ==Every requirement was checked, and any unknowns are stated== | "K2 is taller, by 485 m. Both heights came from search." |
| ==Partial== | ==It stopped before the work was done== | "The step limit was reached after finding only the height of K2." |
| ==Blocked== | ==It cannot continue without something== | "The search tool is unavailable, so neither height could be checked." |

### 2.6 Step, run and attempt

- ==A **step** is one trip around the loop: a Thought, an Action and its Observation.==
- ==A **run** is the whole sequence of steps for one task, from the question to the final answer or a stop. All of its steps share one growing context.==
- ==An **attempt** is one run at a task that may be tried again. A second attempt is a new run, with a fresh context.==

So ==**retrying a failed step happens inside a run and keeps the context**, while **a new attempt at the task starts a new run and loses the context of the previous run**==. The retry of [[#1.7 What a task needs, and what a retry buys|§1.7]] is the first kind; Reflexion ([[#2.9 Reflexion - learning from a failed attempt|§2.9]]) is about the second.

### 2.7 What a long run costs

The K2 run showed two facts about the context: ==it **only grows** (each step appends, and nothing is removed), and **the model keeps nothing between calls** within the same run, so every call is sent the whole context again.== So the same early lines are read, and paid for, again and again: in the K2 run, the question was read on every one of the model's calls.

**Predict:** if a task takes twice as many steps, does it cost twice as much? ==Two numbers matter, and they are different: the **size of the context at one call**, which must fit in the context window, and the **total read across all calls**, which is the bill of token consumption.==

**Derivation.** ==Let the starting prompt have $c$ tokens and let each step add $t$ tokens on average. The prompt at call $i \in \{1, \dots, n\}$ is==

$$\text{prompt}_i = c + (i-1)t .$$

In the notation of [[#2.3 How ReAct is implemented|§2.3]], $\text{prompt}_i$ is the length of $C_i$ in tokens, and $t$ is the length of $y_i \,\Vert\, \text{"Observation: "} \,\Vert\, o_i$. The formulas are exact when every step adds exactly $t$ tokens; with unequal steps and $t$ their average, $\text{prompt}_i$ and the total below are approximations (exact for the final context $c + nt$, not for the total, which weights early steps more). Both count **input** tokens, the tokens the model reads; each token the model writes is generated once and then read again on every later call.

Adding the prompts of all $n$ calls,

$$\text{total} = \sum_{i=1}^{n}\big(c + (i-1)t\big) = nc + t\sum_{i=1}^{n}(i-1),$$

and ==the sum of the first integers, $0 + 1 + \cdots + (n-1) = n(n-1)/2$, gives==

$$\boxed{\text{total} = nc + t\,\frac{n(n-1)}{2}} . \qquad\qquad\text{(5)}$$
^eq-5

==**The token cost grows with the square of the task length**, while the context itself grows only linearly.==

**Worked example: 20 steps of 300 tokens.** ==Take $c = 1{,}000$, $t = 300$ and $n = 20$.==
- ==The first three contexts are 1,000, then 1,300, then 1,600 tokens, a running total of 3,900.== Check with [[#^eq-5|eq. (5)]] for $n = 3$: $3\times1{,}000 + 300\times3 = 3{,}900$.
- ==For all 20 steps: $20\times1{,}000 + 300\times190 = 77{,}000$ tokens.==
- ==The final transcript is only $1{,}000 + 20\times300 = 7{,}000$ tokens long, so the model has read 11 times the length of the finished transcript.==
- ==For $n = 40$ the total is $40{,}000 + 300\times780 = 274{,}000$ tokens, about 3.6 times the 20-step total ($274/77 \approx 3.56$): doubling the task length almost quadruples the bill.==

**Two different quantities.** The last call is sent only the context as it stands at that point: ==call 20 is sent $1{,}000 + 19\times300 = 6{,}700$ tokens, and after its own 300 tokens are appended the transcript is 7,000 tokens. That is the requirement on the **context window**.== ==The 77,000 is not the size of any prompt: it is the running sum $1{,}000 + 1{,}300 + 1{,}600 + \cdots + 6{,}700$ of what the model read across all 20 calls, which is the **token bill** and the time.== The context grows in a straight line because each step appends its own 300 tokens once; earlier prompts are not appended again, because they are already in it.

An everyday version: a diary that gains one page a day is 20 pages long on day 20. If you re-read it from the start every morning, you have read $1 + 2 + \cdots + 20 = 210$ pages in total; the diary never became 210 pages.

> [!note] Two numbers for the "final context"
> One slide gives the final context as $1{,}000 + 20\times300 = 7{,}000$ and the next as $1{,}000 + 19\times300 = 6{,}700$. ==Both are right: 6,700 is what call 20 reads, and 7,000 is the transcript after call 20's own step is appended.==

![[02 - Attachments/CS5326_L13_context_cost.svg|620]]

*[[#^eq-5|Eq. (5)]] for $c = 1{,}000$ and $t = 300$. The context sent at call $n$ (blue) grows linearly and is 6,700 tokens at call 20; the total read across all calls (orange) grows quadratically: 77,000 at $n = 20$ and 274,000 at $n = 40$.*

==**The context window is the agent's scarcest resource.** **Prompt caching** softens the cost: the provider saves the model's internal computation== (the KV cache, the stored attention keys and values of earlier tokens, [[Lecture_06_Decoding_KV_Cache_MQA_GQA_FlashAttention|Lecture 6]]) ==on the unchanged opening (**prefix**) of a prompt, and charges less when the next call begins the same way. A ReAct agent's context only appends, so nearly all of it is reused. But caching lowers the price of re-reading, not the length: the context is just as long and fills the window just as fast.==

### 2.8 Strengths and limits of ReAct

Yao et al. (2022) report, with only one or two examples in the prompt:
- On ==**ALFWorld**, a text-based household task benchmark, ReAct beat supervised and reinforcement-learning baselines by 34 points of success rate. **Success rate** is tasks completed divided by tasks attempted, and a point is one percentage point.==
- On ==**WebShop**, an online shopping benchmark, the gain was 10 points.==
- ==On question answering, grounding each step in a lookup reduced hallucination.==

Limits:
- ==**ReAct is greedy:** it commits to one step at a time and cannot go back and try another branch.== *(Tree search over ReAct-style steps, LATS (Language Agent Tree Search) in [[Lecture_11_Inference_Time_Improvements_Part1#7.12 LATS - search with a real environment|Lecture 11 §7.12]], is one remedy.)*
- ==**Every thought and observation stays in the prompt**, so long tasks overflow the context== ([[#2.7 What a long run costs|§2.7]]).
- ==**Free-text actions must be parsed, and parsing breaks if the model rephrases.**== An action is a line of free text, and the controller extracts the tool and its argument by pattern matching. `Action: search[K2 height]` parses; `Action: I will search for the height of K2`, `Action: Search("K2 height")` and `Action: search[K2 height` (a missing bracket) do not, so the step is lost. ==Structured function calling, in the tools part of the unit, fixes this.==
- ==**A failed run teaches the next run nothing:** the context lasts only for the run== ([[#2.6 Step, run and attempt|§2.6]]), ==so a second attempt starts again from the question alone.==

### 2.9 Reflexion - learning from a failed attempt

A ReAct agent that fails and tries again starts from the same prompt, so it will often make the same mistake, because nothing it learned survived. People do not work this way: after a failure we remember what went wrong.

**Idea.** ==**Reflexion**== (Shinn et al., 2023) ==adds a **note to self**. After a failed attempt, the agent writes a short lesson in plain language and stores it, and the next attempt starts with the stored lessons in its prompt. The model's weights never change.==

The paper calls this ==**verbal reinforcement learning**: classical reinforcement learning sends back a number (a reward) and changes weights, while Reflexion sends back a sentence and changes the next prompt.==

![[02 - Attachments/L13_react_vs_reflexion.png|680]]

*ReAct versus Reflexion on a second attempt. Left: ReAct keeps nothing from the last attempt, so the robot walks into the glass door again ("The exit is straight ahead. I am sure of it."); attempt 1 ended the same way. Right: Reflexion's episodic memory holds a note ("the door is glass. Use the handle."), so the stored lesson changes the next attempt while the model weights do not change.*

*(Expanding on this: ==in the paper the lesson is triggered by a failure signal such as a failed unit test or an environment's "task failed"==, so Reflexion inherits the caveat of [[#1.7 What a task needs, and what a retry buys|§1.7]]: ==it helps only when the failure is noticed. Where ReAct's retry lives inside a run, Reflexion works across attempts, which is why it needs a memory that outlives the context.==)*

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Task success ([[#^eq-1\|eq. (1)]]) | ==$P = p^n$, steps independent, all must succeed== | [[#1.6 The price of freedom - why long tasks fail\|§1.6]], [[#1.8 Worked example - a 20-step task\|§1.8]] |
| Half-life length ([[#^eq-2\|eq. (2)]]) | ==$n_{1/2} = \ln 0.5/\ln p$; general target $n = \ln P/\ln p$==, the longest task with $p^n \ge P$ | [[#1.6 The price of freedom - why long tasks fail\|§1.6]], [[#1.9 How per-step reliability compounds, and the limits of the formula\|§1.9]] |
| Required per-step success ([[#^eq-3\|eq. (3)]]) | ==$p = P^{1/n}$==, minimum for $p^n \ge P$ | [[#1.7 What a task needs, and what a retry buys\|§1.7]] |
| Retry ([[#^eq-4\|eq. (4)]]) | ==$p_k = 1 - (1-p)^k$, $P_k = (1-(1-p)^k)^n$, $k$ attempts==, independent attempts and steps | [[#1.7 What a task needs, and what a retry buys\|§1.7]], [[#1.8 Worked example - a 20-step task\|§1.8]] |
| Context at call $i$ | ==$c + (i-1)t$== tokens, $i \in \{1, \dots, n\}$ | [[#2.7 What a long run costs\|§2.7]] |
| Total tokens read ([[#^eq-5\|eq. (5)]]) | ==$nc + t\,n(n-1)/2$== input tokens over $n$ calls | [[#2.7 What a long run costs\|§2.7]] |

---

## Summary

- **The agent loop ([[#1. The Agent Loop|§1]])**
  - [[Lecture_11_Inference_Time_Improvements_Part1|Lecture 11]]'s methods end with text; the user is the loop. An agent closes three gaps: it can look things up, change things, and see results.
  - Agent = model in a loop with feedback: the model chooses, the controller executes, the result returns as text.
  - Who decides the next step: nobody (chatbot), the programmer (workflow), the model at run time (agent).
  - Four questions: goal, hands, driver, feedback; driver and feedback decide agency. A plan run blind passes driver and fails feedback.
  - Six verdicts; read the pattern, not a count; approval limits authority, not agency; judge from the record of actions.
  - $P = p^n$: at $p = 0.95$, 20 steps succeed about 36% of the time, and $n_{1/2} \approx 13.5$. A 0.9 target allows only about 2 steps.
  - One retry per step ($p_2 = 0.9975$) lifts 20-step success to about 95%; detecting and repairing failure beats a slightly better model, if failures are noticed, retries independent, and the right attempt recognizable.
  - 0.99 vs 0.95 per step is a 69-step vs a 14-step task. The formula assumes independence, fatal failures and perfect detection.
  - Four components: LLM, tools, memory, planning, with a controller around them; a teaching map, not an architecture.

- **ReAct and Reflexion ([[#2. ReAct and Reflexion|§2]])**
  - Chain of thought thinks without looking; action-only agents look without thinking. ReAct interleaves Thought, Action and Observation.
  - The controller inserts the Observation; stopping generation at "Observation:" keeps the model from inventing tool replies.
  - Loops end by the model finishing (check the answer), a limit (enforced in the controller, not the prompt), or a need for a person; report Complete, Partial or Blocked.
  - Step, run, attempt: retries inside a run keep the context; a new attempt starts fresh.
  - Context grows linearly ($c + (i-1)t$), total tokens read quadratically ($nc + t\,n(n-1)/2$): 77,000 for 20 steps, 274,000 for 40. Prompt caching cuts the price, not the length.
  - ReAct beat baselines by 34 points on ALFWorld and 10 on WebShop, but is greedy, overflows the context, breaks on rephrased actions, and forgets between attempts.
  - Reflexion stores a plain-language lesson after a failed attempt and prepends it next time: verbal reinforcement learning, no weight change.
