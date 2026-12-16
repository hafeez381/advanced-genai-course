## A. What an agent is, and how to test for one ([[Lecture_13_LLM_Agents#1.1 Where the last unit stopped|§1.1–1.5]])

A chat model only writes text. This block defines what makes a system an agent and gives four questions to test any system.

- **Chat has three gaps.** The model can't look things up (its **memory** is stale), can't **change** anything (you carry out its advice), and never sees results (so it can't **correct course**). In chat, **you are the loop**.
- **An agent closes all three gaps** with a **frozen model** (fixed weights) running in a feedback loop:
  1. The model chooses an action.
  2. The **controller** (external program) runs it in the **environment** (files/websites/DB/other programs).
  3. The result comes back as text.
  4. The model reads the result and chooses again, until the goal is met or a limit is hit.
- **Who decides the next step:**

| System   | Who decides the next step                                 |
| -------- | --------------------------------------------------------- |
| Chatbot  | nobody (there is only one step)                           |
| Workflow | the programmer, steps fixed in code, model fills in steps |
| Agent    | the model, at run time                                    |

- **Four questions.** **Goal** asks what outcome is wanted and whether it can be checked. **Hands** asks whether the system acts beyond text. **Driver** asks whether the model chooses the order. **Feedback** asks whether results change the next step. Goal and Hands set up the task; **Driver and Feedback decide agency**.
- **Verdicts:**
  - Fails Hands: non-agentic, it only writes.
  - Fails Driver: non-agentic, it's a workflow.
  - Passes Driver but fails Feedback: non-agentic, a plan run blind.
  - Passes all four: agentic.
  - A fixed process with one agentic step: hybrid, and you name that step.
  - Actions not visible: insufficient evidence.

## B. Compounding reliability and retries ([[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|§1.6–1.9]])

An agent takes many steps, and each step can fail. This block shows how quickly the failures add up and what a retry can fix.

$$P=p^n,\qquad n_{\max}=\Big\lfloor\frac{\ln P}{\ln p}\Big\rfloor,\qquad n_{1/2}=\frac{\ln 0.5}{\ln p},\qquad p_{\min}=P^{1/n}$$

- **Reading:** A task with $n\in\{1,2,\dots\}$ steps succeeds only if every step succeeds. When the steps are independent, the task success $P\in(0,1)$ is the per-step success $p\in(0,1)$ multiplied by itself $n$ times, so **a small drop in $p$ becomes a large drop in $P$ when $n$ is large**. The other three formulas solve the same equation. $n_{\max}$ is the largest number of steps that keeps the success at $P$ or above, $n_{1/2}$ is the number of steps where it falls to 50%, and $p_{\min}$ is the per-step success that $n$ steps need.
- **Why the inequality flips:** start from $p^n\ge P$, which gives $n\ln p\ge\ln P$. Dividing by $\ln p<0$ flips it to $n\le\ln P/\ln p$.
- Freedom costs reliability, because one bad step can spoil everything after it.
- **Retries** allow up to $k\ge1$ independent attempts per step, with $k=1$ meaning no retry:

$$p_k=1-(1-p)^k,\qquad P_k=\big(1-(1-p)^k\big)^n$$

- **Reading:** $p_k$ is the chance that a step succeeds within $k$ attempts, and $P_k$ is the chance that all $n$ steps do. **A few retries raise the success of a long task a lot.** With $p=0.9$ and $n=20$, the task succeeds 12% of the time without retries and 82% with $k=2$.
- These hold because all $k$ attempts fail with probability $(1-p)^k$ since $P(\text{attempt fails at step})=1-p$, and $P(\text{at least one attempt succeeds})$ = $p_k$ is the complement of that. All $n$ succeed with prob $P_k=(p_k)^n$
- **Detecting and repairing a failed step beats a slightly better model.** Judge every component by whether it raises $p$ or lets the agent detect and repair failures.
- **A retry works only if** three things hold: 
	1. the failure is noticed, 
	2. the retry is a fresh independent attempt, and 
	3. the correct attempt can be recognized (the verifier's job).
- **Limits of the formula:**
  - Failures are not really independent, since a wrong early assumption spoils later steps.
  - Not every failure is fatal, since agents sometimes recover.
  - Failure detection is not perfect, and detecting failures is the hardest part.
  - If a fixed sequence works, use a workflow, which is cheaper and more predictable.

## C. The four components ([[Lecture_13_LLM_Agents#1.10 The four components|§1.10–1.11]])

Block B showed that an agent must act, remember and recover from errors. This block names the part of the system that does each job.

- **Context** is all the text the model gets on one turn. The **context window** is the maximum number of tokens it accepts.
- **Around the controller sit four components**, each defined by what goes wrong without it:

| Component | Job | Without it |
|---|---|---|
| LLM | makes the decisions | there is no agent |
| Tools | read and change the environment | it can only talk |
| Memory | holds what outlives the prompt or conversation | it repeats itself and forgets |
| Planning | breaks the goal into steps and revises on failure | it wanders |

- **Retrieval is both a tool and memory**, model with retrieval = Augmented LLM
- Reasoning models plan inside their hidden thinking.
- **Gap left open:** the map says what an agent has, not **how one step is written** or **how failures are noticed**. ReAct answers that.

## D. ReAct: one step, the loop, and how it ends ([[Lecture_13_LLM_Agents#2.1 Before ReAct - two half-solutions|§2.1–2.6]])

The components do not say what one step looks like. ReAct gives the format of a step, the loop that runs it, and the ways it ends.

- **Before ReAct there were two half-solutions.** Chain-of-thought reasons from memory only, so wrong facts persist. Action-only agents call tools without reasoning, so they lose track of the goal.
- **ReAct** (reason plus act) interleaves three parts:
  - **Thought** is free text that changes nothing and records state and intent.
  - **Action** is a tool request.
  - **Observation** is the tool's real reply. It is **inserted by the controller, never generated by the model**.
- **Implementation:** a prompt with the tool list and one or two example traces (in-context learning, no training), plus a controller loop:
  1. Set $C_1$ to the instructions, examples and question.
  2. Generate $y_i=M(C_i)$, with the stop string `"Observation:"`.
  3. If $y_i$ contains `"Answer:"`, return it.
  4. Parse the action $a_i$, run it, and get the observation $o_i$.
  5. Set $C_{i+1}=C_i\,\Vert\,y_i\,\Vert\,\text{"Observation: "}\,\Vert\,o_i$ (add observation to context). Repeat up to `max_steps`, then return "stopped: step limit reached".
- **Loop symbols:** $C_i\in\mathcal V^*$ is the context at call $i$ over the token vocabulary $\mathcal V$. $M:\mathcal V^*\to\mathcal V^*$ is the model. $\Vert$ is concatenation.
- **Both safeguards live in the controller, not the model.** The stop at "Observation:" prevents invented replies, and the step limit bounds the run. **The model only writes text; the controller does everything else.**
- **Three exits.** 
	1. The model finishes, and you verify the answer by a rule, a test or an LLM judge. 
	2. A limit on steps, time or spend is hit; a limit stated only in the prompt is just a request. 
	3. The agent needs a person, for missing information, permission or a conflict.
- **Three statuses.** **Complete** means every requirement was checked and unknowns are stated. **Partial** means it stopped early. **Blocked** means it cannot continue.
- **Step vs run vs attempt.** 
	1. A **step** is one loop: Thought, Action, Observation trip. 
	2. A **run** is all the sequence of steps sharing one growing context. 
	3. An **attempt** is one run at a task, and a new attempt starts from a fresh context. Retrying a step stays inside a run; Reflexion works across attempts.

## E. Cost of a long run, ReAct's limits, and Reflexion ([[Lecture_13_LLM_Agents#2.7 What a long run costs|§2.7–2.9]])

The ReAct loop puts every step back into the prompt. This block works out what that costs, lists the limits of ReAct, and shows how Reflexion fixes one of them.

- **The context only grows, and the model keeps nothing between calls**, so every call re-reads the whole history:

**Size of context at one call** & **total read across all calls:**
$$\text{prompt}_i=c+(i-1)t,\qquad \text{total}=\sum_{i=1}^{n}\text{prompt}_i=nc+t\,\frac{n(n-1)}{2}$$

- **Reading:** The prompt at call $i\in\{1,\dots,n\}$ holds the $c\ge0$ starting tokens plus the $t\ge0$ tokens ($y_i$) added by each of the $i-1$ earlier steps, with one call per step. **Every call reads the whole history again**, so the total is the sum of all $n$ prompts.
- **What grows how fast:** the context at one call grows linearly, which hits the window limit. The total input tokens grow quadratically, which drives the bill and the time.
- **Common error:** the total is not the window size. The window only needs the last prompt, $c+(n-1)t$. The final transcript is $c+nt$.
- **The context window is the agent's scarcest resource.**
- **Prompt caching** reuses the KV (key–value) cache of the unchanged prefix. ReAct only appends, so almost all of it is reused. **Caching lowers the price, not the context length.**

- **Four limits of ReAct:**
  1. **Greedy:** it can't backtrack (tree search such as LATS, Language Agent Tree Search, is one fix).
  2. **Context overflow:** everything stays in the prompt.
  3. **Brittle free-text parsing:** (used to parse actions) fixed by structured function calling.
  4. **Forgets across attempts.** new attempt uses fresh context

- **Reflexion fixes limit 4.** After a failed attempt, the agent writes a plain-language lesson to episodic memory and prepends it to the next attempt's prompt.