---
type: study-aid
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[RA4.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Full notes: [[RA4_Agent_Memory]]
Related: [[Lecture_13_LLM_Agents#1.10 The four components|Lecture 13 (agent components)]], [[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt|Lecture 13 (Reflexion)]], [[ATML_Lecture_13 - Model Compression#9. Compressing the KV Cache|ATML L13 (KV-cache compression)]]
%% nav:end %%

# RA4 Cheatsheet — From Storage to Experience: Evolution of LLM Agent Memory (Luo, Tian et al., Findings of ACL 2026)

*Exam cheatsheet for [[RA4_Agent_Memory]]. Scope: the whole paper, main text ([[#1. Motivation and Framing|§1]]–[[#7. Conclusion and Limitations|§7]]) and Appendices A–D ([[#8. Appendix A - Overview and Contributions|§8]]–[[#11. Appendix D - Datasets and Benchmarks|§11]]).*

## Topic Inventory

- The Story in One Chain
- 1. Motivation and Framing
  - 1.1 The problem
  - 1.2 Two obstacles
  - 1.3 Three stages, three RQs
- 2. Formal Definitions
  - 2.1 Agent with memory
  - 2.2 The three stages as operators
- 3. Drivers (RQ1, Why)
- 4. Evolutionary Path (RQ2, How)
  - 4.1 Storage modes
  - 4.2 Reflection modes
  - 4.3 Experience modes
  - 4.4 Reflection versus experience
- 5. Transformative Experience (RQ3, What)
  - 5.1 Active exploration
  - 5.2 Cross-trajectory abstraction
- 6. Future Directions
- 7. Conclusion and Limitations
- 8. Appendix A - Overview and Contributions
- 9. Appendix B - Representative Works
  - 9.1 Storage works
  - 9.2 Reflection works
  - 9.3 Experience works
- 10. Appendix C - Multimodal Memory
- 11. Appendix D - Datasets and Benchmarks
  - 11.1 Storage-stage benchmarks
  - 11.2 Reflection-stage benchmarks
  - 11.3 Experience-stage benchmarks
- Formula Summary Sheet
- Summary

---

## Concept Map

![[02 - Attachments/CS5326_RA4_concept.svg|760]]

*Policy reads memory retrieved from an external repository ([[#2.1 Agent with memory|§2.1]]). Three drivers ([[#3. Drivers (RQ1, Why)|§3]]) push memory Storage → Reflection → Experience ([[#4. Evolutionary Path (RQ2, How)|§4]]); Experience adds exploration and abstraction, which feed each other ([[#5. Transformative Experience (RQ3, What)|§5]]).*

---

## The Story in One Chain

*Each stage exists because the one before it fails somewhere. Retell this chain and the rest of the survey hangs off it.*

![[02 - Attachments/CS5326_RA4_failure_chain.svg|820]]

*Top row: the driver behind each stage and its two sub-dimensions ([[#3. Drivers (RQ1, Why)|§3]]). Middle row: the stages with their modes ([[#4. Evolutionary Path (RQ2, How)|§4]]). Pink row: how each stage fails, which is what the next stage fixes. Bottom: inside Experience, exploration (mechanisms and dimensions, two separate lists) and abstraction (mechanisms and granularity) feed each other ([[#5. Transformative Experience (RQ3, What)|§5]]).*

1. **Start: the LLM agent is stateless.** Each call sees only its context, so across a long task it drifts from its goal and repeats the same errors ([[#1.1 The problem|§1.1]]).
2. **Driver 1, long-term consistency (the primary, early driver), answered by Storage.** The driver has two sides: consistency of **state** (keep reasoning states, sync the world picture, keep a stable persona) and of **goals** (hold the high-level goal so local steps don't drift). Storage records each trajectory $\tau_i$ faithfully, one entry per run. The research is about fitting an ever-growing history into a limited context: **linear** (longer windows, dropping tokens), then **vector** (embed trajectories, retrieve by similarity, recency and importance), then **structured** (databases, memory hierarchies like MemGPT, knowledge graphs) ([[#4.1 Storage modes|§4.1]]).
3. **Storage fails.** It stores everything the model did, including hallucinations, logic errors and failed attempts. In a changing world, old entries go stale yet still look relevant, so similarity search keeps returning them. And memory grows linearly, so errors spread through it ([[#3. Drivers (RQ1, Why)|§3]]).
4. **Driver 2, dynamic environments (the more enduring driver), answered by Reflection.** Its two sides are **temporal validity** (knowledge goes stale silently) and **causal structure** (effects arrive late and cascade). Reflection turns memory from a recorder into a critic: evaluate each trajectory and store a corrected lesson $m'_i$, using **introspection** (the model critiques itself), **environment** (real outcomes as anchors) or **coordination** (other agents reach consensus) ([[#4.2 Reflection modes|§4.2]]).
5. **Reflection fails.** It works one trajectory at a time, so its lessons are fragmented and tied to the task they came from: costly to retrieve and a burden on inference for a new task, with no transferable strategy. Per-trajectory lessons can still grow memory linearly, and agents strongly tend to follow successful past runs, which can fail after a minor shift in context ([[#4.3 Experience modes|§4.3]]).
6. **Driver 3, continual learning (the ultimate driver), answered by Experience.** Its two sides are **storage constraints** (unbounded growth spreads errors) and the **need for experience** (episodic, task-bound memory must be abstracted). Experience induces a short rule set $\mathcal K$ from a whole batch of similar trajectories, far shorter than the batch (the Minimum Description Length, or MDL, principle, [[#^eq-6|eq. (6)]]). $\mathcal K$ is a policy prior that works on unseen tasks, with no trajectory matching. It can be **explicit** (text rules, code, skills), **implicit** (in the weights or as latent vectors) or **hybrid** (an explicit buffer periodically distilled into the weights) ([[#4.4 Reflection versus experience|§4.4]]).
7. **What makes Experience work (RQ3).** Exploration actively gathers new trajectories, abstraction turns them into priors, and the priors steer the next exploration. This loop is the engine of self-evolution.
   - **Exploration** ([[#5.1 Active exploration|§5.1]]) has two separate breakdowns, not paired with each other. *Mechanisms* say how it is driven: **reward-based** (rewards pull towards valuable states), **curriculum-based** (tasks of rising difficulty), **reuse-based** (abstract and reuse past trajectories so exploration is efficient). *Dimensions* say what grows: **breadth** (curiosity in unfamiliar environments), **depth** (skills in specialized tasks), **strategy** (better long-horizon decision paths).
   - **Abstraction** ([[#5.2 Cross-trajectory abstraction|§5.2]]) has *mechanisms*: **contrastive induction** (compare successful and failed trajectories to find where a strategy works), **action distillation** (group low-level action sequences into reusable higher-level patterns) and **code encapsulation** (package recurring behaviour as reusable functions) give shallow or intermediate experience, and **gradient internalization** (fine-tune groups of trajectories into the weights) gives deep experience. *Granularity*: **shallow** is natural-language rules, **intermediate** is code or plan templates, **deep** is the weights. Deeper generalizes further but is less interpretable.
8. **What is still open.** The future directions are **benchmarks for experience** (Experience can barely be measured: 4 Experience benchmarks against 14 Storage and 15 Reflection, [[#11.3 Experience-stage benchmarks|§11.3]]), **active memory perception** (retrieval is still triggered passively, so the agent should decide whether a task needs memory and which type), **working-memory organization** (within-task working memory becomes the bottleneck on long tasks), **distributed shared memory** (agents share memory only by talking to each other, which is slow and noisy) and **multimodal memory** (still mostly at the Storage stage) ([[#6. Future Directions|§6]]).
9. **The lesson.** Memory evolves by gaining information density and abstraction, not capacity. The stages overlap rather than replace each other, and the survey's case is qualitative, with no quantitative comparison across stages ([[#7. Conclusion and Limitations|§7]]).

---

## 1. Motivation and Framing

### 1.1 The problem

- **LLM agent** = LLM + external tools + modular components → planning, tool use, environment interaction (ReAct).
- LLMs are **stateless**: each call sees only its context ([[Lecture_13_LLM_Agents#2.7 What a long run costs|L13 §2.7]]).
- Consequence: no logical consistency across multi-step tasks, no learning from past interactions, recurring reasoning errors.
- **Memory** = the architectural cornerstone of agents and the path to **self-evolution** (an agent improving itself from its own experience).

### 1.2 Two obstacles

| Obstacle                       | Meaning                                                                                                                                                                                                                                                   |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Paradigmatic fragmentation** | Two weakly integrated paradigms: **engineering** (OS-style memory management, e.g. MemGPT paging between main context and external storage) vs **cognitive science** (simulating human memory, e.g. MemoryBank's Ebbinghaus forgetting curve).            |
| **No technological synthesis** | Most papers improve one isolated step of memory processing (only writing, only retrieving, or only updating memories). Nobody has identified which key technologies actually drove progress, so there is no roadmap of what is robust enough to build on. |

- Prior surveys: Zhang et al. (2024) list engineering modules but don't explain why memory moved from one design to the next; Hu et al. (2025b) describe how memory is written, managed and retrieved, but sort methods into fixed functional categories rather than an evolution.

### 1.3 Three stages, three RQs

| Stage | Role |
|---|---|
| **Storage** | Faithful recording of past trajectories |
| **Reflection** | Evaluation loop that manages and refines records |
| **Experience** | Prospective guidance: abstract behaviour patterns from clusters of interactions |

| RQ  | Question                         | Answer                                                                                                |
| --- | -------------------------------- | ----------------------------------------------------------------------------------------------------- |
| RQ1 | **Why** does memory evolve?      | Long-range consistency, dynamic environments, continual learning ([[#3. Drivers (RQ1, Why)\|§3]])     |
| RQ2 | **How** does it evolve?          | Storage → Reflection → Experience ([[#4. Evolutionary Path (RQ2, How)\|§4]])                          |
| RQ3 | **What** does Experience change? | Active exploration + cross-trajectory abstraction ([[#5. Transformative Experience (RQ3, What)\|§5]]) |

![[02 - Attachments/RA4_fig1_overview.png|780]]

*Survey Fig. 1: Reason/Act loop produces a trajectory (state summaries, CoT, actions, feedback); Store → Reflect → Abstract; Storage modes (linear, vector, structured), Reflection modes (introspection, environment, coordination), Experience modes (explicit, implicit, hybrid) each updated by an evolver that learns from $N$ trajectories.*

---

## 2. Formal Definitions

### 2.1 Agent with memory

$$a_t \sim \pi_\theta(a_t \mid I, o_t, m_t), \qquad m_t = \operatorname{Retrieve}(\mathcal M, o_t) \qquad\qquad\text{(1)}$$
^eq-1

| Symbol | Meaning |
|---|---|
| $\theta$ | LLM parameters (frozen parametric knowledge) |
| $\pi_\theta$ | Policy: context → distribution over action space $\mathcal A$ |
| $I$ | Static system instruction |
| $o_t \in \mathcal O$ | Observation at step $t$ |
| $\mathcal M$ | **Global memory repository**: an external store that connects what the frozen weights $\theta$ know with an environment $E$ that keeps changing |
| $m_t$ | **Retrieved instantiation**: the part of $\mathcal M$ fetched for $o_t$ and put into the context at step $t$ |

- Stages are ranked by **how much processing past trajectories get**: kept raw (Storage), corrected one at a time (Reflection), abstracted across many (Experience). The survey calls this the "degree of utilization of memory".
- **Stages do not fully replace each other**: a mechanism can keep earlier-stage traits.

### 2.2 The three stages as operators

$$\tau = \langle(o_1, a_1), \dots, (o_T, a_T)\rangle \qquad\qquad\text{(2)}$$
^eq-2

$$\mathcal M_{\text{raw}} = \{\tau_i\}_{i=1}^{N}, \qquad \tau_i \in \mathcal T \qquad\qquad\text{(3)}$$
^eq-3

$$m'_i = \mathcal F_{\text{ref}}(\tau_i \mid \phi), \qquad \mathcal F_{\text{ref}} : \mathcal T \to \mathcal S, \qquad \mathcal M \leftarrow \mathcal M \cup \{m'_i\} \qquad\qquad\text{(4)}$$
^eq-4

$$\mathcal T_{\text{batch}} = \{\tau_i \mid \operatorname{Sim}(\tau_i, \tau_j) > \epsilon\} \subset \mathcal M_{\text{raw}} \qquad\qquad\text{(5)}$$
^eq-5

$$\boxed{\mathcal K = \mathcal F_{\text{exp}}(\mathcal T_{\text{batch}}) \quad \text{s.t.} \quad \lvert\mathcal K\rvert \ll \sum_{\tau\in\mathcal T_{\text{batch}}}\lvert\tau\rvert} \qquad\qquad\text{(6)}$$
^eq-6

| | Storage | Reflection | Experience |
|---|---|---|---|
| Operator | identity copy | $\mathcal F_{\text{ref}}$: one trajectory → one refined unit | $\mathcal F_{\text{exp}}$: batch of similar trajectories → rule set $\mathcal K$ |
| Goal | **raw fidelity**: one memory entry per execution trace, unchanged | **quality density**: keep only useful, corrected content (a **semantic filter**) | **cross-trajectory abstraction**: compress many trajectories into a few rules (**MDL**) |
| Output | $\tau_i$ | $m'_i$ (critique or corrective insight, criteria $\phi$), stored as an independent entry that separates the useful logic from the trajectory's noise | $\mathcal K$ = **policy prior**: lifts $\pi_\theta$ from rule-consistent actions to decisions at a higher abstraction level |

- $\mathcal T$ = space of all trajectories; $T$ = steps in one run; $\mathcal S$ = space of evaluated or corrected reasoning paths.
- **MDL** (Minimum Description Length): prefer the hypothesis minimizing $L(H) + L(D \mid H)$. Eq. (6) says abstraction is compression: the rules must be far shorter than the trajectories they summarize (cf. rate–distortion, [[ATML_Lecture_13 - Model Compression#2.3 The rate–distortion objective|ATML L13 §2.3]]).
- Reflexion's stored lesson ([[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt|L13 §2.9]]) is an $m'_i$.

> [!note] Unclear in source
> [[#^eq-5|Eq. (5)]] leaves $\tau_j$ unbound; read as a reference trajectory (cluster centre). "Topologically similar" is not defined.

![[02 - Attachments/CS5326_RA4_operators.svg|760]]

*Storage copies each $\tau_i$ ([[#^eq-3|eq. (3)]]); Reflection maps each $\tau_i$ to $m'_i$ ([[#^eq-4|eq. (4)]]); Experience maps a batch to a much smaller $\mathcal K$ ([[#^eq-6|eq. (6)]]).*

---

## 3. Drivers (RQ1, Why)

| Driver                    | Status                                 | Sub-dimensions                                                                                                                                                                                                                                                                                                                       |
| ------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Long-term consistency** | **Primary impetus of early evolution** | LLMs are coherent only locally (inside the context); over many steps → redundant exploration, accumulating errors, broken reasoning. **State**: keep reasoning states (Tree of Thoughts), keep the agent's picture of the world in sync with the real environment, store interactions as persistent persona traits so behaviour stays uniform (Generative Agents). **Goals**: store the high-level goal explicitly, so locally sensible steps don't drift away from it; **shared goal memory** coordinates multi-agent systems ([[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail\|L13 §1.6]]). |
| **Dynamic environments**  | **More enduring impetus**              | **Temporal validity**: knowledge is conditional; **stale memory fails silently** and still looks semantically relevant, so similarity retrieval keeps returning it; memory needs active management: timestamps, decay of old entries, more flexible retrieval. **Causal structure**: actions have delayed, cascading effects, so memory must link causes to effects across time steps and support causally consistent world models. |
| **Continual learning**    | **Ultimate requirement**               | Open world → out-of-distribution patterns; without turning memory into reusable knowledge the agent stays in trial and error. **Storage constraints**: memory grows linearly; early fix was vectorization for capacity, but **unrestricted growth hurts** (errors propagate and contaminate learning) → deliberate policies for adding and deleting memories. **Need for experience**: most memory is **episodic** (records of specific episodes) and tied to one task (e.g. Reflexion), so it must be abstracted into experience that guides future tasks.                                                                             |

![[02 - Attachments/RA4_fig2_dynamic_env.png|680]]

*Survey Fig. 2. Left: the same query later retrieves stale but semantically matching memories, and the solution fails. Right: an action at $T_0$ causes feedback only at $T_k$, which causes feedback at $T_{k+1}$.*

- Research vision: logical consistency → dynamic adaptation → autonomous evolution.
- *(Mapping: consistency needs Storage; a changing world needs Reflection; learning beyond training data needs Experience.)*

---

## 4. Evolutionary Path (RQ2, How)

### 4.1 Storage modes

*Goal: resolve limited context window vs ever-growing history.*

| Mode | Mechanism | Research focus |
|---|---|---|
| **Linear** | Time-ordered token stream, **FIFO** | Extend the context window (change attention or position encoding, [[Lecture_04_Long_Context_Extension\|Lecture 4]]); sparsify: mechanically drop noise (keep only important tokens, compress prompts) |
| **Vector** | Embed trajectories in high-dim space; large capacity | **Retrieval optimization**: semantic proximity; weighting by **temporal decay** and **importance** (Generative Agents: recency, importance, relevance) |
| **Structured** | Explicit data structures; fixes linear storage's capacity limit and vector retrieval's fuzzy matches | Tables in relational databases; **hierarchies** that trade capacity against retrieval speed (MemGPT); **networks of entities and relations** (knowledge graphs) |

### 4.2 Reflection modes

*Storage ignores quality (hallucinations, logic errors, useless attempts). Reflection: **passive recorder → active critic**.*

| Mode | Feedback source | Does |
|---|---|---|
| **Introspection** | Model's internal knowledge, **no external feedback** | Correct errors inside trajectories; manage the memory **lifecycle** (add, update, delete); compress or distil long trajectories |
| **Environment** | External outcomes as anchors | Real outcomes anchor the critique, curbing hallucination; used to improve behaviour and calibrate the internal world model |
| **Coordination** | Society of heterogeneous agents | Agents with different roles reach consensus, covering each single agent's blind spots |

- Introspection uses the same model that made the error; environment feedback is independent ([[Lecture_13_LLM_Agents#1.7 What a task needs, and what a retry buys|L13 §1.7]]).

### 4.3 Experience modes

*Why move past Reflection: reflected memories are **fragmented and context-dependent** (costly retrieval); agents **follow successful trajectories**, so un-abstracted corrections break under small context shifts. Experience isolates similar trajectories from their specific contexts → compresses the repository and generalizes to unknown environments ("intuition").*

| Mode | Where it lives | Forms | Trade-off |
|---|---|---|---|
| **Explicit** | Symbolic, human-readable, editable | Natural-language policies; executable code; **evolvable skill library** (induce, reuse, refine) | Interpretable and editable, but retrieved text fills the context on every call (more prefill and KV reads, [[ATML_Lecture_13 - Model Compression#^eq-16\|ATML L13 eq. (16)]]) |
| **Implicit** | Model **parameters** | Fine-tuning; **latent variables** injected into hidden layers at inference | No inference overhead or context limit; opaque, needs training |
| **Hybrid** | Both: an explicit store and the weights | Cycle of accumulation and internalization. **Experience transfer**: explicit cache periodically compressed into weights | Aims for both: explicit memory for fast, editable updates now; internalized into weights later for cheap inference |

### 4.4 Reflection versus experience

| Dimension | Reflection | Experience |
|---|---|---|
| Signature | **Intra-trajectory transformation**: $\mathcal F_{\text{ref}}(\tau_i \mid \phi) = m'_i$ | **Inter-trajectory induction**: $\mathcal F_{\text{exp}}(\mathcal T_{\text{batch}}) = \mathcal K$ |
| Output | $m'_i$ tied to original task context | Universal rules/skills $\mathcal K$, not tied to any specific scenario |
| Retrieval | Retrieved for semantically similar past tasks | Policy prior for **unseen** scenarios, no trajectory matching |
| Examples | Reflexion, CLIN, AgentFold | FLEX, MemSkill, SkillRL |

- Path: faithful recording → error correction → high-order abstraction.
- Not every paper that says "experience" fits the survey's concept (representative works: [[#9. Appendix B - Representative Works|§9]]).

---

## 5. Transformative Experience (RQ3, What)

### 5.1 Active exploration

- **Passive recorder → goal-driven collector of experience.** Exploration is **memory-centric**: experience steers it, its outcomes are abstracted back.

Two independent classifications: **mechanisms** say *how* exploration is driven, **dimensions** say *which direction* capability grows. Any mechanism can serve any dimension; the paper pairs none of them.

**Exploration mechanisms** (evolved from random exploration → intrinsic motivation and feedback):

| Mechanism | How it drives exploration |
|---|---|
| **Reward-based** | Design and optimize immediate rewards that pull the agent toward valuable states |
| **Curriculum-based** | Generate and adjust task sequences of rising difficulty |
| **Reuse-based** | Abstract and reuse past trajectories to explore efficiently |

**Exploration dimensions** (which boundary of capability expands):

| Dimension | What grows |
|---|---|
| **Breadth** | Fills knowledge gaps in unfamiliar environments, driven by **curiosity**, turning memory into structured experience |
| **Depth** | High-order skills within specialized (vertical) tasks |
| **Strategy** | Decision paths, so long-horizon planning gets more precise |

### 5.2 Cross-trajectory abstraction

- Isolated trajectories → **universal patterns** → **stable policy priors**. Reflection corrects **within** one trajectory; abstraction induces **across** trajectories. Lets the agent decide above specific action sequences: prospective guidance on unknown tasks, underlying regularities.
- **Granularity** = how far the result departs from the original trajectories; it sets both the generalization boundary and the interpretability.

| Mechanism | Operation | Granularity produced |
|---|---|---|
| **Contrastive induction** | Compare successful and failed trajectories to find where a strategy works and where it fails | Shallow or intermediate (Fig. 3 groups these three together) |
| **Action distillation** | Group low-level action sequences into reusable higher-level patterns | Shallow or intermediate |
| **Code encapsulation** | Package recurring behaviour as reusable functions | Shallow or intermediate |
| **Gradient internalization** | Fine-tune trajectory groups into weights | Deep |

| Granularity | Form | Generalization | Interpretability |
|---|---|---|---|
| **Shallow** | Natural-language rules | lowest | highest |
| **Intermediate** | Execution skeletons (code, plan templates); NL redundancy removed completely | middle | middle |
| **Deep** | Weights: experience becomes decision-making intuition | highest | lowest |

![[02 - Attachments/RA4_fig3_abstraction.png|640]]

*Survey Fig. 3: trajectory groups feed four mechanisms; three (blue) give shallow/intermediate experience, gradient internalization (pink) gives deep experience in the weights.*

- **Exploration ⇄ abstraction feedback loop = the engine of self-evolution**: explore → abstract into priors → priors steer next exploration. High abstraction also avoids error propagation ([[#3. Drivers (RQ1, Why)|§3]]).

---

## 6. Future Directions

| Direction | Problem today | Goal |
|---|---|---|
| **Active memory perception** | Passive triggering retrieves indiscriminately; irrelevant or obsolete memory disrupts reasoning; recent work: autonomous retrieval controllers | Decide **whether** and **which type** of memory a task needs; on-demand invocation (fewer bytes per step, [[ATML_Lecture_13 - Model Compression#8.5 Three ways to speed up decoding\|ATML L13 §8.5]]) |
| **Working-memory organization** | Within-task working memory is the bottleneck on long horizons | Reorganize the task's history into flexible, editable segments so attention goes where it matters: keep the memory of separate sub-task stretches apart, revisit key decision points, prune adaptively |
| **Experience benchmarks** | Datasets test retrieval/denoising (Storage, Reflection) only | Test abstraction and generalization over the experience lifecycle; tied to **meta-learning** (learning how to learn), which self-evolving systems need; the survey's path is offered as the foundation |
| **Distributed shared memory** | Agents share memory only by talking to each other, which is slow and noisy | **Consensus memory systems** syncing individual and collective knowledge |
| **Multimodal memory** | Modalities not unified | **Memory units** (single stored entries) that bind all modalities of one event with **unified timing and semantics**: same time span, same meaning (e.g. the frames, speech and text of "user opened the fridge" in one entry); world-model integrity for embodied agents; current work: multimodal abstraction, cross-modal temporal alignment, efficient consolidation |

---

## 7. Conclusion and Limitations

- **Central claim:** memory evolution is **not capacity expansion** but higher **information density** and higher **cognitive abstraction**.

| Limitation | Detail |
|---|---|
| No quantitative comparison | Stages have different goals; no unified benchmark; models, environments and prompts differ |
| Overlap with learning paradigms | Experience (esp. implicit) overlaps fine-tuning, RL, meta-learning; **not** claimed as a new paradigm; the point is how these techniques sit inside memory-centric agents, bridging trajectories and parameter updates |
| Recency bias | Boom in 2024–2025, Experience coherent only from the second half of 2025; early works may be underweighted; some preprints not peer reviewed; prioritizes works with novel architectures or reproducible results |

- **Acknowledgment:** NSFC Young Scientists Fund (No. 62206233) and RMGS (2025 First Processing Cycle).

---

## 8. Appendix A - Overview and Contributions

- Stages ranked by **depth of trajectory utilization**: Storage = faithful preservation (capacity), Reflection = **recorder → evaluator** (fights hallucination, logic errors), Experience = cross-trajectory abstraction → **transferable, reusable heuristics**.
- Two shifts to reach Experience (exploration, abstraction) turn agents from **passive recipients** into **goal-driven collectors**, improving proactive generalization to unknown tasks.

| Claimed contribution | Content |
|---|---|
| **Scope and coverage** | Forward-looking overview; fixes missing evolutionary view and fragmentation; includes overlooked and newest work |
| **Organization and structure** | The three-stage framework organizes the drivers, the evolution path and the newest traits of the field |
| **Insights and critical analysis** | Evolutionary taxonomy keyed on **degree of utilization of past trajectories**; the two pivotal Experience traits (active exploration, cross-trajectory abstraction); open issues |
| **Timeliness and relevance** | "Inaugural year of LLM agents"; **first** evolutionary survey of agent memory; frontier through 2025 |

---

## 9. Appendix B - Representative Works

![[02 - Attachments/RA4_fig4_taxonomy.png|820]]

*Survey Fig. 4: stage → mode → 18 sub-categories → example systems, along the evolution path (green Storage, blue Reflection, pink Experience).*

### 9.1 Storage works

*Storage stays contaminated by the model's stochasticity and hallucinations.*

| Mode | Sub-category | Mechanism | Examples |
|---|---|---|---|
| Linear (FIFO) | **Context window adaptation** | Change attention, positional encoding or input structure; **more capacity, stored content unchanged** | StreamingLLM ([[ATML_Lecture_13 - Model Compression#9.3 Eviction\|ATML L13 §9.3]]), SelfExtend, PCW (Parallel Context Windows) |
| Linear | **Information sparsification** | **Mechanical denoising**: drop low-value tokens by statistics or attention scores; no reflection, no abstraction | H2O (evict by cumulative attention, [[ATML_Lecture_13 - Model Compression#9.3 Eviction\|ATML §9.3]]), Quest (query–key block retrieval, [[ATML_Lecture_13 - Model Compression#9.4 Selection with page summaries — Quest\|§9.4]]), LLMLingua (perplexity, [[ATML_Lecture_13 - Model Compression#9.8 Compression — shrink the input\|§9.8]]) |
| Vector | **Semantic retrieval** | Fetch memories near the query in embedding space; results come back as **raw past records**, not organized or abstracted | ARM-RAG (retrieves past reasoning chains), MemLong (retrieval-attention in decoding), Larimar (latent-matrix episodic memory, one-shot read–write) |
| Vector | **Weighted retrieval** | Score memories on several signals (recency, importance, relevance); better ranking, **still no abstraction** | MemoryBank (Ebbinghaus decay), Generative Agents / Stanford Town (relevance + recency + importance) |
| Structured | **Tabular database** | Relational DB as symbolic memory | ChatDB, DB-GPT (NL → SQL controller), MAC-SQL (multi-agent roles) |
| Structured | **Tiered architectures** | Layers like a computer's memory hierarchy: a small fast context plus a large slow store | MemGPT (main vs external context), SwiftSage (adjusts how much it retrieves), MemoChat, MemOS |
| Structured | **Semantic graphs** | Store entities and their relations as a graph; supports multi-hop reasoning (chaining facts) | MemLLM (stores subject–relation–object triplets), AriGraph (graph world model), GraphReader (coarse-to-fine traversal) |

### 9.2 Reflection works

*Raw storage mixes successes with hallucinations and invalid attempts → error accumulation, repeated failure.*

| Mode | Sub-category | Mechanism | Examples |
|---|---|---|---|
| Introspection (no external feedback) | **Error rectification** | Verify and repair via **self-critique** | Reflexion, TiM (keep only validated memories), LLM-MapRepair (consistency checks) |
| Introspection | **Dynamic maintenance** | Memory **lifecycle** | CAMA (updates knowledge schemas by clustering), Zep and Mem0 (keep structured entity relations up to date), OS-style controllers (MemGPT) |
| Introspection | **Knowledge compression** | Distil trajectories into compact units | MemOrb (extracts coherent character profiles), LEGOMem (splits interactions into modular procedural memories), AgentFold (**context folding**: keeps the working context small) |
| Environment (fixes introspection's **risk of factual inconsistency**) | **Environment modeling** | Align memory with environments, tools, user preferences | DEAL (world rules from demos), ToolMem (tool behaviour from outcomes), CLIN, EM (expectation–maximization) updates that keep memory consistent under distribution shift |
| Environment | **Decision optimization** | **Memory management as a learnable policy** from rewards | Memory-R1 (discrete memory actions from outcome rewards), MDSF (refines memory with value-annotated trajectories), Self-Goal (prune goal hierarchies) |
| Coordination | **Multi-dimensional calibration** | Several agents with different roles manage memory together | MIRIX (core, episodic, semantic modules), CoGent (perception, caching, execution roles), CSR (collaborative reflection across roles) |

### 9.3 Experience works

*Why: reflection is trajectory-level (no transferable strategy), grows memory linearly, causes **trajectory following** (copying past runs instead of reasoning) → Experience extracts context-independent wisdom for **zero-shot transfer**.*

| Mode | Sub-category | Mechanism | Examples |
|---|---|---|---|
| Explicit | **Heuristic guidelines** | Turn intuition into natural-language rules, later into structured graphs of rules | ReasoningBank (**success vs failure contrast**), dynamic "prompt lists" (Suzgun et al.), ArcMem (experience graphs), FLEX (modular, composable rule units), LightMem |
| Explicit | **Procedural primitives** | Turn reasoning chains into **executable** skills (functions), cutting planning | IPS (frequent action sequences → functions), AccelOpt (kernel-optimization skills), CASCADE (composed skills) |
| Implicit | **Latent modulation** | Encode experience as latent vectors injected into reasoning; **weights unchanged** | MemGen ("Memory Weaver" latent tokens), LatentEvolve (Fast Retrieval + Slow Integration) |
| Implicit | **Parameter internalization** | Train experience into the weights by distillation or RL | Hint distillation (Alakuijala et al.), AgentEvolver (**Experience Stripping**: drop retrieved text in training so the model must internalize it), Agent-LV (early experience, **no extrinsic reward**), Verl (RL + tool calls) |
| Hybrid ("**Accumulate–Internalize**") | **Experience transfer** | Fixes explicit memory's **storage explosion** and **retrieval latency**, and the weights lagging behind a changing environment | EvolveR (offline distillation → policy optimization), Hybrid-Replay and ReasoningBank (replay buffer; on-policy + off-policy updates) |

---

## 10. Appendix C - Multimodal Memory

- Inputs: text, audio, images; video = audio + vision. Needed for embodied navigation, web browsing. **Mostly at the Storage stage.**

| Aspect | Content |
|---|---|
| **Representation** | Dominant: **text-centred** (an MLLM, a multimodal LLM, converts everything to text) → loses non-textual information. Fix: dense originals stored **alongside** text summaries, multi-path indexing, shared embedding space. Trend: pure text → **hybrid** representations. |
| **Retrieval: parallel fusion** | Semantic, lexical and visual channels at once, combined by **rank fusion** |
| **Retrieval: hierarchical** | Coarse filter on summaries → original modality for precision (like Quest, [[ATML_Lecture_13 - Model Compression#9.4 Selection with page summaries — Quest\|ATML L13 §9.4]]) |
| **Retrieval: agent-driven** | Agent issues modality-specific queries over turns until sufficient |
| **Challenge: alignment** | Modalities differ in granularity and in how much meaning each signal carries, and one entity can look entirely different across modalities; misalignment loses recall and injects noise |
| **Challenge: temporal consistency** | Continuous time, events don't line up with fixed time windows (one action spans many frames) → adaptive segmentation, multi-scale indexing, hierarchical consolidation |
| **Challenge: consolidation and forgetting** | No unified cross-modal similarity; **validity differs by modality** (preferences last, scene state expires); consolidation loses perceptual detail |

- Future: cross-modal hallucination at Reflection; **modality-invariant policy priors** at Experience.

---

## 11. Appendix D - Datasets and Benchmarks

- Existing benchmarks mostly test **storage and retrieval of static data**.

### 11.1 Storage-stage benchmarks

| Type | Benchmarks |
|---|---|
| **Extreme context** (physical limits) | RULER (multi-needle, effective window), BABILong (1M words), HELMET (7 categories, 128k), MMNeedle (vision) |
| **Interactive consistency** (across sessions) | BEAM (10M tokens), LongMemEval (knowledge update, abstention), LOCCO (memory decay over long chats), MemoryBank (persona and user traits) |
| **Relational fact** (multi-hop) | MPR, HotpotQA, MADial-Bench (proactive and passive recall) |
| In Table 2 but given no type in the text | LongBench (32k), LongBench v2 (8k–2M words), DialSim (multi-party dialogue) |

> [!warning] Possible source inconsistency
> Table 2 credits LongMemEval and LoCoMo both to Maharana et al. (2024); LongMemEval is usually Wu et al. (2024).

### 11.2 Reflection-stage benchmarks

| Type | Benchmarks |
|---|---|
| **Error correction** | Minerva (search, edit, match), HaluMem (**fabrication and omission**) |
| **Personalization** | Implicit preferences: PersonaMem v2, Mem-PAL. User traits: PerLTQA, PrefEval. Key information: PRM, ImplexConv. Shared components: LIDB, Share |
| **Dynamic reasoning** | Selective forgetting: MABench. Backtracking on decisions: StoryBench. Real-world scenarios: MT-Mind2Web, WebChoreArena. Summarization and transition: LoCoMo |

### 11.3 Experience-stage benchmarks

| Type | Benchmarks |
|---|---|
| **Deployment** (extract and internalize from feedback) | StreamBench (online learning on task streams), MemoryBench (procedural memory, user feedback) |
| **Transfer** (abstraction, generalization) | Evo-Memory (experience reuse), LABench (lifelong learning, skill retention) |

- Counts: 14 Storage, 15 Reflection, **only 4 Experience** → the gap [[#6. Future Directions|§6]] names.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Agent policy with memory ([[#^eq-1\|eq. (1)]]) | $a_t \sim \pi_\theta(a_t \mid I, o_t, m_t)$, $m_t = \operatorname{Retrieve}(\mathcal M, o_t)$ | [[#2.1 Agent with memory\|§2.1]], [[RA4_Agent_Memory#2.1 The LLM agent framework\|RA4 §2.1]], [[Lecture_13_LLM_Agents#1.3 What an agent is\|L13 §1.3]] |
| Trajectory ([[#^eq-2\|eq. (2)]]) | $\tau = \langle(o_1, a_1), \dots, (o_T, a_T)\rangle$ | [[#2.2 The three stages as operators\|§2.2]], [[RA4_Agent_Memory#2.2 Storage\|RA4 §2.2]] |
| Raw storage ([[#^eq-3\|eq. (3)]]) | $\mathcal M_{\text{raw}} = \{\tau_i\}_{i=1}^N$, $\tau_i \in \mathcal T$ | [[#2.2 The three stages as operators\|§2.2]], [[#4.1 Storage modes\|§4.1]] |
| Reflection ([[#^eq-4\|eq. (4)]]) | $m'_i = \mathcal F_{\text{ref}}(\tau_i \mid \phi)$, $\mathcal M \leftarrow \mathcal M \cup \{m'_i\}$ | [[#2.2 The three stages as operators\|§2.2]], [[#4.2 Reflection modes\|§4.2]], [[#4.4 Reflection versus experience\|§4.4]] |
| Similar batch ([[#^eq-5\|eq. (5)]]) | $\mathcal T_{\text{batch}} = \{\tau_i \mid \operatorname{Sim}(\tau_i, \tau_j) > \epsilon\}$ | [[#2.2 The three stages as operators\|§2.2]] |
| Experience ([[#^eq-6\|eq. (6)]]) | $\mathcal K = \mathcal F_{\text{exp}}(\mathcal T_{\text{batch}})$ s.t. $\lvert\mathcal K\rvert \ll \sum_{\tau\in\mathcal T_{\text{batch}}}\lvert\tau\rvert$ | [[#2.2 The three stages as operators\|§2.2]], [[#4.4 Reflection versus experience\|§4.4]], [[#5.2 Cross-trajectory abstraction\|§5.2]] |
| MDL principle | prefer $H$ minimizing $L(H) + L(D \mid H)$ | [[#2.2 The three stages as operators\|§2.2]], [[RA4_Agent_Memory#2.4 Experience\|RA4 §2.4]] |
| Ebbinghaus retention (outside the paper) | $R = e^{-t/S}$, strength $S > 0$ grows on recall | [[#9.1 Storage works\|§9.1]], [[RA4_Agent_Memory#9.2 Storage in detail\|RA4 §9.2]] |
| Weighted retrieval score (outside the paper) | $\alpha_{\text{rec}}\,\text{recency} + \alpha_{\text{imp}}\,\text{importance} + \alpha_{\text{rel}}\,\text{relevance}$ | [[#4.1 Storage modes\|§4.1]], [[#9.1 Storage works\|§9.1]], [[RA4_Agent_Memory#9.2 Storage in detail\|RA4 §9.2]] |

---

## Summary

- **Motivation ([[#1. Motivation and Framing|§1]])**
  - Stateless LLMs lose consistency and repeat errors; memory fixes this and enables self-evolution.
  - Field split: OS-style engineering (MemGPT) vs cognitive science (MemoryBank); no synthesis of key technologies.
  - Frame: Storage → Reflection → Experience; RQ1 why, RQ2 how, RQ3 what Experience changes.
- **Formalism ([[#2. Formal Definitions|§2]])**
  - $a_t \sim \pi_\theta(\cdot \mid I, o_t, m_t)$; $\mathcal M$ is external and distinct from $\theta$; $m_t$ is what is retrieved now.
  - Storage = raw one-to-one copies; Reflection = one trajectory → one refined $m'_i$ (quality density); Experience = batch → short $\mathcal K$ (MDL, policy prior).
  - Stages overlap; classification is by degree of memory utilization.
- **Drivers ([[#3. Drivers (RQ1, Why)|§3]])**
  - Consistency (state, goals) = primary early driver; dynamic environments = more enduring; continual learning = ultimate.
  - Stale knowledge fails silently and still looks relevant to similarity retrieval.
  - Unrestricted memory growth spreads errors; episodic memory must be abstracted.
- **Path ([[#4. Evolutionary Path (RQ2, How)|§4]])**
  - Storage: linear (FIFO), vector (retrieval with decay/importance), structured (tables, hierarchies, graphs).
  - Reflection: introspection (no external signal), environment (outcome anchors), coordination (multi-agent consensus).
  - Experience: explicit (text, code, skill library), implicit (weights, latents), hybrid (cache → weights).
  - Reflection = intra-trajectory, needs similar-task retrieval; Experience = inter-trajectory, works on unseen scenarios.
- **Experience's novelty ([[#5. Transformative Experience (RQ3, What)|§5]])**
  - Exploration mechanisms: reward-, curriculum-, reuse-based; separately, exploration dimensions: breadth, depth, strategy.
  - Abstraction: contrastive induction, action distillation, code encapsulation, gradient internalization.
  - Shallow → intermediate → deep: more generalization, less interpretability.
  - Exploration and abstraction form the self-evolution loop.
- **Future and limits ([[#6. Future Directions|§6]], [[#7. Conclusion and Limitations|§7]])**
  - Open: on-demand retrieval, working memory, Experience benchmarks, shared memory, multimodal memory.
  - Evolution = density and abstraction, not capacity.
  - Qualitative only; Experience is not a new learning paradigm; recency bias toward 2024–2025.
- **Appendix A ([[#8. Appendix A - Overview and Contributions|§8]])**
  - Taxonomy keyed on depth of trajectory utilization; claims: coverage, structure, insight, first evolutionary survey.
- **Appendix B ([[#9. Appendix B - Representative Works|§9]])**
  - 18 sub-categories: Storage 7, Reflection 6, Experience 5.
  - Sparsification and context extension add capacity without semantics; weighted retrieval prioritizes without abstraction.
  - Decision optimization learns memory management as a policy (Memory-R1); environment fixes introspection's factual drift.
  - Explicit: guidelines (ReasoningBank) and executable primitives (IPS); implicit: latents (MemGen) or weights (AgentEvolver, Agent-LV); hybrid: Accumulate–Internalize (EvolveR).
- **Appendix C ([[#10. Appendix C - Multimodal Memory|§10]])**
  - Storage-stage only; text-centred → hybrid representation; parallel, hierarchical, agent-driven retrieval; alignment, temporal, consolidation challenges.
- **Appendix D ([[#11. Appendix D - Datasets and Benchmarks|§11]])**
  - Storage: extreme context, interactive consistency, relational fact; Reflection: error correction, personalization, dynamic reasoning; Experience: 4 benchmarks (StreamBench, MemoryBench, Evo-Memory, LABench).
