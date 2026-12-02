---
type: study-aid
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[RA4.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[RA3_Actionable_MI]]
Related: [[Lecture_13_LLM_Agents#1.10 The four components|Lecture 13 (agent components)]], [[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt|Lecture 13 (Reflexion)]]
%% nav:end %%

# From Storage to Experience — A Survey on the Evolution of LLM Agent Memory Mechanisms (Luo, Tian et al., Findings of ACL 2026)

*Scope: Abstract through the Limitations section (pp. 41622–41630). The Acknowledgment, References and Appendices A–D (overview table, representative works, multimodal memory, datasets) are not covered.*

*[[Lecture_13_LLM_Agents#1.10 The four components|Lecture 13 §1.10]] listed memory as one of an agent's four components ("what do I know beyond this prompt?"), and the agent-memory part of the unit was still to come. This survey is about that component: how an agent keeps, cleans and generalizes what happened in past runs.*

## Topic Inventory

- 1. Abstract and Introduction
  - 1.1 Why agents need memory
  - 1.2 Two obstacles in current research
  - 1.3 The three stages and three research questions
- 2. Background
  - 2.1 The LLM agent framework
  - 2.2 Storage
  - 2.3 Reflection
  - 2.4 Experience
  - 2.5 Reading the three stages
- 3. Evolutionary Drivers
  - 3.1 Long-term consistency
  - 3.2 Dynamic environments
  - 3.3 Continual learning
- 4. Evolutionary Path
  - 4.1 Storage - linear, vector, structured
  - 4.2 Reflection - introspection, environment, coordination
  - 4.3 Experience - explicit, implicit, hybrid
  - 4.4 Reflection versus experience
- 5. Transformative Experience
  - 5.1 Active exploration
  - 5.2 Cross-trajectory abstraction
- 6. Future Directions
- 7. Conclusion and Limitations
  - 7.1 Conclusion
  - 7.2 Limitations
- Formula Summary Sheet
- Summary

---

## Concept Map

![[CS5326_RA4_concept.svg|760]]

*How the survey fits together. The agent's policy reads memory retrieved from an external repository ([[#2.1 The LLM agent framework|§2.1]]). Three needs ([[#3. Evolutionary Drivers|§3]], RQ1) drive memory from faithful Storage to quality-filtering Reflection to cross-trajectory Experience ([[#4. Evolutionary Path|§4]], RQ2). Experience brings two new mechanisms, active exploration and cross-trajectory abstraction, which feed each other ([[#5. Transformative Experience|§5]], RQ3); [[#6. Future Directions|§6]] lists what remains open.*

---

## 1. Abstract and Introduction

### 1.1 Why agents need memory

**LLM-based agents** integrate a large language model with external tools and modular components, enabling planning, tool use and interaction with an environment (ReAct, [[Lecture_13_LLM_Agents#2.2 ReAct - Thought, Action, Observation|Lecture 13 §2.2]]). ==But LLMs are **stateless**: each call sees only its context== ([[Lecture_13_LLM_Agents#2.7 What a long run costs|Lecture 13 §2.7]]). ==That statelessness stops agents from keeping logical consistency across complex multi-step tasks and from learning from prior interactions==, which often produces recurring reasoning errors. **Memory mechanisms** fix this deficiency; the authors call them the architectural cornerstone of LLM agents, underpinning robust operation and the path to **self-evolution** (an agent improving itself from its own experience).

### 1.2 Two obstacles in current research

1. **Paradigmatic fragmentation.** Methods oscillate between two weakly integrated paradigms: an **engineering** one that borrows design principles from operating systems to manage memory data (e.g. MemGPT, Packer et al. 2023, which pages information between a small "main context" and large external storage the way an OS pages memory), and a **cognitive-science** one that simulates how human memory forms, consolidates and is retrieved (e.g. MemoryBank, Zhong et al. 2023, which forgets memories along an Ebbinghaus-style forgetting curve). Without synergy, the field has no coherent line of evolution.
2. **The absence of technological synthesis.** Many methods address isolated stages of memory processing, but no summary isolates the key technologies that actually drove progress, so researchers lack a roadmap of which innovations are robust enough to build on.

Earlier surveys lack a unified evolutionary view: Zhang et al. (2024) classify engineering modules without explaining the logic of the key transitions, and Hu et al. (2025b) cover the dynamic processes of memory but stay within static functional categories.

### 1.3 The three stages and three research questions

The survey proposes a framework centred on **dynamic evolution**, with three stages:
1. ==**Storage**: diverse storage modes for the faithful recording of past interaction trajectories.==
2. ==**Reflection**: a loop of dynamic evaluation that actively manages and refines those records.==
3. ==**Experience**: prospective guidance, by abstracting high-level behaviour patterns and strategies from clusters of interactions.==

It then follows a **"Why–How–What"** logic:
- **RQ1: Why do memory mechanisms evolve?** Long-range consistency, interaction with dynamic environments and continual learning are the catalysts ([[#3. Evolutionary Drivers|§3]]).
- **RQ2: How do they evolve?** The path Storage → Reflection → Experience and the structural shifts along it ([[#4. Evolutionary Path|§4]]).
- **RQ3: What changes does Experience bring?** Proactive exploration and cross-trajectory abstraction, and how they address bottlenecks in adaptability and autonomy ([[#5. Transformative Experience|§5]]).

Finally it outlines future directions ([[#6. Future Directions|§6]]): more dynamic, task-dependent triggering of memory; working memory as a vital core; better datasets, especially for Experience; and distributed shared memory and multimodal memory.

![[RA4_fig1_overview.png|780]]

*Figure 1 of the survey. Left: the agent workflow, a loop of Reason and Act from Step 0 to Step N with the environment, whose historical trajectory (state summaries, chains of thought, action executions, environmental feedback) is the raw material of memory. Centre: the evolution path Store → Reflect → Abstract. Top: Storage modes (linear window, vector space, structured database or graph). Bottom: Reflection modes (introspection, environment, coordination between agents). Right: Experience modes (explicit library, implicit latent network, hybrid of both), each with an evolver that updates them over $N$ trajectories.*

---

## 2. Background

### 2.1 The LLM agent framework

An LLM agent is a decision-making entity with parameters $\theta$, interacting with a dynamic environment $E$. Its **policy** $\pi_\theta$ maps the current context to a probability distribution over the action space $\mathcal A$. At step $t$ the agent receives an observation $o_t \in \mathcal O$ and retrieves relevant information $m_t$ from its memory module $\mathcal M$; the action is sampled as

$$a_t \sim \pi_\theta(a_t \mid I, o_t, m_t), \qquad m_t = \operatorname{Retrieve}(\mathcal M, o_t), \qquad\qquad\text{(1)}$$
^eq-1

where $I$ is the static system instruction. The survey separates the **global memory repository** $\mathcal M$ from its **retrieved instantiation** $m_t$ at time $t$, and ==defines **LLM agent memory** $\mathcal M$ as an **externalized repository** that bridges the frozen parametric knowledge in $\theta$ and the evolving dynamics of the environment==. *(In [[Lecture_13_LLM_Agents#1.10 The four components|Lecture 13]]'s terms: $\theta$ is the LLM, $I$ the instructions, $o_t$ the latest observation, and $m_t$ what the memory component puts into the context on this call.)*

The three stages are classified by the **level of information abstraction and cognitive processing**.

### 2.2 Storage

Storage is the foundational layer. ==It preserves trajectories with **minimal transformation**, keeping a **one-to-one correspondence** between memory entries and execution traces.== A **trajectory** is the chronological sequence of observation–action pairs within one task session,

$$\tau = \langle(o_1, a_1), \dots, (o_T, a_T)\rangle, \qquad\qquad\text{(2)}$$
^eq-2

and the raw storage is the cumulative set of past trajectories,

$$\mathcal M_{\text{raw}} = \{\tau_i\}_{i=1}^{N}, \qquad \tau_i \in \mathcal T, \qquad\qquad\text{(3)}$$
^eq-3

where $\mathcal T$ is the space of all possible interaction trajectories. *(A trajectory here is one run in [[Lecture_13_LLM_Agents#2.6 Step, run and attempt|Lecture 13 §2.6]]'s sense, and $T$ is its number of steps.)*

### 2.3 Reflection

Reflection is a **semantic transformation** $\mathcal F_{\text{ref}} : \mathcal T \to \mathcal S$, where $\mathcal S$ is the space of evaluated or corrected reasoning paths. Like Storage, it populates the global repository, ==but it aims at **quality density rather than raw fidelity**==. It analyses a completed trajectory $\tau_i$ and produces a refined memory unit that encapsulates critiques or corrective insights:

$$m'_i = \mathcal F_{\text{ref}}(\tau_i \mid \phi), \qquad\qquad\text{(4)}$$
^eq-4

where $\phi$ is the evaluation criteria. The key difference is the storage protocol: Storage keeps raw logs, while ==Reflection acts as a **semantic filter**, injecting processed insights back into the repository==, $\mathcal M \leftarrow \mathcal M \cup \{m'_i\}$. Once stored, $m'_i$ is an independent entry that decouples the valuable logic from the noise of the original trajectory and serves as a refined reference for future retrieval. *(Reflexion's stored lesson, [[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt|Lecture 13 §2.9]], is exactly such an $m'_i$.)*

### 2.4 Experience

==Experience is the highest cognitive layer, characterized by **cross-trajectory abstraction**.== It aims to satisfy the **Minimum Description Length (MDL) principle** by compressing redundant trajectories into generalized schemas. *(Expanding on MDL: among hypotheses that explain the data, prefer the one that minimizes the total length of describing the hypothesis plus describing the data given it, $L(H) + L(D \mid H)$; a good rule is short and makes the trajectories cheap to describe.)* Let $\mathcal T_{\text{batch}} \subset \mathcal M_{\text{raw}}$ be a subset of topologically similar trajectories,

$$\mathcal T_{\text{batch}} = \{\tau_i \mid \operatorname{Sim}(\tau_i, \tau_j) > \epsilon\}, \qquad\qquad\text{(5)}$$
^eq-5

with $\operatorname{Sim}$ a similarity between trajectories and $\epsilon$ a threshold. The Experience function $\mathcal F_{\text{exp}}$ is an **inductive operator** that extracts a set of universally applicable rules $\mathcal K$:

$$\mathcal K = \mathcal F_{\text{exp}}(\mathcal T_{\text{batch}}) \quad \text{s.t.} \quad \lvert\mathcal K\rvert \ll \sum_{\tau\in\mathcal T_{\text{batch}}}\lvert\tau\rvert . \qquad\qquad\text{(6)}$$
^eq-6

==Formally, $\mathcal K$ serves as a **policy prior**== that elevates $\pi_\theta$ beyond rule-consistent actions, enabling decisions at a higher level of abstraction. ==The constraint says the rules must be much shorter than the trajectories they summarize: abstraction is compression.==

> [!note] Unclear in source
> [[#^eq-5|Eq. (5)]] leaves $\tau_j$ unbound. Read here as similarity to a reference trajectory $\tau_j$ (a cluster centre), i.e. $\mathcal T_{\text{batch}}$ is one cluster of mutually similar trajectories; "topologically similar" is not defined further.

![[CS5326_RA4_operators.svg|760]]

*The three stages as operators on trajectories. Storage copies each $\tau_i$ into memory one-to-one ([[#^eq-3|eq. (3)]]). Reflection maps each trajectory to its own refined unit $m'_i$ under criteria $\phi$ ([[#^eq-4|eq. (4)]]). Experience maps a whole batch of similar trajectories to a small rule set $\mathcal K$, much shorter than the batch ([[#^eq-6|eq. (6)]]).*

### 2.5 Reading the three stages

The survey's own summary box makes three points:
- It formalizes the agent workflow and characterizes memory within it as three stages of evolution: Storage, Reflection and Experience (Figure 1).
- The stages are defined by the **degree of utilization of memory**, without other technical definitions.
- ==**The stages do not replace each other completely.**== A memory mechanism may keep features of an earlier stage even when its essence has moved to the next.

---

## 3. Evolutionary Drivers

With the stages defined, the first question is RQ1: **why** do memory mechanisms evolve? The survey names three requirements that bridge the gap between pretrained models and the real world.

### 3.1 Long-term consistency

Consistency across long horizons is a prerequisite for deploying agents in the real world and ==was **the primary impetus for the early evolution** of memory==. LLMs are coherent locally, within the context window, but in multi-step interactions they suffer redundant exploration, accumulating errors and breaks in reasoning. Two dimensions:
- **Consistency of state.** Statelessness leaves agents with no internal anchor, which led to memory modules. They (i) keep internal reasoning states so thought stays coherent (e.g. Tree of Thoughts, Yao et al. 2023); (ii) synchronize the agent's picture of the world with the external world, preventing decisions from inaccurate perception; and (iii) internalize interactions as persistent persona traits so behaviour stays uniform (e.g. Generative Agents, Park et al. 2023).
- **Consistency of goals.** Because of how agents plan, they often optimize for locally consistent actions and drift from the global objective. Memory mitigates this by holding persistent, explicit high-level goals; in multi-agent systems, **shared memory of goals** turns isolated behaviours into coordinated collective execution. *(This is the compounding-error problem of [[Lecture_13_LLM_Agents#1.6 The price of freedom - why long tasks fail|Lecture 13 §1.6]]: each locally reasonable step can still move the run away from its goal.)*

### 3.2 Dynamic environments

==Dynamic environments are **a more enduring impetus**.== Unlike static benchmarks, real settings combine temporal validity and causality, which quickly make fixed reasoning patterns and static storage fragile.
- **The temporal validity of knowledge.** ==Knowledge in a dynamic environment is usually **conditional rather than eternally valid**==: strategies that were once correct gradually lose utility. Crucially, ==**outdated knowledge often fails without overt indication**: though factually wrong now, it may still look highly relevant in its semantic representation, so similarity-based retrieval keeps returning it.== This pushes memory from static storage toward **active management**: awareness of time, decay policies and more flexible retrieval.
- **The causal structure of the environment.** Real-world causes have delayed outcomes and cascading effects, so memory must go beyond documenting interactions to build **causal dependencies across time steps**. Robust planning then comes from internal world models that are causally consistent.

![[RA4_fig2_dynamic_env.png|680]]

*Figure 2 of the survey. Left, temporal validity: at first the top-2 retrieval returns current memories and yields a correct solution; as time passes the same query retrieves stale memories that still match semantically, and the solution fails. Right, causal structure: an action at $T_0$ causes environmental feedback only at $T_k$, after a long time gap, which in turn causes feedback at $T_{k+1}$; memory must link these across time.*

### 3.3 Continual learning

==Continual learning is **the ultimate requirement**.== Deployment in an open world inevitably meets patterns outside the training distribution, and without internalizing memories into reusable, actionable knowledge the agent stays in repetitive trial and error. So memory must not only reproduce past trajectories but also handle the bottlenecks of scale and the need for abstraction in dense memory.
- **Constraints on storage.** Long real-world interaction makes memory grow linearly. Early mechanisms scaled capacity with vectorization, but recent work finds that ==**unrestricted growth hurts performance**: errors propagate within the memory and contaminate learning.== Hence more strategic policies for adding and deleting memories.
- **The requirement for experience.** Most agent memory is **episodic** (records of specific episodes) and tied to specific tasks (e.g. Reflexion). Raw clusters of memory must be turned into experience that guides behaviour in future scenarios, which is why research now explores ways to abstract experience.

**The survey's summary.** Long-horizon consistency, dynamic environments and continual learning drive agents from static models toward autonomous systems that operate in the real world over long horizons. The driving force is a leap in research vision: from logical consistency in complex reasoning, to dynamic adaptation in environmental perception, to the autonomous evolution of LLM agents. *(The three drivers line up with the three stages: consistency needs Storage, a world that changes needs Reflection to filter and update, and learning beyond the training distribution needs Experience.)*

---

## 4. Evolutionary Path

The drivers explain why; RQ2 asks **how** memory evolves, through the three stages in turn.

### 4.1 Storage - linear, vector, structured

Storage is the starting point. Its goal is to resolve the conflict between the **limited context window** and the **ever-growing interaction history**, by preserving trajectories $\tau_i$ as faithfully as possible so the agent's actions stay consistent.
- **Linear.** The most direct record: trajectories are a time-ordered stream of tokens, usually managed **first-in, first-out (FIFO)**. Research extends the context window by changing attention or position encoding ([[Lecture_04_Long_Context_Extension|Lecture 4]]), and sparsifies information by mechanically removing noise (e.g. keeping only important tokens or compressing prompts).
- **Vector.** Trajectories are encoded into a high-dimensional embedding space, greatly expanding capacity. The research focus shifts from storage design to **retrieval optimization**: retrieval by semantic proximity, and weighted retrieval that adds **temporal decay** and **importance scores** (e.g. Generative Agents score memories by recency, importance and relevance).
- **Structured.** Explicit data structures overcome the capacity limit of linear storage and the ambiguity of vector retrieval: tabular storage in relational databases; **hierarchies** that trade capacity against retrieval speed (MemGPT's main context versus external storage); and **topological networks** of entities and relations (knowledge graphs of the interaction history).

### 4.2 Reflection - introspection, environment, coordination

Storage does not address **quality**: raw trajectories are contaminated by hallucinations, logic errors and ineffective attempts. ==Reflection turns memory **from a passive recorder into an active critic**==, using feedback signals to correct and denoise past trajectories.
- **Introspection.** The agent acts as its own critic, using the model's internal knowledge **without external feedback**. Work covers correcting errors within trajectories, maintaining the **lifecycle** of memories (adding, updating, deleting), and compressing or distilling long trajectories.
- **Environment.** Signals from the external environment are the anchors for reflection, which mitigates hallucination: real-world outcomes are used to optimize behaviour policies proactively and to calibrate internal world models.
- **Coordination.** Reflection extended to a collective: role division and consensus among **societies of heterogeneous agents** overcome the blind spots of individual cognition.

*(Why the environment matters: introspection asks the same model that made the error to find it, while environmental feedback, like a failed test or a returned error, is an independent signal. This is the "detect the failure" requirement of [[Lecture_13_LLM_Agents#1.7 What a task needs, and what a retry buys|Lecture 13 §1.7]].)*

### 4.3 Experience - explicit, implicit, hybrid

Reflection removes noise and hallucination, but ==reflected memories are **fragmented and context-dependent**==, which makes retrieval costly and burdens inference on new tasks. Recent work also finds that ==agents strongly tend to **follow successful trajectories**, so corrected trajectories without abstraction can still cause errors after minor shifts in context.== Experience therefore extracts general heuristics by **isolating similar trajectories from their specific contexts**, compressing the repository and generalizing to unknown environments through something like human intuition.
- **Explicit.** Symbolic, human-readable and editable experience with high generalizability, extracted from clusters of trajectories. Experiences are concretized as **natural-language policies** or abstracted directly into **executable entities** (code); a further line distils trajectories into an **evolvable skill library** with a lifecycle of induction, reuse and refinement.
- **Implicit.** Interaction histories are internalized **into the model's parameters**, removing the inference overhead and context limits of explicit memory: by fine-tuning experience into the model's capabilities, or by turning experience into **latent variables** in hidden layers that are invoked during inference.
- **Hybrid.** A cycle of accumulation and internalization: through **experience transfer**, explicit experience acts as a high-capacity cache that is periodically compressed into the model's weights by parameter updates.

*(The trade-off: explicit experience is interpretable and editable but costs context on every call ([[Lecture_13_LLM_Agents#2.7 What a long run costs|Lecture 13 §2.7]]); implicit experience costs nothing at inference but is opaque and needs training; hybrid tries to get both, like a cache that is periodically written back to slower storage.)*

### 4.4 Reflection versus experience

| Dimension | Reflection | Experience |
|---|---|---|
| Functional signature | ==Intra-trajectory transformation==: $\mathcal F_{\text{ref}}(\tau_i \mid \phi) = m'_i$ | ==Inter-trajectory induction==: $\mathcal F_{\text{exp}}(\mathcal T_{\text{batch}}) = \mathcal K$ |
| Output form | Refined memory unit $m'_i$ tied to the original task context | Universal rules or skills $\mathcal K$ detached from any specific scenario |
| Retrieval dependency | Retrieved to assist semantically similar past tasks at inference time | Applicable to unseen scenarios as a policy prior, without trajectory-level matching |
| Representative works | Reflexion (Shinn et al., 2023), CLIN (Majumder et al., 2023), AgentFold (Ye et al., 2025) | FLEX (Cai et al., 2025b), MemSkill (Zhang et al., 2026), SkillRL (Xia et al., 2026) |

*Table 1 of the survey. Reflection injects refined units $m'_i$ back into $\mathcal M$ to help similar future tasks; Experience extracts a separate rule set $\mathcal K$ that serves as a policy prior for unseen scenarios: a shift from trajectory-local refinement to cross-trajectory abstraction.*

**The survey's summary.** Memory evolves from faithful recording (Storage), to error correction (Reflection), to high-order abstraction (Experience). Some papers use the word "experience" but fall outside the survey's concept of it; representative studies are in its Appendix B, which these notes do not cover.

---

## 5. Transformative Experience

RQ3 asks **what changes Experience brings**. Two technical features define the stage.

### 5.1 Active exploration

==Active exploration uses memory to turn agents **from passive recorders into goal-driven collectors of experience**.== In the Experience stage memory is no longer just storage of history; it also acquires valuable experience by actively exploring the environment. Exploration becomes a **memory-centric process**: prior experience guides its direction, and its outcomes are abstracted back into memory.

**Exploration mechanisms** have moved from random exploration toward intrinsic motivation and feedback:
- **Reward-based** drivers guide agents toward more valuable states by designing and optimizing immediate reward functions.
- **Curriculum-based** drivers generate and adjust sequences of tasks of increasing difficulty.
- **Reuse-based** drivers make exploration efficient by abstracting and reusing past trajectories.

**Exploration dimensions** expand the boundaries of the agent's capability in three directions:
- **Breadth:** alleviates cognitive gaps in unfamiliar environments, turning memory into structured experience through **curiosity** mechanisms.
- **Depth:** extracts high-order skills within vertical (specialized) tasks, moving memory from following instructions to complex experiential strategies.
- **Strategy:** dynamically optimizes decision paths, using accumulated experience to make long-horizon planning more precise.

### 5.2 Cross-trajectory abstraction

Cross-trajectory abstraction compresses isolated trajectories into **universal patterns**, turning scattered episodic experience into **stable policy priors**. The agent can then go beyond specific action sequences, decide at a higher level of abstraction, get prospective guidance on unknown tasks and understand underlying regularities.

**Abstraction mechanisms.** ==Unlike reflection, which corrects errors within single trajectories, abstraction performs **inductive operations across trajectories**.== By operational logic:
- **Contrastive induction:** uses the contrast between successful and failed trajectories to delineate the boundaries of a policy precisely.
- **Action distillation:** chunks and aggregates fine-grained behaviour sequences across granularity levels into high-order patterns of thought.
- **Code encapsulation:** packages recurring behaviour into reusable program functions, exploiting the compositionality of code.
- **Gradient internalization:** internalizes groups of trajectories into the model's parameters by fine-tuning.

**Abstraction granularity**, by how far the result departs from the original trajectories, in three progressive levels:
- **Shallow:** keeps part of the semantic logic, using natural-language "rules" as experience.
- **Intermediate:** removes the redundancy of natural language completely, keeping only modular **skeletons for execution** (e.g. code or plan templates).
- **Deep:** compresses the distribution of trajectories into the model's weights, turning experience into decision-making **intuition**.

==Deeper levels generalize further but are less interpretable==; the hierarchy sets both the boundary of generalization and the degree of interpretability.

![[RA4_fig3_abstraction.png|640]]

*Figure 3 of the survey. Groups of trajectories (1 to $N$) feed four abstraction mechanisms: contrastive induction, action distillation and code encapsulation (blue arrow) produce shallow and intermediate-level experience, while gradient internalization (pink arrow) produces deep-level experience in the weights.*

**The survey's summary.** Active exploration and cross-trajectory abstraction are the two main features of the Experience stage, and ==**the feedback loop between them is the engine** of the agent's autonomous, continuous evolution==: exploration gathers trajectories, abstraction turns them into priors, and the priors direct the next exploration. Highly abstract memories also let agents avoid problems common in conventional memory mechanisms (such as the error propagation of [[#3.3 Continual learning|§3.3]]).

---

## 6. Future Directions

The survey closes its argument with five open directions.
- **Active memory perception.** Some mechanisms still trigger passively, so the agent retrieves indiscriminately from much of the repository, and persistently retrieving irrelevant or obsolete memories disrupts its reasoning. Recent work uses autonomous retrieval controllers; future mechanisms should decide **whether** a task needs extra memory and **which type**, so memory is invoked on demand.
- **Organization of working memory.** As tasks and horizons grow, building **working memory** within a task (the information actively held for the current step) becomes the main bottleneck. Agents must reorganize past trajectories into dynamic, plastic memory intervals to allocate attention well. Directions: isolating interval memory, retrospectively integrating critical decision points, and adaptively pruning working memory.
- **Benchmarks for experience.** Existing datasets mainly test retrieval and denoising (the Storage and Reflection stages); tests of abstraction and generalization in the Experience stage are markedly insufficient. Evaluating the lifecycle of experience is tied to an agent's **meta-learning** ability (learning how to learn), which self-evolving systems need; the survey's evolution path is offered as a foundation for such benchmarks.
- **Distributed shared memory.** Multi-agent collaboration is the path toward "organizations", making shared memory central. Today it relies on explicit dialogue between agents, which is limited by bandwidth and adds noise. Future work should build **consensus memory systems** that synchronize individual and collective knowledge efficiently, for a more agile, socialized evolution of experience.
- **Multimodal memory.** Visual perception, linguistic reasoning and other modalities need integrating into memory units with **unified timing and semantics**; for embodied agents, the integrity of internal world models directly affects planning and execution. Current work explores multimodal abstraction, temporal alignment across modalities and efficient consolidation (details in the survey's Appendix C, not covered here).

---

## 7. Conclusion and Limitations

### 7.1 Conclusion

The survey reviews memory mechanisms for LLM agents through an evolutionary framework of three progressive stages: storage, reflection and experience. Its central claim: ==**memory evolution is not merely the expansion of storage capacity but an increase in information density and a move up the dimensions of cognitive abstraction.**== Through active exploration and cross-trajectory abstraction, Experience-stage memory lets agents transcend situational constraints and acquire transferable behavioural experience. The authors hope it guides the design of more advanced memory mechanisms toward general artificial intelligence.

### 7.2 Limitations

- **No direct quantitative comparison.** The analysis is qualitative. The three stages have different design goals, no unified benchmark evaluates all stages, and differences in foundation models, environments and prompts across studies would make direct numerical comparison misleading.
- **Relation to established learning paradigms.** The Experience stage, especially implicit experience, overlaps technically with fine-tuning, reinforcement learning and meta-learning. ==The taxonomy does **not** claim Experience is a new learning paradigm==; it emphasizes how these techniques are deployed inside memory-centric agent architectures, as the intermediary between trajectories and parameter updates.
- **Temporal coverage and recency bias.** Research grew rapidly in 2024–2025, and Experience emerged as a coherent direction only in the second half of 2025. So (i) early influential works may get less attention than they deserve, and (ii) some included preprints are not yet peer reviewed. The survey prioritizes works that propose novel architectures or show reproducible results.

---

## Formula Summary Sheet

| Concept | Formula | Where |
|---|---|---|
| Agent policy with memory ([[#^eq-1\|eq. (1)]]) | $a_t \sim \pi_\theta(a_t \mid I, o_t, m_t)$, $m_t = \operatorname{Retrieve}(\mathcal M, o_t)$ | [[#2.1 The LLM agent framework\|§2.1]], [[Lecture_13_LLM_Agents#1.3 What an agent is\|L13 §1.3]] |
| Trajectory ([[#^eq-2\|eq. (2)]]) | $\tau = \langle(o_1, a_1), \dots, (o_T, a_T)\rangle$ | [[#2.2 Storage\|§2.2]] |
| Raw storage ([[#^eq-3\|eq. (3)]]) | $\mathcal M_{\text{raw}} = \{\tau_i\}_{i=1}^N$, $\tau_i \in \mathcal T$ | [[#2.2 Storage\|§2.2]], [[#4.1 Storage - linear, vector, structured\|§4.1]] |
| Reflection ([[#^eq-4\|eq. (4)]]) | $m'_i = \mathcal F_{\text{ref}}(\tau_i \mid \phi)$, $\mathcal M \leftarrow \mathcal M \cup \{m'_i\}$ | [[#2.3 Reflection\|§2.3]], [[#4.2 Reflection - introspection, environment, coordination\|§4.2]], [[#4.4 Reflection versus experience\|§4.4]] |
| Similar batch ([[#^eq-5\|eq. (5)]]) | $\mathcal T_{\text{batch}} = \{\tau_i \mid \operatorname{Sim}(\tau_i, \tau_j) > \epsilon\}$ | [[#2.4 Experience\|§2.4]] |
| Experience ([[#^eq-6\|eq. (6)]]) | $\mathcal K = \mathcal F_{\text{exp}}(\mathcal T_{\text{batch}})$ s.t. $\lvert\mathcal K\rvert \ll \sum_{\tau\in\mathcal T_{\text{batch}}}\lvert\tau\rvert$ | [[#2.4 Experience\|§2.4]], [[#4.4 Reflection versus experience\|§4.4]], [[#5.2 Cross-trajectory abstraction\|§5.2]] |
| MDL principle | prefer the hypothesis minimizing $L(H) + L(D \mid H)$ | [[#2.4 Experience\|§2.4]] |

---

## Summary

- **Motivation ([[#1. Abstract and Introduction|§1]])**
  - LLMs are stateless, so agents lose consistency and repeat errors; memory is the fix.
  - Research is split between OS-style engineering (MemGPT) and cognitive-science designs (MemoryBank), and lacks a synthesis of key technologies.
  - The survey's frame: Storage → Reflection → Experience, organized by RQ1 (why), RQ2 (how), RQ3 (what Experience changes).

- **Formal stages ([[#2. Background|§2]])**
  - The policy acts on $I$, $o_t$ and retrieved memory $m_t$; memory $\mathcal M$ is an external repository, separate from $\theta$.
  - Storage keeps raw trajectories one-to-one; Reflection maps each trajectory to a refined unit $m'_i$ under criteria $\phi$; Experience induces a short rule set $\mathcal K$ from a batch of similar trajectories (MDL: $\lvert\mathcal K\rvert \ll \sum\lvert\tau\rvert$).
  - Stages overlap; a mechanism can keep traits of an earlier stage.

- **Drivers ([[#3. Evolutionary Drivers|§3]])**
  - Long-term consistency (state and goals) drove early memory.
  - Dynamic environments: knowledge goes stale silently while still looking relevant, and causes have delayed effects, so memory needs time-awareness, decay and causal links.
  - Continual learning: unbounded memory growth spreads errors, and episodic memory must be abstracted into experience.

- **Evolutionary path ([[#4. Evolutionary Path|§4]])**
  - Storage: linear (FIFO, longer context, compression), vector (semantic and recency/importance-weighted retrieval), structured (tables, hierarchies, graphs).
  - Reflection: introspection (self-critique, lifecycle, distillation), environment (real outcomes as anchors), coordination (multi-agent consensus).
  - Experience: explicit (natural-language rules, code, skill libraries), implicit (fine-tuning or latent variables), hybrid (explicit cache periodically internalized).
  - Reflection is intra-trajectory and needs trajectory-level retrieval; Experience is inter-trajectory and acts as a policy prior on unseen scenarios.

- **Transformative experience ([[#5. Transformative Experience|§5]])**
  - Active exploration: reward-, curriculum- and reuse-based drivers; breadth, depth and strategy dimensions.
  - Cross-trajectory abstraction: contrastive induction, action distillation, code encapsulation, gradient internalization; shallow (rules), intermediate (skeletons), deep (weights).
  - Exploration and abstraction form the feedback loop that drives self-evolution.

- **Future and limits ([[#6. Future Directions|§6]], [[#7. Conclusion and Limitations|§7]])**
  - Open: on-demand memory retrieval, working-memory organization, Experience benchmarks, shared memory across agents, multimodal memory.
  - Memory evolution means higher information density and abstraction, not just capacity.
  - The survey is qualitative, does not claim Experience is a new learning paradigm, and leans toward 2024–2025 work, some not yet peer reviewed.
