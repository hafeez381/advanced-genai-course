---
type: study-aid
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[RA4.pdf]]'
tags:
- course/cs5326
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · ← [[03 - Learning/CS5326 Advanced GenAI/Reading Assignments/RA3_Actionable_MI]]
Related: [[Lecture_13_LLM_Agents#1.10 The four components|Lecture 13 (agent components)]], [[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt|Lecture 13 (Reflexion)]], [[ATML_Lecture_13 - Model Compression#9. Compressing the KV Cache|ATML L13 (KV-cache compression)]]
%% nav:end %%

# From Storage to Experience — A Survey on the Evolution of LLM Agent Memory Mechanisms (Luo, Tian et al., Findings of ACL 2026)

*Scope: the whole paper. [[#1. Abstract and Introduction|§1]]–[[#7. Conclusion and Limitations|§7]] cover the main text (Abstract through Limitations, pp. 41622–41630); [[#8. Appendix A - Overview and Contributions|§8]]–[[#11. Appendix D - Datasets and Benchmarks|§11]] cover Appendices A–D (overview and contributions, representative works, multimodal memory, datasets and benchmarks). The References list is not reproduced; works it lists appear by name where the survey discusses them.*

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
  - 7.3 Acknowledgment
- 8. Appendix A - Overview and Contributions
  - 8.1 The three stages, restated
  - 8.2 The four claimed contributions
- 9. Appendix B - Representative Works along the Path
  - 9.1 The taxonomy
  - 9.2 Storage in detail
  - 9.3 Reflection in detail
  - 9.4 Experience in detail
- 10. Appendix C - Multimodal Memory
  - 10.1 Current approaches
  - 10.2 Unique challenges
- 11. Appendix D - Datasets and Benchmarks
  - 11.1 Storage-stage benchmarks
  - 11.2 Reflection-stage benchmarks
  - 11.3 Experience-stage benchmarks
- Formula Summary Sheet
- Summary

---

## Concept Map

![[02 - Attachments/CS5326_RA4_concept.svg|760]]

*How the survey fits together. The agent's policy reads memory retrieved from an external repository ([[#2.1 The LLM agent framework|§2.1]]). Three needs ([[#3. Evolutionary Drivers|§3]], RQ1) drive memory from faithful Storage to quality-filtering Reflection to cross-trajectory Experience ([[#4. Evolutionary Path|§4]], RQ2). Experience brings two new mechanisms, active exploration and cross-trajectory abstraction, which feed each other ([[#5. Transformative Experience|§5]], RQ3); [[#6. Future Directions|§6]] lists what remains open.*

---

## 1. Abstract and Introduction

### 1.1 Why agents need memory

**LLM-based agents** integrate a large language model with external tools and modular components, enabling planning, tool use and interaction with an environment (ReAct, [[Lecture_13_LLM_Agents#2.2 ReAct - Thought, Action, Observation|Lecture 13 §2.2]]). ==But LLMs are **stateless**: each call sees only its context== ([[Lecture_13_LLM_Agents#2.7 What a long run costs|Lecture 13 §2.7]]). ==That statelessness stops agents from keeping logical consistency across complex multi-step tasks and from learning from prior interactions==, which often produces recurring reasoning errors. **Memory mechanisms** fix this deficiency; the authors call them the architectural cornerstone of LLM agents, underpinning robust operation and the path to **self-evolution** (an agent improving itself from its own experience).

### 1.2 Two obstacles in current research

1. **Paradigmatic fragmentation.** <mark style="background: #ABF7F7A6;">Methods oscillate between two weakly integrated paradigms</mark>: an **engineering** one that borrows design principles from <mark style="background: #FFF3A3A6;">operating systems to manage memory data</mark> (e.g. MemGPT, Packer et al. 2023, which pages information between a small "main context" and large external storage the way an OS pages memory), and a **cognitive-science** one that <mark style="background: #FFF3A3A6;">simulates how human memory forms</mark>, consolidates and is retrieved (e.g. MemoryBank, Zhong et al. 2023, which forgets memories along an Ebbinghaus-style forgetting curve). Without synergy, the field has no coherent line of evolution.
2. **The absence of technological synthesis.** Many <mark style="background: #ABF7F7A6;">methods address isolated stages of memory processing</mark>, but no summary isolates the key technologies that actually drove progress, so researchers lack a roadmap of which innovations are robust enough to build on.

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

![[02 - Attachments/RA4_fig1_overview.png|780]]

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

==Formally, $\mathcal K$ serves as a **policy prior**== that elevates $\pi_\theta$ beyond rule-consistent actions, enabling decisions at a higher level of abstraction. ==The constraint says the rules must be much shorter than the trajectories they summarize: abstraction is compression.== *(The same rate-versus-error trade-off as [[ATML_Lecture_13 - Model Compression#2.3 The rate–distortion objective|ATML L13 §2.3]]: Storage keeps everything at zero distortion, Experience spends very few bits.)*

> [!note] Unclear in source
> [[#^eq-5|Eq. (5)]] leaves $\tau_j$ unbound. Read here as similarity to a reference trajectory $\tau_j$ (a cluster centre), i.e. $\mathcal T_{\text{batch}}$ is one cluster of mutually similar trajectories; "topologically similar" is not defined further.

![[02 - Attachments/CS5326_RA4_operators.svg|760]]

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
- **The temporal validity of knowledge.** ==Knowledge in a dynamic environment is usually **conditional rather than eternally valid**==: strategies that were once correct gradually lose utility. Crucially, ==**outdated knowledge often fails without overt indication**: though factually wrong now, it may still look highly relevant in its semantic representation, so similarity-based retrieval keeps returning it.== *(Inside one generation the same thing breaks key clustering, [[ATML_Lecture_13 - Model Compression#9.5 Selection by clustering keys|ATML L13 §9.5]]: nearness to the query is not the same as being needed.)* This pushes memory from static storage toward **active management**: awareness of time, decay policies and more flexible retrieval.
- **The causal structure of the environment.** Real-world causes have delayed outcomes and cascading effects, so memory must go beyond documenting interactions to build **causal dependencies across time steps**. Robust planning then comes from internal world models that are causally consistent.

![[02 - Attachments/RA4_fig2_dynamic_env.png|680]]

*Figure 2 of the survey. Left, temporal validity: at first the top-2 retrieval returns current memories and yields a correct solution; as time passes the same query retrieves stale memories that still match semantically, and the solution fails. Right, causal structure: an action at $T_0$ causes environmental feedback only at $T_k$, after a long time gap, which in turn causes feedback at $T_{k+1}$; memory must link these across time.*

### 3.3 Continual learning

==Continual learning is **the ultimate requirement**.== Deployment in an open world inevitably meets patterns outside the training distribution, and without internalizing memories into reusable, actionable knowledge the agent stays in repetitive trial and error. So memory must not only reproduce past trajectories but also handle the bottlenecks of scale and the need for abstraction in dense memory.
- **Constraints on storage.** Long real-world interaction makes memory grow linearly, as the KV cache does within one generation ([[ATML_Lecture_13 - Model Compression#^eq-16|ATML L13 eq. (16)]]). Early mechanisms scaled capacity with vectorization, but recent work finds that ==**unrestricted growth hurts performance**: errors propagate within the memory and contaminate learning.== Hence more strategic policies for adding and deleting memories.
- **The requirement for experience.** Most agent memory is **episodic** (records of specific episodes) and tied to specific tasks (e.g. Reflexion). Raw clusters of memory must be turned into experience that guides behaviour in future scenarios, which is why research now explores ways to abstract experience.

**The survey's summary.** Long-horizon consistency, dynamic environments and continual learning drive agents from static models toward autonomous systems that operate in the real world over long horizons. The driving force is a leap in research vision: from logical consistency in complex reasoning, to dynamic adaptation in environmental perception, to the autonomous evolution of LLM agents. *(The three drivers line up with the three stages: consistency needs Storage, a world that changes needs Reflection to filter and update, and learning beyond the training distribution needs Experience.)*

---

## 4. Evolutionary Path

The drivers explain why; RQ2 asks **how** memory evolves, through the three stages in turn.

### 4.1 Storage - linear, vector, structured

Storage is the starting point. Its goal is to resolve the conflict between the **limited context window** and the **ever-growing interaction history**, by preserving trajectories $\tau_i$ as faithfully as possible so the agent's actions stay consistent.
- **Linear.** The most direct record: trajectories are a time-ordered stream of tokens, usually managed **first-in, first-out (FIFO)**. Research extends the context window by changing attention or position encoding ([[Lecture_04_Long_Context_Extension|Lecture 4]]), and sparsifies information by mechanically removing noise (e.g. keeping only important tokens, [[ATML_Lecture_13 - Model Compression#9.3 Eviction|ATML L13 §9.3]], or compressing prompts, [[ATML_Lecture_13 - Model Compression#9.8 Compression — shrink the input|§9.8]]).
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

*(The trade-off: explicit experience is interpretable and editable but costs context on every call ([[Lecture_13_LLM_Agents#2.7 What a long run costs|Lecture 13 §2.7]]; every memory token adds prefill compute and KV-cache reads, [[ATML_Lecture_13 - Model Compression#^eq-15|ATML L13 eqs. (15)]]–[[ATML_Lecture_13 - Model Compression#^eq-16|(16)]]); implicit experience costs nothing at inference but is opaque and needs training; hybrid tries to get both, like a cache that is periodically written back to slower storage.)*

### 4.4 Reflection versus experience

| Dimension | Reflection | Experience |
|---|---|---|
| Functional signature | ==Intra-trajectory transformation==: $\mathcal F_{\text{ref}}(\tau_i \mid \phi) = m'_i$ | ==Inter-trajectory induction==: $\mathcal F_{\text{exp}}(\mathcal T_{\text{batch}}) = \mathcal K$ |
| Output form | Refined memory unit $m'_i$ tied to the original task context | Universal rules or skills $\mathcal K$ detached from any specific scenario |
| Retrieval dependency | Retrieved to assist semantically similar past tasks at inference time | Applicable to unseen scenarios as a policy prior, without trajectory-level matching |
| Representative works | Reflexion (Shinn et al., 2023), CLIN (Majumder et al., 2023), AgentFold (Ye et al., 2025) | FLEX (Cai et al., 2025b), MemSkill (Zhang et al., 2026), SkillRL (Xia et al., 2026) |

*Table 1 of the survey. Reflection injects refined units $m'_i$ back into $\mathcal M$ to help similar future tasks; Experience extracts a separate rule set $\mathcal K$ that serves as a policy prior for unseen scenarios: a shift from trajectory-local refinement to cross-trajectory abstraction.*

**The survey's summary.** Memory evolves from faithful recording (Storage), to error correction (Reflection), to high-order abstraction (Experience). Some papers use the word "experience" but fall outside the survey's concept of it; representative studies are in its Appendix B ([[#9. Appendix B - Representative Works along the Path|§9]]).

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

![[02 - Attachments/RA4_fig3_abstraction.png|640]]

*Figure 3 of the survey. Groups of trajectories (1 to $N$) feed four abstraction mechanisms: contrastive induction, action distillation and code encapsulation (blue arrow) produce shallow and intermediate-level experience, while gradient internalization (pink arrow) produces deep-level experience in the weights.*

**The survey's summary.** Active exploration and cross-trajectory abstraction are the two main features of the Experience stage, and ==**the feedback loop between them is the engine** of the agent's autonomous, continuous evolution==: exploration gathers trajectories, abstraction turns them into priors, and the priors direct the next exploration. Highly abstract memories also let agents avoid problems common in conventional memory mechanisms (such as the error propagation of [[#3.3 Continual learning|§3.3]]).

---

## 6. Future Directions

The survey closes its argument with five open directions.
- **Active memory perception.** Some mechanisms still trigger passively, so the agent retrieves indiscriminately from much of the repository, and persistently retrieving irrelevant or obsolete memories disrupts its reasoning. Recent work uses autonomous retrieval controllers; future mechanisms should decide **whether** a task needs extra memory and **which type**, so memory is invoked on demand (fewer retrieved tokens is the "fewer bytes per step" lever of [[ATML_Lecture_13 - Model Compression#8.5 Three ways to speed up decoding|ATML L13 §8.5]]).
- **Organization of working memory.** As tasks and horizons grow, building **working memory** within a task (the information actively held for the current step) becomes the main bottleneck. Agents must reorganize past trajectories into dynamic, plastic memory intervals to allocate attention well. Directions: isolating interval memory, retrospectively integrating critical decision points, and adaptively pruning working memory.
- **Benchmarks for experience.** Existing datasets mainly test retrieval and denoising (the Storage and Reflection stages); tests of abstraction and generalization in the Experience stage are markedly insufficient. Evaluating the lifecycle of experience is tied to an agent's **meta-learning** ability (learning how to learn), which self-evolving systems need; the survey's evolution path is offered as a foundation for such benchmarks (the existing ones are catalogued in [[#11. Appendix D - Datasets and Benchmarks|§11]]).
- **Distributed shared memory.** Multi-agent collaboration is the path toward "organizations", making shared memory central. Today it relies on explicit dialogue between agents, which is limited by bandwidth and adds noise. Future work should build **consensus memory systems** that synchronize individual and collective knowledge efficiently, for a more agile, socialized evolution of experience.
- **Multimodal memory.** Visual perception, linguistic reasoning and other modalities need integrating into **memory units** (the single entries the memory stores) with **unified timing and semantics**, i.e. one entry binds the frames, audio and text of the same event, aligned to the same time span and carrying one shared meaning ([[#10.2 Unique challenges|§10.2]] explains why this is hard); for embodied agents, the integrity of internal world models directly affects planning and execution. Current work explores multimodal abstraction, temporal alignment across modalities and efficient consolidation (details in the survey's Appendix C, [[#10. Appendix C - Multimodal Memory|§10]]).

---

## 7. Conclusion and Limitations

### 7.1 Conclusion

The survey reviews memory mechanisms for LLM agents through an evolutionary framework of three progressive stages: storage, reflection and experience. Its central claim: ==**memory evolution is not merely the expansion of storage capacity but an increase in information density and a move up the dimensions of cognitive abstraction.**== Through active exploration and cross-trajectory abstraction, Experience-stage memory lets agents transcend situational constraints and acquire transferable behavioural experience. The authors hope it guides the design of more advanced memory mechanisms toward general artificial intelligence.

### 7.2 Limitations

- **No direct quantitative comparison.** The analysis is qualitative. The three stages have different design goals, no unified benchmark evaluates all stages, and differences in foundation models, environments and prompts across studies would make direct numerical comparison misleading.
- **Relation to established learning paradigms.** The Experience stage, especially implicit experience, overlaps technically with fine-tuning, reinforcement learning and meta-learning. ==The taxonomy does **not** claim Experience is a new learning paradigm==; it emphasizes how these techniques are deployed inside memory-centric agent architectures, as the intermediary between trajectories and parameter updates.
- **Temporal coverage and recency bias.** Research grew rapidly in 2024–2025, and Experience emerged as a coherent direction only in the second half of 2025. So (i) early influential works may get less attention than they deserve, and (ii) some included preprints are not yet peer reviewed. The survey prioritizes works that propose novel architectures or show reproducible results.

### 7.3 Acknowledgment

The work is partially supported by the National Natural Science Foundation of China Young Scientists Fund (No. 62206233) and RMGS (2025 First Processing Cycle).

---

## 8. Appendix A - Overview and Contributions

The main text ends with its limitations; the appendices then fill in what the page limit left out, starting with an overview that restates the framework and spells out what the authors claim is new.

### 8.1 The three stages, restated

The overview repeats the formal set-up of [[#2. Background|§2]] and the three drivers of [[#3. Evolutionary Drivers|§3]], stressing that the drivers are the fundamental factors behind changes both in memory mechanisms and in the agent's own capabilities. The stages are again defined by **the depth to which historical trajectories are used**:
- **Storage**, the foundational layer: faithful preservation of trajectories from long-duration interaction, to address the agent's limited memory capacity.
- **Reflection**: dynamic evaluation loops turn memory **from a recorder of information into an evaluator**, mitigating hallucinations and logical errors in memory.
- **Experience**, the highest level of cognition: abstraction across many trajectories extracts higher-order behaviour patterns, compressing redundant memory into **transferable, reusable heuristic strategies**.

The two technological shifts needed to reach Experience are again active exploration and cross-trajectory abstraction ([[#5. Transformative Experience|§5]]); they turn agents from passive recipients of information into goal-driven collectors of experience and improve **proactive generalization to unknown tasks**.

### 8.2 The four claimed contributions

| Contribution | What the authors claim |
|---|---|
| **Scope and coverage** | A comprehensive, forward-looking overview that addresses the missing evolutionary perspective and the fragmentation of the field; it includes overlooked research, the most recent advances and broader theoretical perspectives. |
| **Organization and structure** | The paper is organized around the three-stage framework, and on that basis systematically lays out the drivers, the pathways of development and the frontier characteristics of memory mechanisms. |
| **Insights and critical analysis** | Original interpretation: a taxonomy from an evolutionary perspective that uses **the degree of utilization of past interaction trajectories** as its yardstick; the two pivotal characteristics of the Experience stage; and a list of underexplored or unresolved issues. |
| **Timeliness and relevance** | Presented as the first survey to examine memory mechanisms from an evolutionary perspective, written in "the inaugural year of LLM agents" and covering the frontier through 2025, when agents first meet the real world and urgently need to adapt and learn. |

The authors' stated aim is synthesis and analysis of existing research, giving researchers a foundation for understanding and designing memory mechanisms.

---

## 9. Appendix B - Representative Works along the Path

[[#4. Evolutionary Path|§4]] described each stage's modes in a sentence or two; Appendix B names the representative works behind each mode and says, for each, its core contribution, its mechanism and where it sits on the evolution path.

### 9.1 The taxonomy

![[02 - Attachments/RA4_fig4_taxonomy.png|820]]

*Figure 4 of the survey: the full taxonomy. Each stage (Storage §B.1, Reflection §B.2, Experience §B.3, coloured green, blue and pink down the "evolution path" arrow) splits into the modes of [[#4. Evolutionary Path|§4]] (linear, vector, structured; introspection, environment, coordination; explicit, implicit, hybrid), each mode into finer sub-categories, and each sub-category lists three or so example systems. The 18 sub-categories are the rows of the tables in [[#9.2 Storage in detail|§9.2]]–[[#9.4 Experience in detail|§9.4]].*

### 9.2 Storage in detail

Storage aims to preserve trajectories as precisely as possible so that the agent keeps an accurate picture of its internal and external state. It supplies the context needed for continuity and reasoning, but it **remains susceptible to contamination from the stochasticity and hallucinations of the underlying model**, since it records whatever the model produced. Work on writing, managing and retrieving memory falls into the three categories of [[#4.1 Storage - linear, vector, structured|§4.1]].

**Linear** storage is the most primitive form: interaction records are a chronological token stream inside the context window, managed **first-in, first-out (FIFO)**, so the oldest tokens are dropped first.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Context window adaptation** | Extends the usable input length by modifying attention, positional encoding or input structure. **Expands raw capacity but does not change the semantics of what is stored.** | StreamingLLM (optimizes attention computation; keeps a few initial "attention sink" tokens plus a recent window; [[ATML_Lecture_13 - Model Compression#9.3 Eviction\|ATML L13 §9.3]] calls this eviction), SelfExtend (remaps positions so unseen long distances reuse trained ones, [[Lecture_04_Long_Context_Extension\|Lecture 4]]), PCW, Parallel Context Windows (splits a long input into windows processed in parallel) |
| **Information sparsification** | Compression as **mechanical denoising, independent of agent reflection**: statistical or attention-based heuristics drop low-utility tokens. Efficient, but **no semantic abstraction**. | H2O, Heavy-Hitter Oracle (evicts tokens with low cumulative attention scores from the KV cache, [[ATML_Lecture_13 - Model Compression#9.3 Eviction\|ATML L13 §9.3]]), Quest ([[ATML_Lecture_13 - Model Compression#9.4 Selection with page summaries — Quest\|ATML L13 §9.4]]) and Xiao et al. (2024) (retrieve salient memory blocks by query–key similarity), LLMLingua (finds redundant segments by perplexity and deletes them, [[ATML_Lecture_13 - Model Compression#9.8 Compression — shrink the input\|ATML L13 §9.8]]) |

**Vector** storage removes the capacity limit by embedding trajectories in a high-dimensional space, but it creates a new problem: finding the task-relevant memories in a huge repository. Research therefore moved to **retrieval optimization**.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Semantic retrieval** | Relevance = geometric proximity in embedding space. Better recall, but retrieved content is treated as **flat historical evidence**. | ARM-RAG (retrieves past reasoning chains by semantic alignment), MemLong (fine-grained retrieval-attention during decoding for long-context reasoning), Larimar (internalizes episodic memory into a latent matrix with one-shot read–write) |
| **Weighted retrieval** | Adds multi-dimensional importance scores on top of similarity. Better prioritization, but still **retrieval-centric rather than abstraction-driven**. | MemoryBank (temporal decay by the **Ebbinghaus forgetting curve**), Generative Agents / "Stanford Town" (weighted sum of relevance, recency and importance) |

*(Expanding on the two weighted scores. The Ebbinghaus curve models retention after time $t$ as $R = e^{-t/S}$, where $S > 0$ is the memory's strength; MemoryBank increases $S$ each time a memory is recalled, so used memories fade more slowly. Generative Agents score each memory as $\alpha_{\text{rec}}\,\text{recency} + \alpha_{\text{imp}}\,\text{importance} + \alpha_{\text{rel}}\,\text{relevance}$, with recency an exponential decay since last access, importance an LLM-rated 1–10 score, relevance the embedding cosine similarity, each min–max normalized to $[0,1]$ and all weights set to 1 in the original paper. H2O, [[ATML_Lecture_13 - Model Compression#9.3 Eviction|ATML L13 §9.3]], splits its KV budget the same way: half by accumulated attention (importance), half by recency.)*

**Structured** storage keeps memory in predefined relational structures, emphasizing the integrity and enforcement of knowledge, which allows precise operations, logic-based reasoning and efficient **multi-hop** retrieval (following several links in a row).

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Tabular database** | Stores knowledge in mature relational databases. | ChatDB (databases as symbolic memory), DB-GPT (a controller translates natural-language queries into SQL for secure, efficient access), MAC-SQL (multi-agent: database construction and maintenance split across specialized roles) |
| **Tiered architectures** | Inspired by computer storage hierarchies and human cognition; trade capacity against access latency. | MemGPT (dual layer: main context and external context, giving "virtual context"), SwiftSage (cognitive-inspired, adjusts retrieval intensity dynamically), MemoChat and similar streaming-update designs (stay stable long-term without exhaustive retrieval), MemOS |
| **Semantic graphs** | Interaction history as a network of entities and relations, for reasoning beyond flat storage. | MemLLM (triplet extraction for precise update and retrieval), neuro-symbolic graphs with logical constraints (Wang et al., 2024b), AriGraph (graph-based world model for environment-centric reasoning), GraphReader (coarse-to-fine traversal of text graphs for long-context retrieval) |

### 9.3 Reflection in detail

Storage keeps everything, so it does not touch **quality**: raw trajectories mix successful sequences with hallucinations, logic errors and invalid attempts, and storing all of them passively leads to **error accumulation and repeated failures**. Reflection uses introspection, the environment and coordination as feedback signals to rectify and denoise past trajectories ([[#4.2 Reflection - introspection, environment, coordination|§4.2]]).

**Introspection** uses the agent's own knowledge, with no external feedback, through three functional pathways:

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Error rectification** | Targets hallucinations and multi-step reasoning errors by verifying and repairing stored trajectories through **self-critique**. | Reflexion (reflects on failed trajectories and distils corrective feedback into textual memory, which made introspective reflection a central mechanism rather than a peripheral heuristic, [[Lecture_13_LLM_Agents#2.9 Reflexion - learning from a failed attempt\|Lecture 13 §2.9]]), TiM, Think-in-Memory (post-reasoning verification keeps only validated memories), LLM-MapRepair (introspective consistency checks find contradictory or erroneous segments) |
| **Dynamic maintenance** | **Lifecycle management** of memory content. | CAMA (incrementally updates knowledge schemas by clustering), Zep and Mem0 (parse and update structured entity relations), OS-inspired rule-based controllers that update and persist core memories (MemGPT and others) |
| **Knowledge compression** | Distils high-dimensional trajectories into compact, reusable representations. | MemOrb (structured reflections that extract coherent character profiles), LEGOMem (decomposes interactions into modular procedural memories), multi-granularity abstraction matched to task demands, AgentFold and other **context-folding** methods (keep the working context small during reasoning; compare [[ATML_Lecture_13 - Model Compression#9.8 Compression — shrink the input\|ATML L13 §9.8]]) |

**Environment.** Introspection relies on the model's own knowledge, so it risks **inconsistency with factual reality**; environmental reflection uses real-world outcomes to optimize behaviour and calibrate the model's internal knowledge.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Environment modeling** | Aligns internal memory with changing external conditions: environments, tools and user preferences. | DEAL (infers and validates world rules from demonstrations), ToolMem (summarizes tool behaviour from execution outcomes), CLIN, preference-aware updates mixing short-term variation with long-term trends, EM-based (expectation–maximization) formulations that keep memory consistent under distribution shift |
| **Decision optimization** | Treats **memory management as a learnable policy** driven by environmental rewards or execution feedback. | Memory-R1 (learns discrete memory actions, such as add, update and delete, from outcome-based rewards), MDSF (refines memory quality with value-annotated decision trajectories), Self-Goal (uses interaction feedback to validate and prune goal hierarchies) |

**Coordination** extends reflection from the individual to the collective, using role specialization and consensus among multiple agents to relieve the cognitive bottlenecks and hallucinations of a single model on complex memory.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Multi-dimensional calibration** | Distributed memory management by **heterogeneous agent societies**. | MIRIX (coordinates core, episodic and semantic memory modules for multimodal long contexts), CoGent (splits graph reasoning into perception, caching and execution roles to reduce context loss), narrative coherence by integrating episodic and semantic memories across agents (Balestri and Pescatore, 2025), CSR and Ozer et al. (2025) (collaborative reflection across roles with personalized feedback) |

### 9.4 Experience in detail

Reflection corrects at the level of single trajectories, so it **does not yet yield transferable, strategy-level knowledge**. Trajectory-focused reflection can also **grow the memory bank linearly**, burdening inference, and may produce **trajectory following** (copying old runs instead of reasoning). Experience therefore abstracts **context-independent "universal wisdom"** from clusters of trajectories, freeing the agent from verbose memory banks and aiming at **zero-shot transfer** to unknown scenarios through intuitive skills or rules ([[#4.3 Experience - explicit, implicit, hybrid|§4.3]]).

**Explicit** experience is human-readable, editable and generalizable, used like a reference manual or a function library; it eases inference and gives interpretability and self-evolution.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Heuristic guidelines** | Crystallize implicit intuition into **natural-language strategies**, then into structured schemas. | ReasoningBank (abstracts decision principles by **contrasting successful and failed trajectories**), Suzgun et al. (2025) (dynamically generated "prompt lists" for real-time guidance), rule induction from supervision with "cross-domain knowledge diffusion" (Xu et al., 2025a) and "semantic task guidance" (Hassell et al., 2025), ArcMem and Zhang et al. (2025b) (multi-turn traces abstracted into **experience graphs** whose topology captures logical dependencies), FLEX (modular, compositional heuristic units reused across tasks), LightMem |
| **Procedural primitives** | Abstract complex reasoning chains into **executable entities**, cutting planning overhead. | IPS (skill induction: frequent action sequences become functions invoked as atomic actions), AccelOpt (accumulates kernel-optimization skills that iteratively improve accelerator performance), CASCADE (composes and cascades procedural primitives into complex behaviours) |

*(Text rules alone are linear and cannot model complex dependencies, which is why heuristic guidelines moved toward graphs; procedural primitives go one step further and make the rule directly executable, the intermediate granularity of [[#5.2 Cross-trajectory abstraction|§5.2]].)*

**Implicit** experience skips discrete text retrieval and stores history as **implicit priors**, removing inference overhead and context limits.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Latent modulation** | Encodes experience into latent variables or activations and "weaves" it into current reasoning **without parameter updates**. | MemGen (a "Memory Weaver" generates and injects latent token sequences conditioned on the current reasoning state; compare gist tokens, [[ATML_Lecture_13 - Model Compression#9.8 Compression — shrink the input\|ATML L13 §9.8]]), LatentEvolve (alternates Fast Retrieval and Slow Integration in latent space, transferring experience to decisions without changing static parameters) |
| **Parameter internalization** | Turns explicit trajectories into capabilities in the weights by **gradient updates**. | Context distillation ([[ATML_Lecture_13 - Model Compression#6. Knowledge Distillation\|ATML L13 §6]]–[[ATML_Lecture_13 - Model Compression#7. Distillation for LLMs\|§7]], teacher = model with the context, student = model without it): Alakuijala et al. (2025) (iteratively distils corrective hints into weights), Liu et al. (2025b) (turns business rules into model priors, easing RAG retrieval overload), AgentEvolver ("Experience Stripping": removes retrieved segments during training so the model must internalize them). Reinforcement learning: Agent-LV (an "early experience" paradigm using implicit world models and sub-reflective prediction, internalizing trial and error **without extrinsic rewards**), Lyu et al. (2025) (RL on student-generated reflections, moving from Reflection to Experience), Feng et al. (2025a) (group-based policy optimization across multi-turn interactions), Verl (standard alignment of RL with tool calls) |

**Hybrid** experience sets up a dynamic **"Accumulate–Internalize" cycle**. It targets two problems of explicit repositories over long interaction, **storage explosion** and **retrieval latency**, and one problem of implicit experience, **parameter updates lagging behind a changing environment**.

| Sub-category | Mechanism | Representative works |
|---|---|---|
| **Experience transfer** | Progressively decouples the agent from external retrieval by internalizing capability. | EvolveR (offline distillation turns trajectories into structured experience for inference, which then generates high-quality trajectories for policy optimization; gradient updates move the explicit pool into the weights), Hybrid-Replay and ReasoningBank (an explicit **replay buffer** of high-value exploration trajectories; a hybrid on-policy and off-policy update uses explicit memory for immediate exploration and encodes successes into the weights offline, so the agent keeps performing from internalized "intuition" without external support) |

*(On-policy updates learn from data the current policy just generated; off-policy updates learn from stored data generated earlier, here the replay buffer.)*

---

## 10. Appendix C - Multimodal Memory

[[#6. Future Directions|§6]] listed multimodal memory as an open direction; Appendix C gives the detail. Multimodal memory extends text-centred memory to heterogeneous perception, mainly visual and auditory signals: inputs are text, audio and images, with video a composite of audio and vision. Agents in hybrid settings that need language reasoning and perception together, such as **embodied navigation** and **interactive web browsing**, need memory that captures cross-modal dependencies in real-world interaction.

### 10.1 Current approaches

Multimodal memory work is **still mostly at the Storage stage**, with little on Reflection or Experience. It is discussed along two dimensions.

**Multimodal representation.** The dominant paradigm is **text-centred unified representation**: a pretrained **MLLM** (Multimodal Large Language Model) textualizes every modality. This loses whatever information resists description in text. To limit the loss of visual information, recent work stores **dense representations of the original modality alongside their text summaries**, and uses multi-path indexing and adaptive retrieval to compensate; **embedding into a shared space** (as in CLIP-style models) is another common tool. Overall the field trades off semantic-level operations against fidelity to the original modality, moving from pure textualization toward **hybrid representations** that keep several modalities side by side.

**Multimodal retrieval.** Hybrid representations mean queries and targets often cross modality boundaries, and queries differ in how much they need semantic abstraction versus perceptual fidelity. Three strategies:

| Strategy | How it works |
|---|---|
| **Parallel fusion** | Retrieve along semantic, lexical and visual channels at once, then combine the complementary signals by **rank fusion** for more robust recall. |
| **Hierarchical retrieval** | Cascade across levels of abstraction: filter coarsely over semantic summaries, then go to the original modality for precise reconstruction (the idea of Quest's page summaries, [[ATML_Lecture_13 - Model Compression#9.4 Selection with page summaries — Quest\|ATML L13 §9.4]]). |
| **Agent-driven retrieval** | The agent itself issues modality-specific queries over several turns, according to its current intent, until it judges the information sufficient. |

### 10.2 Unique challenges

Heterogeneity across modalities creates three problems that text memory does not have.
- **Multimodal alignment.** Visual, auditory and textual signals must be bound into one semantic unit, which is much harder than single-modality alignment: signal granularity is asymmetric, semantic density differs greatly, and one entity's representations in different modalities may diverge entirely. Misalignment both prevents complete recall and may inject irrelevant signals that disrupt reasoning.
- **Temporal consistency.** Multimodal memory runs along a continuous time axis rather than discrete tokens, so choosing the length and granularity of memory units matters. Event boundaries often do not match physical time: one action may span many frames and a long stretch of speech. Memory needs **adaptive segmentation, multi-scale indexing and hierarchical consolidation**.
- **Consolidation and forgetting.** Text memory can consolidate and forget within one semantic space; multimodal memory cannot, because (i) similarity across modalities has **no unified metric**; (ii) **temporal validity differs by modality**: a textual preference may stay valid for a long time while a scene's state may become invalid immediately after the environment changes, which makes decay functions hard to design (compare [[#3.2 Dynamic environments|§3.2]]); and (iii) consolidation can lose perceptual detail in non-text signals.

Because work is concentrated at Storage, multimodal memory is at an early stage. The survey expects future work to tackle **cross-modal errors and hallucinations at the Reflection stage**, and to extract **modality-invariant policy priors** from clusters of multimodal trajectories at the Experience stage.

---

## 11. Appendix D - Datasets and Benchmarks

The last appendix backs the "benchmarks for experience" direction of [[#6. Future Directions|§6]] with evidence. Many datasets evaluate long-term consistency and self-evolution in dynamic environments, but **existing benchmarks still mainly test storage and retrieval of static data**, leaving other memory capabilities in dynamic interaction unevaluated. Following the evolution path of [[#4. Evolutionary Path|§4]], the survey sorts benchmarks by stage (Table 2 of the survey, reproduced below in three parts).

### 11.1 Storage-stage benchmarks

The cornerstone stage: can the agent **store and retrieve information accurately over long distances** across scenarios, tasks and modalities? The text groups them into three types:
- **Extreme context**: the physical limits of memory, i.e. extracting tiny facts from masses of distracting information. Examples: RULER (multi-needle retrieval defines the model's *effective* window), BABILong (reasoning tasks embedded in million-word backgrounds), HELMET (memory reliability in long context), MMNeedle (the same challenge in vision). The core question is the model's authentic memory capacity.
- **Interactive consistency**: memory consistency across sessions. Examples: BEAM (coherent dialogue at ten-million scale), LongMemEval (knowledge updates and the ability to refuse, i.e. abstain, during continuous interaction), LOCCO and MemoryBank (persona consistency and accuracy over long histories).
- **Relational fact**: semantic association and **multi-hop** reasoning. Examples: MPR (multi-hop reasoning over personal trivia), HotpotQA (integrating facts across documents), fact-checking frameworks on knowledge recall and evidence integration (Lin et al., 2025a, 2026), MADial-Bench (recall in proactive and passive paradigms in emotional-support dialogue).

| Dataset | Reference | Size | What it evaluates |
|---|---|---|---|
| LongBench | Bai et al. (2023) | 4.7k | Faithful preservation and retrieval: information extraction and reasoning across tasks, sequences up to 32k tokens |
| LongBench v2 | Bai et al. (2024) | 503 | Complex multiple-choice questions over sequences of 8k to 2M words; memory capacity and reasoning precision |
| RULER | Hsieh et al. (2024) | Scalable | Retrieval and synthesis in long context (multi-needle extraction, multi-hop reasoning) to find true memory capacity |
| MMNeedle | Wang et al. (2024a) | 280k | Find a target sub-image in a huge image collection from text and visual content; limits of multimodal retrieval |
| HotpotQA | Yang et al. (2018) | 113k | Multi-hop question answering over Wikipedia documents, with supporting facts |
| MemoryBank | Zhong et al. (2023) | 194 | Recall and summarize user traits over ten days of interaction; retrieval precision and user portraits in long dialogue |
| BABILong | Kuratov et al. (2024) | Scalable | Reasoning over facts scattered through extremely long natural-language documents, up to one million tokens |
| DialSim | Kim et al. (2024b) | 1.3k | Retrieval precision on spontaneous questions in long multi-party, multi-session dialogue |
| LongMemEval | Maharana et al. (2024) | 500 | Extract information from multi-session chat histories; retrieval and reasoning across long-range dependencies |
| BEAM | Tavakoli et al. (2025) | 100 | Memory capacity and retrieval precision on coherent, topically diverse conversations up to ten million tokens |
| MPR | Zhang et al. (2025k) | 108k | Multi-hop reasoning over user-specific facts with explicit or implicit memory; retrieval precision |
| LOCCO | Jia et al. (2025) | 1.6k | Memory persistence and recall of historical facts across long chronological conversations; information decay |
| MADial-Bench | He et al. (2024b) | 160 | Retrieval and recognition of past events over many turns, simulating passive and proactive recall for emotional support |
| HELMET | Yen et al. (2024) | Scalable | Long-context models across seven categories, sequences up to 128k tokens; overall memory capacity |

> [!warning] Possible source inconsistency
> Table 2 cites Maharana et al. (2024) for both LongMemEval and LoCoMo. LoCoMo is the Maharana et al. paper; LongMemEval is usually credited to Wu et al. (2024, "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"). Both are reproduced here as the survey gives them.

### 11.2 Reflection-stage benchmarks

How well does the agent turn raw trajectories into **high-quality memory**, with emphasis on denoising and fidelity, deep alignment with users, and perception in complex environments? Three types:
- **Error correction**: do errors or hallucinations appear during the memory lifecycle? Minerva (search, edit and match operations on memory), HaluMem (hallucinations during extraction or update).
- **Personalization**: mining deep personal information from history by reflection: implicit preferences (PersonaMem v2, Mem-PAL), user traits (PerLTQA, PrefEval), key information (PRM, ImplexConv) and shared components (LIDB, Share).
- **Dynamic reasoning**: memory in multi-step reasoning and complex environments: selective forgetting (MABench), backtracking on decisions (StoryBench), real-world scenarios (MT-Mind2Web, WebChoreArena) and summarization and transition (LoCoMo).

| Dataset | Reference | Size | What it evaluates |
|---|---|---|---|
| Minerva | Xia et al. (2025a) | Scalable | How well LLMs use and manipulate context memory, via a programmable framework of atomic and composite tasks that pinpoints specific deficiencies |
| HaluMem | Chen et al. (2025b) | 3.5k | Memory fidelity: rates of **fabrication and omission** during storage and retrieval in multi-turn dialogue |
| MABench | Hu et al. (2025a) | 2.1k | Accurate retrieval and **test-time learning** over incremental multi-turn interactions |
| PRM | Yuan et al. (2023) | 700 | Personalized assistants keeping a dynamic memory bank of evolving user knowledge for tailored responses |
| PersonaMem v2 | Jiang et al. (2025a) | 1k | Personalized responses from implicit personas extracted from long interactions with thousands of user preferences |
| LoCoMo | Maharana et al. (2024) | 50 | Memory reliability: question answering and event summarization over conversations up to 9k tokens across 35 sessions |
| WebChoreArena | Miyai et al. (2025) | 451 | Retrieval and complex aggregation through multi-step navigation and reasoning over hundreds of web pages |
| MT-Mind2Web | Deng et al. (2024) | 720 | Conversational web navigation with multi-turn instruction following; context dependency and limited memory |
| StoryBench | Wan and Ma (2025) | 80 | Reflection and sequential reasoning in interactive-fiction decision trees, tracing back and revising earlier choices |
| PerLTQA | Du et al. (2024) | 8.6k | Personalized QA retrieving semantic and episodic memory from a bank of thirty characters |
| ImplexConv | Li et al. (2025c) | 2.5k | Implicit reasoning in personalized dialogue: subtle or semantically distant information over 100 sessions; hierarchical memory efficiency |
| Share | Kim et al. (2024a) | 3.2k | Long-term interaction quality: persona data and shared-history memories extracted from movie scripts to keep a consistent two-person relationship |
| Mem-PAL | Huang et al. (2025c) | 100 | Service-oriented personalization: subjective traits and preferences from dialogue and behaviour logs over many sessions |
| PrefEval | Zhao et al. (2025) | 3k | Robust proactive preference following: inferring explicit or implicit user traits amid long-context distraction, up to 100k tokens |
| LIDB | Tsaknakis et al. (2025) | 210 | Discovering latent preferences over multi-turn interaction in a three-agent framework; elicitation and adaptation efficiency |

*(The survey's text writes "PersonMemv2" in Table 2; the benchmark's own name is PersonaMem.)*

### 11.3 Experience-stage benchmarks

The pinnacle of the path: can the agent **abstract general experience from fragmented trajectories** in dynamic environments and keep evolving through use? Such benchmarks are scarce but strongly empirical. StreamBench and MemoryBench simulate real deployment and test extracting and internalizing experience over input–feedback cycles; Evo-Memory and LABench test **transfer**, measuring abstraction and generalization by applying acquired experience to a range of other tasks.

| Dataset | Reference | Size | What it evaluates |
|---|---|---|---|
| StreamBench | Wu et al. (2024) | 9.7k | Continuous improvement and online learning from iterative feedback over diverse task streams; adaptation after deployment |
| MemoryBench | Ai et al. (2025) | 20k | Continual learning of LLM systems from simulated accumulated user feedback across domains; effectiveness of **procedural memory** |
| Evo-Memory | Wei et al. (2025a) | 3.7k | Test-time learning and memory evolution over continuous task streams; reuse of experience across scenarios |
| LABench | Zheng et al. (2025) | 1.4k | Lifelong learning and knowledge transfer across interdependent tasks in dynamic environments; acquiring and retaining skills |

*(Only four Experience benchmarks against fourteen Storage and fifteen Reflection ones: this imbalance is the gap the "benchmarks for experience" direction of [[#6. Future Directions|§6]] points to.)*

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
| Ebbinghaus retention (MemoryBank decay, outside the paper) | $R = e^{-t/S}$, strength $S > 0$ grows on each recall | [[#9.2 Storage in detail\|§9.2]] |
| Weighted retrieval score (Generative Agents, outside the paper) | $\alpha_{\text{rec}}\,\text{recency} + \alpha_{\text{imp}}\,\text{importance} + \alpha_{\text{rel}}\,\text{relevance}$, each term in $[0,1]$ | [[#4.1 Storage - linear, vector, structured\|§4.1]], [[#9.2 Storage in detail\|§9.2]] |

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

- **Overview and contributions ([[#8. Appendix A - Overview and Contributions|§8]])**
  - Stages are ranked by how deeply past trajectories are used: recorder (Storage), evaluator (Reflection), transferable heuristics (Experience).
  - Claimed contributions: scope and coverage, three-stage organization, an evolutionary taxonomy keyed on trajectory utilization, and timeliness (first evolutionary survey, frontier through 2025).

- **Representative works ([[#9. Appendix B - Representative Works along the Path|§9]])**
  - Storage is still contaminated by the model's stochasticity and hallucinations.
  - Linear: context-window adaptation (StreamingLLM, SelfExtend, PCW) adds capacity without changing semantics; sparsification (H2O, Quest, LLMLingua) is mechanical denoising with no abstraction; these are the KV-cache methods of [[ATML_Lecture_13 - Model Compression#9. Compressing the KV Cache|ATML L13 §9]].
  - Vector: semantic retrieval (ARM-RAG, MemLong, Larimar) gives flat evidence; weighted retrieval (MemoryBank's Ebbinghaus decay, Generative Agents' recency + importance + relevance) prioritizes but does not abstract.
  - Structured: tabular databases (ChatDB, DB-GPT, MAC-SQL), tiered architectures (MemGPT, SwiftSage, MemOS), semantic graphs (MemLLM, AriGraph, GraphReader).
  - Introspection: error rectification (Reflexion, TiM, LLM-MapRepair), dynamic maintenance (CAMA, Zep, Mem0), knowledge compression (MemOrb, LEGOMem, AgentFold).
  - Environment: modelling (DEAL, ToolMem, CLIN) and decision optimization, i.e. memory management as a learned policy (Memory-R1, MDSF, Self-Goal); coordination: multi-dimensional calibration (MIRIX, CoGent, CSR).
  - Reflection stays trajectory-level, can grow memory linearly and cause trajectory following, which motivates Experience and zero-shot transfer.
  - Explicit: heuristic guidelines (ReasoningBank's success-versus-failure contrast, experience graphs, FLEX) and procedural primitives (IPS, AccelOpt, CASCADE).
  - Implicit: latent modulation without parameter updates (MemGen, LatentEvolve) and parameter internalization by distillation or RL (AgentEvolver's Experience Stripping, Agent-LV without extrinsic rewards, Verl).
  - Hybrid: an Accumulate–Internalize cycle against storage explosion, retrieval latency and lagging weights (EvolveR, Hybrid-Replay replay buffer).

- **Multimodal memory ([[#10. Appendix C - Multimodal Memory|§10]])**
  - Mostly at the Storage stage; representation is moving from pure MLLM textualization to dense originals stored alongside text summaries.
  - Retrieval: parallel fusion, hierarchical (coarse summaries, then originals), agent-driven.
  - Challenges: cross-modal alignment, continuous-time segmentation, and consolidation and forgetting (no unified similarity, modality-specific validity, lost perceptual detail).

- **Benchmarks ([[#11. Appendix D - Datasets and Benchmarks|§11]])**
  - Existing benchmarks mostly test storage and retrieval of static data.
  - Storage: extreme context (RULER, BABILong, HELMET, MMNeedle), interactive consistency (BEAM, LongMemEval, LOCCO, MemoryBank), relational fact (MPR, HotpotQA, MADial-Bench), plus LongBench (v1, v2) and DialSim.
  - Reflection: error correction (Minerva, HaluMem), personalization (PersonaMem v2, Mem-PAL, PerLTQA, PrefEval, PRM, ImplexConv, LIDB, Share), dynamic reasoning (MABench, StoryBench, MT-Mind2Web, WebChoreArena, LoCoMo).
  - Experience: only four, deployment-style (StreamBench, MemoryBench) and transfer-style (Evo-Memory, LABench).
