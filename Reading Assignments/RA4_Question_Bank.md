---
type: study-aid
course: '[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]]'
source:
- '[[RA4.pdf]]'
- '[[RA3 Quiz + solution.pdf]]'
- '[[RA2 + solution.pdf]]'
- '[[RA1 + solution.pdf]]'
tags:
- course/cs5326
- exam-prep
---

%% nav:start %%
[[_CS5326 Advanced GenAI|CS5326 Advanced GenAI]] · Notes: [[RA4_Agent_Memory]] · Cheatsheet: [[RA4_Agent_Memory_Cheatsheet]]
%% nav:end %%

# RA4 Question Bank — LLM Agent Memory (From Storage to Experience)

*Possible quiz questions on the RA4 survey, written in the format of the three past RA quizzes. Answer each one before opening its callout. MCQs give only the correct answer and why it is correct. Every answer links to the section of [[RA4_Agent_Memory]] it comes from.*

## Topic Inventory

- 1. What the RA Quizzes Look Like
- 2. MCQs (1 mark each)
  - 2.1 Framing and formal definitions
  - 2.2 Drivers
  - 2.3 Which stage and mode is this?
  - 2.4 Reflection versus Experience
  - 2.5 Exploration and abstraction
  - 2.6 Future directions, conclusion and limitations
  - 2.7 Appendices (works, multimodal memory, benchmarks)
- 3. Short Answers (2 marks each)
- 4. Numerical Questions (3–6 marks)
- Summary

---

## 1. What the RA Quizzes Look Like

| Quiz | Marks | MCQs | Short answers | Numerical |
|---|---|---|---|---|
| RA1 Chinchilla | 13 | 5 × 1 | 2 × 2 (main claim in two sentences; what is wrong with a generalization) | 4 marks: scale compute by 100 with two exponents, then explain |
| RA2 DPO | 10 | 4 × 1 | none | 6 marks: implicit rewards, loss value, gradient weight, with formulas given |
| RA3 Actionable MI | 10 | 5 × 1 | 1 × 2 (evaluate a researcher's conclusion) | 3 marks: steering vector from given states, then interpret |

What this tells you, all within 15 minutes:
- **MCQs are scenarios.** A researcher does something, and you name the method or the distinction. The wrong options usually **swap two concepts the paper keeps apart**, for example "uses gradients to establish necessity" instead of "uses gradients to rank cheaply". So know each concept's exact role, not just its name.
- **Short answers grade two points**: the verdict and the paper's reason. "Merely rejecting the conclusion earns no credit" (RA3 rubric).
- **The numerical gives the formulas.** Marks come in halves for each quantity, with a final mark for interpreting the result in the paper's terms.
- RA4 is a survey with few equations, so its numerical will most likely use eq. (5)–(6) (batching and compression), a retrieval score, or a memory-growth count ([[#4. Numerical Questions (3–6 marks)|§4]]).

---

## 2. MCQs (1 mark each)

### 2.1 Framing and formal definitions

> [!question]- Q1. According to the survey, why do LLM agents need memory mechanisms in the first place?
> **Answer:** LLMs are stateless, so on their own agents cannot keep logical consistency across multi-step tasks or learn from earlier interactions, which leads to recurring reasoning errors. Memory is called the architectural cornerstone of agents and the path to self-evolution. ([[RA4_Agent_Memory#1.1 Why agents need memory|§1.1]])

> [!question]- Q2. What are the two obstacles in current memory research that motivate the survey?
> **Answer:** Paradigmatic fragmentation, meaning an engineering paradigm (OS-style memory management, e.g. MemGPT) and a cognitive-science paradigm (simulating human memory, e.g. MemoryBank) that are weakly integrated; and the absence of technological synthesis, meaning papers improve isolated steps of memory processing and nobody has identified which key technologies actually drove progress. ([[RA4_Agent_Memory#1.2 Two obstacles in current research|§1.2]])

> [!question]- Q3. On what basis does the survey separate Storage, Reflection and Experience?
> **Answer:** The degree to which past trajectories are utilized, i.e. the level of information abstraction and cognitive processing: kept raw, corrected one at a time, or abstracted across many. The stages are not defined by other technical criteria. ([[RA4_Agent_Memory#2.5 Reading the three stages|§2.5]], [[RA4_Agent_Memory#8.2 The four claimed contributions|§8.2]])

> [!question]- Q4. In $a_t \sim \pi_\theta(a_t \mid I, o_t, m_t)$ with $m_t = \operatorname{Retrieve}(\mathcal M, o_t)$, what is the difference between $\mathcal M$ and $m_t$?
> **Answer:** $\mathcal M$ is the global memory repository, an external store that bridges the frozen knowledge in $\theta$ and the changing environment; $m_t$ is its retrieved instantiation, the part fetched for the current observation $o_t$ and placed in the context at step $t$. ([[RA4_Agent_Memory#2.1 The LLM agent framework|§2.1]])

> [!question]- Q5. Which formal operation describes Reflection?
> **Answer:** $m'_i = \mathcal F_{\text{ref}}(\tau_i \mid \phi)$: one trajectory is mapped, under evaluation criteria $\phi$, to one refined memory unit, which is added back to the repository, $\mathcal M \leftarrow \mathcal M \cup \{m'_i\}$. It is a semantic filter aiming at quality density rather than raw fidelity. ([[RA4_Agent_Memory#2.3 Reflection|§2.3]])

> [!question]- Q6. What does the constraint $\lvert\mathcal K\rvert \ll \sum_{\tau\in\mathcal T_{\text{batch}}}\lvert\tau\rvert$ in the definition of Experience express?
> **Answer:** The Minimum Description Length (MDL) idea: the extracted rule set must be far shorter than the trajectories it summarizes, so abstraction is compression of redundant trajectories into generalized schemas. ([[RA4_Agent_Memory#2.4 Experience|§2.4]])

> [!question]- Q7. Do the three stages replace one another?
> **Answer:** No. A memory mechanism can keep features of an earlier stage even when its essence has moved to the next one. ([[RA4_Agent_Memory#2.5 Reading the three stages|§2.5]])

> [!question]- Q8. What property defines Storage?
> **Answer:** Trajectories are preserved with minimal transformation, keeping a one-to-one correspondence between memory entries and execution traces: $\mathcal M_{\text{raw}} = \{\tau_i\}_{i=1}^N$. ([[RA4_Agent_Memory#2.2 Storage|§2.2]])

### 2.2 Drivers

> [!question]- Q9. Which driver was the primary impetus for the *early* evolution of memory mechanisms?
> **Answer:** Long-term consistency, of state and of goals. LLMs are coherent locally, but over many steps they explore redundantly, accumulate errors and break their reasoning. ([[RA4_Agent_Memory#3.1 Long-term consistency|§3.1]])

> [!question]- Q10. The survey calls one driver "a more enduring impetus" and another "the ultimate requirement". Which is which?
> **Answer:** Dynamic environments are the more enduring impetus; continual learning is the ultimate requirement. ([[RA4_Agent_Memory#3.2 Dynamic environments|§3.2]], [[RA4_Agent_Memory#3.3 Continual learning|§3.3]])

> [!question]- Q11. Why does outdated knowledge "fail without overt indication"?
> **Answer:** Although it is factually wrong now, it can still look highly relevant in its semantic representation, so similarity-based retrieval keeps returning it. This pushes memory towards active management: time awareness, decay policies and more flexible retrieval. ([[RA4_Agent_Memory#3.2 Dynamic environments|§3.2]])

> [!question]- Q12. A team lets its agent's vector memory grow without limit. What does the survey say happens?
> **Answer:** Unrestricted growth hurts performance: errors propagate within the memory and contaminate learning. Hence the need for strategic policies for adding and deleting memories. ([[RA4_Agent_Memory#3.3 Continual learning|§3.3]])

> [!question]- Q13. Why does the causal structure of real environments matter for memory?
> **Answer:** Causes have delayed and cascading effects, so memory must go beyond logging interactions and build causal dependencies across time steps, supporting causally consistent internal world models. ([[RA4_Agent_Memory#3.2 Dynamic environments|§3.2]])

> [!question]- Q14. A multi-agent team keeps drifting from its overall objective while each agent acts sensibly. Which memory remedy from the drivers section fits?
> **Answer:** Shared memory of goals: holding persistent, explicit high-level goals turns isolated behaviours into coordinated collective execution (goal consistency). ([[RA4_Agent_Memory#3.1 Long-term consistency|§3.1]])

### 2.3 Which stage and mode is this?

> [!question]- Q15. An agent keeps its whole interaction history as a time-ordered token stream in the context window and drops the oldest tokens when the window is full. Which stage and mode?
> **Answer:** Storage, linear mode (first-in, first-out). ([[RA4_Agent_Memory#4.1 Storage - linear, vector, structured|§4.1]])

> [!question]- Q16. An agent embeds past trajectories and retrieves memories by a weighted combination of relevance, recency and importance. Which stage, mode and sub-category?
> **Answer:** Storage, vector mode, weighted retrieval (e.g. Generative Agents). It improves prioritization but is still retrieval-centric, not abstraction. ([[RA4_Agent_Memory#9.2 Storage in detail|§9.2]])

> [!question]- Q17. A system evicts tokens with low cumulative attention scores to compress what it keeps. How does the survey classify it?
> **Answer:** Storage, linear mode, information sparsification (e.g. H2O): mechanical denoising, independent of agent reflection, with no semantic abstraction. ([[RA4_Agent_Memory#9.2 Storage in detail|§9.2]])

> [!question]- Q18. MemGPT pages information between a small main context and a large external store. Which mode?
> **Answer:** Storage, structured mode, tiered architecture: it borrows the computer storage hierarchy to trade capacity against access latency. ([[RA4_Agent_Memory#9.2 Storage in detail|§9.2]])

> [!question]- Q19. An agent extracts (subject, relation, object) triplets from its interactions and reasons over them by multi-hop traversal. Which mode?
> **Answer:** Storage, structured mode, semantic graph (e.g. MemLLM, AriGraph). ([[RA4_Agent_Memory#9.2 Storage in detail|§9.2]])

> [!question]- Q20. After failing a task, an agent critiques its own trajectory with no external signal and stores a textual lesson for the next attempt. Which stage and mode?
> **Answer:** Reflection, introspection, error rectification (e.g. Reflexion). ([[RA4_Agent_Memory#9.3 Reflection in detail|§9.3]])

> [!question]- Q21. An agent corrects its memory using unit-test failures and tool error messages. Which mode, and why is it preferred over introspection here?
> **Answer:** Reflection, environment mode. Introspection relies on the model's own knowledge and so risks inconsistency with factual reality; real-world outcomes act as anchors that mitigate hallucination. ([[RA4_Agent_Memory#4.2 Reflection - introspection, environment, coordination|§4.2]])

> [!question]- Q22. Several role-specialized agents deliberate and reach consensus on which stored memories are correct. Which mode?
> **Answer:** Reflection, coordination (multi-dimensional calibration): role division and consensus in a society of heterogeneous agents overcome the blind spots of a single model. ([[RA4_Agent_Memory#9.3 Reflection in detail|§9.3]])

> [!question]- Q23. A system learns when to add, update or delete memories as a policy trained on outcome rewards. Which sub-category?
> **Answer:** Reflection, environment mode, decision optimization (e.g. Memory-R1): memory management as a learnable policy driven by environmental rewards. ([[RA4_Agent_Memory#9.3 Reflection in detail|§9.3]])

> [!question]- Q24. A system maintains memories through their lifecycle by updating entity relations as new facts arrive (e.g. Mem0, Zep). Which sub-category?
> **Answer:** Reflection, introspection, dynamic maintenance. ([[RA4_Agent_Memory#9.3 Reflection in detail|§9.3]])

> [!question]- Q25. An agent compares 50 successful and failed web-navigation runs, writes five natural-language rules, and applies them to unseen websites. Which stage, mode and mechanism?
> **Answer:** Experience, explicit mode, heuristic guidelines, produced by contrastive induction (e.g. ReasoningBank). Its granularity is shallow: natural-language rules. ([[RA4_Agent_Memory#9.4 Experience in detail|§9.4]], [[RA4_Agent_Memory#5.2 Cross-trajectory abstraction|§5.2]])

> [!question]- Q26. A frequently repeated action sequence is packaged as a callable function that the agent invokes as one atomic action. Which mode and mechanism?
> **Answer:** Experience, explicit mode, procedural primitives, produced by code encapsulation (e.g. skill induction in IPS); an intermediate-granularity "skeleton for execution". ([[RA4_Agent_Memory#9.4 Experience in detail|§9.4]])

> [!question]- Q27. A team fine-tunes the model on many trajectories so that no retrieval is needed at inference. Which mode and granularity?
> **Answer:** Experience, implicit mode, parameter internalization, via gradient internalization: deep granularity, the most generalizable and least interpretable. ([[RA4_Agent_Memory#4.3 Experience - explicit, implicit, hybrid|§4.3]], [[RA4_Agent_Memory#5.2 Cross-trajectory abstraction|§5.2]])

> [!question]- Q28. A method injects learned latent tokens into the model's reasoning without changing its weights. Which sub-category?
> **Answer:** Experience, implicit mode, latent modulation (e.g. MemGen). It differs from parameter internalization in that no parameters are updated. ([[RA4_Agent_Memory#9.4 Experience in detail|§9.4]])

> [!question]- Q29. An agent keeps an explicit experience buffer for immediate use and periodically distils it into its weights. Which mode, and what three problems does it target?
> **Answer:** Experience, hybrid mode (the Accumulate–Internalize cycle, experience transfer). It targets storage explosion and retrieval latency of explicit repositories, and parameter updates lagging behind a changing environment. ([[RA4_Agent_Memory#9.4 Experience in detail|§9.4]])

### 2.4 Reflection versus Experience

> [!question]- Q30. What is the functional difference between Reflection and Experience in the survey's Table 1?
> **Answer:** Reflection is intra-trajectory transformation, $\mathcal F_{\text{ref}}(\tau_i \mid \phi) = m'_i$; Experience is inter-trajectory induction, $\mathcal F_{\text{exp}}(\mathcal T_{\text{batch}}) = \mathcal K$. ([[RA4_Agent_Memory#4.4 Reflection versus experience|§4.4]])

> [!question]- Q31. How do their retrieval dependencies differ?
> **Answer:** A reflected unit $m'_i$ is retrieved to help semantically similar past tasks; experience $\mathcal K$ applies to unseen scenarios as a policy prior, without trajectory-level matching. ([[RA4_Agent_Memory#4.4 Reflection versus experience|§4.4]])

> [!question]- Q32. Why is Reflection not enough, according to the survey?
> **Answer:** Reflected memories are fragmented and context-dependent, which makes retrieval costly and burdens inference on new tasks; and agents strongly tend to follow successful trajectories, so corrected but unabstracted trajectories still fail after minor shifts in context. ([[RA4_Agent_Memory#4.3 Experience - explicit, implicit, hybrid|§4.3]])

> [!question]- Q33. Which pair are representative Reflection works, and which pair Experience works, in Table 1?
> **Answer:** Reflection: Reflexion, CLIN, AgentFold. Experience: FLEX, MemSkill, SkillRL. ([[RA4_Agent_Memory#4.4 Reflection versus experience|§4.4]])

### 2.5 Exploration and abstraction

> [!question]- Q34. What are the two technical features that define the Experience stage (RQ3)?
> **Answer:** Active exploration and cross-trajectory abstraction, whose feedback loop is the engine of autonomous, continuous evolution. ([[RA4_Agent_Memory#5. Transformative Experience|§5]])

> [!question]- Q35. An exploration method generates tasks of increasing difficulty for the agent. Which exploration mechanism is it?
> **Answer:** Curriculum-based. (The other two mechanisms are reward-based and reuse-based; mechanisms are a separate classification from the dimensions breadth, depth and strategy.) ([[RA4_Agent_Memory#5.1 Active exploration|§5.1]])

> [!question]- Q36. An agent uses curiosity to fill knowledge gaps in an unfamiliar environment. Which exploration dimension?
> **Answer:** Breadth. Depth extracts high-order skills in specialized tasks; strategy optimizes decision paths for long-horizon planning. ([[RA4_Agent_Memory#5.1 Active exploration|§5.1]])

> [!question]- Q37. As abstraction moves from shallow to intermediate to deep, what happens to generalization and interpretability?
> **Answer:** Generalization increases and interpretability decreases: shallow is natural-language rules, intermediate is execution skeletons (code or plan templates), deep is weights. ([[RA4_Agent_Memory#5.2 Cross-trajectory abstraction|§5.2]])

> [!question]- Q38. Which abstraction mechanism produces deep experience?
> **Answer:** Gradient internalization (fine-tuning groups of trajectories into the weights). Contrastive induction, action distillation and code encapsulation produce shallow or intermediate experience. ([[RA4_Agent_Memory#5.2 Cross-trajectory abstraction|§5.2]])

> [!question]- Q39. How does exploration change the role of memory in the Experience stage?
> **Answer:** Memory turns agents from passive recorders into goal-driven collectors of experience: prior experience guides where to explore, and the outcomes are abstracted back into memory. ([[RA4_Agent_Memory#5.1 Active exploration|§5.1]])

### 2.6 Future directions, conclusion and limitations

> [!question]- Q40. Which future direction is about deciding *whether* a task needs extra memory and *which type*?
> **Answer:** Active memory perception: mechanisms that trigger passively retrieve indiscriminately, and irrelevant or obsolete memories disrupt reasoning. ([[RA4_Agent_Memory#6. Future Directions|§6]])

> [!question]- Q41. Why does the survey call for new benchmarks?
> **Answer:** Existing datasets mainly test retrieval and denoising (Storage and Reflection); abstraction and generalization in the Experience stage are markedly under-tested, and evaluating the experience lifecycle is tied to meta-learning. ([[RA4_Agent_Memory#6. Future Directions|§6]])

> [!question]- Q42. What limits shared memory among agents today?
> **Answer:** It relies on explicit dialogue between agents, which is bandwidth-limited and adds noise; the survey proposes consensus memory systems instead. ([[RA4_Agent_Memory#6. Future Directions|§6]])

> [!question]- Q43. What is the survey's central claim about memory evolution?
> **Answer:** Memory evolution is not merely the expansion of storage capacity but an increase in information density and a move up the dimensions of cognitive abstraction. ([[RA4_Agent_Memory#7.1 Conclusion|§7.1]])

> [!question]- Q44. Why does the survey not compare the three stages quantitatively?
> **Answer:** The stages have different design goals, no unified benchmark evaluates all of them, and differences in foundation models, environments and prompts across studies would make direct numbers misleading. ([[RA4_Agent_Memory#7.2 Limitations|§7.2]])

> [!question]- Q45. Does the survey claim Experience is a new learning paradigm?
> **Answer:** No. It overlaps technically with fine-tuning, reinforcement learning and meta-learning; the survey emphasizes how these techniques are deployed inside memory-centric agents, as the intermediary between trajectories and parameter updates. ([[RA4_Agent_Memory#7.2 Limitations|§7.2]])

### 2.7 Appendices (works, multimodal memory, benchmarks)

> [!question]- Q46. At which stage does most multimodal memory work sit, and what is the dominant representation?
> **Answer:** Mostly at the Storage stage. The dominant representation is text-centred: a multimodal LLM converts every modality to text, which loses information that text cannot express. ([[RA4_Agent_Memory#10.1 Current approaches|§10.1]])

> [!question]- Q47. A multimodal retriever first filters coarsely over text summaries, then goes to the original images for precise reconstruction. Which strategy?
> **Answer:** Hierarchical retrieval. (Parallel fusion searches semantic, lexical and visual channels at once and fuses ranks; agent-driven retrieval lets the agent issue modality-specific queries over several turns.) ([[RA4_Agent_Memory#10.1 Current approaches|§10.1]])

> [!question]- Q48. Why are consolidation and forgetting harder for multimodal memory than for text?
> **Answer:** There is no unified similarity metric across modalities; temporal validity differs by modality (a preference lasts, a scene's state expires immediately), so decay functions are hard to design; and consolidation can lose perceptual detail. ([[RA4_Agent_Memory#10.2 Unique challenges|§10.2]])

> [!question]- Q49. A benchmark measures fabrication and omission during memory storage and retrieval. Which stage does it test?
> **Answer:** The Reflection stage, error correction (HaluMem). ([[RA4_Agent_Memory#11.2 Reflection-stage benchmarks|§11.2]])

> [!question]- Q50. RULER, BABILong and HELMET test which stage, and what capability?
> **Answer:** The Storage stage, extreme context: the physical limits of memory, i.e. extracting tiny facts from masses of distracting text. ([[RA4_Agent_Memory#11.1 Storage-stage benchmarks|§11.1]])

> [!question]- Q51. StreamBench and Evo-Memory belong to which stage, and what distinguishes the two?
> **Answer:** The Experience stage. StreamBench (with MemoryBench) simulates deployment and tests extracting and internalizing experience from feedback; Evo-Memory (with LABench) tests transfer of acquired experience to other tasks. ([[RA4_Agent_Memory#11.3 Experience-stage benchmarks|§11.3]])

> [!question]- Q52. What criterion does the survey's own taxonomy use, as stated among its contributions?
> **Answer:** The degree of utilization of past interaction trajectories, viewed from an evolutionary perspective. ([[RA4_Agent_Memory#8.2 The four claimed contributions|§8.2]])

---

## 3. Short Answers (2 marks each)

*Rubric style of the past quizzes: one mark for the verdict or main point, one for the paper's reason. A bare verdict earns nothing.*

> [!question]- S1. State the survey's main claim and what it implies for building agent memory, in no more than two sentences.
> Memory mechanisms evolve from faithful Storage, through quality-filtering Reflection, to Experience that abstracts transferable rules across trajectories, and this evolution is about information density and abstraction rather than capacity **[1]**. So adding more storage alone does not make a better agent; memory must be filtered and generalized so it guides unseen tasks **[1]**. ([[RA4_Agent_Memory#7.1 Conclusion|§7.1]])

> [!question]- S2. A researcher says: "Our agent has a 1M-token context and a huge vector store, so its memory problem is solved." Evaluate.
> Not justified: capacity is the Storage stage's goal, and Storage keeps hallucinations, logic errors and stale entries, while unrestricted growth lets errors propagate **[1]**. The survey's claim is that progress comes from quality (Reflection) and abstraction (Experience), so a large store without filtering or abstraction still repeats errors and fails to generalize **[1]**. ([[RA4_Agent_Memory#3.3 Continual learning|§3.3]], [[RA4_Agent_Memory#7.1 Conclusion|§7.1]])

> [!question]- S3. A team says: "A reflected memory unit is just Experience extracted from a single trajectory." Evaluate using the survey's distinction.
> Incorrect: Reflection is an intra-trajectory transformation that yields a refined unit tied to its original task context, retrieved for semantically similar tasks **[1]**. Experience is inter-trajectory induction over a batch of similar trajectories, yielding scenario-free rules that act as a policy prior on unseen tasks without trajectory matching; one trajectory cannot give that abstraction **[1]**. ([[RA4_Agent_Memory#4.4 Reflection versus experience|§4.4]])

> [!question]- S4. Explain why similarity-based retrieval is dangerous in a dynamic environment.
> Knowledge is conditional, and outdated knowledge fails without overt indication: it is wrong now but still semantically close to the query **[1]**. Similarity retrieval therefore keeps returning it, so memory needs active management such as time awareness, decay and more flexible retrieval **[1]**. ([[RA4_Agent_Memory#3.2 Dynamic environments|§3.2]])

> [!question]- S5. Why does environment-based reflection mitigate hallucination better than introspection?
> Introspection uses the same model's internal knowledge to judge its own errors, so it risks staying inconsistent with factual reality **[1]**. Environment reflection anchors the critique in external outcomes (test results, tool feedback), an independent signal that can expose errors the model cannot see **[1]**. ([[RA4_Agent_Memory#4.2 Reflection - introspection, environment, coordination|§4.2]], [[RA4_Agent_Memory#9.3 Reflection in detail|§9.3]])

> [!question]- S6. Compare explicit and implicit experience: one advantage of each.
> Explicit experience is human-readable, editable and interpretable, and can be updated without training **[1]**. Implicit experience lives in the weights or latents, so it removes the inference overhead and context limits of retrieving text, at the cost of opacity and training **[1]**. ([[RA4_Agent_Memory#4.3 Experience - explicit, implicit, hybrid|§4.3]])

> [!question]- S7. Explain the feedback loop that the survey calls the engine of self-evolution.
> Active exploration, guided by prior experience, gathers new trajectories rather than passively recording **[1]**. Cross-trajectory abstraction turns them into policy priors, and those priors steer the next round of exploration, so the agent keeps improving **[1]**. ([[RA4_Agent_Memory#5.2 Cross-trajectory abstraction|§5.2]])

> [!question]- S8. A reviewer says: "The Experience stage is just fine-tuning renamed." Evaluate using the survey's limitations.
> Partly right: the survey admits Experience, especially implicit experience, overlaps technically with fine-tuning, RL and meta-learning, and it does not claim a new learning paradigm **[1]**. Its point is how these techniques are deployed inside memory-centric agents, as the intermediary between trajectories and parameter updates, and Experience also includes explicit rules and skills that involve no fine-tuning **[1]**. ([[RA4_Agent_Memory#7.2 Limitations|§7.2]])

> [!question]- S9. Why do deeper levels of abstraction generalize further but become less interpretable?
> Deeper levels depart further from the original trajectories, discarding scenario-specific detail, which is what lets them apply to new tasks **[1]**. The same departure removes the human-readable form: rules are readable, code skeletons less so, and experience compressed into weights is opaque **[1]**. ([[RA4_Agent_Memory#5.2 Cross-trajectory abstraction|§5.2]])

> [!question]- S10. Why must episodic memory be turned into experience for continual learning?
> Most agent memory is episodic and tied to specific tasks (e.g. Reflexion), so it reproduces past cases but does not transfer **[1]**. In an open world the agent meets patterns outside its training distribution; without internalizing memory into reusable, actionable knowledge it stays in repetitive trial and error **[1]**. ([[RA4_Agent_Memory#3.3 Continual learning|§3.3]])

> [!question]- S11. Why are Experience-stage benchmarks scarce, and what should one test?
> Existing datasets mostly test storage, retrieval and denoising of static data, which is what earlier stages need; only four Experience benchmarks exist **[1]**. One should test whether the agent abstracts experience from fragmented trajectories and transfers it to new tasks, i.e. generalization and the experience lifecycle (meta-learning) **[1]**. ([[RA4_Agent_Memory#11.3 Experience-stage benchmarks|§11.3]], [[RA4_Agent_Memory#6. Future Directions|§6]])

> [!question]- S12. A student argues the survey proves Experience-stage memory beats Storage-stage memory. Evaluate.
> Not proven: the survey is qualitative and explicitly gives no direct quantitative comparison **[1]**. The stages have different design goals, no unified benchmark covers them, and models, environments and prompts differ across studies; the claim is an argued trend, not a measured result **[1]**. ([[RA4_Agent_Memory#7.2 Limitations|§7.2]])

> [!question]- S13. Why can the survey say the stages "do not replace each other completely"? Give an example.
> The stages classify how far memory is utilized, not mutually exclusive systems, so a mechanism can keep earlier-stage features while its essence moves on **[1]**. Example: a hybrid Experience system still keeps an explicit store of raw or reflected trajectories (Storage, Reflection) from which it periodically distils rules into weights **[1]**. ([[RA4_Agent_Memory#2.5 Reading the three stages|§2.5]])

---

## 4. Numerical Questions (3–6 marks)

*Formulas are given in the question, as in the past quizzes. Marks are in halves per quantity, plus an interpretation mark.*

> [!question]- N1. Retrieval with recency (4 marks). An agent's memory holds three entries for the query "fastest route to the office". Score each memory as $\text{score} = \text{recency} + \text{importance} + \text{relevance}$, with $\text{recency} = 0.995^{\Delta t}$ ($\Delta t$ in hours since last access), $\text{importance} = \text{rating}/10$, and relevance the given cosine similarity. (a) Which memory does pure similarity retrieval return? (b) Compute all three scores and the weighted top-1. (c) Which driver does this illustrate, and at which stage and mode is this method?
> | Memory | Content | Relevance | $\Delta t$ (h) | Rating |
> |---|---|---|---|---|
> | $m_1$ | "Route A via the bridge is fastest" | 0.90 | 200 | 6 |
> | $m_2$ | "Bridge closed since Monday; take Route B" | 0.70 | 2 | 8 |
> | $m_3$ | "User prefers tea" | 0.10 | 1 | 3 |
>
> **(a)** Highest cosine: $m_1$ (0.90), which is stale: the bridge is closed **[0.5]**.
> **(b)** $m_1$: $0.995^{200} = e^{200\ln 0.995} = 0.367$, so $0.367 + 0.6 + 0.9 = 1.867$. $m_2$: $0.995^{2} = 0.990$, so $0.990 + 0.8 + 0.7 = 2.490$. $m_3$: $0.995 + 0.3 + 0.1 = 1.395$ **[0.5 each = 1.5]**. Weighted top-1: $\boxed{m_2}$ **[0.5]**.
> **(c)** Dynamic environments, temporal validity: outdated knowledge still looks relevant, so similarity alone retrieves it **[0.75]**. The method is Storage, vector mode, weighted retrieval (Generative Agents); it reranks but does not abstract anything **[0.75]**. ([[RA4_Agent_Memory#3.2 Dynamic environments|§3.2]], [[RA4_Agent_Memory#9.2 Storage in detail|§9.2]])

> [!question]- N2. Ebbinghaus decay (3 marks). MemoryBank models retention as $R = e^{-t/S}$, with $t$ the hours since the memory was formed and $S$ its strength. A memory is forgotten when $R < 0.2$. (a) With $S = 24$ h, compute $R$ at $t = 12$ h and $t = 48$ h. (b) After being recalled, the memory's strength rises to $S = 72$ h. When is it forgotten under each strength? (c) Which driver motivates decay policies?
> **(a)** $R(12) = e^{-0.5} = 0.607$; $R(48) = e^{-2} = 0.135$ **[0.5 each]**.
> **(b)** $R < 0.2 \iff t > S\ln 5$. With $S = 24$: $t > 38.6$ h; with $S = 72$: $t > 115.9$ h **[0.5 each]**. Recalled memories fade three times more slowly.
> **(c)** Dynamic environments: knowledge has temporal validity, so memory needs time awareness and decay rather than static storage **[1]**. ([[RA4_Agent_Memory#3.2 Dynamic environments|§3.2]], [[RA4_Agent_Memory#9.2 Storage in detail|§9.2]])

> [!question]- N3. Batching and compression (5 marks). Five stored trajectories have cosine similarity to a reference trajectory $\tau_1$ of 1.00, 0.86, 0.81, 0.42 and 0.79 (for $\tau_1, \dots, \tau_5$), and threshold $\epsilon = 0.8$ in $\mathcal T_{\text{batch}} = \{\tau_i \mid \operatorname{Sim}(\tau_i, \tau_1) > \epsilon\}$. The batch's trajectories are 120, 150 and 130 tokens long. (a) Which trajectories form the batch? (b) An Experience operator extracts 2 rules of 12 tokens each. Does $\mathcal K$ satisfy the compression constraint, and by what ratio? (c) Under MDL (choose the hypothesis minimizing $L(H) + L(D \mid H)$), compare: A, no rules, $L(H) = 0$, $L(D \mid H) = 400$; B, 2 rules, $L(H) = 24$, $L(D \mid H) = 150$; C, 10 rules, $L(H) = 120$, $L(D \mid H) = 60$. (d) Why would Reflection not produce this result?
> **(a)** $\tau_1, \tau_2, \tau_3$ (similarities 1.00, 0.86, 0.81); $\tau_5$ (0.79) is just below $\epsilon$ **[1]**.
> **(b)** $\sum\lvert\tau\rvert = 120 + 150 + 130 = 400$ tokens; $\lvert\mathcal K\rvert = 24$; ratio $400/24 \approx 16.7$, a 94% reduction, so $\lvert\mathcal K\rvert \ll \sum\lvert\tau\rvert$ holds **[1]**.
> **(c)** A: 400. B: $24 + 150 = 174$. C: $120 + 60 = 180$. MDL picks $\boxed{B}$ **[1.5]**: more rules fit the data better but cost more to state, so the shortest total description wins.
> **(d)** Reflection maps each trajectory separately to its own unit $m'_i$ (three units, each tied to its task context); only inter-trajectory induction over the batch can extract shared, scenario-free rules **[1.5]**. ([[RA4_Agent_Memory#2.4 Experience|§2.4]], [[RA4_Agent_Memory#4.4 Reflection versus experience|§4.4]])

> [!question]- N4. Linear storage overflow (3 marks). An agent uses linear (FIFO) storage in a 32,000-token context. The system instruction $I$ takes 2,000 tokens and stays fixed; each step adds a 300-token observation and a 100-token action. (a) After how many steps does FIFO start evicting? (b) At step 100, how many tokens of history have been evicted, and which steps do they cover? (c) Which driver does this failure threaten, and which Storage modes address the capacity problem?
> **(a)** Room for history $= 32{,}000 - 2{,}000 = 30{,}000$ tokens; per step $400$ tokens; $30{,}000/400 = \boxed{75}$ steps **[1]**.
> **(b)** $(100 - 75) \times 400 = 10{,}000$ tokens evicted, covering steps 1–25 **[1]**.
> **(c)** Long-term consistency: early state and goal information is lost, so the agent can drift from its goal and repeat errors. Vector storage (embed and retrieve) and structured storage (databases, tiered hierarchies like MemGPT, graphs) address the conflict between a limited window and ever-growing history **[1]**. ([[RA4_Agent_Memory#4.1 Storage - linear, vector, structured|§4.1]], [[RA4_Agent_Memory#3.1 Long-term consistency|§3.1]])

> [!question]- N5. Memory growth across stages (3 marks). Over 500 tasks, Storage keeps every trajectory (average 2,000 tokens), Reflection keeps one 80-token lesson per trajectory, and Experience keeps 20 rules of 15 tokens. (a) Compute the memory size of each. (b) Which stage best satisfies the survey's view of progress, and why is the Reflection memory still a problem even though it is smaller?
> **(a)** Storage: $500 \times 2{,}000 = 1{,}000{,}000$ tokens. Reflection: $500 \times 80 = 40{,}000$ tokens. Experience: $20 \times 15 = 300$ tokens **[0.5 each]**.
> **(b)** Experience: highest information density, and its rules transfer to unseen tasks **[0.75]**. Reflection still grows linearly with the number of trajectories, and its lessons are fragmented and tied to their task contexts, so retrieval stays costly and they do not generalize **[0.75]**. ([[RA4_Agent_Memory#4.3 Experience - explicit, implicit, hybrid|§4.3]], [[RA4_Agent_Memory#9.4 Experience in detail|§9.4]])

---

## Summary

- **Format:** expect 4–5 scenario MCQs, 1–2 short answers that grade a verdict plus the paper's reason, and one numerical with formulas given ([[#1. What the RA Quizzes Look Like|§1]]).
- **Most testable distinctions:** Storage versus Reflection versus Experience (one-to-one copy, one trajectory to one lesson, a batch to short rules); Reflection versus Experience (intra- versus inter-trajectory, similar tasks versus unseen ones); introspection versus environment; explicit versus implicit versus hybrid; mechanisms versus dimensions of exploration; shallow, intermediate and deep abstraction ([[#2. MCQs (1 mark each)|§2]]).
- **Most testable claims:** the three drivers and their labels (primary early, more enduring, ultimate); stale memory fails silently; unrestricted growth propagates errors; evolution means density and abstraction, not capacity; no quantitative comparison; Experience is not a new paradigm ([[#3. Short Answers (2 marks each)|§3]]).
- **Most likely numericals:** a retrieval score with recency, decay, batching and MDL compression, or context-window overflow ([[#4. Numerical Questions (3–6 marks)|§4]]).
