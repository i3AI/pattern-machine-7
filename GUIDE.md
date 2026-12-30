# Pattern Machine 7 — Recursive Predictive Coarse-Graining

**Founding research guide · 27 December 2026 · Amol Kelkar**

> Can a single repeated learning mechanism, operating continuously on sensory experience, discover increasingly abstract state spaces by preserving the information necessary to predict and influence the world at progressively larger scales?

Pattern Machine is a computational neuroscience research program begun in 2017. Its long-term ambition is to discover a common cortical algorithm. PM7 investigates a specific hypothesis about what that algorithm might compute. The hypothesis can fail without invalidating the larger program.

This document distinguishes enduring goals from working hypotheses and experimental choices. Start with [Experiment 001](experiments/001/PROTOCOL.md) for the first test. Results belong in the [evidence ledger](EVIDENCE.md).

## 1. What are we ultimately trying to achieve?

We seek a relatively simple computational mechanism that, repeated at sufficient scale and connected appropriately, gives rise to increasingly sophisticated cognition.

| Level | Capabilities we want to explain |
|---|---|
| Learning | Learn continuously, acquire a new association in one encounter, consolidate it, retain old knowledge and know when evidence is insufficient. |
| Representation | Discover spatiotemporal patterns, invariances, abstractions and compositional relationships across modalities and timescales. |
| Cognition | Predict, attend selectively, imagine alternatives, reason about consequences and plan under uncertainty. |
| Agency | Regulate needs, instantiate and retire goals, allocate attention and eventually develop a predictive self-model. Consciousness remains an open question. |

The strongest version of the thesis is that the same machinery supports all four levels. We will keep track of every additional mechanism needed to make that happen.

**Commitments**

- Learn online. A new experience should be able to change the next prediction. Local learning is an implementation choice. Gradients, bounded replay and offline consolidation are permissible. Account for their costs and dependencies.
- Design for scale. Track inference cost, update cost, memory growth and parallelism. An explicit table or exhaustive search can serve as an oracle in a small world. A proposed general mechanism needs a credible replacement for operations that grow with lifetime experience.
- Represent uncertainty. Distinguish poor sensory evidence, genuine variation or irrelevance within a pattern, and insufficient knowledge of the pattern. Preserve the possibility that every current hypothesis is wrong.
- Borrow computational insights from biology. Retain a biological detail when it explains or enables a capability. Compare it against simpler implementations of the same function.

## 2. The recurring conceptual move

Across the earlier machines, one question keeps returning.

**Can we compute the consequences of a collection of things without representing each thing individually?**

| Starting point | Possible transformation |
|---|---|
| An explicit dictionary of patterns | Distributed features encoded in learned weights |
| An expanded feature space | Kernel evaluation |
| Individual future trajectories | A conditional distribution over futures |
| Enumerating paths | An aggregate computed by exploiting shared structure |
| Repeated iterative inference | An amortized estimate, refined when necessary |
| Individual experiences | A geometry of relationships between experiences |
| Detailed lower-level patterns | A smaller set of variables with its own dynamics |

These transformations have different mathematical guarantees. In each case, ask what computation survives, what distinctions disappear, how much work moves into training, and where approximation fails. An average over two possible paths can pass through a wall. The representation must preserve alternatives whenever the downstream decision depends on them.

## 3. Central hypothesis — recursive discovery of predictive equivalence

A layer should learn which differences between histories can be safely ignored for the questions it must answer.

A mug appears different as lighting, background and viewpoint change. Many consequences of grasping or filling it remain similar. Two identical-looking mugs, one empty and one full, may respond differently to the same push. Whether mass matters depends on the question.

In language, *large*, *big* and *massive* can occupy many of the same contexts. A higher layer may discover a broader role shared by adjectives. A word can occupy different roles in different contexts. Discovering longer substrings establishes temporal extent. Discovering which substitutions preserve a consequence establishes an abstraction.

Let h be a history of observations and actions. A question q specifies an outcome Y, a horizon and, where appropriate, an intervention or policy. For a family Q, define

```math
h_i \sim_Q h_j \iff
P(Y_q \mid h_i,\operatorname{do}(A_q)) =
P(Y_q \mid h_j,\operatorname{do}(A_q))
\quad \forall q \in Q.
```

For passive questions, omit the intervention. Passive observations alone generally cannot tell us what an untried action would cause. Use randomized interventions or state the assumptions that justify causal interpretation.

Exact equivalence defines a partition. In practice, learn an approximate, budget-constrained representation. A tolerance on pairwise distance need not be transitive. Do not assume a unique clustering. A finite question family also leaves blind spots. Test the representation on questions outside its training set.

The foundation is established work on [predictive representations of state](https://papers.neurips.cc/paper/1983-predictive-representations-of-state.pdf), [causal states in partially observable environments](https://arxiv.org/abs/1906.10437) and [the cost of nearly maximally predictive features](https://arxiv.org/abs/1702.08565). Our research question concerns recursion, online learning, uncertainty, question discovery and scale together.

## 4. The conceptual jump — renormalization

Temperature and pressure summarize enormous numbers of microscopic configurations. What makes these variables especially useful is that we can often describe how they evolve without following individual molecules.

**A successful abstraction creates a state space in which useful dynamics can be expressed more simply.**

| Statistical physics | PM7 hypothesis |
|---|---|
| Microscopic degrees of freedom | Sensory observations or lower-layer states |
| Coarse-graining transformation | Learned compression |
| Relevant variables | Distinctions that preserve consequential predictions |
| Irrelevant variables | Details that can be discarded at this scale |
| Effective dynamics | Transitions among abstract states |
| Repeated renormalization | Repeated application of the learning mechanism |
| Universality | Related abstract dynamics across different domains |

The [information-theoretic work on real-space renormalization](https://arxiv.org/abs/1809.09632) motivates this analogy. No equivalence between physical renormalization and cognition is assumed.

A possible progression in vision runs from local motion through objects, interactions and events to situations and intentions. These are evaluation hypotheses. Do not assign those roles to particular layers.

**Test for closure.** Given an abstract state and an action, measure how much prediction of the next abstract state improves when the predictor also receives the discarded details or a longer history. A large improvement suggests missing state. Also score against external outcomes. A constant code has perfectly predictable dynamics and explains nothing.

## 5. Where maps fit

Treat a map as the geometry induced by predictive relationships. Start with flexible learned dynamics. Examine whether lines, rings, branching structures, tori or unfamiliar geometries arise without prescribing them.

For a distribution over questions, an operational dissimilarity is

```math
d_Q(h_i,h_j) = \mathbb E_{q\sim Q}
D\big(p( Y_q\mid h_i,q),p(Y_q\mid h_j,q)\big).
```

Use the same intervention on both sides when comparing action outcomes. Choose a divergence appropriate to the output. A general divergence need not define a metric.

The same mug can simultaneously occupy a spatial map, a map of graspable objects, a map of containers and a map of possessions. Each preserves different distinctions. A hierarchy can therefore branch, reconnect and exchange predictions across modalities.

Distinguish three claims experimentally.

1. A structure can be decoded from the activations.
2. The learner uses that structure to predict or act.
3. Reusing the structure improves learning in a new setting beyond what an equally resourced baseline achieves.

For the third claim, withhold transitions or combinations and randomize appearances. Compare against flexible dynamics, simple geometry and episodic retrieval with the same evidence. A recognizable embedding plot supports only the first claim.

## 6. Who decides which futures matter?

Predicting every future pixel may reward modeling a television in the background. Predicting only what the agent controls may erase an approaching vehicle. The choice of questions determines the abstraction.

| Source of relevance | Candidate test | Failure to guard against |
|---|---|---|
| Persistence | What remains identifiable across time or viewpoints? | Static backgrounds dominate. |
| Influence | What helps predict changes elsewhere? | Shared causes masquerade as influence. |
| Controllability | Which outcomes change under interventions? | Important external events disappear. |
| Value | Which distinctions change progress toward a goal? | A narrow current goal erases future options. |

Begin with deliberately supplied, measurable questions. Vary them while holding experience fixed. A particularly strong test is a **reversal of equivalence**. The same two objects should be grouped when predicting motion and separated when predicting appearance, with the opposite pattern for a second pair. Check whether a shared lower representation can support both.

Later, learn which questions deserve resources. Attention may allocate finite prediction capacity among competing demands. HTCC offers a possible source of those demands. Keep a channel for new evidence that can contradict current priorities.

## 7. The repeated computational unit

A predictive layer has five responsibilities.

1. Maintain a belief over the current state from incoming evidence, prior state and actions. Preserve competing explanations when the evidence is ambiguous.
2. Answer questions about distributions of possible outcomes at multiple horizons.
3. Transmit a compact predictive state to other layers.
4. Reconcile observations with expectations from other layers, weighted by reliability.
5. Update continuously as outcomes arrive.

A minimal implementation can express the computation as

```math
b_t = f_\theta(b_{t-1},x_t,a_{t-1},c_t),\quad
z_t \sim e_\theta(z\mid b_t),\quad
\hat p_q = p_\theta(Y_q\mid z_t,q).
```

Here x is incoming evidence, c is optional context from other layers, b is the internal belief and z is the transmitted code. The decoder receives the question and code. Audit every skip connection for information that bypasses the budget.

A starting objective is

```math
\mathcal L = \mathbb E_q[-\log p_\theta(y_q\mid z_t,q)] + \beta R(z_t).
```

Measure predictive loss on future outcomes before updating. R may be a coding cost or an information bound. A fixed binary channel gives a hard capacity ceiling. A continuous vector's dimension alone does not specify a bitrate. Sweep budgets and report the prediction–rate curve.

**Recursion.** The next layer learns how the lower layer's predictive states evolve. It can ask longer-horizon questions about changes in those predictions. Anchor higher-level predictions periodically to outcomes in the world. Compare with a flat network that receives the same history, questions and computation. [Temporal-difference networks](https://arxiv.org/abs/1504.05539) provide a precedent for predictions about predictions.

**Feedback.** Top-down expectations can help interpret a noisy signal. Score the forecast issued before that signal arrived against independent sensory evidence. Using an observation already revised by a hypothesis to validate that same hypothesis invites self-confirmation.

**Implementation freedom.** Start with standard MLPs, gated recurrent units or transformer blocks. Add fast memory, learned precision, spikes or local plasticity when a controlled comparison motivates them. Record the behavior each addition buys.

## 8. How PM7 differs from the previous map experiments

| Previous emphasis | PM7 starting point |
|---|---|
| Choose from reusable map shapes | Learn predictive states and inspect the resulting geometry. |
| Represent moves as rotations | Allow state-dependent, irreversible and stochastic changes. |
| Measure navigation success | Test transfer of predictive distinctions directly, then test planning. |
| Find larger chunks | Test which substitutions preserve outcomes. |
| Learn invariance from temporal slowness | Preserve a change when it affects a relevant future, however briefly. |
| Consolidate episodes through dreams | Specify the predictive distribution and uncertainty that must survive consolidation. |
| Extend a promising demonstration | Remove components and compare against simpler explanations first. |

Retain prior findings as hypotheses to retest. Multi-hypothesis tracking, fast memory, predictive feedback and map reuse can each contribute independently. A failure in a maze can expose a rigid representation without settling the broader manifold hypothesis.

## 9. Experimental path

### Stage 1 — Can predictive compression discover abstraction?

Cross appearance with dynamics. Include visually different objects with identical responses and identical-looking objects with different responses. Before informative interaction, ambiguity should remain. Afterwards the representation should separate behaviors while generalizing across appearance.

[Experiment 001](experiments/001/PROTOCOL.md) isolates one hidden response property on a track. Expand to varied positions, lighting, shape, mass, friction, elasticity, surfaces and interventions. Withhold combinations and whole appearance families. Vary the number of underlying behaviors independently of channel capacity.

Use a baseline ladder appropriate to each test. Start with simple physical or statistical rules and matched continuous networks. As temporal complexity grows, compare recurrent predictors, transformers, latent prediction such as JEPA, slow feature analysis and inverse dynamics. Match experience and account for training and inference cost.

**Advance when** predictive transfer, geometry and uncertainty survive controls for shortcuts. Adopt the simplest successful mechanism. Investigate failure before adding depth.

### Stage 2 — Can abstraction recur?

Construct interacting elements that form persistent objects, events and longer situations. Supply no identity or boundary labels to the learner. Apply the same learning rule repeatedly. Compare against increased context, pooling, fixed temporal subsampling and a matched flat predictor.

**Advance when** an upper layer makes a held-out consequential prediction simpler, cheaper or more sample-efficient, while preserving sensitivity to rare decisive details. Measure closure and sensitivity to errors in the lower layer.

### Stage 3 — Can the system learn throughout one lifetime?

Online updates begin in Stage 1. Now introduce new objects, rule changes and returns to old contexts in one continuous stream. Compare direct updates, fast memory, bounded replay, generative replay, slow learning and plain weight averaging.

**Advance when** the learner adapts rapidly and retains prior capabilities within a declared memory budget. Measure prediction before updates, recovery time, forgetting, calibration and storage growth. During consolidation, compare matching full predictive distributions with replaying samples. Check both against real outcomes. Confidently reproducing a teacher's error is a failure.

### Stage 4 — Can abstraction enable planning?

Return to the all-paths idea. Use predictive states at multiple horizons to estimate goal reachability, effort, risk and alternatives. Compare against explicit search and a learned policy at matched decision cost. Test changes of goal, blocked routes, one-way dynamics and stochastic outcomes. Distinguish a lucky outcome from one the agent can reliably choose.

**Advance when** a plan transfers across settings with different appearances or physical details because their abstract dynamics agree. Count planning, precomputation and memory costs.

### Stage 5 — Can the system discover its own questions?

Generate candidate predictive questions and retain those that reduce future errors or improve decisions across contexts per unit of resource. Compare with fixed questions, random questions and immediate surprise. Test whether learned questions transfer to previously unseen goals.

Explore how a need could instantiate a cognitive homeostatic variable, recruit relevant predictions, allocate attention and release resources when resolved. Under HTCC, physiological and cognitive demands compete through shared regulation. The eventual self-model is hypothesized to emerge through predictive loops over that state. Success on earlier stages would leave this hypothesis open.

## 10. How to run the program

Before training, record the hypothesis, supplied information, mechanism, strongest simpler explanation, predicted result, falsification criterion and expected scaling. Ask what happens with a million times more experience. Label exploratory analyses and freeze any revised criterion before collecting new evidence.

For each run record the split, seeds, stream order, budgets, update schedule, code version or snapshot, raw results and uncertainty across independent runs. Separate uncertainty from sensor noise, hidden state and parameter uncertainty where possible. Never score a model on its own corrected observations as the sole ground truth.

Maintain a cumulative [evidence ledger](EVIDENCE.md). Distinguish four kinds of progress.

1. Reproducing a known result.
2. Demonstrating that a mechanism can work.
3. Establishing an advantage or necessity under controlled conditions.
4. Discovering a computational principle that survives independent tests and comparison with prior work.

Preserve failures. When an experiment disappoints, check the measurement, the implementation, identifiability and the hypothesis before adding machinery. A small experiment earns its place by changing a research decision.

## 11. What we are betting on

1. **Abstraction and prediction are linked.** The distinctions worth keeping depend on the consequences we need to anticipate.
2. **Intelligence requires multiple resolutions.** Moving between resolutions of space, time, causality and concepts may reduce the cost of reasoning.
3. **The same operation can recur.** A predictive abstraction can become the input to another predictive abstraction. This is the most consequential and least established claim in PM7.

The central risk is that each level needs a human to specify what matters. A sequence of successful hand-designed tasks would then demonstrate our ability to choose abstractions. The decisive result would be a learner that discovers which distinctions to preserve at a new scale, uses them to transfer to a new situation and revises them when the evidence changes.
