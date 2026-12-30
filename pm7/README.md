# Pattern Machine 7 · Integrated learner

The active research question is whether copies of one learning mechanism can develop complementary abilities through experience at different scales. The first milestone is a network that learns continuously, deals with missing observations and makes independently testable predictions across domains.

## Architecture decisions

- Keep private state distinct from the outgoing prediction. A fast unit can keep recent observations. Its slower neighbor only gets the designated message.
- Learn on general questions available before downstream tasks are known. Start with local prediction and completion, then assess new tasks without modifying the representation to fit them.
- At each scale, issue a prediction before the relevant evidence arrives. Measure reliability against uncorrected observations. Never train against a prediction substituted for missing evidence.
- Supply a temporal ratio of four for the first milestone. Spatial scales, learned timing, action, consolidation and emergent higher-level concepts remain open.
- Test how much a component contributes by disabling it. Keep a direct path as a control for ordinary temporal averaging. Track cumulative capability, adaptation, compute and storage separately.

## Reproduction

Experiment 296 introduces v1. Source in this directory is shared by later experiments. Preserve the exact version used for each result. The reproduction script copies this package alongside the experiments. Keep future versions separate when behavior changes.

## Strategic review

After each experiment reread the founding guide and record the capability gained, the simpler explanation, and the highest-value next decision in the ledger. Reassess the program at 300 or sooner if the evidence changes direction. No fixed experiment count constitutes success.

## First integrated release · experiment 300

| Component | Responsibility | Evidence |
|---|---|---|
| [v1.py](v1.py) | Recursive least squares, private two-input history and optional feedback | [296](../experiments/296/report.html) |
| [transfer_v1.py](transfer_v1.py) | Frozen rollout and downstream question learning | [297](../experiments/297/report.html) |
| [memory_v1.py](memory_v1.py) | Bounded key and outcome bank, direct linear alternative | [298](../experiments/298/report.html) |
| [messages_v1.py](messages_v1.py) | One local forecast representation learned at two rates | [299](../experiments/299/report.html) |
| [feedback_v1.py](feedback_v1.py) | Retrieves four sensory forecasts from a slow message, then completes gaps in the fast history | [300](../experiments/300/report.html) |

The 300 implementation batches independent learners and controls for evaluation. Bank stores comparison keys in parallel. A single deployed Slow configuration needs only its own address table. It stores 1,024 rows with 8 key and 32 outcome values each. Fast adapts continuously. Pair needs a separate two-pass fit. The 300 bank is filled before testing. Each domain has independent parameters. This is the baseline for the next milestone of learning and retaining multiple skills in one uninterrupted lifetime.

### A shared lifetime

[301](../experiments/301/report.html) adds [lifetime_v1.py](lifetime_v1.py), which keeps the two fixed address encoders while learning examples and predictions across changes. [302](../experiments/302/report.html) adds [slow_context_302.py](slow_context_302.py), a separate branch where both units adapt online and the slower message modulates the faster prediction. Neither passed its full retention and adaptation test. Both remain regression references.

[303](../experiments/303/report.html) adds [switch_v1.py](switch_v1.py). Two copies of Unit compete according to their observed errors. A persistent probability vector serves as a potential message to another unit. The number of predictors and persistence strength are supplied. On five seeds the message scarcely distinguished the two directions.

[304](../experiments/304/report.html) adds [loop_v1.py](loop_v1.py). A second Unit learns to forecast the distribution over lower predictors at the next supplied boundary. This is the first version in this phase to use a sequence of learned rule probabilities to guide a new pattern’s first move. The boundary clock, two slots and fixed persistence remain supplied.

[305](../experiments/305/report.html) is a regression test for the unchanged 304 architecture. It loses the ring skill when taught two polarity rules, including with the privileged binary assignments. Separate fitted weights and an explicit family switch are stronger controls.

[306](../experiments/306/report.html) adds [relation_v1.py](relation_v1.py). A local linear map of actual transitions becomes the slower unit’s input and prediction target. Its forecast initializes the next local fit. The 64-value message has a serious limitation when a segment only tests one direction of the input space.

[307](../experiments/307/report.html) adds [evidence_v1.py](evidence_v1.py). The upper update corrects only the outcomes tested by actual inputs. A simpler scalar adjustment was close. Neither recovered the missing capability, so further full-map variants are on hold.

[308](../experiments/308/report.html) adds [bank_v1.py](bank_v1.py). Local predictors pool evidence across events when they explain the observed transitions. Four slots sufficed to retain four rules and combine them under supplied instructions. The eight-slot limit, event boundaries, recruitment threshold and two-stage execution are supplied.

[309](../experiments/309/report.html) adds [replay_v1.py](replay_v1.py). A supervised readout trained on synthetic examples generated entirely from learned predictors can infer a pair of hidden steps from their endpoints. It required an output for every pair to meet the test.

[310](../experiments/310/report.html) adds [match_v1.py](match_v1.py). Reversing the learned relations allows exact pair matching in this small world. A fixed-size summary of both sets of proposals failed at 16 rules. This is a comparison for joint inference. The next milestone is to form the predictive units from a stream without marked groups.

[311](../experiments/311/report.html) adds [stream_v1.py](stream_v1.py). One-tick errors assign observations, sustained unexplained readings recruit a local predictor, and inferred changes advance a slower Unit. It recognizes changes after observing their consequences. Its conditional forecast did not materially improve onset predictions.

[312](../experiments/312/report.html) adds [choice_v1.py](choice_v1.py). The unchanged stream learner can score supplied actions for a new goal at the next event. It helped on predictable streams and trailed a uniform forecast on independent streams. Simple transition counts were competitive.

[313](../experiments/313/report.html) tests the unchanged Stream on six continuous readings. Both worlds passed the prediction and return test. A single true rule often occupied several slots, so the upper unit saw many more changes than the world produced.

[314](../experiments/314/report.html) adds [spatial_v1.py](spatial_v1.py). The same short local predictors operate at many sites. They transferred from 12 sites to 48 and handled four simultaneous motions without supplied regions. The neighborhoods and initial common-motion experience are supplied and test weights are frozen.

[315](../experiments/315/report.html) adds [region_v1.py](region_v1.py). A second local regression forecasts the changing pattern of first-level predictions. It improved average error in most runs but failed the changing-site criterion. Both levels were learned in separate phases.

[316](../experiments/316/report.html) adds [online_spatial_v1.py](online_spatial_v1.py). Local predictor updates and admission happen during an uninterrupted multi-rule stream. All eight slots filled while only two rules were active, preserving motion but blocking acquisition of later rules.

[317](../experiments/317/report.html) adds [consolidate_v1.py](consolidate_v1.py). Before a new predictor takes a permanent slot, it must also explain three other sites. All 20 runs acquired and retained four rules. Admission timing alone explained much of the gain, and half of the runs ended at capacity.

[318](../experiments/318/report.html) adds [probation_v1.py](probation_v1.py). A temporary predictor can earn a permanent slot through later examples. It retained a rule appearing at one site in 15 of 20 runs. All permanent slots eventually filled.

[319](../experiments/319/report.html) adds [compress_v2.py](compress_v2.py) and [consolidate_v2.py](consolidate_v2.py). When a new rule earns admission, combine two older predictors with the smallest total change in their predictions on past inputs. The corrected implementation passed 18 runs of 20. The v1 compression wrapper is invalid because it never admitted a predictor after saturation.

[320](../experiments/320/report.html) adds [hierarchy_v1.py](hierarchy_v1.py). The lower memory grows and merges, the upper learner predicts local rules, and both operate online. Blending improved next-tick forecasts in all 20 runs. Four-tick estimates did not consistently beat simple transport or holding the last rule. An aligned block clock was supplied.

[321](../experiments/321/report.html) tests hierarchy_v1 unchanged on motion, sound and diffusion. Both gates failed in every order. The four-step rollout became unstable on sound even for independent training. This limits the 320 result to its original world.

[322](../experiments/322/report.html) adds [horizons_v1.py](horizons_v1.py). Two copies of an online predictor learn directly from sensory outcomes at different rates. The slower copy received the fast point prediction and failed to preserve the decisions available from matched sensory history. This isolates communication and does not use the spatial memory.

[323](../experiments/323/report.html) adds [uncertainty_v1.py](uncertainty_v1.py). A rank-two summary plus marginal errors let one noisy reading revise forecasts for seven other channels. It helped most on sound, with similar gains for a flat predictor. Signal correlations alone explained much of the improvement.

[324](../experiments/324/report.html) adds [routes_v1.py](routes_v1.py). Local observations support messages over six possible lanes in each direction. Direct borrowing from compatible signs rivals a dedicated grouping step. This is a discrete component test with a supplied chain.

[325](../experiments/325/report.html) adds [panel_v1.py](panel_v1.py). Both time scales reuse Ridge from 322. A slower learner can reuse relationships among predicted responses when names change. Direct targets were competitive and individual events sometimes sufficed.

[326](../experiments/326/report.html) adds [delays_v1.py](delays_v1.py) for causal learning from delayed targets using Ridge. Keep Pooled as a reference. Mixing older forecasts into missing inputs increased near error in every order.

[327](../experiments/327/report.html) introduces [predictive_v1.py](predictive_v1.py). It collects joint statistics of inputs, future readings and signed action effects online. A projection computed after practice preserved delayed consequences for new preferences. Width four passed. Width two lost much of the capability.

[328](../experiments/328/report.html) adds [context_v2.py](context_v2.py), a block implementation of 327 with optional context from a neighboring unit. Exchanging four coordinates preserved joint effects in staged training. Repeating compression at the upper level passed only seven runs.

[329](../experiments/329/report.html) adds [reader_v1.py](reader_v1.py). During concurrent learning, aligning coordinates helped but missed the reliability criterion. The whole-field whitened product reference passed. Close this scheduled projection design.

[330](../experiments/330/report.html) adds [factors_v1.py](factors_v1.py). Two six-number projections and their readers learn together through both sensor and delayed internal errors. All 40 stationary runs passed. This is a candidate for a continuous lifetime test, with supplied multiplicative interactions.

[331](../experiments/331/report.html) adds [lifetime_v2.py](lifetime_v2.py), wrapping 330 with persistent state and optional bounded rehearsal. The shared learner lost decision accuracy in the second world. Separate persistent learners given the world ID succeeded.

[332](../experiments/332/report.html) adds [router_v1.py](router_v1.py). A four-reading comparison to stored sensor distributions allowed a second predictor to be recruited and the first resumed. It passed 19 of 20 runs with two slots and easily separable contexts. Using temporal order gave no clear advantage.

[333](../experiments/333/report.html) introduces [span_v1.py](span_v1.py). A bank learned from unmarked overlapping sensory windows can infer phase and fill missing earlier and later readings in one parallel read. A bank tailored to the three visible positions did better. Older evidence hurt on real switches.

[334](../experiments/334/report.html) adds [stack_v1.py](stack_v1.py). Two Span banks forecast across an intervening phrase. Simple transition counts on the same lower messages were stronger, and direct association was best on aligned phrases. Retire this stack.

[335](../experiments/335/report.html) reuses [router_v1.py](router_v1.py) and 330 without a rule change. Recent ordered observations select between conflicting sensory and delayed action predictions even when snapshots have identical distributions. A simple circulation detector matched the temporal fit.

[336](../experiments/336/report.html) adds [compose_v1.py](compose_v1.py). A shared reader can combine two familiar local skills in an unseen pairing when given correct assignments during training. Using inferred assignments passed only once. Swapping labels at test localized the main damage to learning.

[337](../experiments/337/report.html) adds [plasticity_v1.py](plasticity_v1.py). Keep causal assignments for acting and accumulate 64 examples per inferred combination before updating. This passed 19/20 held-out transfer and retention tests. Retrospective reassignment helped small-group updates but had little additional benefit with full batches.

[338](../experiments/338/report.html) adds [separate_v1.py](separate_v1.py). Calibration from one-tick correlations recovered two groups in a mixed field with deliberately separated speeds. The unchanged 337 Queue then passed 18/20 tests of new combinations and retention.

[339](../experiments/339/report.html) adds [phase_v1.py](phase_v1.py). One-tick predictive compression applied twice recovers two successively slower relationships in a nested rotation process. It uses smaller matrices than direct polynomial fitting. Both stages and evaluation readouts were fitted separately.

[340](../experiments/340/report.html) adds [continuity_v1.py](continuity_v1.py). Two concurrently changing Phase units retained a usable slow coordinate with alignment under fixed sensing. When sensor directions changed, fixed interpretation failed in eight runs even though a newly fitted reader still worked.

[341](../experiments/341/report.html) adds [feedback_v2.py](feedback_v2.py). A small receiver uses delayed measurements to interpret a changing slow state. It improved estimates under uncertainty and forecasts 16 ticks ahead in all runs of the nested rotation test. No phase labels enter training.

[342](../experiments/342/report.html) tests the unchanged receiver on a simulated string. Upper missed every joint test. The recent upstream history predicted downstream movement well in all runs. Keep a path for detailed sensory evidence.

[343](../experiments/343/report.html) adds [coordinate_v1.py](coordinate_v1.py). Two local predictive units can learn complementary outputs through residual error sharing. Their four numbers still lose important detail on the string. Retain detailed observations for questions the message cannot answer.

344 · request_v1 implements a one-round query to two local contributors after a summary. Experimental only. Prefer one-way messages on the tested decision workload.

345 · restore_v1 combines Phase, a direct sensor path and bounded memory. Autonomous slot creation failed when presentation order changed. Keep Known as a diagnostic.

346 · retrieve_v1 selects a bounded replay set by predicting successive readings. Correct process matches did not ensure recovery. Keep as diagnostic only.

347 · conditional_v1 supplies lag traces, multiplicative context and cumulative ridge updates. Reuses frozen Phase features for opposite dynamics. The lag statistic remains engineered.

348 · reconcile_v1 learns weights from delayed external outcomes. Good average performance obscures stale expectations just after changes. Preserve separate predictions and measurements.

349 · Two copies of the Phase stack on disjoint pairs did not yield a transferable direction cue. A single-reading average had lower error.

350 · paired_v1 generalizes the predictive projection to separate input and target moments. It can discover shared context, but also spends its entire budget on common background variation.

351 · teaching_v1 stores the local derivative until delayed outcomes arrive. It transmitted some useful information, but was unreliable under a change of forces and background.

352 · response_v1 selects a shared sensory basis from action responses and reprojects readers from retained moments. Both devices survive, with full training statistics per device.

353 · carry_v1 merges new response directions into bounded sensory memory. At sufficient width alignment alone retained 12 named skills. Prefer fixed compact old readers over weight transport here.

354 · relay_v1 repeats response_v1 with two outputs and uses the prediction as a new action. A simple full-width upper regression matches this on the supplied path.

355 · competition_v1 trains sources and receivers concurrently, selecting among three supplied links from recent errors. Predictors scale linearly with candidate count.

356 · remote_v1 factors a remote regression to estimate a two-number source. Useful transfer without local meters, expensive centralized training and incomplete recovery.

357 · exchange_v1 uses reciprocal local fits and compact messages. Rare severe failures outweighed otherwise useful transfer. Do not adopt this update.

358 · questions_v1 selects candidate effects by predictive usefulness. With three numbers for six independent directions there was no universal choice.

359 · growth_v1 expands only when a candidate reduces error on new examples. Detected all introduced axes in a stationary named-skill stream. Stored directions only grow.

360 · growth_v1 plus matched orthogonal calibration retained old skills through slow drift and added new ones. Unpaired twin histories cannot identify the correct answer without an additional source of evidence.

361 · anticipate_v1 aligns current inputs to upper forecasts across concurrent trajectories. It preserved old meanings for predictable motion but internal agreement concealed accumulated drift under noise.

362 · motor_v1 uses ordinary commands as orientation evidence for one reaching agent. The physics and rotation family are supplied. Treat it as a specialized reference.

363 · control_v1 learns from next readings and ordinary commands. Prefer the additive Linear version for this plant. Position–action products hurt reaching reliability.

364 · lookahead_v1 compares learned forecasts for sequences of commands. Direct long predictions were more accurate, but repeated replanning worsened tracking even with exact dynamics.

365 · A dedicated eight-step reader in the 364 action interface improved irreversible launches. Keep this as an integration test. No hierarchy or autonomous choice of delay was demonstrated.

366 · common_v1 uses one persistent learner with 45 local features and nine receiver features across three domains. Its six-number global message loses near forecasts even when launch decisions survive. Run experiments/366/check.py to verify adapters.

367 · branches_v1 routes named readers through shared two-number messages. Preserved all five questions but new panel responses need information the old answers omitted.

368 · alternatives_v1 exposes the learned response to alternative commands. Conditional choice preserved cross-domain performance in 19 runs, with one consequential room failure.

369 · recall_v1 uses delayed outcomes to select stored responses without the exact question name. Reliable late retrieval in three supplied domains. The initial switch cost remains high.

370 · recruit_v1 checks predictive improvement on delayed outcomes before storing new readers. Useful recall in 18/20, reliable growth in 5/20 jointly. Experimental only.

371 · feedback_v1 repeats Outcome to forecast relative reader errors across domains. Failed joint transfer and suffered under shuffled dynamics. Diagnostic only.

372 · fusion_v1 learns how much to trust higher forecasts from delayed external consequences. All 20 passed with supplied sensor quality.

373 · disagreement_v1 failed to improve on a single calibration estimate. Keep the pooled form of fusion_v1 without quality labels.

374 · correspondence_v1 estimates a relationship between reader errors without a direct balance observation. Supplied order supported transfer, online combination failed the joint test.

375 · residual_v1 learns a persistent projection of prediction updates. Cross-domain transfer without separate endpoint training in 15 of 20 runs at the basic margin, one full pass. Experimental.

376 · repeated_v1 applies the 375 residual operation at two scales. The learned upper direction helped in some runs but a simple product worked better on average.

377 · live_v1 updates projection and readers on a common stream. Continuity protected against coordinate swaps, but earlier skill quality declined even with a fixed representation.

378 · infer_v1 estimates simultaneous amplitudes by fitting both to recent measurements. Lower average interference but only three full retention passes.

379 · append_v1 and infer_v2 validate a candidate coordinate on future device readings. Correct growth decisions on these streams, but only two retention passes.

380 · probe_v1 takes measurements in a learned response plane. At equal energy all 20 main tests passed after the sensory model was frozen. Only 14 cleared the separate comparison against fixed axes.

381 · append_v1, infer_v2 and probe_v1 operate together from batch 32. Mixed exploration passed 17/20. Exclusive focus missed every addition.

382 · port_v1 projects learned directions into feasible force and waveform commands. Discovery survived external context changes. Reliable retention did not.

383 · belief_v1 compares predictions of learned prototypes with incoming observations. Persistent beliefs improved several means against reset beliefs but failed retention on both ports.

384 · repeated_v1 learns a relation among eight rapidly changing local responses. Matched a much wider flat lag matrix in average error on a single planted relationship.

385 · influence_v1 selects upper updates associated with randomized actions. Helps against stronger irrelevant persistence. Keeping two alternatives matched this goal on average.

386 · hierarchy_v1 unifies online response learning and repeated local prediction at two scales. Both external questions survived the joint test in 16/20 runs with supplied wiring.

387 · graph_v1 learns persistent relationships from unordered pairs. Removing known connectivity reduced retention, while known pairs worked without direction.

388 · actionspace_v1 finds much of the action-related space but fails to preserve both answers even when that space is supplied.

389 · hierarchy_v1 Unit discovers an angular motion statistic without command probes. The local result did not reliably transfer through the upper learner.

390 · consolidate_v1 rebuilds upper moments from a bounded history. Raw re-encoding provided no reliable advantage over saved messages. Neither met full requirements.

391 · downward_v1 uses lagged upper context and present source evidence to complete unobserved receivers. Both outcomes passed 20/20. Flat matched with a wider input.

392 · precision_v1 weights current evidence and upper predictions from observed uncertainty. Passed 20/20 on both independent outcomes with occasional stale context.

393 · loop_v1 sustains inference during gaps in clean evidence. Passing unrevised local evidence upward worked as well as passing corrected messages.

394 · partial_v1 and downward_v2 support different probe counts. Incomplete learning passed both tests in 20/20 without accessing reserved observations.

395 · downward_v2 Map applied to continuous motion. The preceding local motion beat the learned downward path on average. No cross-setting transfer claim.

396 · residual_feedback_v1 compares two-stage and joint local forecasts across two domains. No clear advantage to the extra stage. Only two joint transfer passes.

397 · communication_v1 selects a direction from a delayed receiver update. Two retained internal alternatives allowed new questions, while targeting one lost the other.
- recruit_v2.py (398) searches delayed receiver errors and validates additions to a frozen private basis.
- future_v1.py (399) uses regression on future updates at both levels. Retain hierarchy_v1 as the simpler default.
- paired_v1.py (400) repeats hierarchy_v1 in concurrent banks. Bridge uses the Unit forecast to translate their two-number messages.
- trust_v1.py (401) estimates a scalar contribution of another sense using delayed intact messages.
- selective_v1.py (402) compares restricted blends with joint prediction for shared and private questions. Joint retained as reference.
- routing_v1.py (403) learns which whole bank predicts another. Joint is adequate at three candidates, selection scales linearly.
- relation_v1.py (404) repeats the same Unit on two bank codes and averages over 64 steps. Direct products remain competitive.
- delayed_context_405.py (405) combines a prior high state with current motion and local history. Limited benefit, five joint passes. Keep as a regression case.
- history_v1.py (406) exposes a bounded history. Reject as default, because timing failed and the simultaneous skill degraded.
- competition_v1.py (407) compares forecasts against actual arrivals. Timing is accessible when the two candidate delays are supplied.
- lag_search_v1.py (408) proposes delays on a grid. Reject its acceptance rule for discovery because it accepted 13 of 20 null links.
- challenge_v1.py (409) compares proposed links to shifted inputs. Use for auditing, not as a default online rule.
- byte_bank_v1.py (410) applies hierarchy_v1 to binary byte transitions. The wider update representation works much better than the compact hierarchy on the technical corpus.
- channel_v1.py (411) isolates what to transmit. Fixed width supports the first question but one supervised teacher sacrifices transfer.
- placeholder_v1.py (412) predicts short and longer averages of observations and updates. Shared passes both diagnostic domains with fixed coordinates.
- streaming_v1.py (413) accumulates matured forecasts and aligns coordinates. A/B retained. Probe C lacked a viable reference.
- Experiment 414 crosses persistence and future at both layers. Future fails as a sensor when sampled only at the end of a group.
- sampling_v1.py (415) matches the multi-horizon learner with random coverage at constant example count. This restores two levels on grouped probes while preserving text results.
- unit_v2.py (416) provides bounded 64-step streaming batches for multi-horizon selection. Continuous motion still needs the earlier sensor path.
- peer_v1.py (417) restores current predictions but shifted peer evidence does as well. Retain as a comparison only.
- complement_v1.py (418) compares fixed projections. Local variance preserved motion, multi-horizon prediction preserved text. No fixed split passed all domains.
- choice_v1.py (419) uses first-question validation to select a fixed representation. This provides a labeled comparison, not autonomous discovery.
- choice_v2.py (420) compares whole representations with local substitute questions. Neither tested horizon passed all settings.
- address_v1.py (421) fits one frozen linear message per receiver. A two-number broadcast works equally well when delivery is free.
- request_v1.py (422) compares recent local error with benefit estimated only after delivery. Recent error adapted faster under opposite noise changes.
- partner_v1.py (423) uses public two-number sensory messages to learn one outgoing direction per partner before training downstream readers.
- edges_v1.py (424) selects unordered sensor pairs using lag covariance of products. Required no source labels in a single mixed probe bank.
- group_v1.py and partner_v2.py (425) infer two groups by a maximum spanning forest and validate which group predicts each display. Flat compression remains competitive.
- anchor_v1.py (426) rebuilds a narrow representation and translation using recent completed sensory pairs. Fixed downstream readers gained a new sensory route. Full regression also worked.
- correction_v1.py (427) sends a slower forecast of the next eight fast errors back to a byte predictor. Failed across writing and code. Retain as a negative control.
- context_v1.py (428) routes predictions and learning between two cumulative rules using block statistics. Correct motor routing did not ensure clean rule estimates.
- recruit_v1.py (429) validates new predictors against completed blocks. It recovered performance but stored multiple versions of the same condition.
- recruit_v2.py (430) lets the same prediction bank operate on variable output widths. Independent readouts recombine known rules only in favorable coordinates.
- coordinates_v1.py (431) finds axes from changes in fitted predictive maps. Restored local reuse on mixed motor observations under a fixed calibration schedule.
- coordinates_v2.py (432) updates and matches axes from past measurements under passive motion. Storing scalar memories in moving coordinates failed.
- readout_v1.py (433) recombines forecasts by recent measured error in learned coordinates without changing the Joint bank. See the founding-goal review at 433 in EVIDENCE.md for integration and replay limits.
