# Integrated learner releases

Each release is a permanent checkpoint. Preserve source paths, world definitions, budgets, scores and failures. Changes go in new versioned directories. A capability counts as retained only when the current implementation is exercised on the earlier test. Use separate scores for recent reuse, long-term retention, feedback, longer predictions and new questions. Report all earlier failures too.

## r434

Two copies of the 433 prediction bank operate on individual readings and means of eight. Both learn and change coordinates as measurements arrive. The only shared clock is the supplied rate ratio. The learner starts from one previous reading. It has no task or domain input. Evaluation uses teacher forcing within 64-row batches, with each row restricted to preceding observations. The feedback rule estimates forecast error covariance by channel and phase.

The entry test matched 433 exactly. Tail retention, slow prediction and a withheld question were useful. The joint test failed on feedback. See experiment 434. Full historical import issues are tracked separately in the evidence ledger.

## r435

Inherits r434. An additional Clock predicts every eighth reading from the previous endpoint. Three lead times are evaluated from different observation cutoffs before all actual data arrive. The extra forecast never updates r434. The endpoint residual variance calculation is checked independently by channel.

## r436

Fork after all r435 inputs and scores are verified. Change only the fast bank capacity in one copy. Include a reset learner and the two-block temporary predictor. Expanding to 56 slots restored acquisition of eight new processes but did not meet the separate rapid recall criterion.

## r437

Use memory.fork(net, True) to continue an r435 lifetime with 28 fast rules, one transient proposal and pairwise consolidation at capacity. False gives the age-based deletion control. Only the fast reader changes. Pool passed all 20 retention and acquisition tests. Both missed the rapid recall criterion.

## r438

Response wraps the r437 Pool continuation. A second Clock predicts slopes of the last completed block fit. A single cumulative Rule matched it on transfer. Favor that simpler path for the next integration. Transmission of the slopes, timing and applying a predicted matrix to sensor inputs are supplied. Reliability is based on prospective sensor errors. No changes to the r437 training stream or targets.

## r439

Isolate the trained Single change matrix. Twelve schedules predict responses, and error-weighted selection includes zero. Reproduces all Single scores before the new stream. A selection mechanism among supplied windows, with no claim of learned boundaries.

## r440

Online(net, w) receives the continuing r437 network after 438 and a copy of the learned Single transition. It stores 128 pairs of readings and forecasts each new observation using preceding readings. The fast layer still updates every 64 pairs. Schedules and forecast weights update at multiples of eight. The original slower clocks still train, but their forecasts are excluded from the new output. The transition matrix is frozen. The full output passed the aggregate test and failed rapid motion retention. Use as a comparison, preserving the fast path separately.

## r441

Isolated transfer diagnostic. Reuses the Single change matrix from r439 with two more similarly fitted laws. Two unpaired visits constrain a common orthogonal change of sensors. The matching solver and elimination step are supplied. The same test worked with simple correlations for alignment. This component remains outside Online.

## r442

Reuse combines three transferred rules with a recent fit and zero, using r440 Choice without visit resets. It operates on r441’s calibrated view. New laws are handled by a four-transition fit. They do not enter the permanent library.

## r443

Learned fits two-response interactions using one shared set of coefficients across all positions. The older and newer orders are both available. A learned diagonal in one order transfers to fresh initial conditions. Frozen upper training and supplied block timing remain. No alignment solver or identity library is needed in this world.

## r444

Bank learns a common 192-coefficient model combining linear and bilinear response features. Six validated snapshots are mixed with a rolling fit. All slots filled within three visits. Only 5/20 passed the early and late tests together.

## r445

Continual(True) uses the r437 predictive consolidation objective in the 192-dimensional r444 upper fit. Continual(False) removes the oldest fit. Both keep six stored predictions plus recent and pending fits. The online prediction and update paths use real readings only. Event logs serve evaluation. This is a second-scale test on 444, not a replacement for the full r440 stream.

## r446

Inference on the recorded r445 alternatives. The lower level ranks candidates by error on observed pairs and fits a regularized response near their average. Uniform starting weights suffice. Inference is isolated from future training here.

## r447

Loop tests persistent inference with frozen r445 alternatives and 16 observed transitions per block. Direct reuse of corrected estimates failed. Projecting the transmitted table onto the known geometry passed 18/20. Keep this as a privileged diagnostic only.

## r448

Geometry learns output column products from separate half-block fits. Path can enforce the resulting constraint on its upward message. Both worlds assume a fixed output geometry. The unprivileged learner never consumes query answers during sparse inference.

## r449

Learner combines the six r448 predictors with one 16-block fit. Belief learns from a projected estimate corrected on 32 real pairs. Evidence learns directly on the second 16 pairs. Both keep inference and evaluation separate from the second set of training pairs. Neither writes to permanent memory.

## r450

Durable integrates r449 Belief with validation against subsequent measured pairs and r445 pooling. It operates with six stored vectors and associated moments, a rolling fit and up to two pending proposals. Replay includes recovery of r448 training statistics. No query targets enter the online state. Successful on the two tested rotation families after prior full-data calibration. This is a scoped reference model, not yet verified on the older r440 motion and text stream.

## r451

Continue the full equal-gain r450 learner without resetting it. Compare with a paused copy, a frozen bank and lower fits on identical queries. Earlier abilities mostly survived but the cross-domain check failed. Pooled uses an intercept and Previous uses the prior block.

## r452

readout ranks seven upper and three lower proposals on observed pairs before an affine update. It leaves r451 memory and upward messages unchanged. Mixed-domain compatibility passed, with no incremental upper gain on motion or Python.

## r453

Independent message diagnostic. summary.encode compares reduced-rank linear predictions with raw summaries on two recordings. No method showed the required opportunity to predict future four-step products. Do not incorporate as a validated capability.

## r454 and r455

454 changes the question on r453 messages. No shared far-horizon success. The r455 inspection policy uses ten r452 alternatives and two requests. Reject it as a default because it did not reliably beat random inspection. The recommended mixed forecast remains r452, with r450 as the durable memory regression.

## r456

Independent diagnostic. Three r434 Rules per view predict sensory consequences of button presses. Short return patterns allow some transfer across unpaired recordings. Supplied questions alias different locations and counted transitions match the result. Keep r452 as the mixed reference.

## r457

questions.py builds short return tests and selects two more levels of tests on predicted successors. Retain as a candidate for selecting useful distinctions before goals. Currently batch, externally specified root questions and identical action semantics across views.

## r458

effects.py compares predicted differences between buttons. In the additive overlay diagnostic, it preserves question selection and unpaired goal transfer. This supplied action bias would discard useful uncontrolled changes. Keep other evidence accessible.

## r459

dynamics.py applies the earlier action-conditioned regression to 24 selected answers. Cross-view transfer tracks same-view prediction but both lose sustained dynamics. Neither the linear layer nor lookup met the adoption test.

## r460

selection.py compares pair separation with selecting linearly independent answer columns. Navigation performance matched across two methods while their four-step forecasts diverged. The joint gate failed. Close the graph diagnostic. Full rank permits interpolation over individual rooms. No transfer of learned state from r452 into these tests.

## r461

channel.py adds predictions of signed block means to r452. It also computes a flat control on the same 32 transitions. Good late forecasts coexist with weak early return and insufficient immediate gains. Keep as a diagnostic. The original six-entry upper memory does not store the new mapping.

## r462

recall.py repeats validation and merging on the signed channel with a separate six-entry budget. Frozen access recovers an earlier relationship. The active readout heavily favors recent fits ranked on training data. Do not adopt.

## r463

forward.py attaches past forecast errors to the rolling process and to each live map version separately. Stored rules supported early return of two incompatible level processes. No advantage over retrospective access on the second return. No adoption under the frozen criteria. Invalid runs in the experiment directory document the credit-assignment corrections.

## r464

transfer.py applies the r463 memory to rows of newly estimated responses and corrects the selected proposal from two observations. Conditional transfer succeeds with matched dynamics. Unrelated changes cause harm. No new upper training, no implicit coordinate discovery.

## r465

trust.py learns a scalar correction weight from later observations using the r434 Rule. The r463 source stays frozen. All registered tests passed in the new-device sequence. A frozen copy after initial learning behaved similarly. No result on learning both paths together.

## r466

shared.py accepts either adjacent level means or explicit pairs of predicted and measured device outputs into the same bounded memory. The teaching direction can reverse. Joint adoption failed 15/20 against a threshold of 16. The learner is still told where each change occurs.

## r467

events.py tests unannounced changes. The immediate reset path uses r466 stored transforms and the r465 gain. It repeatedly resets during stable intervals. Rejected.

## r468

belief.py compares continuing linear regression with starting anew from a neutral or transferred prior, using predictive probabilities. One retained state suffices in the unmarked device stream. The upper bank is frozen.

## r469

loop.py connects the single retained 468 belief to 466 memory. Following an inferred change, an expected old response and the actual output teach the memory while it is read. New learning and transfer succeeded, earlier skills sometimes degraded even under exact timing.

## r470

consolidation.py groups the same teaching pairs by inferred events. Once stores a single candidate per sufficiently long event and passes 16/20. Cross validates it on a later event and passes 20/20 with far fewer writes. Keep Once as the simplest qualifying reference. The case for requiring validation across events is unresolved. No discovery of input-output pairing or alignment.

## r471

passive.py pairs successive observations for the 470 loop. Direct stores observed dynamics for comparison. Acquisition and delayed recovery work under linear dynamics. Changed sensor coordinates break immediate reuse.

## r472

bridge.py learns a correspondence from simultaneous observations and expresses a six-rule store in the receiver's coordinates. Both learned and exact correspondence passed 13/20, below the 16 required. Keep as a diagnostic.

## r473

clock.py collects measurements until the known-noise test rejects a constant state. This helps answer a next-event question. Applying one event forecast to readings six steps away failed all 20 worlds.

## r474

time.py estimates how many inferred events will occur by each requested time. Weighting predictions by those probabilities passed 20/20 but adapted slowly to tempo shifts. The 473 event reader remains unchanged.

## r475

joint.py integrates 471, 473 and 474. Completed groups update the online dynamics and six-rule memory. Partial groups start forecasts at three horizons. Joint success 12/20 from actual readings, 16/20 with supplied boundaries. No unconditional promotion.

## r476

partial.py masks two sensor channels. Filling the missing targets from forecasts helped stable estimates and hurt on the first state after a change. All three partial learning policies failed the joint requirement.

## r477

evidence.py keeps independent per-output moments and separates inferred state from measured teaching targets. All-observed behavior matched 475 on 43200. No masked policy passed on the partial streams. Keep for comparison only.

## r478

views.py learns a relationship between simultaneous sensor groups by observed-output regression. Recovery held across motion and source bytes, motion passed the joint test in 12/20, and future code predictions lost to a running average.

## r479

message.py maps short histories into predictions and eight principal directions. The candidate failed transfer of two new horizon questions in every world. Keep the old path intact.

## r480

context.py groups histories using four prototypes. Change met transfer gates in 18 worlds and Error in 14. Domain identity is a sufficient simpler explanation. Diagnostic only.

## r481 and r482

routing.py learns which horizons can share a scalar from forecast directions. Raw passed 17/20. repeat.py applies that operation to slower groups using two lower messages. Repeat passed 0/20 and the supplied-state comparison 1/20. The nested linear family is closed.

## r483

reciprocal.py combines two local online regressions through per-channel error statistics and corrects partial readings from observed residuals. The motion effect of feeding the estimate back into state survived in 17/20 joint history comparisons. Ordered code failed in all runs.

## r484

neighborhood.py is a bounded history memory with delayed outcomes and a separate reader. 15/20 meet ordered prediction, 11/20 also transfer. Requires complete readings. Offline compression is diagnostic only.

## r485

combined.py adds delayed masked memory to r483 using r484's reservoir and kernel rule. Live 2/20, Late 1/20. Only one seed gained enough from feeding retrieval into state and that seed failed the full test. This assembly is closed.

## r486

scaled.py preserves the r485 connection with selectable capacity, exact nearest lookup and evaluation copies. In 16 paired schedules larger storage helped code while Live's feedback gain over Late became uncertain after longer experience. Use the larger Late as a reference, with its full scan cost explicit. Run experiments/486/run.py without arguments for serial reproduction including estimates.json.

## r487

sensing.py recovers r486 Pair histories plus one more partially observed future per retained example. Compact sign tables support inference after a new observation. Conditional sensor selection had opposite effects on motion and code. Choice and interpretation must be evaluated separately.

## r488

recursive.py uses the same predictive table at two rates with current evidence from Pair. The second table preserves timing but had 4.47% more error than the direct slow table after longer exposure. Do not require a lower point forecast as the only path.

## r489

teaching.py implements a repeated neural predictor with delayed gradients through stored activations. Fast signs improved over the running mean. Delayed credit had unresolved benefit at longer exposure. Direct access to ordered readings was stronger for slow prediction.

## r490

channel.py scales two recurrent units independently of the 8-bit message budget. Both widths favor a simple pooled sign message on average. The relative advantage of sending predictions versus the latest observation increased with width. No proof of autonomous scale discovery.

## r491

frame.py stores visible response moments and transports fitted action dynamics after matching channel responses. Recovered after 64 examples in the announced permutation test. Exact assignment and action enumeration are diagnostics. Reuses the regression principle, not a continuation of the r490 neural state.

## r492

local.py uses each sensor’s signed response to actions as coordinates. Adapts without resets but loses to a recent fit after 256 steps. The informed coordinates retain useful transferable structure.

## r493

reciprocal.py uses a learned motor forecast when fitting the sensor response model. The calibrated model improves later actions and sensor predictions with slower early recovery. Use the symmetric inverse-moment update and retain the direct-equation checks.

## r494

planning.py applies r493's learned transitions directly to imagined states. External search improved four-step decisions by 21.47 points over greedy decisions at settled checkpoints, with poor performance early after a sensor change.

### 491–495 · From sensor changes to plans

491 uses action responses to align a permutation. 492 learns a continuous sensor map. The reciprocal predictor in r493 uses state forecasts to train that map and measured outcomes to update dynamics. 494 rolls its internal state forward. The r495 planner freezes groups of two commands from the first learned transitions and evaluates representatives before refining the winning sequence. Use experiments/495/run.py from the repository with prior results available. Its audit compares with primitive transitions and reconstructed physical costs. The planner supplies the two-step scale. Recovery after sudden changes remains slow.

### 496–500 · Which predictions to trust

r496 learns long and recent state predictors using r493 feedback. r497 stores 1024-step fits and uses only earlier forecast errors to combine sufficiently old snapshots with the current forecast. r498 compares mixing transition matrices with preserving alternatives throughout four-step plans. r499 runs a shared lifetime across motors and a digital shift register, and a second lifetime with direct sensor coordinates. r500 uses the two forecasts concurrently. Only the first view uses the learned sensor basis. The trust weight is computed before observing the target. The direct branch uses the same regression and storage. Two copies double the work. Experiment 500 requires the regenerated 499 results as a stable-condition regression check. The planning comparison remains specific to motors. There is no domain tag in the shared learner and no claim of autonomous time-scale discovery.

### 501–505 · What crosses a time scale?

r501 weights past linear predictors by observed errors. A second regression predicts later measured relationships from these weights. r502 forecasts which models to trust after a missing stretch. r503 compares retaining, updating or overwriting those fits. r504 represents a mixture by predicted effects rather than slot numbers. r505 trains linear projections on two prefixes, keeping later probes identical. This phase isolates components outside the motor planner. Its strongest direct alternative uses lagged sensor products, then principal components. The supplied clocks, targets and test gaps remain limitations. Rebuild 505 traces with its run.py before running its audit. Experiment 504's export.py regenerates additional example forecasts after its run.

### 506–510 · Sparse learning and a second consumer

r506 compares transmission schedules. r507 fits the prediction from received summaries alone. r508 uses that receiver as a relay across streams driven by a shared process. r509 keeps asynchronous inputs but learns a common subspace before new readers are introduced. r510 tests a separate return channel to request details from one source. It loses on average against omitting the extra detail. Keep that failure in interpretations of the architecture. Experiment 507 uses 506's recorded schedules. Experiment 510 checks the shared reader against 509. Run these in order. The linear projection at 509 is a component test outside the temporal relay, with frozen directions and supplied source groups.

### 511–515 · Repeating a prediction and returning evidence

r511 learns asynchronous forecasts of other forecasts. r512 tests which sensor can change without breaking an earlier reader. r513 exposes multiple levels to readers at three experience budgets. r514 returns forecasts of a local observation from three live peers. r515 retains the lower forecasts and uses a supplied timing feature in the reader. Binary availability best preserved clear readings while helping shared forecasts through new outages. It hurt private forecasts during gaps. These experiments test components, not a single cumulative agent. Each run.py generates its own data and estimates before audit.py. Use a single Accelerate thread as in prior runs.

### 516–520 · Retrieving what transfers

r516 learns to mix two time scales from prediction errors. Its lifetime fit interferes across domains. r517 stores relationships among predicted action responses. r518 uses those relationships as a prior on a local fit and brings back the r516 receiver. r519 runs both on motion and Python byte summaries with two delays. r520 holds mixture weights fixed while changing the memory in the immediate pathway. Motion shows early return benefits, code does better with a newly built memory. 516, 519 and 520 use the same frozen 434 source archive, with overlapping content. They are not independent corpora. Each run regenerates its own estimates before its accompanying audit.

### 521–525 · Recombination, feedback and spatial experience

r521 selects parts of stored predictors through learned links. r522 forecasts those links at a slower rate. r523 directs a precise measurement, with a fast discrepancy sufficient here. r524 adapts local reuse to moving images. r525 retains filters by their marginal benefit on recent patches. The latter two use 672 and 1,344 disjoint MNIST digit examples from the local PM6 collection, downsampled by that project, quantized here and packaged in digits.txt with source hashes and indices. Motion is synthetic. No additional data are needed for replay. The optional source.py export check requires the original sibling data and is not invoked by verify.py. Spatial runs do not yet include the temporal feedback receiver.

### 526–530 · From partial observations to a three-scale forecast

526 tests motion propagation, 527 practices on hidden regions, and 528 uses rebuilt 527 results to choose an inspection. These use the 525 digit archive. 529 returns to the r525 online filter bank, pooling forecasts twice and learning at doubled intervals. 530 retains that hierarchy on the same streams and tests the return of block means to the fine prediction. The selected Half readout has no fitted parameters. The local feedback fits are comparisons. No inspection policy runs inside r530. Scripts use sibling experiment imports from the extracted root.

### 531–535 · Message selection and limits of return forecasts

531 adds lagged local direction discovery to the r529 filter learner. Run experiments/531/activity.py after its runner for the exploratory inactive-wave diagnostic. 532 compares clocks and 533 compares residual routes on the same two-source mixtures. 534 uses ordinary 2×2 neighborhoods on alternating digits and driven waves, with an offline lower bound computed only for evaluation. 535 uses these same movies to assess the r529 forecast chain with delayed error weighting at three horizons. This path bypasses the 531 sensor projection. The 525 archive supplies digit examples throughout. Reproduction needs no sibling project. The runners and audits use NumPy with single-threaded Accelerate as in the earlier versions.

### 536–540 · Learning effects and linking separate observations

The full-resolution visual learner receives the 534 backgrounds throughout. 536 learns action maps from randomized presses. 537 uses estimated effects for sensory cancellation. Its audit logs numerical discrepancies for the exact control outside the scoring intervals. Run roundoff.py for details. 538 uses a relation between early and late changes after rewiring. Its optional export_examples.py regenerates report examples. 539 uses two separate collections of local pairs, and 540 interleaves these examples without giving the learner their roles. Paired two- and six-cause conditions share backgrounds, test requests and some spatial effects. The role assignments are computed once after acquisition and the visual filter bank is frozen in the final tests. The outcomes of chosen action pairs do not enter the learner.

### 541–545 · Acting, recovering and testing learned relationships

541 carries the 540 maps into a persistent controlled field. 542 keeps both action and visual learners active and compares each feedback direction. 543 checks global, partial and absent reversal. 544 learns correlated button effects in practice and tests new combinations. Its optional no-split subset has 11 contributing worlds per load, all primary tests have 12. 545 continues directly from that practice state without supplied trial actions. Control experiments 543–545 isolate action and do not train a concurrent visual bank. The comparisons reuse backgrounds and are not independent domain replications.

### 546–550 · Common update and predictive state

546 fits visual changes and action consequences with the same discounted least-squares unit. 547 tests slower feedback on held-out mixtures. 548 compresses measured action changes into four spatial patterns and updates their coefficients with partial evidence. 549 gives that reader control. 550 forms patterns continuously from earlier issued effect forecasts and reads them with incomplete current observations on an isolated branch. The controller itself retains full vision. The excluded first runner of 550 was corrected before score inspection. The archive replays the corrected runner. Tests reuse the 534 worlds and 541 controls. Interpret them as paired architectural comparisons.

### 551–555 · Communication and retrieval across changing sensors

551 applies the same r546 update to paired simulated views of coupled motion. 552 contrasts summaries of local forecasts and observations. 553 saves periodic reader maps. 554 changes earlier visits in a diagnostic copy to isolate their contribution. 555 scores candidates prospectively under actual missing evidence. The sensor studies preserve but do not run the prior action path. Data generation is paired across 551–552 and 553–555. Each new audit checks its stated comparison and the archive verifier regenerates inherited numerical inputs in order.

### 556–560 · Composing missing sensor relationships

556 associates two sensors on disjoint visits via a third. 557 tests stable and changing experience against the same update. 558 selects among four candidate paths from local predictions. 559 uses that learned route for regulation with a separately practiced actuator. 560 learns the bridge representation from overlap moments and reuses the earlier action models. The five studies share simulations and are dependent. 557 also replays 555. The selected path, learned representation and control results establish a combination in fixed dynamics. Retention during change remains unresolved.

### 561–565 · Advice, observation and anticipation

561 fits trust from realized prediction errors. Only the corrected timing is in the release. 562 tests transfer of that advice. 563 repeats the online fit over grouped regions. 564 uses predictions to select observations. 565 uses wider evidence to predict quiet regions before they change. The last three studies share movies. Their learners have separate weights. Simple neighboring readings often suffice.

### 566–570 · Delayed consequences and conditional reuse

566 learns a map between predicted early effects and delayed outcomes. Its eight-dimensional factorization is algebraically sufficient by construction. 567 uses the maps to regulate a reservoir with commands in transit. 568 operates two physical outlets together and tests transfer across goals. 569 uses prospective errors to choose the input to the second learner. 570 takes the separate single-outlet path and learns timing from observed reservoir levels. Shared world draws and dependent replays across studies should not be counted as independent confirmations. The controller receives decay and a schedule for calibration. No single version combines every option.

### 571–575 · Acting while learning and transferring to untried movements

571 uses delayed teaching to repair early estimates in the two-outlet learner. 572 starts empty and acts continuously. 573 compares five ways of interpreting earlier evidence in the same world. 574 replaces motor identities with signed combinations and 575 replays that exact trajectory to test new continuous actions. The out-of-sample action test freezes learning. The results are dependent. 574 stores candidate indices in the simulation and enumerates pairs. Only the final continuous controller avoids that search. The 571 feedback test remains separate.

### 576–580 · Predictive context and learning between views

576 uses short predictions as inputs to a nonlinear temporal interaction. 577 selects directions relevant to delayed effects. 578 gives those directions to a new reader for a different question. 579 replaces the instrument with paired noisy views before learning two tasks. Its initial integer trace was invalid. See CORRECTION.md for the correction included here. 580 starts task learning earlier and aligns the representation as a sensor rotates. Both strands use overlapping simulated histories within each strand. The later one does not depend on the earlier selector or any active controller. Verify with the archived NumPy environment. Repeated direction estimates may differ numerically across linear algebra libraries.

### 581–585 · Choosing temporal evidence and returning to earlier skills

581 freezes disjoint MNIST samples in digits.txt. The source exporter is optional and needs the external PM6 archive. 582 reorders the middle third and introduces continuous sensors. 583 alternates both in a lifetime with saved models. 584 replaces that archive with a cumulative reader and a forecast of its errors. 585 runs 584 unchanged and scores two reciprocal partial reveals. These streams overlap. The selected delay adapts in separate domains, but the cumulative reader is the reliable fallback across returns. Do not assume a helpful correction from a correct delay. The final witness implementation is a comparison and has no deployment endorsement.

### 586–590 · Learning which interactions matter and using the same operation twice

586 combines two predicted signatures. 587 derives a lower projection from a full joint model. 588 replaces that teacher with reciprocal messages. 589 applies the rule to two pairs and then to their forecasts. 590 reuses that implementation for chosen interventions, with local and joint demands in one lifetime. A 512-step refresh uses delayed outcomes and issues predictions before new observations. Inputs are synthetic and the hierarchy is supplied. Earlier sensory and timing experiments remain separate. See the ledger for return tests and scaling caveats.

### 591–595 · Separating independent teaching from prospective feedback

591 tests the three units in persistent motion. 592 and 593 reuse its earlier selected history, and are dependent evidence. Only the corrected 592 packet timing enters this archive. See CORRECTION.md in that experiment. 594 applies the unit to 534's alternating domains with sparse checks. 595 runs the operation over earlier forecasts and scores an untrained choice. Later sensory evidence can teach the system. A slow forecast has yet to demonstrate the same general value. The implementations are versioned alternatives, not one lifelong model.

### Can the learner reuse parts of old skills? · 596–600

596 learned which signals and delays mattered. 597–598 recovered old circuits, with costly delays while acting. 599–600 combined familiar predictions in a new situation even when the sensors mixed their effects. Those tests replayed earlier actions and restored supplied timing and boundaries. The next challenge is to retain skills while using feedback to choose what to observe across domains.

### Which past predictions help on return? · 601–605

601 exposed weak retention during active sensing. In 602 brightness identified useful examples. 603 learned to anticipate changing dynamics. 604 removed the clock but supplied the right history features. 605 kept updating a shared learner across moving digits, waves and vector signals. Variable history helped prediction across all three, yet copying led to better decisions on digits. The next test must isolate what earlier experience contributes to learning a new capability.

### Can earlier learning guide new skills? · 606–610

606 found limited transfer from a single forecast. 607 used multiple expectations to distribute learning. 608 found that sharing helps when local rules agree. 609 learned which sites belonged together and reused those connections for longer predictions. In 610 the same communication rule helped relative to working alone, but copying still won short image forecasts. The next test must add a capability while keeping earlier ones.

### What can different units learn together? · 611–615

611 protected earlier predictions but showed little benefit from specific partners. 612 used visible readings to complete missing ones. 613 started without pretrained models. 614 let each site develop private symbols in different sensor coordinates. In 615 one uninterrupted learner regained near-isolated accuracy after an interruption, but immediate recall failed. This shows coordination among peers. Whether the same operation learns useful higher levels remains open.

### Can one learner keep both skills? · 616–620

A slower copy gained little from summaries of earlier forecasts. On prose and code, messages about which predictor won often made forecasts worse. A learned pair of numbers helped other recipients. In 620 a single learner switched between the two signals, but its prediction error more than doubled on returning to familiar groups after the archive. Preserving learned skills remains unresolved.

### What survived a change of environment? · 621–625

Restoring the learned transformations recovered most of the earlier skill. Choosing transformations together helped even when storage was identical. Letting that choice restrict learning made recovery worse. A second learner could choose observations for a new goal, but simpler estimates often did better. With feedback only from chosen messages, some relationships transferred to new groups on prose and code. Useful recursive abstraction is still unproven.

### What do the messages preserve? · 626–630

Local credit improved predictions at two scales. A parent could learn expectations from the child messages alone. Yet the benefits did not consistently require aligned feedback, and training to predict brightness failed to make motion reliably easier to recover from message counts than with frozen random weights. Retain local credit as an option. Reconsider what we ask each unit to learn.

### Can learned changes guide a new choice? · 631–635

The same learning rule fitted local movements and slower button layouts. It predicted commands missing from recent history and supported a supplied two-step planner on goals absent from training. The learner adapted slowly to switches. The evidence is limited to different images under shared movement rules. Independent sensor coordinates remain untested. Reuse r633.bank, r634.context and r635.plan for the two-level model. The four-direction r631 and r632 implementations are preserved as comparisons.

### Can experience transfer across sensors and timescales? · 636–640

Pictures and multichannel signals could teach one another through paired experience. Separate memories preserved new rules most reliably. A second prototype learned which sensors belonged together, pooled evidence from a single encounter and forecast multiple changing groups at one and eight ticks. These capabilities still live in two implementations. r636 and r637 extend r633. r638 introduces predictive links. r639 limits links to reference sites and r640 learns transitions on the fitted messages.

### Can feedback stay grounded when instruments alternate? · 641–645

Feedback helped interpret eight partial readings. Alternating instruments exposed unstable recursive forecasts. Starting from real measurements retained the gains and restored stability on the failed streams. Separating dynamics from sensor coordinates let one instrument forecast a new rule for a silent partner. Accuracy deteriorated on return to earlier rules. r641 supplies conditioning operations. r642 and r643 test sensor translation and preserve the unstable version. r644 is the grounded predictor. r645 adds recent dynamics and cross-sensor reuse. Keep the live retention failure in comparisons.

### 646–650 · Recognizing, forecasting and checking local rules

A memory of recurring local rules supported choosing new starting conditions. Forecasting changes in those rules helped answer new questions. With eight random readings, testing the warning against observations reduced current error in all 12 worlds. Automatically blending forecasts and seeking maximum disagreement both failed. The assumed sensor equation remains a major limitation. Use r646 for recognition, r648 for forecasting and r650 for the selection and interpretation comparison. Regenerate from releases/pm7-650.zip using verify.py. The excluded diagnostic under 650 started the upper predictor late and is outside the archive.

### 651–655 · Reusing experience on text and handwriting

One question organized memory for another. In 654 the learner used next-reading errors to decide which memory should fill a gap. Error on return stayed within 1% of an isolated copy in both sources. A slower copy using the history of those choices failed to select a reliable predictor 160 ticks ahead. The changes in ordering were artificial. Retain r653 and r654 as local memory components. The 651 and 652 diagnostic folders preserve excluded starts outside the release. The 651 and 652 audits generate the extra example files for the reports. Use releases/pm7-655.zip with verify.py to reproduce the numerical runs.

### 656–660 · Missing observations and control

A learned connection covered a silent sensor. Two connections could predict across a pair never trained together. With a directly learned connection, visible movement outcomes allowed recovery after a hidden change in the controls. Combining these abilities failed to yield reliable control through a missing middle sensor. Good average forecasts can leave the consequences of different actions unresolved. Use r656 for the view, r657 for messages, r659 for the direct controller and r660 for the integration test. The 660 audit also reconstructs intermediate outcomes for its interactive examples. Reproduce numerical results with releases/pm7-660.zip and verify.py.

## Can one message serve old and new readers? · 661–665

Replay retained overlapping predictions. Protecting individual channels failed. Feedback exposed combinations that preserved absent skills, but inferred handovers sometimes hurt joint decisions. A single sender supported a later forecast of energy over longer windows without a clear need for protection. The fast tasks still identified the relevant sources.

## Can earlier skills survive new demands and changing dynamics? · 666–670

Slow feedback taught the sender about a third point. Protecting combinations used by an absent reader kept older skills useful until motion changed. Learning how messages evolve and pairing answers with the messages observed when answers arrived restored useful forecasts without extra labels. Raw sensors still gave better pooled accuracy. The next challenge is choosing which slow forecasts matter.

## Which outcomes deserve attention? · 671–675

A learned choice among twelve outcomes supported later forecasts. Randomized actions exposed a useful signal for unseen rewards. A persistent prior improved average decisions but hurt recovery after changes. Current uncertainty alone guided selective observation. Discovering the slow variables without a supplied list remains open.

## Can a neighbor’s prediction error organize a network? · 676–680

A small change in local prediction error taught senders what to transmit. Feedback from nearby readers retained accuracy as the population grew. Readers found new partners and senders adjusted how much history to retain. Two successive memories helped delayed decisions and hurt prompt ones. The remaining challenge is to learn when to use each path.

## 681–685 · What survives a change in stream?

r681 combines learned temporal paths, r682 predicts actual future channels, r683 isolates reader interference, r684 compares competing readers and r685 tests slow context reuse. Replacing the reader was a diagnostic intervention. The context in 685 uses supplied temporal correlations and per-stream calibration. It helps a new readout and fails the common fast feedback criterion. Preserve these versions as controls. See the individual protocols for exact replay.

## 686–690 · Which observations belong together?

r686–687 learn response probabilities with a latent context, r688 adds continuous duration inference, r689 tests competing source assignments and r690 learns two coordinates per sensor by predicting products of adjacent readings. These are distinct implementations. The r690 coordinates are useful under a hidden wiring change but lack r688's temporal inference. Preserve both as controls. The rejected initial division in 688 is archived separately in the working experiment directory.

## 691–695 · Does another site's forecast leave a lasting change?

r691 combines sensor relationships and a shared Gaussian filter. r692 isolates overwritten coordinates. r693 uses separate beliefs across lanes. r694 and r695 import r693 and reuse a relationship update on map preferences. r695's compact message improves later missing and next estimates slightly after withdrawal. Dense profiles do better. The receiver bank is explicitly allocated. No confirmed decision gain after withdrawal.

### 696–700 · Learning which signals belong together

Separate retrieval, centered relationships, changing assignments, two levels of prediction and hidden wiring. In r700 the model selects inputs by agreement of changes while the lower and upper cells train. Keep the running mean control as the simpler lower implementation. These versions do not demonstrate a shared lifetime across domains.

### 701–705 · Memory and choosing what to measure

r701 learns corrections across histories. r702 routes observations among copies and r703 reads forecast histories. Neither protects transfer generally. r704 passes a goal back through locally learned maps. r705 imports that same operation and accounts for correlated evidence on code and digit scans. A direct estimate suffices when both endpoints are observed. Separate training still helps and skipped readings still arrive later.

### 706–710 · Deciding when slower feedback is useful

706 protects skipped readings. 707 reuses its statistics. 708 compares clocks and 709 integrates periodic predictions with measurement choices. Keeping the public forecast alone worked better than adding the measurement on average. 710 reproduces that forecast in Fixed2 and tests local connection decisions. The inactive candidates still train. Run 706 before the 707 audit and 709 before the 710 audit for saved regression comparisons.

### 711–715 · What a receiver needs and what the slow message carries

The 32-channel condition in 711 could not activate under its sample budget. 712 preserves the gate and gives all candidates equal exposure. Recent evidence helps retire links, while slope predicts better during active use. 713 compresses the 710 public forecast into two numbers. Run 713 before the 714 audit. The history intervention in 714 narrows the interpretation to fast adaptation on source changes. 715 establishes conditional use on uninterrupted streams, with an even stronger one-tick alternative. Keep this simple control in future hierarchy claims.

### 716–720 · Interactions and feedback

716 and 717 use supplied composition or sign structure. 718 learns substitutions by comparing observed interactions. Only the lower level needs them there. 719 uses the same operation twice on independently grouped inputs. 720 imports 719 and adds conditional feedback. It repairs decisions at the expense of lower fidelity. Keep the sensory observations separate in future systems. Run each numbered run.py before its audit.py. The experiments use generated streams and do not depend on earlier output files.

### 721–725 · What survives an incomplete observation?

All five studies reuse r721 Ridge. Their states are new for each study. 721 compares incomplete measurements. 722 and 723 use archived data from 434, 618 and 681. The upper interpretations in 722 interfere, and 723 favors local variance over relayed requests. In 724 both traces recover timing, but only retained inputs support both effects accurately. In 725 observation order is lost. The interval predictor teaches individual matches. Direct use of interval totals remains competitive at 64. No unsupervised segmentation or general cross-domain lifetime is established.

### 726–730 · Acting with unnamed sources

726 adds a nonlinear code trained from sums of unpaired outcomes. 727 adds older forecast paths and cumulative residual weights. 728 preserves earlier memories and introduces allocation. Use the corrected common deadline in 728. Its excluded earlier-timing run is kept in the working tree only. Run 728 before 729 for the latter's audit. 729 Live measures agreement with the working predictor. 730 reuses Live on actions chosen by each learner. It stores actions for audit in choices0.npy through choices11.npy. The learner has a three-slot limit and the mixture enumerates subsets. No general scaling result follows.

### 731–735 · Moving from separate skills to combined action

731 alternates machine and movement tasks with r730. 732 and 733 replay its acting trajectory and learn to use earlier predictions in a new connection. 734 begins from the original three-machine 730 experience instead. 735 recreates 734 Select and then mixes physical inputs while learning. These are two branches. Run the original 730 and all subsequent studies in numerical order before dependent audits. The comparison of four-tick predictions in 731 is in upper.json. Action files are generated by each runner, not supplied checkpoints.

### 736–740 · Learning from overlapping actions

736–738 study delayed outcomes and action selection. 739–740 reconstruct 730 practice and study the transfer of temporal profiles. Run earlier dependencies and these studies in order before auditing. 740 only executes Mix, with the other decisions evaluated on that stream. The reliability diagnostic passed, the decision comparison failed.

### 741–745 · Learning from partial evidence

741 uses the archived 434 code bytes, 581 digit pixels and r739 regression. 742 reads 741 conditioning routines, 743 extends moment learning and 744 uses its forecast maps. 745 branches to shared pairwise moments under independent masking. These are successive tests of an interface, not one checkpoint carrying every earlier skill. The original 743 logging error is preserved under original-log in the working tree. The released run takes copies of per-visit counts and reproduces the same predictions.

### 746–750 · When earlier predictions help later learning

746 rebuilds 730 and tests a new response predictor. 747–749 follow its Direct branch. Later audits use original outputs from 730 and the preceding studies, so run them in order. The 747 probability check uses a separate Cholesky calculation. 750 imports 749 grouping and inference directly on archived 581 digits. This is a new lifetime with supplied position features. The discrete grouping criterion failed to generalize beyond direct similarity.

### 751–755 · Learning when experiences begin and what to keep

751 continues 746 Direct with changes hidden. 752 tests a slower learner and fails its revision criterion. 753 acts using 751, 754 continues through digit images, and 755 repeats the same lifetime with reservoir memory and retrieval from acting inputs. The adapters are supplied. Run the numbered studies in order for dependent audits. Older archived machine memories were useful on return in 755 with a measurable handwriting cost. These runs use NumPy and the frozen digit archive in 581.

### 756–760 · Predicting the next predictor

756 closes hard group selection. 757 repeats the linear Gaussian update on completed independent fast fits and sends its prediction down as a prior mean. 758 reads this map twice for delayed contracts. 759 continues 757 through moving ink and back, with common-stream controls. 760 expands the slow input by an observed context key for diagnosis only. Keep 757 as the reference actor. Motion, features and change criterion are supplied. See EVIDENCE.md for the retention limit and paired comparisons.

### 761–765 · Learning what to send across scales

761 and 762 use the Gaussian update over native handwriting lines and isolate direct interactions. 763 learns a projection at successive scales on a continuing ink and prose stream. 764 replays that learner exactly with an additional partial evidence query. 765 changes the transmitted content. Preserve access to observations. We have no universal justification for a point forecast as the sole state. The trajectory is separate from the earlier actor.

### 766–770 · What to observe

766 and 767 form a separate encoder and replay comparison. For the continuing path use 763, 764 and 768–770. Their prefix audits check actual continuity through acquisition, missing feedback and prospective action. 770 adds 434 code bytes, then returns to 581 handwriting. Supplied targets and clocks remain. Prospective action is not established across all sources.

### 771–775 · Different roles on a link

771 continues 769 into a branch with future queries withheld. 772 and 773 test separate temporal and spatial instances with simple pooling and compression controls. 774 identifies a difference between the directions used to send and receive. 775 trains that distinction with one number each way on fixed single-hop links. Each site uses two local 8×8 running matrices, sending, receiving and correlation vectors, a scalar energy and the current block. The 774 comparison in the runner has a separate privileged training path. The narrow learner has no access to those statistics. No integration with the earlier actor is assumed.

### 776–780 · Learning across two links and allocating observations

776 builds a two-link sender from scalar replies. 777 uses native observations. 778 preserves unsupported directions under silence, and 779 combines these ideas across recipients. This branch is distinct from 780, which reconstructs the actual 769 Goal prefix and adds a scheduling readout. All links and distances are supplied. Evidence for using a common message is stronger than evidence for how it was learned.

### 781–785 · Learning from chosen observations

781 is a separate test of message timing. 782 rebuilds the three-rate predictive architecture for randomly partial examples. 783 removes the passive examples. Mix explores on every fourth block and otherwise selects observations using estimated error covariance. 784 compares two-slot routing with a single active learner. 785 replays the 783 Mix trajectory with a readout for unseen linear payoffs, checking original behavior against 783. Run 783 before auditing 785. Questions and the exploration schedule remain supplied. Short-history controls explain most decision transfer.

### 786–790 · Relations and transfer

786 and 787 implement controlled tests of pair messages and aggregate outside feedback. 788 adds a passive joint forecast to the exact 783 Mix life. 789 uses the same actor at two checkpoints to adapt to permuted channels. 790 keeps the actor fixed after both first visits and tests what each inferred map can transport. The graph matcher is a separate diagnostic with supplied breaks and known source membership. Tests 788–790 check original outputs against the arrays produced by 783. Run in archive order.

### 791–795 · Acquisition, interference and movement

791 removes acquisition questions from 783. 792 introduces a slower reference while checking Raw exactly against 791. 793 learns button-specific links in a separate camera learner. 794 tests greedy map union. Its exact large-case implementation requires a C++17 compiler (c++ on PATH, or set CXX to the compiler executable) to build a temporary shared library on macOS or Linux. Its audit compares simple and accelerated mergers. 795 keeps the one-step estimator and instead fits a two-dimensional frame on a supplied translation subset. It uses NumPy without compiling the large 794 merger. Use the archived Python and NumPy requirements and run verify.py in sequence. Numerical reproducibility of eigensolvers can depend on the BLAS backend.

### 796–800 · From selected movements to new plans

796 evaluates movement groups on fresh observations. 797 switches to pairwise agreement under changed order. Its empty-group fallback is defective, so preserve that failure and use the corrected 798 implementation for new callers. 798 learns from partial views, 799 from selected trajectories. 800 restores the actual 799 actor from its recorded paths and applies an external planner to a new alignment goal. Run in archive order. The 797 arrays feed the 798 bypass audit and 799 arrays feed 800. No change to the inferred frame is trained from alignment examples.

### 801–805 · Revision and exchange

801 groups pairs for planning. 802 scores movement hypotheses. 803 learns candidate transformations from partial observations. 804 accumulates pairwise vote agreement and 805 reuses that implementation for clock and camera evidence. Run in order with the original 799 arrays. Each restores the base actor separately. The 805 transfer result is matched by direct linear prediction.

### 806–810 · Predictions at two speeds

806 introduces a fresh repeated learner. 807 restores 806 at four streams, 808 continues 807 and 809 reconstructs the Bridge after 808 without its separate action correction. 810 branches directly from 806 before upper training. Run in numerical order to preserve intermediate arrays needed by subsequent runners. The 810 sparse and privileged models keep distinct moments and beliefs. Only the latter observes all symbol messages for fitting.

### 811–815 · Limits of the common representation

811 and 812 check frozen 806 predictions before evaluating allocation and simultaneous updating. 813 uses the Stored route with the 581 digit archive and no pretraining. 814 introduces a separate local covariance model and 815 uses its Field moments to compose regressions across disjoint observations. Only the first three use the earlier adaptive state. These experiments do not constitute one continuous lifetime.

### 816–820 · Returning skills and independent confidence

816 integrates the 812 and 813 routes. 817 and 818 restore the 816 actor and verify its saved forecasts. 819 and 820 compare different memory designs on an uninterrupted stream. 820 varies the duration of mixed layouts and updates confidence from each inspection. Use the within-experiment controls for causal comparisons. This series needs the archived 581 digits and the intermediate arrays generated by 816. It does not demonstrate transfer to a previously untrained channel.

### 821–825 · Learning a new decision and choosing evidence

Run in numeric order to regenerate intermediate arrays. 821–823 restore 820 separately. 823 checks 822 and implements 16 admissions during the interruption despite the protocol count of 17. 824 compares its ordinary baseline with 823 before turnover. 825 replays 824 then uses the same population for handwriting with a separate fitted reward. 824 and 825 use the same attention function. The policy has a supplied menu and a preview never trains the population. The new goal improved inspection on synthetic pairs only.

### 826–830 · Learning from delayed consequences

826 starts from 820 and 822. 827 continues its Delayed policy. 828 continues 827 Self and 829 continues the common carried state of 828. Each checks earlier predictions. 830 starts fresh and repeats the 827 regression on 581 images and 434 source bytes. It tests reuse of the learning computation, not retention of prior weights. The 826–829 synthetic results assume a persistence cue and a prescribed observation interface. The natural data do not show an advantage over the learned fixed location. The runners store diagnostic arrays for auditing beyond the memory needed for prediction.

### 831–835 · Which distinctions survive another layer?

831 starts a growing sparse predictor. 832 uses its local rule to train a fresh population. 833 restores that exact bank and checks its predictions. 834 is a separate bounded history learner. 835 restores the last 834 pair encoder and verifies its labels and next-symbol probabilities, then tests a new question. All need 434 code and 581 images. Earlier studies use overlapping archive material. The reports distinguish rule reuse, continued weights and independent evaluations.

### 836–840 · One fast predictor through five studies

Run 836–840 in sequence. 836 uses 581 and 434. 837 continues its checkpoint. Raw in 837 overflows as recorded, so numerical warnings are expected and its predictions have no aggregate score. Its failed arrays are isolated from the continuing state. The 836 diagnostic correction and 837 export history are documented in EVIDENCE.md. The archive contains final reproducible scripts, not superseded runs. 838, 839 and 840 also use 618. The Fast branch of 838 continues to 839. The fast weights and the separately trained slow weights of 839 continue to 840. Checks are evaluation only. Other branches are controls, not accumulated capabilities.

### 841–845 · From forecasting to active interpretation and retention

Run in numerical order from 840. Use the archived inputs from 434, 581 and 618. 841 retains the Fast and Slow states. 842 adds four command maps and a planner. 843 restores those maps and keeps the camera pose across actions. 844 continues Joint with a new balanced encoding of reused inputs. 845 clones the effective Gentle checkpoint including its camera state. The last two studies use separate, fixed-weight tests on earlier material. Consult the protocols for the limits of those retention claims.

### 846–850 · What a learned movement can answer

Run 846–850 in order after 845. The first two both load the earlier materials and check the same probes. Only 846 makes predictions with the old Fast weights. 847 starts fresh maps, reused by 848, 849 and 850. 849 learns connections from the 848 world. 850 reads two saved states of those connections. Run from a fresh extraction to regenerate the raw arrays and test exact result hashes. The independent audit in 848 tolerates arithmetic reorderings within 1e−12 at ties.

### 851–855 · Continuous learning at two speeds

Run 851–855 in order after 845. 851 starts from 845 Live. Its Fast and Raw states continue into 852. Plain continues into 853, then Live into 854. 855 extends those two predictors with recurrent and cross-scale message inputs. Input archives are reused. Only the corrected 855 comparator is included. Its audit also checks the seven unaffected paths against the rejected run when that local directory exists.

### 856–860 · Choosing what to learn and what to share

Run in order from 855. The continuing branch is Both, then 856's base with a separate question module, 857's base and Fast error forecaster, 858 Explore and 859 Error. 860 clones the two base predictors without the attention modules. The initial local states in each population are identical. The archive material overlaps earlier training. A site’s private slice is separate from its peers during 860 only.

### 861–865 · Transfer and return

Run in order after 860. Half learners from 861 continue in 862. The original and moved checkpoints support 863, then 864 uses both the calibration and checkpoints. Reused slices are identified in the protocols. 865 starts fresh and repeats reduced rank regression across two clocks in one lifetime. Its byte stride is 36865. It carries the operation forward without importing a trained checkpoint.

### 866–870 · Reusing changes in predictive maps

Run after 865. 866 uses its rank-four fit. 867 changes the sensor frame. 868 uses unrestricted fits and simultaneous diagonalization with 867 clustering as a control. Keep 868 raw 96-window archives for 869. 870 starts a new stream using the same map comparison and regression operations. Full histories are retained for audit only. Switch times in 869–870 are supplied.

### 871–875 · Which capabilities survive less supervision?

871 reuses 870’s last learned coordinates and saved local maps. 872 starts a fresh learner on three archives and applies 871’s selection. 873 and 874 read the actual forecasts from earlier runs. Keep 870, 872 and 873 diagnostics for those dependencies. 875 starts with no forecasts and limits its training stream to four measured positions per frame. Its audit reconstructs the masks. It has no trained upper pathway.

### 876–880 · Learning under partial observations

876 and 877 share the two-rate ridge unit. Keep 877 diagnostics for 878. 879 uses 878 routines but computes its own measured features. 880 starts a spatial learner on the matched 877 sensory masks. Models see no unmeasured targets. The visibility schedules, temporal clocks and region layout are supplied.

### 881–885 · Finding partners in simultaneous streams

881 uses the 880 source material in simultaneous lanes. Keep 881 raw arrays for 882 and 883 comparisons. 883's Live arm only receives measurements since contact began. Keep 883 arrays for 884 and 885. These analyses read real contacts and losses but do not alter the learner's training access. The latter uses source-specific budgets only in evaluation.

### 886–890 · Learning what an action changes

886 lets three 883-style networks select their measurements. 887 and 888 use the live 883 model with simulated actuator effects. 889 runs an equivalent streaming update with commands determined by predicted effects on fresh goals. Keep 889 raw arrays for 890, which compares alternative decisions on this history with mixed command coordinates. All five use the 881 source layout. No learner receives simulated fault flags for fitting.
