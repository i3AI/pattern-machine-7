# 007 · Can the learner discover which experiences belong together?

**Research brief · ready to run · Stage 1**

Experiments 005 and 006 provide the two endpoints. Pooling within a known class improves estimates. Pooling across classes erases useful distinctions. The open question is whether prediction can select the grouping without being told which input matters.

## Change the question while holding experience fixed

Use two independent simulated carts per incomplete observation. Each has a short or long travel range and an independent paint cue. Supply four shuffled binary indicators, two for the travel ranges and two independent distractors. Each has the same frequency. Never supply a cue-to-cart lookup to the learned methods. Sample a question asking for cart A or B. Within each cart's range the true distance is uniform over two outcomes. Because the two questions are evaluated on identical observations, the relevant grouping must reverse for some pairs.

## Compare

Train a direct predictor, an unconditional frequency table, a learner choosing among four candidate one-indicator partitions per question using earlier predictive log losses, and a reference with the true indicator supplied. Share streams. The selector learns relevance within a restricted family. It does not discover arbitrary features. Add a random question-label control. Cap probability floors consistently. Score before updating. Record the running winner, log loss, distance to the true distribution and update cost.

Use 20 fresh seeds 30–49, 4,096 observations per stream. Hold out the four bit patterns 0000, 0111, 1000 and 1111 during training. Randomize the physical assignment to indicator indices per seed. Confirm each candidate cue retains both values and every pair of cues admits all four combinations in training. Freeze before testing all held-out inputs under both questions. Use independent Laplace-smoothed counts. No updates on test answers.

## Decision

Require correct cue choice for both questions, mean held-out total variation distance ≤0.10 for each question and lower error than unconditional pooling in at least 16 of 20 runs. Compare against the direct predictor at equal experience. With randomized question labels the assigned question must carry no information. A passing selector demonstrates discovery among supplied features. If the direct predictor ties it, keep that simpler reference. If the selector fails, check identifiability and sample efficiency before increasing model complexity. Storage scales linearly with questions × cues × outcomes, independent of lifetime. This test precedes any hierarchy.

Implementation choices fixed before training. The direct neural predictor receives a vector of four signs and a two-value question indicator, has one 16-unit ReLU hidden layer and four softmax outputs, and uses online SGD with learning rate 0.05 divided by the square root of (1 + step / 512). Use add-one smoothing in every count table, a 1e−12 log floor, and independent uniform random questions for the shuffled control. For that control score against the mixture of the two true distributions. A randomly assigned question can carry no information by design even though the input indicators still do. Apply the 16/20 criterion jointly to the selector on the unshuffled task. Treat a paired mean held-out error difference within two percentage points as a practical tie.
