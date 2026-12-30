# 009 · Can a learner discover a relationship when neither clue is useful by itself?

Stage 1. Written before training. The 008 task was additive by construction. Replace the mixture with a genuine interaction while retaining a single-light positive control. The guide requires testing whether a model can preserve the distinction needed to answer a question, even when individual features have no predictive power.

## World and split

Six binary lights, two named carts. Each cart uses a different pair of lights assigned by a random permutation. Two lights are irrelevant. In the relationship task, matching lights mean a short movement, one or two spaces, and different lights mean a long movement, three or four. Within each pair of distances probability is uniform. The name always identifies the cart. In the control task only the first light of each assigned pair determines short versus long. A learner sees light states, cart name and previous answers, never the assignments.

Train on all displays with an even number of active lights, test on those with an odd number. Each split has 32 patterns. Every assignment of any five or fewer lights is equally frequent across each split, so the correct pair cannot be inferred from single-light correlations. Four possibilities for each individual pair remain in both sets. Balance pertains to the population. Actual training samples are drawn uniformly with replacement.

## Comparisons

Twenty independent seeds 80–99. For each seed use the same examples, assignments, questions, starting weights and within-range random choices across control and interaction. Train once through 4,096 labeled examples. Evaluate after 128, 512 and 4,096 on 32 unseen displays × both questions, without test updates.

- Select one light or select one pair by cumulative predictive log loss, with one initial count per outcome as in 008. Compare six single features and 15 pairs respectively.
- Additive regression on six signs and an intercept. Compare with the same regression including 15 pairwise sign products. Use a separate matrix for each question, identity regularization, clipped nonnegative scores and probability normalization.
- A neural network with eight inputs, one layer of 16 ReLU units and four softmax outputs. Use 007's learning schedule. All models see the same information. Only the interaction regression explicitly receives product features, computed from that information.

Report mean total variation error, per-run errors, whether the pair selector picks both true pairs, and sample efficiency. The statistical models use fixed online sufficient statistics. Selection costs O(d²) work for d lights and a bounded outcome alphabet. Storing full second-order regression statistics on all pair products uses O(d⁴) memory and the checkpoint solve is O(d⁶). This is a diagnostic ceiling, unsuitable for large inputs.

## Decisions

Require a final mean error ≤10% for a working predictor. Require pair selection to recover both pairs and meet that error individually in at least 16/20 runs. Expect additive and one-light error ≥40% on the relationship and ≤10% on the control. If the neural network solves both without engineered products, prefer it for the next transfer test. If explicit pairs alone work, ask whether a learned intermediate representation can replace enumeration. Compare a reused intermediate with a matched network trained from scratch before claiming hierarchy. Record actual predictions for every predictor.
