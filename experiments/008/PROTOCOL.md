# 008 · Should the learner combine clues or choose one?

Experiment 007 gave a selector four lights. One light predicted the outcome when the question reliably identified its cart. A randomly assigned question instead required combining information from two lights. The direct neural predictor then won every comparison. We need to distinguish a failure of competition between clues from a need for more complex nonlinear representations.

## Design

Keep four binary lights with two unknown assignments to carts. Ask about A or B with equal probability. The answer comes from the named cart with probability 1, .75 or .5 in separate streams, otherwise from the other cart. A light off means equally likely travel of one or two spaces and on means three or four. The probability of using the other cart is hidden. Train on the same 12 displays as 007. Test on the four excluded displays and both questions. Report agreement and disagreement separately, restricting disagreement metrics to runs where a held-out display separates the two active lights. Also report an exhaustive all-display diagnostic with equal weight per display. Training and testing displays can induce different correlations between lights.

Use 24 new runs per reliability, seeds 50–73. Share assignments, questions, displays, probabilities used for random switching, starting neural weights and distance coin flips across settings. No external data. Predict before updating. At 128, 512 and 4096 examples measure mean total variation on withheld displays without updating from those tests.

## Comparisons

1. Select one light per question by cumulative log loss as in 007.
2. Maintain for each question a linear least-squares prediction of the four outcome indicators from the four signed lights plus intercept. Initialize the five by five Gram matrix to identity. Accumulate cross-products online and solve at evaluation. Clip negatives and normalize the four scores. This estimates additive effects without using cart labels, reliability or the identity of the two relevant lights.
3. Keep joint frequency counts for each of six pairs of lights, each question and each of four combinations. Choose the pair with lowest cumulative log loss. This allows nonlinear interactions but requires more data and storage.
4. Reuse the 16-hidden-unit direct neural predictor, learning rate and log floor from 007. No tuning.

Fixed budgets per stream. Count tables have add-one smoothing. With d lights, the single selector costs O(d) and pair counting O(d²) per trial. The additive predictor uses O(d²) storage and accumulation and a cubic solve at checkpoints. Only the count and neural methods are scored pre-update at every step. The additive learner uses sufficient statistics, no example storage. Compare data efficiency, not equal compute.

## Decision

Prefer the additive model as the reference for mixtures if it achieves ≤.10 final mean withheld error at both imperfect reliabilities, beats selection in at least 18/24 runs at each and loses at most .03 mean error to selection at full reliability. Keep a method within .02 as a practical tie. Compare disagreement cases and all-display errors before generalizing the result. If additive succeeds, test a genuine interaction that has no single-light signal. If it fails, check training correlations, coverage and whether the pair model succeeds before expanding the architecture. No claim about discovery of features from pixels.
