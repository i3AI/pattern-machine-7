# 010 · Can one learner's forecasts make a new prediction easier?

Experiment 009 rewarded checking every pair of lights. Instead of extending that search to groups of four, ask if a previously learned forecast can replace a set of observations. Under Guide §§3–5 and 7, a useful intermediate representation should reduce the work required to learn a new consequence. This is supervised transfer with a known compositional structure and a negative control.

## Experience

For each of 20 seeds 100–119, assign eight of ten binary lights to four disjoint hidden pairs at random. Each pair controls one gate. Its gate opens when the lights differ. A first learner receives ten lights followed by four observed gate outcomes for 4,096 examples. It never sees the wiring or later task. Freeze it. A second learner must predict whether the states of gates A and B will differ. In the control it must instead predict whether the two unused lights differ. Train on displays with an even number of lights on, sampled with replacement. Test on all 512 odd displays. Hold streams and initial weights fixed across downstream methods.

## Methods

Fully connected networks with 32 ReLU units and sigmoid outputs. Train with binary cross-entropy, Adam at 0.01 and batches of 16. Each online batch is predicted before updates. No replay. The first network has four outputs. Downstream networks each have one. Compare five inputs to the same downstream learner.

1. Ten raw lights.
2. 32 hidden activations from an untrained copy of the first network.
3. Its 32 trained hidden activations.
4. Four predicted gate probabilities.
5. The four actual gate states as an ideal reference, privileged at test time.

Standardize each feature from first-stage training inputs only. Pad to 32 dimensions with zeros. Effective parameter counts differ. Test after 64, 256, 1024, 4096, 5120 and 8192 examples. Compare 5120 raw examples to 1024 downstream examples plus 4096 source examples. This matches example counts only. Four observed outputs per source example and extra inference make this more expensive supervision. Count weights multiplied per forward pass, labels and parameters. Memory per learner is independent of stream length. The simulator materializes its finite input set for evaluation.

## Decision

Require forecasts to average ≥90% at 1024 downstream examples and beat raw and learned hidden states by ≥10 and ≥5 percentage points respectively, winning both comparisons in ≥16 runs. A claim of lower total example cost requires beating raw at 5120 by ≥5 points. Predict forecasts lose ≥20 points to raw on the unrelated task. If hidden features transfer as well, do not credit predictive compression specifically. If forecasts work only on aligned targets, replace the source labels with future observations before more depth. Report probability errors and failures. Do not infer autonomous discovery of useful questions.
