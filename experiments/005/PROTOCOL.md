# 005 · Does pooling past outcomes help a learner express uncertainty?

Stage 1. Frozen before running. Experiment 004 showed that easier inputs did not reliably fix uncertainty. Test a change to learning with the raw pictures.

## Comparison

Reuse 003's unmodified two-number network, random camera, balanced paint–movement sampling, 25% missing first pictures and original 17 positions. Ten fresh seeds 10 through 19. Each pair shares initial weights, stream order and all 2,000 batches of 64. Hold out 16 paint patterns per seed. Test all combinations as in 003. The first 32 patterns are for training. Score before learning.

The baseline learns from the one position where each cart landed. The intervention changes only the target for trials missing the first picture. For each of the four second commands keep running counts over all 17 possible positions observed on previous missing trials, initialized with a half count per position. Train on the corresponding normalized frequencies. Update the table after the batch, including no test data. Verify that the first batch uses uniform targets and that the two conditions share the stream. No change to inference.

This assumes that all ambiguous examples for the same command can pool evidence. It is correct by construction here. Supplying this grouping prevents any claim that the network discovered it. Four by 17 counts take fixed space independent of lifetime. The table would not scale to arbitrary questions without an approximation.

## Decisions

Require the original joint criteria in at least 8 of 10 fresh runs. Each pass needs at least 95% complete accuracy and mean probability mass to move (total variation distance) at most 5% on complete and 10% on missing trials. Require lower missing error than baseline in at least eight paired runs, with no more than one percentage point decrease in average complete accuracy, to retain pooling as a reference. Report all seeds, mean paired differences, failures and the correct 25% masked accuracy. If it works, test whether the grouping survives when a visible cue changes the conditional probabilities. If it fails, compare simple stabilization methods before adding architecture.
