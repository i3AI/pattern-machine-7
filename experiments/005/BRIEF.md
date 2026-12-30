# Experiment 005 · Should a learner remember the odds when the evidence is incomplete?

**Decision record.** This is a retrospective explanation of the choice after Experiment 004. The original [protocol](PROTOCOL.md) contains the rules frozen before training. The [report](report.html) separates those rules from the measured results.

## What 004 established

The network predicted the right position on all complete examples when we supplied exact movement. That remained true when we also removed the useless remaining picture on incomplete examples. Yet the same change took the two-number network from five passes to zero. The average error on incomplete examples increased from 6.80% to 15.96%. All five failed that part. In runs 1 and 3 the network also assigned too little probability to correct answers on complete trials, even though they remained its top choices.

Removing the extra image changed input diversity and training dynamics. These data cannot identify the cause. One plausible explanation is that the learner adjusts too strongly toward each new outcome even when that outcome is just one of several possibilities.

## Why this matters for the project

The guide asks a predictive layer to retain all distinctions needed for the next prediction, including uncertainty (§§1, 3, 7 and 9). A learner that turns four possibilities into a single confident answer passes misleading information to the next layer. Before building a hierarchy, establish that a small layer can switch between confident and uncertain predictions on the same stream.

## Candidate next steps, in order

1. **Change what the example teaches.** Accumulate past outcomes of equivalent incomplete observations and use their frequencies as the target. Keep the network and images fixed. This directly tests whether a better estimate of the distribution is useful.
2. **Change the update rule.** Reduce the step size or average recent weights. This tests a simpler explanation, unstable updates, but changes learning on complete examples as well.
3. **Change the representation.** Compare a learned categorical message to explicit movement states and an unknown state. This changes capacity and optimization together. Defer it until we understand the continuous baseline.

## The chosen test

After the cart resets to position 8, a double push to the right gives four possible positions, 10, 12, 14 and 16. The first picture is sometimes missing. For those trials, the remaining picture cannot distinguish the four distances. Suppose the latest cart landed on 14.

- **Individual outcome.** Use 14 as the training answer.
- **Past frequencies.** Use the share of earlier incomplete trials that ended at each position after the same command. Only after training on this batch add its observed results to the counts.

Both methods use the same raw images, commands and correct answers. Only incomplete examples change their training targets. Neither method can consult a table at test time. The frequency method uses 68 extra counters during training and assumes we know which examples are equivalent. This assumption is deliberately generous.

## What would change our direction?

Across ten fresh paired runs, require at least eight joint passes and at least eight improvements in missing-picture error, while losing no more than one percentage point of average complete accuracy. Each pass requires at least 95% complete accuracy and no more than 5% and 10% total variation error for complete and incomplete examples respectively. Total variation is the share of predicted probability that must be reassigned to match the correct odds.

Success justifies keeping frequencies as a comparison for a known grouping. Then test a world where combining every incomplete case gives the wrong odds. Failure favors testing optimizer stability. Neither result establishes that the network discovers equivalent experiences on its own.
