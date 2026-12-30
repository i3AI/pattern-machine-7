# 006 · When does averaging erase useful information?

Stage 1. Written before running. In 005, all incomplete observations for a given command had the same four possible answers. Now a visible indicator distinguishes carts that move 1 or 2 spaces from carts that move 3 or 4. The two possibilities within a group are equally likely.

## Test

On incomplete examples only, supply the indicator as a signed input replacing the constant missing flag (−1 short, +1 long, 0 complete). This is an explicitly supplied cue. The learner never receives the exact movement on incomplete trials. The two pictures, training distribution, network, optimizer and evaluation match 005. Share ten new streams, seeds 20–29, across three methods. Use 2,000 online updates of 64 examples each. Evaluate all 16 unfamiliar paint patterns at all 13 camera positions, with all commands and all four gains.

1. Train on individual observed outcomes.
2. Pool all earlier incomplete outcomes for each second command, ignoring the cue.
3. Pool earlier incomplete outcomes separately for each second command and cue.

Initialize counts with 0.5 per sensor as in 005. Update after predicting and training. Count storage doubles from 68 to 136 entries for the conditional method. No inference table or replay. This is feasible for the small supplied cue set only.

## Decisions

On complete trials require at least 95% accuracy and mean total variation distance no greater than 5%. On incomplete trials require at most 10% distance to the ideal distribution assigning half the probability to each compatible position. An implementation check requires 50% maximum top-answer accuracy, since pairs of true responses yield identical inputs in the exhaustive test. Chance across all four outcomes is 25%. Record all seeds.

Predict that ignoring the cue produces at least 35% mean incomplete error, while conditional pooling reduces it in at least eight pairs. To prefer conditional pooling over single observations, require at least eight joint passes, lower incomplete error in at least eight pairs and no more than one point loss in average complete accuracy. If the cue is ignored even with correct targets, diagnose the representation. If supplied grouping succeeds, move to discovery of groupings. The study ends at this comparison because the following phase changes from supplying to learning groups.
