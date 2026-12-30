# 003 · Can the same network predict motion and recognize missing evidence?

Stage 1. Frozen before training. We ask whether a compact message can preserve both a movement rule and the absence of evidence.

## Task and controls

Use the random camera from 002. Train on all 32 paint patterns crossed with all four gains equally in expectation, to prevent paint predicting the missing rule. Test all 16 new patterns × four rules × two first commands × four second commands × 13 camera offsets in both conditions. On 25% of training trials, blank the first picture and give the encoder an explicit missing flag. The decoder gets only the message and second command. Without the first picture every movement is equally likely, even given the second picture. No labels for gain, probabilities or missing status reach the decoder.

Compare two continuous numbers, two hard bits and three hard bits. Initialize shared dimensions identically. Use five paired seeds 0–4, 2,000 batches of 64 with the 001 optimizer and surrogate gradient, no replay. The extra bit adds 97 parameters. Record each seed separately. Check that masked accuracy is 25% and report mean log loss, average probability on the most likely position and mean total variation distance (half the sum of absolute differences between predicted probabilities and the correct distribution) for each condition.

## Expected result and limit

Four different certain answers and one uniform answer require five distinct messages for a fixed second command. Two bits allow four. Three bits allow eight. A continuous code has no fixed bit limit. An oracle that reads displacement and detects absence can send five messages with three bits. This counting argument concerns exact forecasts, not how close a four-message approximation can get. Extra capacity might still fail to train.

Success in a run requires at least 95% accuracy with both pictures, mean distance from the ideal distribution ≤0.05 with pictures and ≤0.10 with a missing picture. Require four successful runs out of five for reliability. If continuous succeeds, retain it as reference. If three bits fail despite sufficient theoretical capacity, separate learning the visual comparison from learning the code before increasing depth. If all fail, test training stability with a known displacement input. No conclusion about unseen forms of uncertainty.

The additional flag and one extra hidden unit cost constant memory and time per example. No state grows with the stream. The network is updated once per batch. Generalizing beyond a small fixed set of possible outcomes remains open.
