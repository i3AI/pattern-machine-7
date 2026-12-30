# 002 · Does the learner need both images to predict motion?

Written before training. Stage 1 of the guide. The strongest alternative explanation for 001 is that reading the final position suffices.

## Task

Reuse the 001 trials, textures, split, push labels, 17 targets, optimizer, continuous two-number code and seeds 0–4. A cart moves 1, 2, 3 or 4 cells when pushed once. It resets to position 8 before a second push of −2, −1, +1 or +2. Predict the final sensor. During the first push only, the camera's 13 columns wrap around. Shift both images by the same uniformly sampled number of columns. Now each image alone has exactly the same distribution for each hidden response on new patterns.

## Conditions and prediction

- Fixed start, two images. Reproduce the 001 continuous reference.
- Fixed start, last image. Zero the first image in training and evaluation. Predict a near tie with the reference.
- Random start, last image. Same removal. Exactly 25% on the complete balanced test is mandatory. Any deviation invalidates the comparison.
- Random start, two images. A plain fully connected network must learn a relationship between observations.
- Random start, alignment. Replace the pixels by 13 scores, one per circular shift, padded to the same width. Each is the fraction of total squared brightness matched by the dot product after shifting. This supplies a translation comparison, without supplying the correct shift. A perfect shift reader is an analytical ceiling. This control tests how much work is done by the representation.

## Measurements and decisions

All five variants use identical trainable dimensions, initialization, examples and 2,000 updates of 64 trials per seed. Use a separate random stream for camera shifts. Evaluate all 16 new textures × four responses × two first pushes × four second pushes × all possible camera shifts (one for centered, 13 for randomized). Report per-seed accuracy, log loss, each shift's accuracy and the share of correct answers for each response. An additional diagnostic counts trials correct at every shift. There is no tuning.

Call the shortcut sufficient if last-only centered accuracy reaches 90% in four seeds or more. Call a two-image variant reliable if accuracy reaches 90% and every response reaches 80% in at least four seeds. Prefer raw images if reliable. If only alignment succeeds, test how to learn the comparison. If neither succeeds, diagnose the decoder with exact displacement. Never infer that 001 used the shortcut solely because another model can. Keep uncertainty as a separate next problem.

The network has fixed memory and work per trial, independent of stream length. Computing all circular dot products costs extra work proportional to rows × columns squared. It is a diagnostic, not a general visual front end.
