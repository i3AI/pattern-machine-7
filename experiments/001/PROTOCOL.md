# 001 · Does a predictive bottleneck recover behavior across appearances?

Frozen before the first training run, 27 December 2026. This is a minimal test of one layer.

## World and information boundary

A cart has a visible 5×5 texture and a hidden response gain g in {1,2,3,4}. On a frictionless one-dimensional track, a signed impulse a moves it g × a cells in a fixed time from rest. Each trial shows a centered cart, a random unit probe (±1), and the resulting image. A fixture resets it to center and rest. The model predicts which of 17 sensor positions the cart's center will trigger after a second impulse (±1 or ±2). Both impulses are independently randomized. No gain, texture ID, displacement, segmentation, or equivalence labels enter training. The target is a dedicated position sensor. This deliberately supplies the relevance criterion. It does not test discovery of relevant questions. The first images are identical in distribution across gains in balanced evaluation.

## Comparison

Train once through 2,000 fresh batches of 64 independent trials. Score before updating. Same random inputs, initialization, optimizer, architecture and update count for two continuous tanh units versus two hard binary units with a straight-through gradient through tanh. The discrete code has four possible values by design. Only the code and query reach the decoder. Five paired seeds 0–4. No tuning on these runs.

Of 32 training textures each appears with three gains, reserving gain 1 + texture index modulo 4. Test on seen pairs, withheld pairs, and 16 entirely new textures. Every evaluation crosses the two probe and four query impulses. Also test fresh textures with the post-probe frame replaced by the first frame. Chance on fresh textures is 25% given the query. An analytical displacement reader gets 100% in this noiseless world. Report negative log likelihood in nats and accuracy. Track streaming accuracy over training.

## Primary tests and decisions

On new textures compare latent Euclidean distance from each anchor to (i) same gain, different texture and (ii) different gain, same texture. Hold probe fixed. Score 1 for closer to (i), 0.5 for ties. Separately test agreement across opposite probes and report code usage. Evaluate all matched triples.

For a first demonstration require ≥90% new-texture and withheld accuracy, ≥90% new-texture triplet score and ≤30% no-evidence accuracy in at least four of five seeds for the same model. Claim a practical compression advantage only if binary also leads continuous by ≥5 percentage points on mean new-texture accuracy and wins on at least four seeds. These thresholds guide decisions, not statistical significance.

If both succeed, try an unknown number of behaviors, varied starting positions and noise before adding layers. If neither succeeds, diagnose perceptual versus coding failure with a displacement oracle. If continuous alone succeeds, keep it as reference and test less brittle rate constraints. If accuracy succeeds but geometry fails, distinguish information available to the decoder from actual equivalence in the code. No conclusion here establishes recursion.
