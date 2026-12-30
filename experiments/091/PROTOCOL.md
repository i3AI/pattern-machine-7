# 091 · Which two observations should memory keep?

GUIDE §§3,6,7,9,11. Unchanged four 089 streams including fair noise. Fresh seeds 1780–1799. The learner sees symbols at lags 0 through 31 inclusive. Candidate memory holds two distinct lags as a joint symbol. Use 8192 training observations then 4096 four-step test forecasts. Select on training origins 31 through 8183, with outcomes no later than 8191. Candidate score is sum of true outcome log probabilities before updates, using independent categorical counts with .5 per possible symbol for every lag-pair and horizon. Equal weighting across horizons. First lexicographic maximum. Freeze chosen lag pair and update its counts when test outcomes arrive. Exclude gap origins 8184–8191 from fitting. Compare:

- next-step choice
- choice by 1,2,8 steps (four withheld)
- choice by 1,2,4,8
- direct choice for four alone
- fixed latest two
- 089 eight-symbol smoothing on same included origins with same feedback delay.
All receive four-step training feedback to learn their final readout. Score four ticks into future. No hidden phase or word labels. Report selected lags, occupied rows, log loss, Brier and accuracy. A memory of two symbols still needs a buffer of 32 symbols for access. Batched exhaustive search stores or recomputes up to 496 tables per horizon; selected table at most K² rows per horizon. O(K³) counts per pair and quadratic search with maximum lag. No representation closure claim.

Require withheld multi-horizon choice to lower four-step loss ≥.01 vs next-only in ≥16/20 runs in at least two structured worlds, within .02 mean of direct four in all three. Compare included vs withheld. If direct wins, use separate lag choices as a reference. If two observations lose to short context, document candidate limitation. Null mean excess ≤.02 for selected models. Reject gains on one periodic stream as evidence of broad superiority. Close case after decision.
