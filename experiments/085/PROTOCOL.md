# 085 · Share a rule or protect different memories?

GUIDE §§3,5,6,7,11. Fresh 084 streams seeds 1660–1679, same splits, schedule, noise, initialization, local tables and online evaluation. Shared world repeats 084. Reversal world uses equality for Q in the middle and difference for P on both sides. Null random central lamp. No sign, property identity as correct, switch time or rule given. All methods operate on the same local messages. Compare:

1. Both tables updated on each training tick as in 084.
2. Protected: update each table in proportion to its posterior probability of explaining that answer, before switching prior.
3. Shared: one four-row table. Update each of the two proposed entries in proportion to the posterior above, summing if identical.
4. Recent: both tables updated, multiply all prior central observations by .98 each training tick before adding (retain .5 pseudocount).
5. Given mismatch of probabilities with adaptive weights from 084, intentionally wrong relation on Q reversal.
6. Informed alternatives: likelihood weighting of four possibilities, difference or equality on P or Q, uniform .01 mixing with prior. Supplied family ceiling comparison.

First five weight pairs independently per 084. Count 128 local counts once, then 16 counts + one free weight per two-table method, 8+1 shared, 1 or 3 independent weights for supplied rules. Constant per tick, no replay. Compare first 32 encountered predictions and late 64 held-out probes per phase, probability loss, accuracy and branch weight. Demand sharing lowers early mean loss by ≥.15 bits over both-updated at first switch in ≥16/20 shared worlds without >.05 late loss penalty. Expect reversal cost ≥.15 early loss above protected at first switch in ≥16/20 reversals. Call protection useful only if it beats both-updated on early return by ≥.10 bits and within .05 late loss in ≥16/20 for both structured worlds. Include null average accuracy and loss. No claims of discovery from informed baselines. Close comparison.
