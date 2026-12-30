# 004 · Where does prediction break down?

Stage 1. Frozen before running. The learner in 003 had to extract motion and learn when to discard irrelevant pixels, then encode and decode its answer. Here we simplify those jobs independently.

## Design

Repeat 003 on exactly its five data streams, network initializations, optimizer and budgets. Test the continuous two-number and three-bit models. Exclude two bits because the four available messages cannot exactly represent the five required distributions. Use four input conditions for each model, reusing 003 only after reproducing its raw scores.

1. Raw pictures and an explicit missing flag as before.
2. On missing trials blank the remaining image too. With no reference it carries no information about distance. The first command remains.
3. On complete trials replace the images by a single signed displacement divided by four in the first input coordinate. Compute it by aligning the two pictures, never from the hidden label. Check that the sign and magnitude are correct. Leave missing trials untouched.
4. Apply both simplifications. In all conditions preserve the flag and both commands. No changes to the decoder.

## Decision

Repeat 003's three criteria in the same run. Require ≥95% complete accuracy, ≤0.05 complete mean total variation distance and ≤0.10 missing mean distance. Four passing seeds out of five constitute reliability. Compare effects of each input change with the other input held fixed. Record changes in successful runs and distances. These are diagnostic interventions on the training task. They do not prove what an existing network learned internally.

If blanking alone rescues continuous forecasts, investigate how to learn to ignore uninformative evidence. If supplying displacement alone rescues a model, study the visual front end. If both together still fail, prioritize the optimization and representation of uncertainty before more perception work. The analytical five-message reference gets 100% on complete pictures and zero distance in both conditions. A specific scalar encoding may itself affect optimization.

No replay. Work per trial is constant in experience length. The optional image alignment adds 13 small dot products per trial. This diagnostic supplies a relationship we ultimately want a network to discover.
