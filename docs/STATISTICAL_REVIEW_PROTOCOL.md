# Part 6 · Review amendment

Written after the [initial analysis](STATISTICAL_PROTOCOL.md) and before
the following checks. Preserve the original family, effect estimands and
published Part 5 outputs. No model selection, threshold changes or DS2 access.

1. Withhold the sign-flip test for the mechanically nondecreasing V recall
   contrast. Retain its slot as a non-rejecting input of one in Holm. Report
   no p-value for that contrast. Retain all eight interval denominators.
2. With seed 6042 run 2,000 independent simulations per scenario for 10, 17
   and 22 eligible people. Study the exact two-sided sign-flip rejection
   rate at .05 and coverage of the mean by the nominal 95% and 99.375%
   percentile intervals (1,999 fresh patient resamples per simulation).
   Include independent standard normal effects, symmetric effects with
   probabilities .1/.8/.1 on −1/0/1, centered Bernoulli(.1) and standard
   normal marginals with common correlation .20. Only the first two
   satisfy patient sign exchangeability. Also simulate a null family with
   seven Gaussian endpoints correlated .50 within each of ten independent
   people and one reserved slot. Report Monte Carlo error. No choice of
   procedure will be made from these results.
3. For each primary contrast inspect the maximum absolute mean change under
   deletion of one person and sign reversals. Keep eligible and nonzero
   counts separate. Do not remove any patient from the main analysis.
4. Verify original refit membership and summaries. For comparisons sharing
   fits, apply each patient bootstrap replicate to each complete training
   round. Give all three rounds equal weight. Report paired changes, a
   central 95% scenario range and within- and between-round variance on this
   finite mixture. This is a stress test with smaller training sets and
   overlapping fits. It cannot provide a full retraining confidence interval.
