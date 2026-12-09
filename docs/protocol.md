# P5 protocol - Medicare Part D prescription fraud

**Working title:** Excluded Is Not Fraudulent: Leakage-Free, Label-Noise-Aware Deep Learning
for Medicare Prescription Fraud
**Status:** draft for author approval (2026-11-17). Written before any model is trained.

## Question
When exclusion-list labels are made time-correct, how well can deep tabular models and
gradient boosting flag Part D prescribers who are *later* excluded, and how much did the
earlier, leakage-prone design overstate performance?

## Data
- CMS Medicare Part D Prescribers - by Provider, data years 2019-2022 (one row per NPI per year,
  84 columns; 2022 = 1,332,309 prescribers, 738 MB). 2019-2021 to download next.
- OIG LEIE `UPDATED.csv`, snapshot 2026-11-17 (84,224 rows; 9,023 with an NPI).
- Later, if needed: OIG monthly reinstatement files (LEIE drops reinstated people).

## Pilot facts (2022 file, computed 2026-11-17)
- 761 of 2022 prescribers appear in LEIE.
- 57 were excluded *before* 2023: using them as labels leaks the outcome into the features year.
- 311 were excluded in 2023-2024 (the honest prediction target); 393 in 2025+.
- Top exclusion types among future exclusions: 1128(b)(4) license revocation 305,
  1128(a)(1) program-related crime 204, 1128(a)(4) controlled-substance felony 97,
  1128(a)(3) health-care-fraud felony 48. Most are **not** fraud convictions: this is the label-noise problem.

## Labels
- Positive for feature year Y: NPI excluded between Y+1-01-01 and Y+2-12-31.
- Excluded on or before Y-12-31: dropped from year Y (only used in the "naive" design below).
- Label families reported separately: fraud-related (1128a1, a3, b1, b7), controlled-substance
  (a4, b3), licence-related (b4), other.

## Designs compared
- **A. Naive (prior-work style):** label = ever in LEIE; random 80/20 split within one year.
- **B. Time-correct:** train 2019-2020, validate 2021, test 2022 (24-month future window complete by 2024-12-31).
- Inflation = metric(A) - metric(B), with bootstrap CIs. This is a headline result.

## Features
- Claims, 30-day fills, cost, day supply, beneficiaries; brand/generic/other splits; opioid,
  long-acting opioid, antibiotic, antipsychotic (65+) rates; beneficiary age, sex, race mix,
  dual-eligibility, average risk score; prescriber type, state, rurality (RUCA).
- Peer-normalised versions: z-score within prescriber type x year.
- Never used as features: names, street address, NPI.

## Models (5 seeds each)
1. Logistic regression (L2)  2. LightGBM  3. MLP  4. ResNet-MLP  5. FT-Transformer (small)
6. Best deep model trained with non-negative PU loss (nnPU), treating unlabeled as unlabeled.

## Metrics
- Primary: AUPRC (prevalence is about 0.02%). Also AUROC.
- Investigator workload: precision and recall at top-k (k = 100, 500, 1,000) - "if auditors check the top 500, how many are real?"
- Calibration: ECE, Brier, reliability diagram.
- 95% CIs by 1,000 bootstrap resamples; paired bootstrap for model differences.

## Fairness and harm checks
- Share of top-k flags by state, rurality and prescriber type vs base share, to show whether
  the model would concentrate audits unfairly (e.g., on rural or minority-serving prescribers).

## Ethics
- Public, patient-de-identified data. No flagged individual is ever named in the paper, code
  outputs or figures; only aggregates are reported.

## Amendments (2026-11-17, after pipeline check, before the full grid)
Seen at this point: seed-0 LightGBM and MLP results only. Each change is reported in the paper.
1. **Entity-disjoint validation.** Overlapping 24-month windows made 113 of 257 validation (2021)
   positives the same prescribers as 2020 training positives, so validation AUPRC (0.028) was
   about 13x test (0.0021) and early stopping favoured memorising individuals. Fix: drop from
   validation every NPI that is positive in any training year. Test (2022) has no overlap with
   training positives and stays complete.
2. **Test sensitivity analysis.** Also report test metrics excluding NPIs that were validation positives.
3. **Lift added as a headline metric** (AUPRC / prevalence), because raw AUPRC is not comparable
   between designs A and B, whose prevalences differ (0.057% vs 0.023%).
4. **Trajectory feature set (secondary).** Year-over-year change features (difference and ratio vs
   the prior year for volume, cost and opioid/antipsychotic measures, plus a new-prescriber flag),
   needing DY2018 for 2019 rows. Reported as a separate "base + trajectory" arm for LightGBM and
   ResNet-MLP in design B; the base feature set stays the primary analysis.
5. **Design A model selection** uses a stratified holdout from its own training portion, mirroring design B.
6. Number not used (numbering slip on 2026-11-17; no change was made under this number).
7. **One LightGBM selection rule for all designs.** Early stopping on validation AUPRC with about 150
   positives stopped design B at 5 trees while design A was forced to 100, which would bias the A-vs-B
   comparison. All designs now early-stop on validation AUROC with a minimum of 100 trees.
8. **Deep models** train on a negative subsample (250k; FT-Transformer 100k) with importance
   weights; evaluation always uses the full year. FT-Transformer reduced to 1 layer for CPU.

9. **Second dataset (2026-11-18, before any Part B data is seen).** CMS Medicare Physician & Other
   Practitioners - by Provider (Part B), DY2018-2022, labelled with the same LEIE rules and run through
   designs A, B and Btraj with the same models and selection rules. Reported as a replication of the main
   findings (inflation A - B, trajectory gain, exclusion-type breakdown), not as a new model search.
10. **Deep-model training recipe (2026-11-18, after the first grid's deep results were seen).** FT-Transformer
   performed at chance (design B test AUROC 0.50; A 0.56). Diagnosis: uniform mini-batches of 1,024 held about
   5 positives, and importance weighting left positives at about 0.02% of the loss, so the networks spent their
   steps fitting the base rate (constant logits). Fix, applied to every deep model (MLP, ResNet-MLP,
   FT-Transformer) so the comparison stays fair: class-balanced mini-batches (half positives drawn with
   replacement, half negatives), unweighted BCE, a prior-shift correction of the logits back to the training
   prevalence (so calibration metrics stay meaningful), validation every epoch, and early stopping on validation
   AUROC (the same rule as LightGBM, amendment 7). Epoch caps, batch size, learning rate and negative subsample
   sizes are unchanged. One epoch is one pass over the negative subsample, so a balanced epoch has twice the
   gradient steps of a uniform one (half of each batch is negatives); early stopping usually ends runs sooner. nnPU keeps its own
   risk estimator. The first-grid deep results are kept and reported in the supplement as "uniform batches".
11. **nnPU check (2026-11-18, after the second grid's nnPU results were seen).** nnPU stayed near chance
   (design B test AUROC 0.53) and its prior-sensitivity runs were nearly identical. A code check found no
   sampling or prior bug: each step already drew 128 positives (with replacement) and 1,024 unlabelled rows,
   the class prior was applied (0.5x to 5x of the training positive rate), and early stopping already used
   validation AUROC (an old log label called it AUPRC). The sensitivity runs look alike because a prior of at
   most 0.3% makes the positive terms tiny. A balanced P/U variant gave the same result in a smoke test
   (test AUROC 0.56). Conclusion: the nnPU risk estimator fits this label poorly; nnPU is kept, unchanged, as a
   reported negative baseline (uniform P/U batches, as run).

12. **Revision after internal peer review (2026-11-18, after all Part D v2 results and three internal reviews
   were seen).** All items are post hoc and are labelled as such in the paper; the v2 results stay in the supplement.
   a. *Bootstrap.* Per-seed independent resampling, averaged across seeds, made CIs too narrow, and paired tests
      used seed 0 only. Replaced by one shared set of row-level Poisson(1) weights per replicate (keyed by row, common
      to all seeds, models and designs); the seed-mean metric is computed per replicate; paired differences use the
      same weights and all seeds. Holm correction over the confirmatory family: A minus B for each model, and
      LightGBM minus each other model in B. Btraj and every analysis added here are exploratory.
   b. *Equal tuning budget.* LightGBM, MLP, ResNet-MLP and FT-Transformer each get 6 random configurations from a
      search space written before the search, chosen on design B seed-0 validation AUROC. Deep models use LayerNorm in
      place of BatchNorm (class-balanced batches distort BatchNorm running statistics) and validate every quarter
      epoch on all validation positives plus a fixed 200,000-negative subsample. Logistic regression keeps its C grid.
      Chosen configurations run with 5 seeds in A, B and Btraj (LightGBM, ResNet-MLP); nnPU reruns on the tuned best
      deep backbone.
      Fixed before the search (2026-11-18): the validation subsample is 50,000 negatives (AUROC variance here comes
      from the 144 validation positives, and FT spent over half its time validating), and patience is 8 quarter-epoch
      checks (2 epochs) for every deep family.
   c. *Part B.* The v2 Part B grid was stopped part-way and its runs archived without being reviewed. Part B runs
      once, with the configurations chosen on Part D, unchanged.
      Part B also runs the release-aligned design and the two prior-work designs (FAU random and NPI-grouped split;
      LightGBM) as replications of items d and e (added 2026-11-18, before any Part B v3 result exists). Part B logistic
      regression runs last in the queue because of its run time.
   d. *Prior-work designs.* A faithful reproduction of the Florida Atlantic University label and split rule (taken
      from the full texts), with a random split and with an NPI-grouped split (LightGBM), to separate the effects of
      label rule, split and prior-exclusion removal. Design A is renamed "single-year, ever-excluded".
   e. *Release-aligned labels.* For feature year Y, positive if excluded within 24 months after the public release
      of the data-year-Y file; prescribers excluded before that release are dropped. Tests usefulness at the time the
      data become available.
   d/e details (fixed 2026-11-18 from lit_facts.md, before any of these designs was run): FAU rule = positives are
      types (a)(1), (a)(2), (a)(3), (b)(4), (b)(7), (c)(3)(G)(i), (c)(3)(G)(ii); a provider-year is positive if the data
      year is before the exclusion end year (start + minimum period: 5 years for (a); 10 years / permanent for
      (c)(3)(G)(i)/(ii); 0 for (b)(4) and (b)(7), which have no fixed minimum - our assumption; capped by a waiver
      date; rounded to the nearest year); already-excluded providers stay in; other exclusion types stay negative;
      2019-2022 pooled; stratified 80/20 row split (or NPI-grouped). Release dates are not published exactly; R_Y is
      taken as 1 July of the release year in the CMS file name (DY2019 RY21, DY2020 RY22, DY2021 RY23, DY2022 RY24).
   f. *Simple baselines.* Specialty-by-state training exclusion rate, total claims, opioid-rate peer z-score, and
      year-over-year claim drop.
   g. *Ablation.* LightGBM without state and without beneficiary race and ethnicity shares (B and Btraj).
   h. *Extra reporting.* Calibration-in-the-large, recalibration intercept and slope, Brier skill score, observed
      rate in the top 500; group-wise recall, precision and false-positive rate at the top 500; recall by exclusion
      year (Y+1 vs Y+2); an exclusion-type table with alternative family groupings ((a) vs (b); FAU-style fraud set);
      LEIE NPI coverage by year and type, and a name-plus-state linkage estimate of positives missing an NPI
      (aggregates only).
   i. *Metrics.* The primary metric stays AUPRC (with lift), as in the protocol; AUROC is secondary.

## Reporting
TRIPOD+AI checklist; code and configs released; data via download script (not redistributed).

## Target
Preprint SSRN + arXiv -> Journal of Big Data (fallback: Expert Systems with Applications).
