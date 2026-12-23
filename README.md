🇬🇧 English · 🇵🇱 [Wersja polska](README.pl.md)

# Credit Scoring Model — Excel Scorecard (WoE/IV + MLE Logistic Regression)

> An end-to-end credit scoring pipeline built **from scratch in Excel**: manual WoE/IV binning,
> logistic regression estimated by maximum likelihood (MLE) via Solver, scorecard scaling,
> and a full validation suite (AUC, KS, Gini, PSI).
>
> **Current version: v2.** Section 6 describes what I found wrong in v1 and how I fixed it.

---

## 1. Objective

Build an interpretable scorecard that estimates the probability of default (PD) from loan
application data, together with a validation suite consistent with credit risk modelling practice.

The project deliberately **avoids ML libraries** — every step (binning, WoE, IV, likelihood
function, ROC, KS, PSI) is computed explicitly in the sheet, to demonstrate understanding of the
mechanics rather than a single `sklearn` call.

## 2. Data

- **Source:** *German Credit* dataset (`credit-g`) from OpenML, fetched in Python via
  `sklearn.datasets.fetch_openml("credit-g", version=1)`.
- **Size:** 1,000 observations, 20 explanatory features + `class` target.
- **Target encoding:** `good → 0`, `bad → 1`, so **the modelled event (1) is default**.
  This drives the WoE direction (`WoE = ln(GoodDist / BadDist)` → higher WoE = lower risk).
- **Ingestion pipeline:** the [`fetch_data.py`](scripts/fetch_data.py) script downloads the data,
  recodes the target and writes the raw file → the CSV is imported into Excel. The raw pull is
  included in this repo as [`credit_data.csv`](data/credit_data.csv) (1,000 × 21, no missing values).
- **Train/test split (700 / 300):** performed manually in Excel — a helper random column was added
  across all 1,000 rows, the rows were sorted by that column, then split into the first 700 (train)
  and remaining 300 (test). This reshuffles the records relative to the original CSV order, which is
  why the `Dev_sample` ordering differs from the source file.
- The two sets are **disjoint** — training and test share no records (no data leakage).

```python
# fetch_data.py (excerpt)
data = fetch_openml("credit-g", version=1, as_frame=True)
df = data.frame.copy()
df['class'] = df['class'].map({'good': 0, 'bad': 1})
df.to_csv("credit_data.csv", index=False)
```

> Methodological note: WoE/IV tables are derived **only on the training sample**
> (`Dev_sample` sheet = 700 development records) and then *applied* to the test sample.
> No information from the test set enters the binning.

## 3. Workbook structure (sheets)

| Sheet | Contents |
|---|---|
| `Dev_sample` | Raw development sample (700 rows) — basis for WoE/IV derivation |
| `Binning_WOE_IV` | Manual binning: Good/Bad, GoodDist/BadDist, **WOE**, IV per bin, IV total; category-to-bin lookup tables |
| `credit_amount test` | χ² homogeneity test, Cramér's V and Cochran–Armitage trend test behind the `credit_amount` binning decision |
| `TRAIN_DATA` | 700 training rows: raw features → WoE → logit → PD → points → score → decision |
| `TEST_DATA` | 300 test rows, same scoring pipeline |
| `TRAIN_AUC` / `TEST_AUC` | ROC curve points (TPR/FPR, computed by formula over unique PD thresholds) and AUC via the trapezoidal rule |
| `TRAIN_SUMMARY` / `TEST_SUMMARY` | β coefficients, log-likelihood, AUC, KS, Gini, PD statistics |
| `TRAIN_Histogram` / `TEST_Histogram` | Score distribution by 20-point band, observed bad rate and decision per band |
| `SCORECARD_SCALING` | Scaling parameters: PDO, Base score, Odds, Factor, Offset |
| `POINTS_TABLE` | Scorecard points per variable/bin |
| `PSI` | Population Stability Index (train vs test) by score band |
| `Summary` | Decision policy (cut-offs), counts and average PD per bucket |
| `Documentation` | Bilingual (EN/PL) binning & variable-selection methodology notes |

## 4. Methodology

1. **Binning + WoE/IV.** Variables grouped into bins; per bin:
   `WoE = ln(GoodDist / BadDist)`, `IV_bin = (GoodDist − BadDist) · WoE`, `IV_total = Σ IV_bin`.
   Numeric variables start from percentile-based cut points rounded to business-friendly values;
   bins are merged where they do not differ statistically, so that WoE is monotonic.
   For `credit_amount` the merge was backed by a χ² homogeneity test (details in section 6).
2. **Variable selection.** Inclusion threshold IV ≥ 0.02, with two overrides:
   - `foreign_worker` (IV ≈ 0.046) rejected — ~97% of its IV comes from a cell of 27 customers
     (3 of them bad), so the signal is unstable;
   - `personal_status` (IV ≈ 0.041) rejected — it encodes sex together with marital status,
     a sensitive characteristic that should not drive credit decisions.

   **Final model: 11 of 20 features** — `duration`, `credit_amount`, `age`, `checking_status`,
   `credit_history`, `purpose`, `savings_status`, `employment`, `property_magnitude`,
   `other_payment_plans`, `housing`.
3. **Logistic regression (MLE).** Linear model on the WoE variables; parameters β0…β11 obtained
   by **maximising the log-likelihood in Solver** (11 predictors + intercept).
   The Solver solution was cross-checked against an independent Newton–Raphson fit in Python
   (coefficients agree to < 0.0001).
4. **Scorecard scaling.** `Factor = PDO / ln(2)`, `Offset = Base − Factor · ln(Odds)`.
   Parameters: **PDO = 30, Base score = 600, Odds = 20:1**, hence Factor ≈ 43.28, Offset ≈ 470.34.
   Interpretation: at a score of 600 the good:bad odds are 20:1; every 30 points doubles the odds.
   Points follow the standard convention — **positive points = lower risk**:
   `points_bin = −Factor · β · WoE`, `Score = Offset − Factor · β0 + Σ points`.
5. **Decision policy:** Reject `< 500` · Manual review `500–579` · Accept `≥ 580`.
   The cut-offs were set where the observed bad rate on the training sample crosses ~30% and ~10%.

## 5. Results (verified)

| Metric | Train (700) | Test (300) |
|---|---|---|
| **AUC** | 0.800 | 0.819 |
| **KS** | 0.479 | 0.549 |
| **Gini** | 0.600 | 0.637 |

- **PSI (train vs test) = 0.075** → below 0.10. Because the split is random, this mainly confirms
  that the two samples are consistent; it is not evidence of stability over time (see Limitations).
- Test slightly outperforms train — this is within noise at N_test = 300 and is not a warning
  sign (no leakage, confirmed by the disjoint sets).

Decision distribution:

| Bucket | Train: count | Train: observed bad rate | Test: count | Test: observed bad rate |
|---|---|---|---|---|
| Accept | 114 | 2.6% | 41 | 2.4% |
| Manual review | 304 | 18.4% | 139 | 13.7% |
| Reject | 282 | 55.3% | 120 | 54.2% |

The bad rate rises sharply across the buckets on both samples, so the score ranks risk as intended.
The `Summary` sheet reports the average *model* PD per bucket (train 4.6% / 18.4% / 54.6%), which is
why its Accept figure differs from the observed 2.6%.

## 6. What I found in v1 and what I fixed (v2)

I published v1 and came back to it a few months later with a fresh eye and better statistical
tools. A re-audit found several problems — some methodological, some in the workbook mechanics.
I kept the old model in the git history, so both versions can be compared.

**Methodology**

1. **`credit_amount` binning was justified by a story, not a test.** v1 kept a non-monotonic WoE
   and argued that merging bins would "dilute" the strongest bins, adding an economic explanation
   that small loans are riskier. A χ² homogeneity test showed that bins 1–3 (0–3000) do not differ
   at all (χ² = 0.17, df = 2, p = 0.917, Cramér's V = 0.02) — the "hump" was noise.
   **Fix:** bins 1–3 merged into 0–3000. The final 4 bins are monotonic
   (bad rate 28.1% / 29.8% / 32.9% / 54.3%), the association remains significant
   (χ² = 13.73, df = 3, p = 0.003), and IV dropped only from 0.0846 to 0.0834.
2. **A sensitive variable was in the model.** `personal_status` combines sex and marital status,
   and in v1 it had the largest coefficient of all predictors.
   **Fix:** the variable was removed and the model re-estimated. Test performance did not suffer
   (AUC 0.815 → 0.819, Gini 0.631 → 0.637), so it was never carrying information that was worth
   the fairness risk.
3. **Inaccurate figures in the documentation.** The `foreign_worker` note quoted ~3.7% of the
   population; the correct figure is 27 customers = 3.9% (3 of them bad).
   **Fix:** all numbers in `Documentation` were re-derived from the sheets.

**Workbook mechanics**

4. **Hard-coded values.** In v1 the PSI table, the ROC points (TPR/FPR) and the score lists feeding
   the histograms were pasted as values, so they would silently go stale after any change to the model.
   **Fix:** the whole workbook is now formula-driven — TPR/FPR are computed from the PD column
   (`SORT` + `UNIQUE` over PD thresholds), the histogram score lists are pulled from the scoring
   sheets (`SORT` + `FILTER`), and PSI is linked to the histograms.
5. **Two inconsistent "Decision" columns.** The histogram and PSI sheets assigned decisions by
   observed bad rate per band, while the scoring sheets used the score cut-offs. On test they
   disagreed for scores 540–579 (labelled Accept in one place, Manual review in the other).
   **Fix:** every decision label now comes from the same score cut-offs.
6. **Non-standard sign convention for points.** In v1 good characteristics had negative points and
   the final score formula flipped the sign. The result was correct but hard to read.
   **Fix:** standard convention — positive points = lower risk, and the score adds them up.
7. **Housekeeping:** sheet name typo (`SCORECARD_SCALLING` → `SCORECARD_SCALING`), the test
   histogram chart skipped the first score band, and leftover `LET/IF` formulas with two identical
   branches were simplified to a single lookup.

**Lessons for the next model**

- A merge decision needs a statistical test, not a narrative — and "it looks non-monotonic" is
  not the same as "the bins really differ".
- Sensitive attributes should be screened out *before* modelling, not discussed in Limitations.
- Every number shown in a summary should be a formula traceable to the data, never a pasted value.
- Map scorecard points by bin label rather than by floating-point values (v2 still uses exact
  lookups on floats; it works, but it is fragile).

## 7. How to open

The model workbook: [`Credit_risk_model.xlsx`](model/Credit_risk_model.xlsx).

> **Requires Microsoft Excel 2021 or Microsoft 365.**
> The model uses `XLOOKUP` and dynamic-array functions (`FILTER`, `SORT`, `UNIQUE`). Excel 2019 and older
> do not support them and will display `#NAME?`. Other spreadsheets (Google Sheets, recent
> LibreOffice versions) support these functions, but the workbook has not been tested there.

## 8. Limitations

The model is built on `credit-g` (OpenML), a classic benchmark whose properties bound how the
results should be read. It is an **application** scorecard (not behavioural, not segmented),
validated on a single random hold-out. Treat it as a demonstration of the modelling *process*,
not a production-ready component.

- **Small sample.** 1,000 observations (300 bad) limit how tightly stability can be assessed,
  especially for the rarer BAD class. Statistical tests have limited power at this size.
- **Weak individual predictors.** In the multivariate model some coefficients are not individually
  significant (e.g. `credit_amount` z ≈ −1.2; `property_magnitude`, `other_payment_plans` and
  `housing` around −1.5). They were kept because they passed the IV threshold and have the expected
  sign, but a stricter selection step would be a reasonable next iteration.
- **No out-of-time validation.** The split is random, not temporal, so behaviour over time is unknown.
- **No behavioural variables.** Purely application data; production PD models also use transactional
  and account-history features.
- **No segmentation.** A single model covers the whole population; production setups often segment
  (by product, age band, pre-score, etc.).
- **No missing values.** The dataset is complete, so imputation quality and the impact of missingness
  cannot be assessed (some "absence" is encoded as a category, e.g. *no checking account*).
- **Unregularized logit.** In principle this raises overfitting risk on a small sample. Two facts
  argue against *material* overfitting here: test performance matches/exceeds train
  (AUC 0.819 vs 0.800), and the WoE coarse-binning step is itself a strong regularizer that reduces
  effective degrees of freedom. An L2-penalized fit remains a sensible robustness check.
- **Partial drift coverage.** Score-level PSI was computed (0.075); on a random split it reflects
  sampling consistency rather than drift. Per-variable characteristic stability (CSI) and temporal
  drift were not assessed.
- **Limited fairness testing.** `personal_status` (which encodes sex) was excluded from the model,
  but no formal bias assessment was run. `age` remains in the model — common in application
  scorecards, but also a protected characteristic in EU law, and would need review in a real setting.
- **No production validation.** Not tested on operational data or in a live scoring environment.
- **Benchmark data.** `credit-g` is educational; its variables are simplified and do not reflect the
  full structure of real credit data.

## 9. Reproducibility & next steps

Built and verified with:

| Component | Version |
|---|---|
| Python | 3.14 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |

`fetch_openml("credit-g", version=1)` pins the OpenML dataset version, so the raw pull is stable
across environments. Note: the 700/300 split was drawn manually in Excel (no fixed seed), so the
*exact* partition is not regenerable from the script alone — the resulting train/test sheets are
stored in the workbook.

Natural extensions: PD calibration, out-of-time validation, reject inference, per-variable CSI,
a formal fairness check, stricter variable selection, and an L2-regularized comparison.

---

*Author: [LukaszB-DA](https://github.com/LukaszB-DA) · Portfolio project — credit risk modelling / quantitative analytics.*
