# Validation record

## Submitted execution

- Main run: Python 3.14.10 on Linux; package versions are recorded in `saved_results/run_metadata.json` and `requirements-lock.txt`.
- All 36 model/target/location comparisons completed (180 fitted validation folds), plus the training-median baseline.
- Main run took approximately 86 seconds in this environment. Other computers may take longer.
- Fold sizes: 1,005 / 1,005 / 1,005 / 1,005 / 1,004.
- Numeric imputation, scaling and categorical encoding are fitted separately within each training fold.
- The same code was also run successfully in Python 3.12.14 during preparation; the final saved main results use Python 3.14.

## Reproduction checks

`python run_experiments.py` runs the experiment and automatically verifies the results. To verify the included results separately from the project folder, use `python -m model.verify_results --results model/saved_results`.

- Checked all 36 pooled metrics and 180 fold-level result rows against the saved predictions.
- Checked complete unique prediction coverage, positive target values, original fold assignment, and absence of location-group overlap across training and validation.
- Reproduced all 8 earlier raw/log RF location comparisons. The maximum per-property difference from the archived predictions was 7.26e-08 CAD (floating-point scale, far below one cent).
- Reproduced 4 earlier raw-price Ridge variants, including the Census comparison, to within 0.01 CAD in MAE/RMSE.
- Recomputed polygon/Census matches and checked all 5024 training rows against the earlier geographic audit.
- Checked that the median baseline uses only training-fold prices.
- Input and root-script hashes tie the results to the submitted files. `verification.json` is the machine-readable record.

## Demos

All three demos ran in Python 3.14 with `--no-show`. Each saved its PNGs and tables. The same computations also passed in Python 3.12.

- RF: predictions on the 1,005-house demonstration validation fold agree with the earlier no-location/raw archive; leaf outputs equal bootstrap-weighted training means; final predictions equal the mean of 150 trees.
- Ridge: per-feature contributions plus the intercept equal the prediction; an independent centered normal-equation solution agrees with the fitted alpha=100 model. Displayed alpha comparisons are real fits on one fold, not newly selected hyperparameters.
- Location: the six original held-out examples match their real official polygons. Their property IDs agree across all three demos.
- Figure-generation callbacks run when saving all example views. A Windows desktop GUI session was not tested; on a system without GUI support use `--no-show` and open the saved PNGs.

## Extracted-package check

The ZIP was extracted into a new folder. The archived-output verification passed from that copy. A small Ridge run was also launched from an unrelated working directory, using the default output path, to check that input paths resolve relative to the scripts.

## Limits

These checks establish execution and consistency, not clean data provenance, statistical significance, future-market performance, or the student's understanding of every line. Library algorithm implementations were used, not reimplemented or mathematically proved by these tests.

The source-provenance manifest in `docs/source_manifest.json` confirms that the three demonstration scripts retain the earlier archived code, while the root modules were refactored/extended for this submission.

## Results overview update

The full 36-comparison run and a single-comparison run were repeated with Python 3.14.10. Both verification runs passed. The regenerated scores agree with the previous full run to floating-point precision. The HTML overview was checked for the number of result rows, displayed headline scores, and existing CSV and chart links.

## Submission layout check

The single top-level entry point was tested from an extracted copy of the new two-folder package. It generated the result overview and automatically verified all 36 comparisons and 180 fold-level scores. The report figure script also ran successfully with the relocated model and demo paths.

## Reruns on other systems

The revised entry point verifies the pooled and fold scores against its own predictions before writing the HTML overview. It compares those verified scores with all available rows from the frozen report metrics and with the original RF and Ridge reference studies. The full Linux rerun returned `Internal checks: PASS` and `Archived report comparison: MATCH` for 36 comparisons and 180 fold scores. The frozen report metrics and their original environment metadata are in `model/reference_results/`.

A native Windows run reported different RF scores. The precise numerical cause and the dependency versions on that computer have not been established. The revised workflow reports `ARCHIVE_DIFFERENT` in `verification.json` when internally consistent scores diverge. Its mismatch path was tested with a controlled RF reference difference. Separate repeat runs wrote to `results/` and `results_2/`.
