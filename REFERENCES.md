# Code, software and method references

MATH 4070 housing-price project 

This file distinguishes **where the project scripts came from**, **which software implements the algorithms**, and **which papers describe the methods**. A paper citation does not mean its authors supplied the Python code. Links below were consulted or checked during assembly. Documentation for the installed scikit-learn 1.8 version is used where available.

## 1. Script-by-script provenance

The project-specific scripts were developed in this housing-project conversation with OpenAI ChatGPT/Codex assistance. They are not claimed to be independently written from scratch by me. No complete third-party GitHub project or Kaggle notebook was copied into this submission. Historical provenance below is based on the available project archives; it is not an audit of every earlier drafting interaction.

| Submitted script | Immediate project source and work in this version | External implementation used |
|---|---|---|
| `model/linear_model.py` | New small wrapper for the project's OLS comparison | scikit-learn `LinearRegression` [S1] |
| `model/ridge_model.py` | Extracted the `Ridge(alpha=100)` setting from `Location_Study/compare_location.py` | scikit-learn `Ridge` [S2]; method [M1] |
| `model/random_forest_model.py` | Extracted the fixed forest settings from `Housing_Random_Forest_Location_Real_Data_Tests/test_rf_location.py`; made bootstrap and max_features explicit | scikit-learn `RandomForestRegressor` [S3]; method [M2] |
| `model/preprocess.py` | Consolidated the matching numeric/category pipelines in the previous two study scripts | scikit-learn imputation, scaling, encoding, composition and Pipeline [S4] |
| `model/location_features.py` | Refactored the polygon loop, edge/hole checks and exact Census row selections from `Location_Study/compare_location.py`; added input validation and official-label input option | Matplotlib `Path.contains_points` [S5]; pandas and openpyxl [S6, S9] |
| `run_experiments.py` | Top-level entry point that launches the experiments and then verifies the results | Project code |
| `model/run_experiments.py` | Common runner based on the earlier RF five-fold OOF loop and Ridge comparison; added OLS, shared choices, baseline, saved metadata and checkpoints | scikit-learn Pipeline [S4]; NumPy/pandas [S6–S7]; threadpoolctl [S10] |
| `model/evaluation.py` | New shared metrics/error-summary code; extends the old RF price-band summaries with paired Census errors | scikit-learn metrics [S8]; NumPy/pandas/Matplotlib [S5–S7] |
| `model/results_report.py` | Project code that formats the computed scores as an offline HTML overview and a terminal summary | pandas [S6]; Python standard library [S11] |
| `model/verify_results.py` | Checks this run's predictions and metrics, then records differences from the final report, earlier RF/Ridge studies, and geographic matches | NumPy/pandas [S6–S7]; Python standard library [S11] |
| `demo/forest_location/location_demo.py` | Retained from `Housing_Real_Record_Demos.zip`, revised two-file version; point-in-polygon logic originally from `compare_location.py` | Matplotlib Path, patches and RadioButtons [S5]; data [D2] |
| `demo/forest_location/random_forest_demo.py` | Retained from the same two-demo archive; uses the actual no-location/raw-price RF and its first tree; new project UI was built around these calculations | scikit-learn RF and `plot_tree` [S3, S12]; Matplotlib [S5] |
| `demo/ridge/ridge_demo.py` | Retained from `Housing_Ridge_Real_Record_Demo.zip`; real-house contributions and explanatory alpha comparisons | scikit-learn Ridge [S2], NumPy `lstsq`/`solve` [S7], Matplotlib [S5] |
| `demo/report_figures/build_report_figures.py` | Rebuilds the report's five figures from the project model modules, H1 tree predictions, and saved validation scores. Original figure PDFs are copied from the final Overleaf source package. | scikit-learn [S1–S4], Matplotlib [S5], pandas [S6], NumPy [S7] |

The three copied demo `.py` files retain their earlier computational logic. The new root modules are a refactor/extension, not an unchanged copy of the old studies. The earlier optional RF official/Census template was **not** treated as evidence of a completed experiment. This submission actually joins the archived inputs and executes the additive variants named in the README.

`model/reference_results/` contains previously generated **outputs** for verification. It is not training input and is not a third-party source-code repository. `model/requirements.txt` specifies package versions; `model/requirements-lock.txt` records all packages in the tested Python 3.14 environment.

## 2. Software documentation

**[S1] scikit-learn developers. LinearRegression (version 1.8).**
Ordinary least-squares estimator used by `model/linear_model.py`.
https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LinearRegression.html

**[S2] scikit-learn developers. Ridge (version 1.8).**
Estimator and penalty convention used by `model/ridge_model.py` and the Ridge demo. The intercept is not included in the penalty.
https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.Ridge.html

**[S3] scikit-learn developers. RandomForestRegressor (version 1.8).**
Provides training, bootstrap samples, trees and prediction averaging. This project uses `max_features=1.0`, so all features are available at each split; it must not be described as randomly restricting features to a smaller subset at each split. Bootstrap sampling remains enabled.
https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html

**[S4] scikit-learn developers. Preprocessing and composite estimators (version 1.8).**
Used as library APIs; the housing-specific column choices and fold loop are project code.

- https://scikit-learn.org/1.8/modules/generated/sklearn.compose.ColumnTransformer.html
- https://scikit-learn.org/1.8/modules/generated/sklearn.pipeline.Pipeline.html
- https://scikit-learn.org/1.8/modules/generated/sklearn.impute.SimpleImputer.html
- https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.StandardScaler.html
- https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- https://scikit-learn.org/1.8/common_pitfalls.html

**[S5] Matplotlib development team. Matplotlib documentation (version 3.10.8).**
Used for polygon containment, plots and demo widgets. `contains_points` is a library routine; the handling of polygon rings and ambiguous matches is adapted from the previous project script.

- https://matplotlib.org/3.10.8/api/path_api.html
- https://matplotlib.org/3.10.8/api/pyplot_summary.html
- https://matplotlib.org/3.10.8/api/widgets_api.html
- https://matplotlib.org/3.10.8/api/patches_api.html

**[S6] pandas development team. pandas documentation.**
Used for CSV/Excel input, validated joins, grouping and output tables.

- https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html
- https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.read_excel.html
- https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html

**[S7] NumPy developers. NumPy documentation.**
Used for numerical arrays, log/exp, averages, metrics calculations, and independent least-squares/Ridge calculations in the demo.

- https://numpy.org/doc/2.3/reference/generated/numpy.linalg.lstsq.html
- https://numpy.org/doc/2.3/reference/generated/numpy.linalg.solve.html
- https://numpy.org/doc/2.3/reference/index.html

**[S8] scikit-learn developers. Regression metrics (version 1.8).**

- https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.mean_absolute_error.html
- https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.mean_squared_error.html
- https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.r2_score.html

**[S9] openpyxl developers. openpyxl documentation.**
Excel reader used through pandas for `profile.xlsx`.
https://openpyxl.readthedocs.io/en/stable/

**[S10] threadpoolctl contributors. threadpoolctl.**
Used to limit numerical-library thread oversubscription during fitting.
https://github.com/joblib/threadpoolctl

**[S11] Python Software Foundation. Python Standard Library.**
`pathlib`, `argparse`, `json`, `hashlib`, `datetime`, `time`, `platform`, `importlib.metadata`, `copy` and `textwrap` support paths, command-line options, metadata and demo display. They are standard-library dependencies, not student implementations.
https://docs.python.org/3.14/library/

**[S12] scikit-learn developers. plot_tree (version 1.8).**
Used only to draw the demo's first tree.
https://scikit-learn.org/1.8/modules/generated/sklearn.tree.plot_tree.html

**[S13] SciPy developers. SciPy documentation.**
Numerical dependency of scikit-learn; no separate SciPy algorithm is claimed as a project contribution.
https://docs.scipy.org/doc/scipy/

Other packages listed by `model/requirements-lock.txt` are transitive software dependencies (for example joblib and plotting/image support). Their implementations retain their own upstream authorship and licences. No library source files are bundled or relicensed here.

## 3. Method and software papers

**[M1] Hoerl, A. E., & Kennard, R. W. (1970).** Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics, 12*(1), 55–67.
https://doi.org/10.1080/00401706.1970.10488634

Role: mathematical background for Ridge. The code calls scikit-learn; it is not code copied from this paper.

**[M2] Breiman, L. (2001).** Random Forests. *Machine Learning, 45*, 5–32.
https://doi.org/10.1023/A:1010933404324

Role: method background for forest ensembles. The submitted implementation is scikit-learn's regressor with the settings explicitly recorded in `model/random_forest_model.py`, not a reproduction of every algorithmic setting in the paper.

**[M3] Pedregosa, F., et al. (2011).** Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
https://jmlr.org/papers/v12/pedregosa11a.html

Role: citation for the machine-learning software used throughout the experiments.

## 4. Data references

**[D1] Lisachov, V. Toronto_real_estate. Kaggle.**
https://www.kaggle.com/datasets/vsevolodlisachov/toronto-real-estate

**[D2] City of Toronto. Neighbourhoods. Toronto Open Data.**
https://open.toronto.ca/dataset/neighbourhoods/

**[D3] City of Toronto. Neighbourhood Profiles, 2021 Census. Toronto Open Data.**
https://open.toronto.ca/dataset/neighbourhood-profiles/

See [DATA_SOURCES.md](model/DATA_SOURCES.md) for the actual archived inputs, field definitions, licence notes and unresolved estimated-area provenance. Dataset references are not code-source claims.

## 5. AI acknowledgement

OpenAI **ChatGPT/Codex** was used during this project to help collect useful resources, revise the code, organize the reference, execute checks and debug. The results reported in the final report come from the archived Linux run on the project dataset without ai.

## Project documentation

- [Data sources and limitations](model/DATA_SOURCES.md)
- [Results summary](model/RESULTS_SUMMARY.md)
- [Validation record](model/docs/VALIDATION.md)
- [Report and presentation figure guide](demo/report_figures/README.md)
