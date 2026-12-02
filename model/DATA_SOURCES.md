# Data sources and definitions

## Housing snapshot

Vsevolod Lisachov, **Toronto_real_estate**, Kaggle:
https://www.kaggle.com/datasets/vsevolodlisachov/toronto-real-estate

`data/train.csv` is the existing project's processed 5,024-row training snapshot. It is copied unchanged from `Location_Study.zip`; equality with the training table in `Housing_Random_Forest_Location_Real_Data_Tests.zip` was checked during assembly. `data/folds.csv` preserves the historical property-to-fold assignment. This submission starts at these processed inputs. It does not claim to reproduce the earlier raw scraping, cleaning, or creation of the estimated-area field.

Earlier project notes recorded the housing dataset licence as CC BY-NC-SA 4.0. That historical licence statement was not independently re-established from the current Kaggle page during this assembly; the page did not expose readable licence text. A separate Kaggle notebook's licence is not evidence of the dataset licence. Dataset attribution is retained, and this package does not apply a new blanket licence to third-party data.

| Column | Meaning / role |
|---|---|
| `property_id` | Unique project row identifier; join/check key, never a predictor |
| `sold_price` | Sale-price target in CAD, never an input feature |
| `location_group` | Saved rounded-coordinate group used only to keep rows together in validation |
| `estimated_area_sqft` | Estimated area in square feet; construction/provenance unverified |
| `bedrooms`, `bathrooms` | Listing room counts; missing values imputed within each training fold |
| `latitude`, `longitude` | Listing coordinates |
| `list_year`, `list_month` | Listing date components |
| `home_type` | Listing property category |
| `neighbourhood` | Original listing label, not a verified official polygon label |
| `fold` (in `folds.csv`) | Historical validation fold 1–5; never a predictor |

The prior project had a separate 1,390-row holdout. Those target values are not included or re-evaluated in this submission. `reference_results/geographic_matches.csv` retains the previous geographical audit, including holdout coordinates, but is read only by verification. None of it is used to fit a model.

## Official geography and Census

City of Toronto, **Neighbourhoods**:
https://open.toronto.ca/dataset/neighbourhoods/

`data/boundary.geojson` is the 158-area WGS84 polygon snapshot from the existing `Location_Study.zip`. The earlier study recorded a February 20, 2026 boundary update. Historical equivalence of these boundaries for every listing date has not been verified. Coordinates are passed as longitude, latitude to the polygon test. Interior holes and ambiguous edges are handled explicitly. All 5,024 training rows match in this snapshot; that does not verify that the original geocoding was correct.

City of Toronto, **Neighbourhood Profiles**, 2021 Census:
https://open.toronto.ca/dataset/neighbourhood-profiles/

`data/profile.xlsx` is the archived 158-neighbourhood workbook. The original study recorded resource metadata dated October 6, 2023. `location_features.py` joins Census rows to the matched polygon by neighbourhood number. No house price is used for this join.

- `official_neighbourhood`: categorical name from the polygon's `AREA_NAME`.
- `household_income`: **Median total income of household in 2020 ($)**, from the 2021 Census profile. This is an area-level statistic, not the purchaser's or occupant's income.
- `apartment_share`: sum of occupied dwellings in duplex flats, apartment buildings below five storeys, and apartment buildings of at least five storeys, divided by total occupied private dwellings in the same structural-type table. It does **not** mean shared housing or roommates. Published rounded counts yield approximately 1.00067 for area 170; the ratio is capped at 1, matching the earlier study. Unexpected values of 1.001 or more cause an error.

Contains information licensed under the Open Government Licence – Toronto.
https://www.toronto.ca/city-government/data-research-maps/open-data/open-data-licence/

## Reproducibility boundaries

- Inputs are archived snapshots; downloading today's data may give different results.
- Area estimates may contain unverified target-related information. These scores do not resolve that issue.
- The saved coordinate groups prevent identical rounded-location groups crossing folds; nearby groups can still be on different sides. This is not a test on entirely unseen districts or future dates.
- All six variants use exactly the same houses. The code stops if the geographic join is incomplete instead of silently dropping difficult records.
- Imputation, scaling and encoding are fitted only on training folds. External fixed polygons and Census values can be joined before those folds because the join does not learn from sale prices.
- Original one-hot encoding is retained (`drop=None`). OLS coefficients can be non-unique with an intercept; scikit-learn uses a least-squares numerical solution. Individual coefficients are not causal effects.
- Data-file hashes in `run_metadata.json` identify the input bytes used for the submitted run.
