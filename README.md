# Ames Housing • Preprocessing for sale price regression

**Dujana Rehman**  |  Python · pandas · NumPy · scikit-learn

[One-page case study](Ames_Case_Study.pdf) · [Preprocessing notebook](Ames_Preprocessing.ipynb) · [Verified results](audit.json) · [Independent checks](verify.py)

The first export passed its missing-value checks but lost information. For example, 20 distinct three-season porch measurements became just two numbers. The revised export preserves all 20. I checked the saved feature tables against the original sales to catch errors that a clean-looking summary can miss.

## What the audit found

| Export | Sale years | Homes | Features | Missing or infinite cells | Aligned prices |
|---|---|---:|---:|---:|---:|
| Training | 2006–2008 | 947 | 304 | 0 | 947 |
| Holdout | 2009–2010 | 513 | 304 | 0 | 513 |

All **443,840** feature values are finite. The two exports share the same column names and order. The verifier found no repeated feature rows and no constant training columns. All 1,460 labels match the source after a stable sort by sale year.

The holdout comes from the labeled training file. A nominal 20% split would divide 2009, so the entire year stays with the later sales. This produces a 35.1% holdout. The target is `SalePrice`. The feature tables exclude `SalePrice`, `Id` and `Utilities`.

## Three decisions that changed the data

**1. Keep meaningful differences in size.** An earlier power transformation collapsed several positive measurements. For these five nonnegative fields, the revised notebook tries `log1p`, checks skewness and verifies that the transformed values preserve rank and distinct counts after scaling.

| Measurement | Source values | Earlier export | Revised export |
|---|---:|---:|---:|
| Screened porch area | 76 | 61 | 76 |
| Low-quality finished area | 24 | 2 | 24 |
| Miscellaneous feature value | 21 | 2 | 21 |
| Three-season porch area | 20 | 2 | 20 |
| Pool area | 8 | 2 | 8 |

Counts cover distinct values across both splits. The earlier column summarizes a prior local export. The verifier independently checks the source and revised values.

**2. Distinguish absence from incomplete records.** A garage with a missing rating needs a different treatment from a house with no garage. The workflow uses the recorded area and capacity to identify 81 homes without garages and the basement area to identify 37 homes without basements. It keeps a single flag for each condition. Two homes with positive basement area had an incomplete description. Their missing attributes are treated as unknown.

**3. Preserve neighborhood identity.** NoRidge and IDOTRR each had 26 training sales. Frequency encoding gave both the same number. The revised version represents 25 neighborhoods with 25 binary columns. The verifier checks each indicator against the original neighborhood of every home.

## Reproduce the audit

Use Python 3.11 or 3.12 in a fresh virtual environment. Run commands from this directory. The six unit tests use small synthetic examples and work without the housing data.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

1. Obtain the labeled `train.csv` from the [Kaggle House Prices data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data). Place it at `data/train.csv`. The original and derived records stay local.
2. Start `jupyter lab`, open [Ames_Preprocessing.ipynb](Ames_Preprocessing.ipynb) and run all cells in order. The first run writes four CSV files to `outputs/`. Later runs choose a new numbered folder.
3. Run the command below, substituting the actual output folder if needed. Omit the report option to print results only. The verifier refuses to overwrite a report.

```bash
python verify.py --raw data/train.csv --outputs outputs --report local-audit.json
```

Compare the counts with [audit.json](audit.json). The report records SHA-256 fingerprints of the original files reviewed. Line endings and floating-point formatting can change these fingerprints. The checks compare values and schema independently.

## Scope and limitations

- The reported results come from the four reviewed exports. The published notebook is a portable extract of the working notebook with machine paths and cell outputs removed. It has been syntax-checked. The independent verifier ran on the original v2 exports.
- Eight holdout homes contain at least one category absent from the fitted vocabulary. For those fields the encoder emits zeros. Monitor unseen categories if this pipeline is used on new data.
- Four pairs of binary columns coincide in training. Only `MSSubClass_90` and `BldgType_Duplex` match across both splits. The export retains them. Account for redundancy and the full one-hot groups before interpreting linear coefficients.
- This is a data preparation case study. No predictive score is claimed. For model selection, refit preprocessing within each training fold and reserve later sales for evaluation.

The project includes no client records, competition data files, or individual predictions.
