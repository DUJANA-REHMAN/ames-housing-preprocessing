"""Check the four Ames exports against the labeled source, independently of Jupyter."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MEASURES = ["LowQualFinSF", "3SsnPorch", "PoolArea", "MiscVal", "ScreenPorch"]
SPLITS = {"train": (2006, 2007, 2008), "test": (2009, 2010)}
GROUPS = {
    "NoGarage": ["GarageType", "GarageFinish", "GarageQual", "GarageCond"],
    "NoBasement": ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    require(len(header) == len(set(header)), f"{path.name} has duplicate headers")
    return pd.read_csv(path)


def check_pair(x, y, raw, split):
    require(len(x) == len(y) == len(raw), f"{split} row count mismatch")
    require(list(y) == ["SalePrice"], f"{split} label header mismatch")
    require(np.array_equal(y.SalePrice, raw.SalePrice), f"{split} labels out of order")
    require(y.SalePrice.gt(0).all() and np.isfinite(y.SalePrice).all(), "Invalid sale price")
    require(x.columns.is_unique, "Repeated feature name")
    require(not {"SalePrice", "Id", "Utilities"} & set(x), "Unexpected target, ID or utility column")
    require(not any(c.startswith("Unnamed:") for c in x), "Exported index found")
    require(all(pd.api.types.is_numeric_dtype(t) for t in x.dtypes), "Non-numeric feature")
    require(np.isfinite(x.to_numpy(dtype=float)).all(), f"{split} missing or infinite value")
    require(not x.duplicated().any(), f"{split} duplicate feature row")


def check_measures(raw, features):
    counts = {}
    for name in MEASURES:
        pairs = pd.DataFrame({"original": raw[name], "saved": features[name]}).drop_duplicates()
        pairs = pairs.sort_values("original")
        require(pairs.notna().all().all() and pairs.original.is_unique
                and pairs.saved.is_unique and pairs.saved.is_monotonic_increasing,
                f"{name} lost distinct values or rank order")
        counts[name] = int(len(pairs))
    return counts


def check_flags(raw, x):
    flags = {"NoGarage": raw.GarageArea.eq(0) & raw.GarageCars.eq(0),
             "NoBasement": raw.TotalBsmtSF.eq(0)}
    result = {}
    for name, absent in flags.items():
        require(x[name].eq(absent.astype(int)).all(), f"{name} disagrees with raw measurements")
        for col in GROUPS[name]:
            block = x.filter(regex="^" + col + "_")
            require(block.shape[1] > 0 and block.loc[absent].eq(0).all().all(),
                    f"{col} assigned to an absent structure")
        result[name] = int(absent.sum())
    require("GarageYrBlt_Missing" not in x, "Redundant garage-year indicator")
    return result


def duplicates(x):
    # Compare actual values, including columns that have different integer dtypes.
    groups = {}
    for c in x:
        if x[c].isin([0, 1]).all():
            groups.setdefault(np.packbits(x[c].to_numpy(dtype=np.uint8)).tobytes(), []).append(c)
    return [names for names in groups.values() if len(names) > 1]


def audit(raw_path, output_dir):
    raw = read_csv(raw_path).sort_values("YrSold", kind="stable").reset_index(drop=True)
    require(len(raw) == 1460 and raw.Id.is_unique, "Expected 1,460 labeled Ames sales")
    require(set(raw.YrSold) == {2006, 2007, 2008, 2009, 2010}, "Unexpected sale years")
    frames, sources, summary = {}, {}, {}
    files = [raw_path]
    for split, years in SPLITS.items():
        source = raw.loc[raw.YrSold.isin(years)].reset_index(drop=True)
        paths = [output_dir / f"{v}_{split}.csv" for v in ("X", "y")]
        files.extend(paths)
        x, y = map(read_csv, paths)
        check_pair(x, y, source, split)
        frames[split], sources[split] = x, source
        summary[split] = {
            "rows": len(x), "columns": len(x.columns), "years": list(years),
            "missing": int(x.isna().sum().sum()), "infinite": int(np.isinf(x.to_numpy()).sum()),
            "label_matches": len(y), "structural_flags": check_flags(source, x),
            "distinct_preserved": check_measures(source, x),
        }

    train, test = frames["train"], frames["test"]
    require(train.columns.equals(test.columns), "Feature order or names differ")
    require(train.shape == (947, 304) and test.shape == (513, 304), "Unexpected v2 schema")
    require(not train.nunique().le(1).any(), "Constant training feature")
    x = pd.concat([train, test], ignore_index=True)
    require(not x.duplicated().any(), "Repeated row across splits")
    require(train.YrSold.max() < test.YrSold.min(), "Overlapping sale periods")
    base = sources["train"]
    # Recreate selected features directly from the source. No test fitting.
    for c in ["YrSold", "OverallQual", "YearBuilt"] + MEASURES:
        v = np.log1p(raw[c]) if c in MEASURES else raw[c]
        fit = v.iloc[:len(train)]
        expected = (v - fit.mean()) / fit.std(ddof=0)
        require(np.allclose(x[c], expected, rtol=2e-6, atol=2e-6), f"{c} alignment or scaling failed")

    neighborhoods = sorted(base.Neighborhood.unique())
    names = ["Neighborhood_" + v for v in neighborhoods]
    require(len(names) == 25 and set(x.filter(regex="^Neighborhood_")) == set(names),
            "Neighborhood vocabulary mismatch")
    for level, name in zip(neighborhoods, names):
        require(x[name].eq(raw.Neighborhood.eq(level).astype(int)).all(),
                f"Incorrect one-hot indicator for {name}")
    require(x[names].sum(axis=1).eq(1).all(), "Expected exactly one neighborhood per home")
    require(x["LotFrontage_Missing"].eq(raw.LotFrontage.isna().astype(int)).all(),
            "Lot frontage missingness changed")

    unseen = {}
    affected = pd.Series(False, index=test.index)
    for col in ["Exterior1st", "Exterior2nd", "ExterCond", "MiscFeature", "BsmtFinType2"]:
        def labels(frame):
            values = frame[col].astype("string").fillna("Unknown")
            if col == "BsmtFinType2":
                values = values.mask(frame.TotalBsmtSF.eq(0), "NoBasement")
            return values
        held = labels(sources["test"])
        new = ~held.isin(labels(base).unique())
        if new.any():
            unseen[col] = int(new.sum())
            affected |= new
            require(test.loc[new].filter(regex="^"+col+"_").eq(0).all().all(),
                    f"Unexpected handling for a new {col} level")

    return {
        "dataset": "Ames Housing / labeled train.csv", "target": "SalePrice",
        "sales_per_year": {str(k): int(n) for k, n in raw.YrSold.value_counts().sort_index().items()},
        "splits": summary, "feature_cells": int(x.size), "unique_feature_rows": len(x),
        "training_neighborhoods": len(names), "distinct_preserved": check_measures(raw, x),
        "structural_flags": check_flags(raw, x), "binary_matches_train": duplicates(train),
        "binary_matches_all": duplicates(x), "unseen_test_entries_by_field": unseen,
        "affected_test_rows": int(affected.sum()),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--report", type=Path, help="Optional new JSON file for this run")
    args = parser.parse_args()
    report = audit(args.raw, args.outputs)
    body = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.report:
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            f.write(body)
    print(body, end="")


if __name__ == "__main__":
    main()
