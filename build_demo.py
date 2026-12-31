"""Build the browser model. Only fitted parameters and aggregate test metrics leave Python."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def serialize(fitted, kind, numeric, groups):
    prep, model = fitted
    imputer, scaler = prep.transformers_[0][1]
    encoder = prep.transformers_[1][1][-1]
    offset = len(scaler.mean_)
    choices = {}
    for name, values, rare in zip(groups, encoder.categories_, encoder.infrequent_categories_):
        common = [str(s) for s in values if rare is None or s not in rare]
        indices = {key: offset+i for i, key in enumerate(common)}
        offset += len(common)
        if rare is not None:
            indices["Other"] = offset
            offset += 1
        choices[name] = indices
    assert offset == model.n_features_in_
    bundle = dict(kind=kind, numeric=numeric, choices=choices, width=offset,
                  medians=imputer.statistics_.tolist(), flags=imputer.indicator_.features_.tolist(),
                  center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), trees=[])
    if kind == "forest":
        for estimator in model.estimators_:
            t = estimator.tree_
            bundle["trees"].append([
                [float(t.value[i, 0, 1])] if left == -1 else
                [int(t.feature[i]), float(t.threshold[i]), int(left), int(t.children_right[i])]
                for i, left in enumerate(t.children_left)])
    else:
        bundle["base"] = model._baseline_prediction.item()
        for step in model._predictors:
            bundle["trees"].append([
                [float(n["value"])] if n["is_leaf"] else
                [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
                for n in step[0].nodes])
    return bundle


def publish(fitted, kind, numeric, groups, check, predicted, metrics):
    bundle = serialize(fitted, kind, numeric, groups)
    bundle["metrics"] = metrics
    payload = json.dumps(bundle, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    # Feed private test inputs through a pipe. Never write them into the site.
    sample = check.iloc[np.linspace(0, len(check)-1, min(1200, len(check)), dtype=int)]
    rows = json.loads(sample.to_json(orient="records", double_precision=15))
    for row in rows:
        for key, mapping in bundle["choices"].items():
            cat = row[key] if row[key] is not None else "missing"
            if cat not in mapping and "Other" in mapping:
                row[key] = "Other"
    js = """const {score} = require('./predict.js');
const {m, rows} = JSON.parse(require('fs').readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(rows.map(row => score(m,row))));"""
    output = subprocess.run(["node", "-e", js], input='{"m":'+payload+',"rows":'+json.dumps(rows)+'}',
                            cwd=HERE, text=True, capture_output=True)
    if output.returncode:
        raise RuntimeError(output.stderr[:400])
    got = np.array(json.loads(output.stdout))
    expected = predicted[check.index.get_indexer(sample.index)]
    error = np.max(np.abs(got - expected))
    print("Rows checked", len(rows), "maximum error", error)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)
    print("Scores", metrics, "categories", {k:list(v) for k,v in bundle["choices"].items()})
    (HERE / "model.js").write_text("const model=" + payload + ";\n", encoding="utf8")


def build(path):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    raw = pd.read_csv(path).sort_values("YrSold", kind="stable")
    assert raw.Id.is_unique and raw.SalePrice.gt(0).all()
    numeric = ["OverallQual", "YearBuilt", "GrLivArea", "TotalBsmtSF",
               "FullBath", "GarageCars", "LotArea", "Fireplaces"]
    groups = ["Neighborhood"]
    x, y = raw[numeric + groups], raw.SalePrice
    early = raw.YrSold < 2009
    assert (early.sum(), (~early).sum()) == (947, 513)
    assert raw.YrSold.min() == 2006 and raw.YrSold.max() == 2010

    def fit(rows, leaves):
        num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
        cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(min_frequency=1, handle_unknown="ignore", sparse_output=False))
        prep = ColumnTransformer([("num", num, numeric), ("cat", cat, groups)])
        reg = HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=leaves,
                                             min_samples_leaf=12, learning_rate=.055,
                                             l2_regularization=1, early_stopping=False, random_state=42)
        return make_pipeline(prep, reg).fit(x[rows], np.log(y[rows]))

    validation = {}
    for leaves in [7, 15, 25]:
        errors = []
        for year in [2007, 2008]:
            model = fit(raw.YrSold < year, leaves)
            val = raw.YrSold == year
            errors.extend(abs(y[val] - np.exp(model.predict(x[val]))))
        validation[leaves] = float(np.mean(errors))
    best = min(validation, key=validation.get)
    fitted = fit(early, best)
    held = y[~early]
    predicted = np.exp(fitted.predict(x[~early]))
    metrics = dict(mae=mean_absolute_error(held, predicted),
                   median_error=median_absolute_error(held, predicted),
                   r2=r2_score(held, predicted), selected_leaves=best,
                   validation_mae=validation, test_rows=len(held),
                   baseline_mae=float(abs(held-y[early].median()).mean()))
    assert metrics["mae"] < metrics["baseline_mae"]
    publish(fitted, "price", numeric, groups, x[~early], predicted, metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    with threadpool_limits(limits=4):
        build(parser.parse_args().csv)
