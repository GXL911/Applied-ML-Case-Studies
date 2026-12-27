"""Run the registered M5 comparison, seal the decision, then score once."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy

from m5_metrics import ITEM_KEYS, M5Metrics


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
HORIZON = CONFIG["horizon"]
ARMS = ("global", "per_store")
FEATURES = [
    "item", "department", "category", "store", "state",
    "weekday", "month", "event_1", "event_2", "snap", "horizon",
    "price", "price_over_last_28_days", "last_1", "last_7", "last_14", "last_28",
    "sales_mean_7", "sales_mean_28", "sales_mean_84", "sales_std_28",
    "nonzero_fraction_28", "same_weekday_mean_4", "sales_52_weeks_ago",
]
CATEGORICAL = list(range(9))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_origins(origin):
    spacing = CONFIG["training_origin_spacing"]
    earliest = origin - (CONFIG["training_origins"] - 1) * spacing - HORIZON
    return list(range(earliest, origin - HORIZON + 1, spacing))


class Data:
    def __init__(self, archive):
        train_until = CONFIG["final_origin"]
        days = [f"d_{day}" for day in range(1, train_until + 1)]
        with ZipFile(archive) as bundle:
            with bundle.open("sales_train_evaluation.csv") as source:
                sales = pd.read_csv(source, dtype=dict.fromkeys(days, np.int32))
            with bundle.open("calendar.csv") as source:
                calendar = pd.read_csv(source)
            with bundle.open("sell_prices.csv") as source:
                prices = pd.read_csv(source, dtype={
                    "item_id": "category", "store_id": "category",
                    "wm_yr_wk": np.int16, "sell_price": np.float64,
                })
        self.panel = sales[ITEM_KEYS].copy()
        assert self.panel[["item_id", "store_id"]].duplicated().sum() == 0
        assert len(self.panel) == 30_490
        self.history = np.ascontiguousarray(sales[days].to_numpy().T)
        del sales
        self.calendar = calendar
        expected_dates = pd.date_range("2011-01-29", periods=train_until + HORIZON)
        assert self.calendar.date.tolist() == expected_dates.strftime("%Y-%m-%d").tolist()
        panel_codes = [pd.factorize(self.panel[key], sort=True) for key in ITEM_KEYS]
        self.category_codes = np.column_stack([codes for codes, _ in panel_codes])
        self.stores = [
            np.flatnonzero(self.category_codes[:, 3] == store)
            for store in range(len(panel_codes[3][1]))
        ]
        items = panel_codes[0][1]
        stores = panel_codes[3][1]
        self.day_weeks, weeks = pd.factorize(self.calendar.wm_yr_wk, sort=True)
        # The panel has a row for each item and store combination.
        series_lookup = np.full((len(items), len(stores)), -1, dtype=np.int32)
        series_lookup[self.category_codes[:, 0], self.category_codes[:, 3]] = np.arange(len(self.panel))
        price_items = items.get_indexer(prices.item_id)
        price_stores = stores.get_indexer(prices.store_id)
        assert (price_items >= 0).all() and (price_stores >= 0).all()
        price_series = series_lookup[price_items, price_stores]
        price_weeks = weeks.get_indexer(prices.wm_yr_wk)
        matched = price_weeks >= 0
        assert (price_series >= 0).all()
        assert not prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any()
        self.price_grid = np.full((len(weeks), len(self.panel)), np.nan)
        self.price_grid[price_weeks[matched], price_series[matched]] = prices.sell_price.to_numpy()[matched]
        self.day_categories = np.column_stack([
            self.calendar.wday.to_numpy(), self.calendar.month.to_numpy(),
            pd.factorize(self.calendar.event_name_1, sort=True)[0],
            pd.factorize(self.calendar.event_name_2, sort=True)[0],
        ])
        self.snap_by_day = self.calendar[
            [f"snap_{state}" for state in panel_codes[4][1]]
        ].to_numpy()
        self.metrics = M5Metrics(self.panel)

    def prices(self, days):
        return self.price_grid[self.day_weeks[days]]

    def features(self, origin, destination):
        # Origin is a one-based day label and also the exclusive history slice end.
        history = self.history[:origin]
        last_28 = history[-28:]
        recent_prices = self.prices(slice(origin - 28, origin))
        price_counts = np.isfinite(recent_prices).sum(axis=0)
        prior_price = np.divide(
            np.nansum(recent_prices, axis=0), price_counts,
            out=np.full(len(self.panel), np.nan), where=price_counts > 0,
        )
        static = np.column_stack([
            history[-1], history[-7], history[-14], history[-28],
            history[-7:].mean(axis=0), last_28.mean(axis=0), history[-84:].mean(axis=0),
            last_28.std(axis=0), (last_28 > 0).mean(axis=0),
        ])
        weekday_history = last_28.reshape(4, 7, len(self.panel)).mean(axis=0)
        future_price = self.prices(slice(origin, origin + HORIZON))
        future_price_ratio = np.divide(
            future_price, prior_price, out=np.full_like(future_price, np.nan),
            where=prior_price > 0,
        )
        assert origin >= 364 and HORIZON <= 364
        for step in range(HORIZON):
            day = origin + step
            part = destination[step]
            part[:, :5] = self.category_codes
            part[:, 5:9] = self.day_categories[day]
            part[:, 9] = self.snap_by_day[day, self.category_codes[:, 4]]
            part[:, 10] = step + 1
            part[:, 11] = future_price[step]
            part[:, 12] = future_price_ratio[step]
            part[:, 13:22] = static
            part[:, 22] = weekday_history[step % 7]
            part[:, 23] = history[day - 364]

    def dates(self, origin):
        return self.calendar.date.iloc[origin], self.calendar.date.iloc[origin + HORIZON - 1]

    def season_naive(self, origin):
        return np.tile(self.history[origin - 7:origin], (HORIZON // 7, 1))


def get_features(data, origin):
    snapshots = training_origins(origin)
    series = len(data.panel)
    columns = len(FEATURES)
    training = np.empty((len(snapshots), HORIZON, series, columns), dtype=np.float32)
    target = np.empty((len(snapshots), HORIZON, series), dtype=np.int32)
    for index, snapshot in enumerate(snapshots):
        assert snapshot + HORIZON <= origin
        data.features(snapshot, training[index])
        target[index] = data.history[snapshot:snapshot + HORIZON]
    future = np.empty((HORIZON, series, columns), dtype=np.float32)
    data.features(origin, future)
    return training.reshape(-1, series, columns), target.reshape(-1, series), future


def fit_arm(training, target, future, stores):
    columns = len(FEATURES)
    y_hat = np.empty(future.shape[:2], dtype=np.float64)
    fit_seconds = predict_seconds = 0.0
    for store in stores:
        start = perf_counter()
        dataset = lgb.Dataset(
            training[:, store, :].reshape(-1, columns),
            label=target[:, store].ravel(),
            feature_name=FEATURES,
            categorical_feature=CATEGORICAL,
        )
        model = lgb.train(CONFIG["lightgbm"], dataset, num_boost_round=CONFIG["boost_rounds"])
        fit_seconds += perf_counter() - start
        start = perf_counter()
        prediction = model.predict(
            future[:, store, :].reshape(-1, columns),
            num_threads=CONFIG["lightgbm"]["num_threads"],
        )
        y_hat[:, store] = prediction.reshape(HORIZON, -1)
        predict_seconds += perf_counter() - start
        del dataset, model
    assert np.isfinite(y_hat).all() and (y_hat >= 0).all()
    return y_hat, {"fit_seconds": fit_seconds, "predict_seconds": predict_seconds}


def forecast(data, origin, order):
    started = perf_counter()
    training, target, future = get_features(data, origin)
    feature_seconds = perf_counter() - started
    print(f"d_{origin}: {target.size:,} training rows, {feature_seconds:.1f}s feature build", flush=True)
    preds = {"season_naive": data.season_naive(origin)}
    timing = {}
    for arm in order:
        groups = [slice(None)] if arm == "global" else data.stores
        preds[arm], timing[arm] = fit_arm(training, target, future, groups)
        print(f"d_{origin} {arm}: {timing[arm]['fit_seconds']:.1f}s fit", flush=True)
    return preds, {"shared_features_seconds": feature_seconds, "arms": timing}


def score_window(archive, data, origin, truth, preds, timing):
    reference_file = {
        1913: "weights_validation.csv",
        CONFIG["final_origin"]: "weights_evaluation.csv",
    }.get(origin)
    published_weights = None
    if reference_file is not None:
        with ZipFile(archive) as bundle, bundle.open(reference_file) as source:
            published_weights = pd.read_csv(source)
    prepared, max_weight_error = data.metrics.prepare(
        data.history[:origin], data.prices(slice(origin - 28, origin)), published_weights,
    )
    scores = {arm: data.metrics.evaluate(prepared, truth, prediction)
              for arm, prediction in preds.items()}
    if origin == CONFIG["final_origin"]:
        assert round(scores["season_naive"]["wrmsse"], 6) == 0.847017
    gain = scores["global"]["wrmsse"] - scores["per_store"]["wrmsse"]
    print(f"d_{origin}: {scores['global']['wrmsse']:.6f} global, "
          f"{scores['per_store']['wrmsse']:.6f} per store; gain {gain:+.6f}", flush=True)
    return {
        "origin": origin, "forecast_dates": data.dates(origin), "training_origins": training_origins(origin),
        "scores": scores, "global_minus_per_store": gain, "timing": timing,
        "max_archived_weight_error": max_weight_error if reference_file else None,
    }


def environment(archive):
    data_hash = digest(archive)
    if data_hash != CONFIG["dataset_sha256"]:
        raise ValueError("Archive SHA-256 does not match the registered dataset")
    return {
        "dataset_sha256": data_hash,
        "code_sha256": {name: digest(HERE / name) for name in
                        ("protocol.json", "run_experiment.py", "m5_metrics.py")},
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "features": FEATURES,
    }


def develop(archive, destination, signature):
    lock = destination / "selection.json"
    if lock.exists():
        raise ValueError("Selection already frozen")
    data = Data(archive)
    results = []
    assert len(CONFIG["development_origins"]) == 3
    for index, origin in enumerate(CONFIG["development_origins"]):
        assert origin + HORIZON <= CONFIG["final_origin"]
        checkpoint = destination / f"development_d{origin}.json"
        if checkpoint.exists():
            saved = read_json(checkpoint)
            if saved["environment"] != signature:
                raise ValueError(f"Checkpoint {checkpoint.name} is from a different run")
            result = saved["result"]
        else:
            order = ARMS if index % 2 == 0 else ARMS[::-1]
            preds, timing = forecast(data, origin, order)
            result = score_window(archive, data, origin, data.history[origin:origin + HORIZON], preds, timing)
            write_json(checkpoint, {"environment": signature, "result": result})
        results.append(result)
    rule = CONFIG["selection"]
    gains = [result["global_minus_per_store"] for result in results]
    mean_gain = float(np.mean(gains))
    wins = sum(gain > 0 for gain in gains)
    medians = {arm: float(np.median([r["timing"]["arms"][arm]["fit_seconds"] for r in results]))
               for arm in ARMS}
    ratio = medians["per_store"] / medians["global"]
    selected = (
        "per_store" if mean_gain >= rule["minimum_mean_wrmsse_gain"]
        and wins >= rule["minimum_winning_windows"]
        and ratio <= rule["maximum_median_fit_time_ratio"] else rule["default"]
    )
    report = destination / "development.json"
    write_json(report, {"environment": signature, "windows": results})
    write_json(lock, {
        "environment": signature, "development_sha256": digest(report),
        "selected": selected, "mean_global_minus_per_store": mean_gain, "winning_windows": wins,
        "median_fit_seconds": medians, "median_fit_time_ratio": ratio, "selection_rule": rule,
    })
    print(f"Frozen selection: {selected}", flush=True)


def check_lock(destination, signature):
    lock_path = destination / "selection.json"
    lock = read_json(lock_path)
    if (lock["environment"] != signature
            or lock["development_sha256"] != digest(destination / "development.json")):
        raise ValueError("The locked specification or development report changed")
    return lock, digest(lock_path)


def final_forecast(archive, destination, signature):
    _, lock_hash = check_lock(destination, signature)
    if (destination / "final_predictions.json").exists():
        raise ValueError("Final predictions already frozen")
    origin = CONFIG["final_origin"]
    data = Data(archive)
    preds, timing = forecast(data, origin, ARMS[::-1])
    output = destination / "final_predictions.npz"
    np.savez_compressed(output, **preds)
    write_json(destination / "final_predictions.json", {
        "prediction_sha256": digest(output), "selection_sha256": lock_hash,
        "timing": timing,
    })


def final_truth(archive, data, origin):
    with ZipFile(archive) as bundle, bundle.open("sales_test_evaluation.csv") as source:
        truth = pd.read_csv(source)
    keys = ["item_id", "store_id"]
    truth = truth.set_index(keys)
    panel_index = pd.MultiIndex.from_frame(data.panel[keys])
    assert truth.index.is_unique and len(truth) == len(panel_index)
    days = [f"d_{day}" for day in range(origin + 1, origin + HORIZON + 1)]
    target = truth.reindex(panel_index)[days].to_numpy().T
    assert np.isfinite(target).all()
    return target


def final_score(archive, destination, signature):
    lock, lock_hash = check_lock(destination, signature)
    if (destination / "final.json").exists():
        raise ValueError("Final assessment already recorded")
    manifest = read_json(destination / "final_predictions.json")
    predictions_path = destination / "final_predictions.npz"
    if (manifest["selection_sha256"] != lock_hash
            or manifest["prediction_sha256"] != digest(predictions_path)):
        raise ValueError("Final predictions do not match their frozen manifest")
    origin = CONFIG["final_origin"]
    data = Data(archive)
    with np.load(predictions_path) as saved:
        preds = {arm: saved[arm] for arm in (*ARMS, "season_naive")}
    result = score_window(archive, data, origin, final_truth(archive, data, origin), preds, manifest["timing"])
    selected = lock["selected"]
    other = next(arm for arm in ARMS if arm != selected)
    scores = result["scores"]
    write_json(destination / "final.json", {
        "selection_sha256": lock_hash, "prediction_sha256": manifest["prediction_sha256"],
        "selected": selected, "other": other,
        "selected_gain_over_other": scores[other]["wrmsse"] - scores[selected]["wrmsse"],
        "result": result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["develop", "final-forecast", "final-score"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    signature = environment(args.archive)
    phases = {"develop": develop, "final-forecast": final_forecast, "final-score": final_score}
    phases[args.phase](args.archive, args.run_dir, signature)


if __name__ == "__main__":
    main()
