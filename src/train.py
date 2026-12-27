"""Train an anomaly detector on server metrics and track it with MLflow."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "infra-anomaly"
MODEL_NAME = "infra-anomaly-detector"

METRICS = ["cpu_pct", "mem_pct", "disk_pct", "load1", "net_rx_kbps", "net_tx_kbps"]
SERVERS = ["web01", "db01"]
FEATURES = METRICS + [f"is_{s}" for s in SERVERS]
INCIDENT_RANGES = {
    "cpu": ("cpu_pct", 97, 100),
    "memory": ("mem_pct", 97, 100),
    "disk": ("disk_pct", 97, 100),
    "load": ("load1", 8, 12),
    "network": ("net_rx_kbps", 800, 1200),
}


def load_data(path):
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp")
    if set(df.server) != set(SERVERS) or df.duplicated(["server", "timestamp"]).any():
        raise ValueError("Expected distinct timestamps for both known servers")
    for s in SERVERS:
        df[f"is_{s}"] = (df["server"] == s).astype(int)
    return df


def time_split(df, train_frac=0.8):
    """Train on the past, test on the most recent data (no shuffling)."""
    train, test = [], []
    for _, g in df.sort_values("timestamp").groupby("server"):
        cut = int(len(g) * train_frac)
        if not 0 < cut < len(g):
            raise ValueError("Each server needs training and held-out samples")
        train.append(g.iloc[:cut])
        test.append(g.iloc[cut:])
    return pd.concat(train), pd.concat(test)


def benchmark(test, seed=42):
    """Assign disjoint held-out samples to five incident types and controls."""
    rng = np.random.default_rng(seed)
    data = test.copy().reset_index(drop=True)
    data["scenario"] = "normal"
    for _, group in data.groupby("server"):
        if len(group) < 6:
            raise ValueError("Need at least six held-out points per server")
        indices = rng.permutation(group.index)
        count = max(1, len(group) // 12)
        for n, (scenario, (feature, low, high)) in enumerate(INCIDENT_RANGES.items()):
            rows = indices[n * count : (n + 1) * count]
            data.loc[rows, "scenario"] = scenario
            data.loc[rows, feature] = rng.uniform(low, high, count)
    return data


def score_report(y_true, y_pred, scores):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
    }


def zscore_baseline(train, test, threshold):
    """Simple rule: flag a point if any metric is far from the server's usual value."""
    stats = train.groupby("server")[METRICS].agg(["mean", "std"])
    scores = np.zeros(len(test))
    for server in SERVERS:
        mask = (test["server"] == server).to_numpy()
        if not mask.any() or server not in stats.index:
            continue
        mean = stats.loc[server].xs("mean", level=1)
        std = stats.loc[server].xs("std", level=1).replace(0, 1e-6).fillna(1e-6)
        z = ((test.loc[mask, METRICS] - mean) / std).abs()
        scores[mask] = z.max(axis=1).to_numpy()
    return (scores > threshold).astype(int), scores


def export_model(pipe, metrics, run_id, version, out):
    """Save the model in a plain folder so the API can load it without MLflow."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "model.joblib")
    meta = {
        "features": FEATURES,
        "servers": SERVERS,
        "model_name": MODEL_NAME,
        "model_version": str(version) if version else None,
        "mlflow_run_id": run_id,
        "model_sha256": hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Model exported to {out}/ (MLflow version {version})")


def fit_model(train, n_estimators, contamination, seed):
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=n_estimators, contamination=contamination, random_state=seed
                ),
            ),
        ]
    )
    return pipe.fit(train[FEATURES])


def evaluate(pipe, cases):
    features = cases[FEATURES]
    return score_report(
        cases.scenario != "normal", pipe.predict(features) == -1, -pipe.score_samples(features)
    )


def write_benchmark(df, path, seed, out):
    train, test = time_split(df)
    cases = benchmark(test, seed)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "benchmark-v1.csv"
    cases.to_csv(csv, index=False)
    manifest = {
        "version": 1,
        "seed": seed,
        "features": FEATURES,
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "scenario_counts": cases.groupby(["server", "scenario"]).size().unstack().to_dict(),
    }
    (out / "benchmark-v1.json").write_text(json.dumps(manifest, indent=2))
    return train, test, cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/metrics.csv")
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--contamination", type=float, default=0.01)
    p.add_argument("--z-threshold", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", TRACKING_URI))
    p.add_argument("--out", type=Path, default=Path("models/candidate"))
    p.add_argument("--benchmark-only", action="store_true")
    args = p.parse_args()

    df = load_data(args.csv)
    if len(df) < 200:
        raise SystemExit(f"Only {len(df)} rows. Collect more data first.")
    train, test, cases = write_benchmark(df, args.csv, args.seed, args.out)
    if not args.benchmark_only:
        track(args, train, test, cases)


def track(args, train, test, test_inj):
    y_true = test_inj.scenario != "normal"
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    # --- Baseline: z-score rule ---
    with mlflow.start_run(run_name="baseline-zscore"):
        mlflow.log_params({"model": "zscore", "z_threshold": args.z_threshold})
        pred, scores = zscore_baseline(train, test_inj, args.z_threshold)
        m = score_report(y_true, pred, scores)
        mlflow.log_metrics(m)
        print("Baseline z-score :", {k: round(v, 3) for k, v in m.items()})

    # --- Isolation Forest ---
    with mlflow.start_run(run_name="isolation-forest"):
        params = {
            "model": "isolation_forest",
            "n_estimators": args.n_estimators,
            "contamination": args.contamination,
            "seed": args.seed,
        }
        mlflow.log_params(params)
        mlflow.log_params(
            {"train_rows": len(train), "test_rows": len(test), "features": ",".join(FEATURES)}
        )

        pipe = fit_model(train, args.n_estimators, args.contamination, args.seed)
        mlflow.log_artifact(str(args.out / "benchmark-v1.json"))

        # Observed samples have no independent incident labels.
        observed_rate = (pipe.predict(test[FEATURES]) == -1).mean()

        m = evaluate(pipe, test_inj)
        mlflow.log_metrics({f"synthetic_{k}": v for k, v in m.items()})
        mlflow.log_metric("observed_anomaly_rate", float(observed_rate))
        print("Isolation Forest :", {k: round(v, 3) for k, v in m.items()})

        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            serialization_format="cloudpickle",
            input_example=train[FEATURES].head(5),
            registered_model_name=MODEL_NAME,
        )
        export_model(
            pipe,
            m,
            mlflow.active_run().info.run_id,
            getattr(info, "registered_model_version", None),
            args.out,
        )
    print(
        f"\nModel registered as '{MODEL_NAME}'. Open the UI with:\n"
        f"  mlflow ui --backend-store-uri {args.tracking_uri}"
    )


if __name__ == "__main__":
    main()
