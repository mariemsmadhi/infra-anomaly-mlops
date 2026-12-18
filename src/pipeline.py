"""Snapshot and register candidates in a shared, single-host workspace."""

import fcntl
import hashlib
import json
from contextlib import contextmanager

import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.samples import exclude_incidents, validate_samples
from src.train import (
    EXPERIMENT,
    FEATURES,
    MODEL_NAME,
    evaluate,
    export_model,
    fit_model,
    load_data,
    write_benchmark,
)


@contextmanager
def workspace_lock(root, name):
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_samples(path):
    return pd.read_csv(path)


def merge_snapshot(incoming, root, *, now=None, minimum=45):
    batch = validate_samples(incoming, minimum=minimum, now=now)
    path = root / "samples.csv"
    with workspace_lock(root, "collection"):
        if path.exists():
            existing = validate_samples(read_samples(path), minimum=1)
            # The upstream query overlaps the previous successful collection.
            batch = pd.concat([existing, batch]).drop_duplicates(
                ["server", "timestamp"], keep="last"
            )
        batch = validate_samples(batch, minimum=minimum)
        staging = path.with_suffix(".tmp")
        batch.to_csv(staging, index=False)
        staging.replace(path)
    return len(batch)


def prepare(root, staging, windows, now, seed):
    # Collection runs hourly; allow one interval plus a 15-minute scheduling margin.
    samples = validate_samples(read_samples(root / "samples.csv"), now=now, max_age_minutes=75)
    clean = validate_samples(exclude_incidents(samples, windows))
    path = staging / "training-source.csv"
    clean.to_csv(path, index=False)
    return write_benchmark(load_data(path), path, seed, staging)


def train_candidate(train, test, cases, seed, trees):
    model = fit_model(train, trees, 0.01, seed)
    metrics = {f"synthetic_{key}": value for key, value in evaluate(model, cases).items()}
    metrics["observed_anomaly_rate"] = float((model.predict(test[FEATURES]) == -1).mean())
    return model, metrics


def register(staging, uri, model, metrics, seed, trees):
    manifest = json.loads((staging / "benchmark-v1.json").read_text())
    params = {
        "source_sha256": manifest["source_sha256"],
        "benchmark_sha256": manifest["benchmark_sha256"],
        "seed": seed,
        "n_estimators": trees,
        "contamination": 0.01,
        "recipe": "iforest-v1",
    }
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}' AND tags.candidate_key = '{key}'"
    )
    if versions:
        return {"version": versions[0].version, "run_id": versions[0].run_id}
    experiment = client.get_experiment_by_name(EXPERIMENT)
    location = (
        (staging.parent / "artifacts").resolve().as_uri() if uri.startswith("sqlite:") else None
    )
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT, location)
    )
    run_id = client.create_run(experiment_id).info.run_id
    try:
        for name, value in params.items():
            client.log_param(run_id, name, value)
        for name, value in metrics.items():
            client.log_metric(run_id, name, value)
        export_model(model, metrics, run_id, None, staging)
        metadata = json.loads((staging / "metadata.json").read_text())
        client.log_artifacts(run_id, str(staging), "candidate")
        try:
            client.create_registered_model(MODEL_NAME)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        version = client.create_model_version(
            MODEL_NAME,
            f"runs:/{run_id}/candidate",
            run_id,
            tags={"candidate_key": key, "model_sha256": metadata["model_sha256"]},
        )
    except Exception:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id)
    client.set_registered_model_alias(MODEL_NAME, "challenger", version.version)
    return {"version": version.version, "run_id": run_id}
