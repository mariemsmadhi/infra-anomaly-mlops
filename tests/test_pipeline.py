from pathlib import Path

import pandas as pd
import pytest
from mlflow import MlflowClient
from pandera.errors import SchemaError

from src.pipeline import merge_snapshot, prepare, read_samples, register, train_candidate
from src.samples import validate_samples

SOURCE = Path(__file__).resolve().parents[1] / "data/metrics.csv"


@pytest.mark.parametrize(
    "failure", ["duplicate", "server", "range", "infinite", "column", "coverage", "stale"]
)
def test_bad_collection_preserves_last_good_snapshot(tmp_path, failure):
    data = read_samples(SOURCE)
    merge_snapshot(data, tmp_path)
    path = tmp_path / "samples.csv"
    original = path.read_bytes()
    now = None
    if failure == "duplicate":
        data = pd.concat([data, data.head(1)])
    elif failure == "server":
        data = data[data.server == "db01"]
    elif failure == "range":
        data.loc[0, "cpu_pct"] = 101
    elif failure == "infinite":
        data.loc[0, "load1"] = float("inf")
    elif failure == "column":
        data = data.drop(columns="disk_pct")
    elif failure == "coverage":
        data = data.groupby("server").head(10)
    else:
        now = pd.Timestamp("2030-01-01", tz="UTC")
    with pytest.raises((ValueError, SchemaError)):
        merge_snapshot(data, tmp_path, now=now)
    assert path.read_bytes() == original


def test_overlapping_collection_and_incident_exclusion(tmp_path):
    data = read_samples(SOURCE)
    merge_snapshot(data, tmp_path)
    assert merge_snapshot(data, tmp_path) == len(data)
    incident = validate_samples(data).iloc[0]
    windows = tmp_path / "incidents.csv"
    windows.write_text(f"vm,start_utc,duration_s\n{incident.server},{incident.timestamp},1\n")
    train, test, _ = prepare(tmp_path, tmp_path, windows, None, 42)
    assert not ((train.server == incident.server) & (train.timestamp == incident.timestamp)).any()
    assert len(train) + len(test) == len(data) - 1


def test_candidate_registration_is_idempotent(tmp_path):
    workspace = tmp_path / "workspace"
    merge_snapshot(read_samples(SOURCE), workspace)
    staging = workspace / "staging"
    staging.mkdir()
    train, held_out, cases = prepare(workspace, staging, None, None, 42)
    model, metrics = train_candidate(train, held_out, cases, 42, 10)
    uri = f"sqlite:///{tmp_path}/registry.db"
    candidate = register(staging, uri, model, metrics, 42, 10)
    assert register(staging, uri, model, metrics, 42, 10) == candidate
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    assert len(client.search_model_versions()) == 1
    run = client.get_run(candidate["run_id"])
    assert run.info.status == "FINISHED"
    assert run.data.metrics == metrics
    artifacts = {item.path for item in client.list_artifacts(run.info.run_id, "candidate")}
    assert artifacts == {
        f"candidate/{name}"
        for name in [
            "benchmark-v1.csv",
            "benchmark-v1.json",
            "training-source.csv",
            "model.joblib",
            "metadata.json",
        ]
    }
