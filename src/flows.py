"""Prefect entry points; data validation and candidate registration live in pipeline.py."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from prefect import flow, task

from src.candidate import Registry, assess
from src.collect_metrics import collect
from src.ops_metrics import record_safely
from src.pipeline import (
    merge_snapshot,
    prepare,
    read_samples,
    register,
    train_candidate,
    workspace_lock,
)
from src.train import SERVERS


@task(retries=2, retry_delay_seconds=[2, 5], persist_result=False)
def fetch_live(root, url, now):
    end = now.floor("min")
    start = end - pd.Timedelta(hours=1)
    snapshot = root / "samples.csv"
    if snapshot.exists():
        previous = pd.read_csv(snapshot, usecols=["server", "timestamp"], parse_dates=["timestamp"])
        watermark = previous.groupby("server").timestamp.max().min()
        start = min(start, watermark.floor("min"))
    else:
        start = end - pd.Timedelta(hours=24)
    batch = collect(start, end, url=url)
    # A valid last sample must not hide large holes in a live scrape.
    expected = int((end - start).total_seconds() / 60) + 1
    counts = batch.groupby("server").size().reindex(SERVERS, fill_value=0)
    if (counts < expected * 0.95).any():
        raise ValueError("Incomplete live query window")
    return batch


save_samples = task(merge_snapshot, persist_result=False)
prepare_training = task(prepare, persist_result=False)
fit_and_evaluate = task(train_candidate, persist_result=False)
register_candidate = task(register, persist_result=False)


@flow(name="collect-samples", persist_result=False)
def collect_flow(workspace: str, fixture: str | None = None, url: str | None = None):
    if bool(fixture) == bool(url):
        raise ValueError("Choose one fixture or Prometheus URL")
    root = Path(workspace)
    now = pd.Timestamp.now("UTC") if url else None
    try:
        data = fetch_live(root, url, now) if url else read_samples(fixture)
        result = save_samples(data, root, now=now)
    except Exception:
        record_safely("collection", False)
        raise
    record_safely("collection", True)
    return result


@flow(name="train-candidate", persist_result=False)
def training_flow(
    workspace: str,
    tracking_uri: str,
    windows: str | None = None,
    live: bool = True,
    seed: int = 42,
    trees: int = 200,
):
    root = Path(workspace)
    now = pd.Timestamp.now("UTC") if live else None
    try:
        with workspace_lock(root, "training"), TemporaryDirectory(dir=root) as directory:
            staging = Path(directory)
            train, held_out, cases = prepare_training(root, staging, windows, now, seed)
            model, metrics = fit_and_evaluate(train, held_out, cases, seed, trees)
            candidate = register_candidate(staging, tracking_uri, model, metrics, seed, trees)
            registry = Registry(tracking_uri, root / "artifacts")
            ref = registry.reference(candidate["version"])
            decision = assess(registry, ref, staging / "assessment")
            registry.client.log_dict(ref.run_id, decision, "evaluation/decision.json")
            result = {
                **candidate,
                "digest": ref.digest,
                "accepted": decision["accepted"],
                "failures": decision["failures"],
            }
    except Exception:
        record_safely("training", False)
        raise
    record_safely("training", True)
    return result
