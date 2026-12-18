import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.train import (
    FEATURES,
    SERVERS,
    benchmark,
    fit_model,
    load_data,
    time_split,
    write_benchmark,
)

SOURCE = Path(__file__).resolve().parents[1] / "data/metrics.csv"


def test_split_and_fit_use_only_past_samples():
    data = load_data(SOURCE)
    train, test = time_split(data.sample(frac=1, random_state=4))
    assert set(train.index).isdisjoint(test.index)
    for server in SERVERS:
        assert (
            train[train.server == server].timestamp.max()
            < test[test.server == server].timestamp.min()
        )
        assert (data[f"is_{server}"] == (data.server == server)).all()
    model = fit_model(train, 5, 0.01, 42)
    assert list(model.feature_names_in_) == FEATURES
    np.testing.assert_allclose(model["scale"].mean_, train[FEATURES].mean())


def test_benchmark_manifest_and_reproducibility(tmp_path):
    data = load_data(SOURCE)
    _, test, cases = write_benchmark(data, SOURCE, 42, tmp_path)
    cases_again = benchmark(test, 42)
    assert cases.equals(cases_again)
    assert not cases.equals(benchmark(test, 43))
    manifest = json.loads((tmp_path / "benchmark-v1.json").read_text())
    assert manifest["source_sha256"] == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert manifest["features"] == FEATURES
    for scenario in ["normal", "cpu", "memory", "disk", "load", "network"]:
        for server in SERVERS:
            count = ((cases.scenario == scenario) & (cases.server == server)).sum()
            assert count == manifest["scenario_counts"][scenario][server] > 0
    with pytest.raises(ValueError, match="six held-out"):
        benchmark(test.head(5))
