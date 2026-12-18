import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import release
from src.candidate import Registry, assess
from src.pipeline import merge_snapshot, prepare, register
from src.quality import Policy
from src.train import FEATURES, METRICS, SERVERS


class FixtureDetector:
    """Controlled predictions let the integration test exercise real policy thresholds."""

    feature_names_in_ = np.array(FEATURES)

    def __init__(self, detect_all):
        self.detect_all = detect_all

    def score_samples(self, rows):
        scores = rows[METRICS].max(axis=1).to_numpy(copy=True)
        if not self.detect_all:
            scores[(rows.is_db01 == 1) & (rows.disk_pct > 90)] = 1.0
        return -scores

    def predict(self, rows):
        return np.where(self.score_samples(rows) < -4, -1, 1)


def make_candidate(workspace, registry, uri, seed, detect_all):
    staging = workspace / f"stage-{seed}"
    staging.mkdir()
    prepare(workspace, staging, None, None, seed)
    candidate = register(staging, uri, FixtureDetector(detect_all), {}, seed, 1)
    return registry.reference(candidate["version"])


def test_verified_release_and_recovery(tmp_path, monkeypatch):
    workspace = tmp_path / "training"
    times = pd.date_range("2026-01-01", periods=1000, freq="min", tz="UTC")
    data = [
        {"timestamp": ts, "server": server, **dict.fromkeys(METRICS, 1.0)}
        for ts in times
        for server in SERVERS
    ]
    merge_snapshot(pd.DataFrame(data), workspace)
    uri = f"sqlite:///{tmp_path}/registry.db"
    registry = Registry(uri, workspace / "artifacts")
    first = make_candidate(workspace, registry, uri, 41, False)
    root = tmp_path / "serving"
    previous = root / "releases/bundled"
    shutil.copytree(Path(__file__).resolve().parents[1] / "models/current", previous)
    (root / "current").symlink_to(previous)
    monkeypatch.setenv("MODEL_DIR", str(root / "current"))

    with TestClient(app) as api:
        monkeypatch.setattr(release.requests, "get", lambda url, **kwargs: api.get(url))
        monkeypatch.setattr(
            release.requests, "post", lambda url, **kwargs: api.post(url, json=kwargs.get("json"))
        )

        def deploy(ref, bootstrap=False):
            return release.deploy(
                registry, ref, workspace, root, "http://testserver", Policy(), bootstrap
            )

        assert not deploy(first)["accepted"]
        assert deploy(first, bootstrap=True)["outcome"] == "promoted"
        assert registry.aliases() == {"champion": first.version}
        second = make_candidate(workspace, registry, uri, 42, True)
        stale = deploy(first)
        assert stale["failures"] == ["Stale challenger"]
        bad_digest = replace(second, digest="0" * 64)
        assert "identity" in deploy(bad_digest)["failures"][0]
        healthy_aliases = registry.aliases()
        real_smoke = release.smoke

        def fail_new_reload(api_url, expected, reload=False):
            if reload and expected["model_sha256"] == second.digest:
                raise RuntimeError("simulated reload error")
            return real_smoke(api_url, expected, reload)

        with monkeypatch.context() as failure:
            failure.setattr(release, "smoke", fail_new_reload)
            with pytest.raises(RuntimeError, match="verified rollback"):
                deploy(second)
        assert registry.aliases() == healthy_aliases
        assert api.get("/health").json()["run_id"] == first.run_id
        assert json.loads((root / "last-release.json").read_text())["outcome"] == "rolled_back"
        result = deploy(second)
        assert result["outcome"] == "promoted"
        assert result["challenger"]["metrics"]["f1"] > result["champion"]["metrics"]["f1"]
        assert registry.aliases() == {"previous": first.version, "champion": second.version}
        release.rollback(registry, second, workspace, root, "http://testserver")
        assert registry.aliases() == healthy_aliases
        assert api.get("/health").json()["model_sha256"] == first.digest
        assert not (root / "pending.json").exists()

    rejecting = Registry(uri, tmp_path / "untrusted")
    assert "trusted local root" in assess(rejecting, second, tmp_path / "reject")["failures"][0]
