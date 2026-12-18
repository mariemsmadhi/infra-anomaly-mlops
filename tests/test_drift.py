import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.drift import assess_drift, compare, write_metrics
from src.train import FEATURES, SERVERS


def samples(shift=False, count=120):
    rows = []
    for server in SERVERS:
        for index in range(count):
            values = dict.fromkeys(FEATURES, 1.0)
            if shift:
                values.update(cpu_pct=80.0, mem_pct=80.0, disk_pct=80.0)
            rows.append(
                {
                    "timestamp": pd.Timestamp("2026-01-01", tz="UTC")
                    + pd.Timedelta(minutes=index),
                    "server": server,
                    **values,
                }
            )
    return pd.DataFrame(rows)


def test_drift_requires_enough_samples_and_detects_constant_feature_shift():
    with pytest.raises(ValueError, match="Insufficient"):
        compare(samples(count=99), samples(count=99))
    report = compare(samples(), samples(shift=True))
    assert report["drift"]
    assert report["drifted_features"] == ["cpu_pct", "mem_pct", "disk_pct"]


def test_persistent_drift_respects_incidents_cooldown_and_exports_metrics(tmp_path):
    reference, current = tmp_path / "reference.csv", tmp_path / "current.csv"
    samples().to_csv(reference, index=False)
    samples(shift=True).to_csv(current, index=False)
    state = tmp_path / "state/drift.json"
    first_day = datetime(2026, 12, 1, tzinfo=timezone.utc)
    first = assess_drift(reference, current, state, now=first_day)
    assert not first["retraining_recommended"]

    incident = tmp_path / "incidents.csv"
    active = first_day + timedelta(days=1)
    incident.write_text(f"start_utc,duration_s\n{active.isoformat()},600\n")
    suppressed = assess_drift(reference, current, state, incidents=incident, now=active)
    assert suppressed["suppressed"]
    assert not suppressed["retraining_recommended"]

    post_incident = assess_drift(reference, current, state, now=active + timedelta(days=1))
    assert not post_incident["retraining_recommended"]
    second = assess_drift(reference, current, state, now=active + timedelta(days=2))
    assert second["retraining_recommended"]
    write_metrics(tmp_path / "metrics/drift.prom", second)
    assert "infra_drift_detected 1" in (tmp_path / "metrics/drift.prom").read_text()

    state_data = json.loads(state.read_text())
    assert state_data["cooldown_until"] == "2026-12-11"
    later = assess_drift(reference, current, state, now=active + timedelta(days=3))
    assert not later["retraining_recommended"]
    assert later["cooldown_until"] == "2026-12-11"
