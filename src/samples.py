"""Validate raw telemetry before it enters a snapshot or training set."""

import numpy as np
import pandas as pd
import pandera.pandas as pa

from src.train import METRICS, SERVERS


def validate_samples(frame, *, minimum=100, now=None, max_age_minutes=5):
    columns = {
        "timestamp": pa.Column(pd.DatetimeTZDtype(tz="UTC", unit="ns"), coerce=True),
        "server": pa.Column(str, pa.Check.isin(SERVERS)),
    }
    for metric in METRICS:
        bounds = pa.Check.in_range(0, 100) if metric.endswith("_pct") else pa.Check.ge(0)
        columns[metric] = pa.Column(float, [bounds, pa.Check(np.isfinite)], coerce=True)
    schema = pa.DataFrameSchema(columns, unique=["timestamp", "server"], strict=True)
    data = schema.validate(frame).sort_values(["server", "timestamp"], ignore_index=True)
    groups = data.groupby("server").timestamp
    if set(groups.groups) != set(SERVERS) or groups.size().min() < minimum:
        raise ValueError(f"Need at least {minimum} samples from each server")
    if now is not None:
        oldest_allowed = now - pd.Timedelta(minutes=max_age_minutes)
        if (groups.max() < oldest_allowed).any() or data.timestamp.max() > now:
            raise ValueError("Stale or future live samples")
    return data


def exclude_incidents(data, windows):
    """Incident logs use the same vm/start_utc/duration_s fields as the lab."""
    if windows is None:
        return data
    keep = pd.Series(True, index=data.index)
    for incident in pd.read_csv(windows).loc[:, ["vm", "start_utc", "duration_s"]].itertuples():
        start = pd.Timestamp(incident.start_utc)
        if (
            incident.vm not in SERVERS
            or start.tz is None
            or not np.isfinite(incident.duration_s)
            or incident.duration_s <= 0
        ):
            raise ValueError("Invalid incident window")
        end = start + pd.Timedelta(seconds=incident.duration_s)
        keep &= ~((data.server == incident.vm) & data.timestamp.between(start, end))
    return data.loc[keep]
