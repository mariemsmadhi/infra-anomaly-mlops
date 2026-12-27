"""Compare recent samples with a fixed training reference and gate drift responses."""

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import FEATURES, SERVERS

PSI_THRESHOLD = 0.2
DRIFT_SHARE_THRESHOLD = 0.3
MIN_SAMPLES_PER_SERVER = 100
PERSISTENCE_DAYS = 2
COOLDOWN_DAYS = 7


def read_samples(path):
    data = pd.read_csv(path, parse_dates=["timestamp"])
    required = {"timestamp", "server", *FEATURES}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")
    if set(data.server) != set(SERVERS) or data.duplicated(["server", "timestamp"]).any():
        raise ValueError("Samples must contain both servers without duplicate timestamps")
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True, errors="raise")
    if data.timestamp.isna().any() or not np.isfinite(data[FEATURES]).all().all():
        raise ValueError("Sample timestamps and features must be finite")
    return data


def _psi(reference, current):
    """Population stability index using reference quintiles as fixed bins."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 6)))
    if len(edges) < 2:
        changed = np.abs(current - edges[0]) > max(abs(edges[0]) * 0.1, 1e-6)
        return float(changed.mean() * 10)
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    observed = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.clip(expected, 1e-6, None)
    observed = np.clip(observed, 1e-6, None)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def _boolean_rate(values):
    if pd.api.types.is_bool_dtype(values):
        flags = values
    else:
        normalized = values.astype(str).str.lower()
        if not normalized.isin({"true", "false", "1", "0"}).all():
            raise ValueError("Anomaly flags must be boolean")
        flags = normalized.isin({"true", "1"})
    return float(flags.mean())


def compare(reference, current, minimum=MIN_SAMPLES_PER_SERVER):
    """Return feature drift and optional prediction-rate comparison; fail closed on small data."""
    for name, data in [("reference", reference), ("current", current)]:
        if set(data.server) != set(SERVERS):
            raise ValueError(f"{name} data must include both servers")
        if (data.groupby("server").size().reindex(SERVERS, fill_value=0) < minimum).any():
            raise ValueError(f"Insufficient {name} samples per server")
    if not np.isfinite(reference[FEATURES]).all().all() or not np.isfinite(
        current[FEATURES]
    ).all().all():
        raise ValueError("Drift input contains nonfinite features")

    feature_scores = {}
    for feature in FEATURES:
        scores = [
            _psi(reference.loc[reference.server == server, feature].to_numpy(),
                 current.loc[current.server == server, feature].to_numpy())
            for server in SERVERS
        ]
        feature_scores[feature] = max(scores)
    drifted = [feature for feature, score in feature_scores.items() if score >= PSI_THRESHOLD]
    anomaly_rate = None
    if "anomaly" in reference and "anomaly" in current:
        anomaly_rate = {
            "reference": _boolean_rate(reference.anomaly),
            "current": _boolean_rate(current.anomaly),
        }
        anomaly_rate["change"] = anomaly_rate["current"] - anomaly_rate["reference"]
    share = len(drifted) / len(FEATURES)
    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "feature_psi": feature_scores,
        "drifted_features": drifted,
        "drifted_feature_share": share,
        "anomaly_rate": anomaly_rate,
        "drift": share >= DRIFT_SHARE_THRESHOLD,
    }


def incident_active(path, now):
    if not path:
        return False
    incidents = pd.read_csv(path, parse_dates=["start_utc"])
    for row in incidents.itertuples():
        start = pd.Timestamp(row.start_utc)
        if start.tzinfo is None:
            raise ValueError("Incident timestamps must include a timezone")
        if start <= now < start + pd.Timedelta(seconds=int(row.duration_s)):
            return True
    return False


def assess_drift(reference_path, current_path, state_path, incidents=None, outage=False, now=None):
    now = now or datetime.now(timezone.utc)
    now = now.astimezone(timezone.utc)
    reference, current = read_samples(reference_path), read_samples(current_path)
    result = compare(reference, current)
    reference_hash = hashlib.sha256(Path(reference_path).read_bytes()).hexdigest()
    state_file = Path(state_path)
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    today = now.date().isoformat()
    active_incident = incident_active(incidents, pd.Timestamp(now))
    suppressed = bool(outage or active_incident)
    previous_day = (now.date() - timedelta(days=1)).isoformat()
    if suppressed or not result["drift"]:
        consecutive = 0
        last_day = None
    elif state.get("reference_sha256") == reference_hash and state.get("last_day") == today:
        consecutive = state.get("consecutive_days", 0)
        last_day = today
    elif state.get("reference_sha256") == reference_hash and state.get("last_day") == previous_day:
        consecutive = state.get("consecutive_days", 0) + 1
        last_day = today
    else:
        consecutive, last_day = 1, today
    cooldown_until = state.get("cooldown_until")
    in_cooldown = cooldown_until is not None and today < cooldown_until
    trigger = result["drift"] and consecutive >= PERSISTENCE_DAYS and not suppressed and not in_cooldown
    if trigger:
        cooldown_until = (now.date() + timedelta(days=COOLDOWN_DAYS)).isoformat()
    result.update(
        reference_sha256=reference_hash,
        checked_at=now.isoformat(),
        suppressed=suppressed,
        suppression_reason="outage" if outage else ("active incident" if active_incident else None),
        consecutive_drift_days=consecutive,
        cooldown_until=cooldown_until,
        retraining_recommended=trigger,
    )
    state_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_file.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "reference_sha256": reference_hash,
        "last_day": last_day,
        "consecutive_days": consecutive,
        "cooldown_until": cooldown_until,
    }, indent=2))
    temporary.replace(state_file)
    return result


def write_metrics(path, result):
    """Write bounded-cardinality Prometheus textfile metrics for a textfile collector."""
    lines = [
        "# HELP infra_drift_detected Whether persistent data drift is present.",
        "# TYPE infra_drift_detected gauge",
        f"infra_drift_detected {int(result['retraining_recommended'])}",
        "# HELP infra_drifted_feature_share Share of monitored features over the drift threshold.",
        "# TYPE infra_drifted_feature_share gauge",
        f"infra_drifted_feature_share {result['drifted_feature_share']}",
        "# HELP infra_recent_sample_rows Number of validated recent samples.",
        "# TYPE infra_recent_sample_rows gauge",
        f"infra_recent_sample_rows {result['current_rows']}",
    ]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Versioned training reference CSV")
    parser.add_argument("--current", required=True, help="Recent samples CSV")
    parser.add_argument("--state", default="state/drift.json")
    parser.add_argument("--report", default="reports/drift.json")
    parser.add_argument("--metrics", help="Optional Prometheus textfile collector output")
    parser.add_argument("--incidents", help="Known incidents CSV; active windows suppress recommendations")
    parser.add_argument("--outage", action="store_true", help="Suppress recommendations during an outage")
    args = parser.parse_args()
    result = assess_drift(
        args.reference, args.current, args.state, args.incidents, args.outage
    )
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2))
    if args.metrics:
        write_metrics(args.metrics, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
