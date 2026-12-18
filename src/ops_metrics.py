"""Persist bounded-cardinality operational metrics for a Prometheus textfile collector."""

import fcntl
import json
import logging
import os
import time
from pathlib import Path

PIPELINES = ("collection", "training")
OUTCOMES = ("promoted", "rejected", "rolled_back")


def _render(state):
    lines = [
        "# HELP infra_pipeline_last_run_success Whether the latest pipeline run succeeded.",
        "# TYPE infra_pipeline_last_run_success gauge",
        "# HELP infra_pipeline_last_run_timestamp_seconds Unix timestamp of the latest pipeline run.",
        "# TYPE infra_pipeline_last_run_timestamp_seconds gauge",
        "# HELP infra_pipeline_last_success_timestamp_seconds Unix timestamp of the last successful run.",
        "# TYPE infra_pipeline_last_success_timestamp_seconds gauge",
    ]
    for name in PIPELINES:
        event = state.get("pipelines", {}).get(name, {})
        if "timestamp" in event:
            lines.append(f'infra_pipeline_last_run_success{{stage="{name}"}} {int(event["success"])}')
            lines.append(f'infra_pipeline_last_run_timestamp_seconds{{stage="{name}"}} {event["timestamp"]}')
            lines.append(
                f'infra_pipeline_last_success_timestamp_seconds{{stage="{name}"}} '
                f'{event.get("last_success", 0)}'
            )
    deployment = state.get("deployment", {})
    if deployment:
        lines.extend([
            "# HELP infra_deployment_last_outcome Latest verified release outcome.",
            "# TYPE infra_deployment_last_outcome gauge",
            "# HELP infra_deployment_outcome_total Number of recorded release outcomes.",
            "# TYPE infra_deployment_outcome_total counter",
        ])
        for outcome in OUTCOMES:
            lines.append(
                f'infra_deployment_last_outcome{{outcome="{outcome}"}} '
                f'{int(deployment.get("last_outcome") == outcome)}'
            )
            lines.append(
                f'infra_deployment_outcome_total{{outcome="{outcome}"}} '
                f'{deployment.get("counts", {}).get(outcome, 0)}'
            )
    return "\n".join(lines) + "\n"


def record_operation(name, outcome, path=None):
    """Record an allowlisted pipeline or release event; disabled unless a path is configured."""
    path = path or os.environ.get("OPS_METRICS_FILE")
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state_path = target.with_suffix(target.suffix + ".json")
    lock_path = target.with_suffix(target.suffix + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        now = time.time()
        if name in PIPELINES and type(outcome) is bool:
            pipelines = state.setdefault("pipelines", {})
            previous = pipelines.get(name, {})
            pipelines[name] = {
                "success": outcome,
                "timestamp": now,
                "last_success": now if outcome else previous.get("last_success", 0),
            }
        elif name == "deployment" and outcome in OUTCOMES:
            deployment = state.setdefault("deployment", {"counts": {}})
            deployment["last_outcome"] = outcome
            deployment["counts"][outcome] = deployment["counts"].get(outcome, 0) + 1
            deployment["timestamp"] = now
        else:
            raise ValueError("Unknown operational metric event")
        for destination, content in [
            (state_path, json.dumps(state, indent=2)),
            (target, _render(state)),
        ]:
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_text(content)
            temporary.replace(destination)
        fcntl.flock(lock, fcntl.LOCK_UN)


def record_safely(name, outcome):
    """Best-effort telemetry must never affect model training or a release decision."""
    try:
        record_operation(name, outcome)
    except Exception:
        logging.getLogger(__name__).exception("Could not record operational metric: %s", name)
