"""Compute release evidence from the same labeled cases for both models."""

import json
import math
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from src.train import FEATURES, INCIDENT_RANGES, SERVERS, score_report


@dataclass(frozen=True)
class Policy:
    precision: float = 0.90
    recall: float = 0.80
    f1: float = 0.85
    roc_auc: float = 0.90
    false_positive_rate: float = 0.01
    latency_p95_ms: float = 100
    min_normal: int = 100
    min_incidents: int = 20

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid policy value: {name}")
            if name.startswith("min_"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"Invalid count: {name}")
            elif name == "latency_p95_ms":
                if value <= 0:
                    raise ValueError("Latency budget must be positive")
            elif not 0 <= value <= 1:
                raise ValueError(f"Invalid threshold: {name}")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text())) if path else cls()


def validate_cases(cases):
    expected = {"normal", *INCIDENT_RANGES}
    if set(cases.server) != set(SERVERS) or cases.duplicated(["server", "timestamp"]).any():
        raise ValueError("Missing server or duplicate case")
    if not np.isfinite(cases[FEATURES]).all().all():
        raise ValueError("Nonfinite feature")
    timestamps = pd.to_datetime(cases.timestamp, utc=True, errors="raise")
    if timestamps.isna().any():
        raise ValueError("Missing case timestamp")
    for server in SERVERS:
        if set(cases.loc[cases.server == server, "scenario"]) != expected:
            raise ValueError(f"Missing or unknown scenario for {server}")
        if not (cases[f"is_{server}"] == (cases.server == server)).all():
            raise ValueError("Inconsistent server features")


def latency_ms(model, features):
    timings = []
    for index in range(55):
        row = features.iloc[[index % len(features)]]
        start = perf_counter()
        model.predict(row)
        model.score_samples(row)
        if index >= 5:
            timings.append((perf_counter() - start) * 1000)
    return float(np.percentile(timings, 95))


def measure(model, cases):
    features = cases[FEATURES]
    prediction = np.asarray(model.predict(features))
    scores = -np.asarray(model.score_samples(features))
    if prediction.shape != (len(cases),) or not np.isin(prediction, [-1, 1]).all():
        raise ValueError("Invalid predictions")
    if scores.shape != prediction.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid anomaly scores")
    flags = prediction == -1
    labels = cases.scenario != "normal"
    metrics = score_report(labels, flags, scores)
    metrics["false_positive_rate"] = float(flags[~labels].mean())
    metrics["latency_p95_ms"] = latency_ms(model, features)
    counts = cases.assign(flag=flags).groupby(["server", "scenario"]).flag.agg(["size", "sum"])
    return {
        "metrics": metrics,
        "scenarios": counts.rename(columns={"size": "cases", "sum": "flagged"})
        .reset_index()
        .to_dict("records"),
    }


def decide(policy, challenger, champion, normal, incidents, bootstrap):
    failures = []
    if normal < policy.min_normal or incidents < policy.min_incidents:
        failures.append("insufficient labeled samples")
    for name, limit in asdict(policy).items():
        if name.startswith("min_"):
            continue
        for metrics in [challenger] + ([champion] if champion is not None else []):
            value = metrics.get(name)
            upper = math.inf if name == "latency_p95_ms" else 1
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or not 0 <= value <= upper
            ):
                failures.append(f"invalid or missing {name}")
                break
        else:
            maximum = name in {"false_positive_rate", "latency_p95_ms"}
            if (maximum and challenger[name] > limit) or (not maximum and challenger[name] < limit):
                failures.append(f"{name} outside threshold {limit}")
    if champion is None:
        if not bootstrap:
            failures.append("bootstrap approval required")
    elif not any(reason.startswith("invalid") for reason in failures):
        if challenger["f1"] <= champion["f1"]:
            failures.append("F1 did not improve")
        if challenger["recall"] < champion["recall"]:
            failures.append("recall regressed")
        if challenger["false_positive_rate"] > champion["false_positive_rate"]:
            failures.append("false positive rate regressed")
    return failures
