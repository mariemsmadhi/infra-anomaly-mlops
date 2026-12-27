from dataclasses import asdict

import pytest

from src.quality import Policy, decide


def boundary_metrics():
    return {key: value for key, value in asdict(Policy()).items() if not key.startswith("min_")}


def test_inclusive_thresholds_and_explicit_bootstrap():
    metrics = boundary_metrics()
    assert not decide(Policy(), metrics, None, 100, 20, True)
    assert decide(Policy(), metrics, None, 100, 20, False) == ["bootstrap approval required"]
    assert "insufficient labeled samples" in decide(Policy(), metrics, None, 99, 20, True)
    assert "insufficient labeled samples" in decide(Policy(), metrics, None, 100, 19, True)


@pytest.mark.parametrize(
    "key,value",
    [
        ("precision", 0.89),
        ("recall", 0.79),
        ("f1", 0.849),
        ("roc_auc", 0.899),
        ("false_positive_rate", 0.011),
        ("latency_p95_ms", 100.01),
        ("f1", float("nan")),
        ("latency_p95_ms", -1),
        ("precision", None),
    ],
)
def test_bad_evidence_rejected(key, value):
    assert decide(Policy(), boundary_metrics() | {key: value}, None, 100, 20, True)


def test_missing_metrics_and_champion_regressions():
    good = boundary_metrics()
    assert decide(Policy(), {}, None, 100, 20, True)
    assert not decide(Policy(), good, good | {"f1": 0.8}, 100, 20, False)
    assert "F1 did not improve" in decide(Policy(), good, good, 100, 20, False)
    champion = good | {"f1": 0.8, "recall": 0.95, "false_positive_rate": 0}
    failures = decide(Policy(), good, champion, 100, 20, False)
    assert failures == ["recall regressed", "false positive rate regressed"]
