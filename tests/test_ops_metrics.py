import pytest

from src.ops_metrics import record_operation


def test_operational_metrics_keep_bounded_pipeline_and_release_labels(tmp_path):
    metrics = tmp_path / "ops.prom"
    record_operation("collection", True, metrics)
    record_operation("collection", False, metrics)
    record_operation("deployment", "promoted", metrics)
    record_operation("deployment", "rolled_back", metrics)
    output = metrics.read_text()
    assert 'infra_pipeline_last_run_success{stage="collection"} 0' in output
    assert 'infra_pipeline_last_success_timestamp_seconds{stage="collection"}' in output
    assert 'infra_deployment_outcome_total{outcome="promoted"} 1' in output
    assert 'infra_deployment_last_outcome{outcome="rolled_back"} 1' in output
    assert "candidate-123" not in output


def test_metrics_reject_unbounded_labels(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        record_operation("deployment", "candidate-123", tmp_path / "ops.prom")
