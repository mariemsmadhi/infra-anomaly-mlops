import pandas as pd

from src.measure_detection import analyze, render_table


def test_report_marks_missing_runs_unmeasured_and_measures_false_alarms():
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    monitor = pd.DataFrame(
        [
            {"timestamp": start, "server": "web01", "anomaly": False, "score": 0.1},
            {
                "timestamp": start + pd.Timedelta(seconds=30),
                "server": "web01",
                "anomaly": True,
                "score": 2.0,
            },
            {
                "timestamp": start + pd.Timedelta(minutes=10),
                "server": "db01",
                "anomaly": True,
                "score": 1.0,
            },
        ]
    )
    injections = pd.DataFrame(
        [{"start_utc": start, "scenario": "cpu", "vm": "web01", "duration_s": 60}]
    )
    report = analyze(monitor, injections)
    cpu = next(row for row in report["runs"] if row["scenario"] == "cpu")
    assert cpu["status"] == "yes"
    assert cpu["delay_seconds"] == 30
    assert cpu["target_met"]
    assert any(row["scenario"] == "disk" and row["status"] == "unmeasured"
               for row in report["runs"])
    assert report["summary"] == {
        "checks_outside_fault_windows": 1,
        "false_alarms": 1,
        "false_alarm_rate": 1.0,
        "measured_runs": 1,
    }
    assert "unmeasured" in render_table(report)


def test_fault_with_no_monitor_coverage_is_not_a_pass():
    monitor = pd.DataFrame(columns=["timestamp", "server", "anomaly", "score"])
    injections = pd.DataFrame(
        [{"start_utc": "2026-01-01T00:00:00Z", "scenario": "disk", "vm": "db01", "duration_s": 30}]
    )
    report = analyze(monitor, injections)
    disk = next(row for row in report["runs"] if row["scenario"] == "disk" and row["server"] == "db01")
    assert disk["status"] == "NO DATA"
    assert disk["target_met"] is False
