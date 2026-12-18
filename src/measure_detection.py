"""Compare injected faults with monitor verdicts and write a machine-readable report."""

import argparse
import json
from pathlib import Path

import pandas as pd

SERVERS = ("web01", "db01")
TARGETS = {"cpu": 60, "mem": 60, "disk": 90, "network": 90}


def analyze(monitor, injections, grace=60, cooldown=180):
    """Return per-run results and calm-window false-alarm statistics."""
    required_monitor = {"timestamp", "server", "anomaly", "score"}
    required_injections = {"start_utc", "scenario", "vm", "duration_s"}
    if not required_monitor.issubset(monitor.columns) or not required_injections.issubset(
        injections.columns
    ):
        raise ValueError("Missing monitor or injection columns")
    monitor = monitor.copy()
    injections = injections.copy()
    monitor["timestamp"] = pd.to_datetime(monitor.timestamp, utc=True, errors="raise")
    injections["start_utc"] = pd.to_datetime(injections.start_utc, utc=True, errors="raise")
    monitor["anomaly"] = monitor.anomaly.astype(str).str.lower().eq("true")
    if monitor.timestamp.isna().any() or injections.start_utc.isna().any():
        raise ValueError("Missing timestamp")
    if not set(monitor.server).issubset(SERVERS) or not set(injections.vm).issubset(SERVERS):
        raise ValueError("Unknown server")
    if (injections.duration_s.astype(int) <= 0).any() or grace < 0 or cooldown < 0:
        raise ValueError("Durations and windows must be nonnegative")

    records, busy = [], pd.Series(False, index=monitor.index)
    observed_pairs = set()
    for incident in injections.itertuples():
        start = incident.start_utc
        end = start + pd.Timedelta(seconds=int(incident.duration_s))
        server_rows = monitor.server == incident.vm
        window = monitor[
            server_rows
            & (monitor.timestamp >= start)
            & (monitor.timestamp <= end + pd.Timedelta(seconds=grace))
        ]
        hits = window[window.anomaly]
        delay = int((hits.timestamp.iloc[0] - start).total_seconds()) if not hits.empty else None
        detected = delay is not None
        scenario_key = str(incident.scenario).lower()
        scenario_key = "mem" if scenario_key == "memory" else scenario_key
        target = TARGETS.get(scenario_key)
        status = "yes" if detected else ("NO DATA" if window.empty else "NO")
        records.append(
            {
                "scenario": incident.scenario,
                "server": incident.vm,
                "status": status,
                "delay_seconds": delay,
                "max_score": float(window.score.max()) if not window.empty else None,
                "target_seconds": target,
                "target_met": bool(detected and (target is None or delay <= target)),
            }
        )
        observed_pairs.add((scenario_key, incident.vm))
        busy |= server_rows & (monitor.timestamp >= start) & (
            monitor.timestamp <= end + pd.Timedelta(seconds=cooldown)
        )

    for scenario in TARGETS:
        for server in SERVERS:
            if (scenario, server) not in observed_pairs:
                records.append(
                    {
                        "scenario": scenario,
                        "server": server,
                        "status": "unmeasured",
                        "delay_seconds": None,
                        "max_score": None,
                        "target_seconds": TARGETS[scenario],
                        "target_met": None,
                    }
                )
    calm = monitor[~busy]
    false_alarms = int(calm.anomaly.sum())
    summary = {
        "checks_outside_fault_windows": len(calm),
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / len(calm) if len(calm) else None,
        "measured_runs": len(injections),
    }
    return {"runs": records, "summary": summary}


def render_table(report):
    lines = ["| Scenario | Server | Status | Detection (s) | Max score | Target (s) |",
             "|---|---|---|---:|---:|---:|"]
    for row in report["runs"]:
        values = [row["scenario"], row["server"], row["status"],
                  row["delay_seconds"] if row["delay_seconds"] is not None else "-",
                  f"{row['max_score']:.3f}" if row["max_score"] is not None else "-",
                  row["target_seconds"] if row["target_seconds"] is not None else "-"]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    summary = report["summary"]
    if summary["false_alarm_rate"] is not None:
        lines.append(
            f"\nFalse alarms outside fault windows: {summary['false_alarms']} / "
            f"{summary['checks_outside_fault_windows']} checks "
            f"({100 * summary['false_alarm_rate']:.1f} %)."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor", default="logs/monitor.csv")
    parser.add_argument("--injections", default="logs/injections.csv")
    parser.add_argument("--grace", type=int, default=60)
    parser.add_argument("--cooldown", type=int, default=180)
    parser.add_argument("--format", choices=("table", "json", "csv"), default="table")
    parser.add_argument("--out", help="Write the selected report to this path")
    args = parser.parse_args()
    report = analyze(pd.read_csv(args.monitor), pd.read_csv(args.injections), args.grace, args.cooldown)
    if args.format == "json":
        content = json.dumps(report, indent=2)
    elif args.format == "csv":
        content = pd.DataFrame(report["runs"]).to_csv(index=False)
    else:
        content = render_table(report)
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content + ("\n" if not content.endswith("\n") else ""))
    else:
        print(content)


if __name__ == "__main__":
    main()
