"""Run a fixture in isolation or serve the two opt-in live schedules."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("--csv", default="data/metrics.csv")
    fixture.add_argument("--workspace", type=Path, required=True)
    fixture.add_argument("--incidents")
    live = commands.add_parser("serve")
    live.add_argument("--workspace", required=True)
    live.add_argument("--url", required=True)
    live.add_argument("--tracking-uri", required=True)
    live.add_argument("--incidents")
    args = parser.parse_args()

    if args.command == "fixture":
        root = args.workspace.resolve()
        root.mkdir(parents=True, exist_ok=True)
        os.environ.update(
            PREFECT_HOME=str(root / "prefect"),
            PREFECT_API_URL="",
            PREFECT_SERVER_ANALYTICS_ENABLED="false",
            MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING="false",
        )
        from prefect.testing.utilities import prefect_test_harness

        from src.flows import collect_flow, training_flow

        with prefect_test_harness():
            collect_flow(str(root), fixture=args.csv)
            result = training_flow(
                str(root), f"sqlite:///{root}/registry.db", args.incidents, live=False
            )
        print(json.dumps(result))
    else:
        from prefect import serve

        from src.flows import collect_flow, training_flow

        serve(
            collect_flow.to_deployment(
                name="hourly",
                cron="0 * * * *",
                parameters={"workspace": args.workspace, "url": args.url},
            ),
            training_flow.to_deployment(
                name="weekly",
                cron="15 2 * * 0",
                parameters={
                    "workspace": args.workspace,
                    "tracking_uri": args.tracking_uri,
                    "windows": args.incidents,
                },
            ),
        )


if __name__ == "__main__":
    main()
