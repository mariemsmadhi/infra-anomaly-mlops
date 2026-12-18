"""Check or deploy a pinned candidate from a configured, trusted MLflow registry."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from src.candidate import Reference, Registry, assess
from src.quality import Policy
from src.release import deploy, rollback, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "deploy", "rollback"])
    parser.add_argument("--version", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        ref = Reference(args.version, args.run_id, args.digest)
        policy = Policy.load(args.policy)
        registry = Registry(os.environ["MLFLOW_TRACKING_URI"], os.getenv("TRUSTED_ARTIFACT_ROOT"))
        if args.command in {"deploy", "rollback"}:
            workspace = Path(os.environ["PIPELINE_WORKSPACE"])
            root = Path(os.environ["SERVING_ROOT"])
            api = os.environ["SERVING_API"]
            if args.command == "deploy":
                report = deploy(registry, ref, workspace, root, api, policy, args.bootstrap)
            else:
                report = rollback(registry, ref, workspace, root, api)
        else:
            with TemporaryDirectory() as tmp:
                report = assess(registry, ref, Path(tmp), policy, args.bootstrap)
    except Exception as error:
        report = {"accepted": False, "failures": [str(error)]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    print(json.dumps(report))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
