"""Resolve immutable registry identities before loading trusted training artifacts."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import joblib
import pandas as pd
from mlflow import MlflowClient

from src.quality import Policy, decide, measure, validate_cases
from src.train import FEATURES, MODEL_NAME, SERVERS, load_data, time_split


@dataclass(frozen=True)
class Reference:
    version: str
    run_id: str
    digest: str

    def __post_init__(self):
        if not re.fullmatch(r"[1-9]\d*", self.version) or not re.fullmatch(
            "[0-9a-f]{32}", self.run_id
        ):
            raise ValueError("Invalid version or run ID")
        if not re.fullmatch("[0-9a-f]{64}", self.digest):
            raise ValueError("Expected SHA-256 digest")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Registry:
    def __init__(self, uri, artifact_root=None):
        self.client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        self.artifact_root = Path(artifact_root).resolve() if artifact_root else None
        self.remote = urlsplit(uri).scheme in {"http", "https"}

    def aliases(self):
        aliases = self.client.get_registered_model(MODEL_NAME).aliases
        return {name: str(version) for name, version in aliases.items()}

    def reference(self, version):
        entry = self.client.get_model_version(MODEL_NAME, str(version))
        if entry.source != f"runs:/{entry.run_id}/candidate":
            raise ValueError("Unexpected model source")
        return Reference(str(entry.version), entry.run_id, entry.tags["model_sha256"])

    def fetch(self, ref, directory):
        if self.reference(ref.version) != ref:
            raise ValueError("Registry identity does not match pinned candidate")
        run = self.client.get_run(ref.run_id)
        uri = urlsplit(run.info.artifact_uri)
        if run.info.status != "FINISHED":
            raise ValueError("Training run is not finished")
        if self.remote:
            if (
                uri.scheme != "mlflow-artifacts"
                or uri.netloc
                or ".." in unquote(uri.path).split("/")
            ):
                raise ValueError("Expected artifacts served by the configured tracking server")
        elif (
            uri.scheme != "file"
            or uri.netloc
            or not self.artifact_root
            or not Path(unquote(uri.path)).resolve().is_relative_to(self.artifact_root)
        ):
            raise ValueError("Run artifacts outside trusted local root")
        folder = directory / "candidate"
        folder.mkdir(parents=True)
        for name in ["model.joblib", "metadata.json", "benchmark-v1.csv", "training-source.csv"]:
            path = Path(
                self.client.download_artifacts(ref.run_id, f"candidate/{name}", str(folder))
            )
            if path.resolve() != folder.resolve() / name:
                raise ValueError("Unexpected downloaded artifact path")
        metadata = json.loads((folder / "metadata.json").read_text())
        if (
            metadata["mlflow_run_id"] != ref.run_id
            or metadata["model_sha256"] != ref.digest
            or sha(folder / "model.joblib") != ref.digest
        ):
            raise ValueError("Model digest or run identity mismatch")
        if metadata["features"] != FEATURES or metadata["servers"] != SERVERS:
            raise ValueError("Unexpected schema")
        for filename, param in [
            ("benchmark-v1.csv", "benchmark_sha256"),
            ("training-source.csv", "source_sha256"),
        ]:
            if sha(folder / filename) != run.data.params[param]:
                raise ValueError(f"Invalid {filename} fingerprint")
        return folder


def score_artifact(folder, cases):
    train, _ = time_split(load_data(folder / "training-source.csv"))
    cutoff = train.groupby("server").timestamp.max()
    for server in SERVERS:
        dates = pd.to_datetime(cases.loc[cases.server == server, "timestamp"], utc=True)
        if dates.min() <= cutoff[server]:
            raise ValueError(f"Evaluation overlaps training history for {server}")
    model = joblib.load(folder / "model.joblib")
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Model feature order differs")
    return measure(model, cases)


def assess(registry, ref, directory, policy=Policy(), bootstrap=False):
    report = {"candidate": asdict(ref), "policy": asdict(policy), "accepted": False}
    try:
        aliases = registry.aliases()
        if str(aliases.get("challenger")) != ref.version:
            raise ValueError("Stale challenger")
        folder = registry.fetch(ref, directory / "challenger")
        cases = pd.read_csv(folder / "benchmark-v1.csv")
        validate_cases(cases)
        normal = int((cases.scenario == "normal").sum())
        report.update(
            benchmark_sha256=sha(folder / "benchmark-v1.csv"),
            normal=normal,
            incidents=len(cases) - normal,
            challenger=score_artifact(folder, cases),
        )
        champion_metrics = None
        if "champion" in aliases:
            champion = registry.reference(aliases["champion"])
            previous = registry.fetch(champion, directory / "champion")
            report["champion"] = {"reference": asdict(champion), **score_artifact(previous, cases)}
            champion_metrics = report["champion"]["metrics"]
        report["failures"] = decide(
            policy,
            report["challenger"]["metrics"],
            champion_metrics,
            normal,
            len(cases) - normal,
            bootstrap,
        )
        report["accepted"] = not report["failures"]
    except Exception as error:
        report["failures"] = [str(error)]
    return report
