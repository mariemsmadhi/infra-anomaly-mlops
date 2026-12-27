"""Serialize release operations and recover interrupted switches from a journal."""

import json
import math
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from src.candidate import assess, sha
from src.ops_metrics import record_safely
from src.pipeline import workspace_lock
from src.train import MODEL_NAME


def write_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(staging, path)


def identity(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    digest = sha(folder / "model.joblib")
    if meta.get("model_sha256", digest) != digest:
        raise ValueError("Invalid serving artifact")
    return {
        "model_version": meta["model_version"],
        "run_id": meta["mlflow_run_id"],
        "model_sha256": digest,
    }


def smoke(api, expected, reload=False):
    if reload:
        requests.post(api + "/reload", timeout=15).raise_for_status()
    health = requests.get(api + "/health", timeout=5)
    health.raise_for_status()
    body = health.json()
    if not body["model_loaded"] or any(body[key] != value for key, value in expected.items()):
        raise ValueError("Serving identity mismatch")
    payload = {
        "server": "web01",
        "cpu_pct": 4,
        "mem_pct": 20,
        "disk_pct": 30,
        "load1": 0.1,
        "net_rx_kbps": 1,
        "net_tx_kbps": 1,
    }
    response = requests.post(api + "/predict", json=payload, timeout=10)
    response.raise_for_status()
    result = response.json()
    if (
        result["model_version"] != expected["model_version"]
        or type(result["anomaly"]) is not bool
        or not math.isfinite(result["score"])
    ):
        raise ValueError("Serving prediction mismatch")


def switch(root, target):
    link = root / ".next"
    link.unlink(missing_ok=True)
    link.symlink_to(target.relative_to(root), target_is_directory=True)
    os.replace(link, root / "current")


def restore(registry, root, api, journal):
    old = Path(journal["old"])
    if identity(old) != journal["old_identity"]:
        raise ValueError("Previous artifact changed; recovery requires operator review")
    switch(root, old)
    smoke(api, journal["old_identity"], reload=True)
    aliases = registry.aliases()
    for alias in ["champion", "previous", "challenger"]:
        value = journal["aliases"].get(alias)
        if value is not None:
            registry.client.set_registered_model_alias(MODEL_NAME, alias, value)
        elif alias in aliases:
            registry.client.delete_registered_model_alias(MODEL_NAME, alias)
    if registry.aliases() != journal["aliases"]:
        raise RuntimeError("Registry rollback verification failed")
    write_json(root / "last-release.json", {**journal, "outcome": "rolled_back"})
    (root / "pending.json").unlink()
    record_safely("deployment", "rolled_back")


def rollback(registry, ref, workspace, root, api):
    """Recover a pending switch, or undo the latest verified release."""
    root = root.resolve()
    with workspace_lock(workspace, "training"):
        pending = root / "pending.json"
        journal = json.loads(
            (pending if pending.exists() else root / "last-release.json").read_text()
        )
        if journal["candidate"] != asdict(ref):
            raise ValueError("Rollback reference does not match journal")
        if not pending.exists():
            aliases = registry.aliases()
            if journal["outcome"] != "promoted" or aliases.get("champion") != ref.version:
                raise ValueError("Release is no longer current")
            current = identity((root / "current").resolve())
            if current["run_id"] != ref.run_id or current["model_sha256"] != ref.digest:
                raise ValueError("Serving artifact changed since release")
            if "challenger" in aliases:
                journal["aliases"]["challenger"] = aliases["challenger"]
            write_json(pending, journal)
        restore(registry, root, api, journal)
        return {"accepted": True, "outcome": "rolled_back", "candidate": asdict(ref)}


def deploy(registry, ref, workspace, root, api, policy, bootstrap=False):
    root = root.resolve()
    with workspace_lock(workspace, "training"):
        pending = root / "pending.json"
        if pending.exists():
            restore(registry, root, api, json.loads(pending.read_text()))
            raise RuntimeError("Recovered interrupted deployment; review and rerun")
        if not (root / "current").is_symlink():
            raise ValueError("Expected a managed current symlink and a rollback artifact")
        old = (root / "current").resolve(strict=True)
        if not old.is_relative_to(root / "releases"):
            raise ValueError("Serving link outside managed releases")
        original = identity(old)
        smoke(api, original)
        with TemporaryDirectory(dir=root) as tmp:
            report = assess(registry, ref, Path(tmp), policy, bootstrap)
            if not report["accepted"]:
                record_safely("deployment", "rejected")
                return report
            aliases = registry.aliases()
            comparison = report.get("champion", {}).get("reference")
            if str(aliases.get("challenger")) != ref.version or aliases.get("champion") != (
                comparison and comparison["version"]
            ):
                raise ValueError("Aliases changed after assessment")
            if comparison and original != {
                "model_version": comparison["version"],
                "run_id": comparison["run_id"],
                "model_sha256": comparison["digest"],
            }:
                raise ValueError("Champion does not match serving model")
            source = Path(tmp) / "challenger/candidate"
            stage = Path(tmp) / "ready"
            stage.mkdir()
            shutil.copyfile(source / "model.joblib", stage / "model.joblib")
            metadata = json.loads((source / "metadata.json").read_text())
            write_json(stage / "metadata.json", {**metadata, "model_version": ref.version})
            expected = identity(stage)
            target = root / "releases" / f"{ref.version}-{ref.run_id}-{ref.digest}"
            if not target.exists():
                stage.rename(target)
            if identity(target) != expected:
                raise ValueError("Existing staged artifact differs")
            journal = {
                "candidate": asdict(ref),
                "old": str(old),
                "old_identity": original,
                "aliases": aliases,
            }
            write_json(pending, journal)
            try:
                switch(root, target)
                smoke(api, expected, reload=True)
                if comparison:
                    registry.client.set_registered_model_alias(
                        MODEL_NAME, "previous", comparison["version"]
                    )
                registry.client.set_registered_model_alias(MODEL_NAME, "champion", ref.version)
                registry.client.delete_registered_model_alias(MODEL_NAME, "challenger")
                final = registry.aliases()
                if (
                    final.get("champion") != ref.version
                    or "challenger" in final
                    or (comparison and final.get("previous") != comparison["version"])
                ):
                    raise RuntimeError("Registry promotion verification failed")
                write_json(root / "last-release.json", {**journal, "outcome": "promoted"})
                pending.unlink()
            except Exception as error:
                journal["error"] = str(error)
                write_json(pending, journal)
                restore(registry, root, api, journal)
                raise RuntimeError(f"Release failed; verified rollback: {error}") from error
    record_safely("deployment", "promoted")
    return {**report, "outcome": "promoted"}
