import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_reliability_plan_is_offline_and_includes_api_outage_boundary():
    result = subprocess.run(
        ["bash", "scripts/reliability.sh", "--dry-run", "--target", "web01", "--target", "db01"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY RUN only" in result.stdout
    assert "api_outage,db01,planned" in result.stdout
    assert "no Vagrant, VM, API or host command will run" in result.stdout


def test_reliability_rejects_unallowlisted_dry_run_target():
    result = subprocess.run(
        ["bash", "scripts/reliability.sh", "--dry-run", "--target", "localhost"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "not in the lab allowlist" in result.stderr
