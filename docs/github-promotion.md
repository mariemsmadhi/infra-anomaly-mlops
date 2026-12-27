# GitHub Actions promotion setup

This project has two workflows:

- **Offline checks** runs on pushes, pull requests and manual dispatch. It never promotes a model.
- **Trusted candidate** validates a registry version, then can promote it only from a protected production environment on matching self-hosted runners.

## 1. Create GitHub environments

In GitHub, create these environments:

- `candidate-validation`
- `production`

Use `Settings -> Environments -> New environment`.

For `production`, add required reviewers who own model releases. It is also reasonable to add a short wait timer and restrict deployment branches to `main`.

The environments can be created from the CLI:

```bash
gh api --method PUT repos/OWNER/REPO/environments/candidate-validation
gh api --method PUT repos/OWNER/REPO/environments/production
```

Environment creation alone does not add reviewers or wait timers.

## 2. Add repository variables

Add these to the environments shown in parentheses.

| Name | Environment | Example | Purpose |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | both | `http://mlflow.internal:5000` | Trusted registry endpoint |
| `MLFLOW_TRACKING_TOKEN` | both secret | runner-only secret | Registry authentication |
| `TRUSTED_ARTIFACT_ROOT` | both optional | `/srv/mlops/artifacts` | Root for verified local artifacts |
| `PIPELINE_WORKSPACE` | production | `/srv/mlops/workspace` | Serialized training/release workspace |
| `SERVING_ROOT` | production | `/srv/mlops/serving` | Managed `current` symlink and release directories |
| `SERVING_API` | production | `http://127.0.0.1:8002` | API used for reload and smoke tests |

Variables are visible to environment-approved workflows. Secrets must not be placed in repository files or workflow arguments.

## 3. Register self-hosted runners

Create two runners or runner groups:

- Validation runner: labels `self-hosted`, `Linux`, `X64`, `candidate-validation`
- Release runner: labels `self-hosted`, `Linux`, `X64`, `candidate-release`

Use GitHub's runner setup page and provide a one-time registration token. Run validation and release runners as dedicated accounts, not on a developer workstation.

The validation runner should be able to read MLflow and write temporary reports only.

The release runner should additionally be able to:

- read approved model artifacts
- write only `PIPELINE_WORKSPACE` and `SERVING_ROOT`
- call `SERVING_API`
- update MLflow aliases
- start/reload the API without broad system access

Before registering the runner, verify it with:

```bash
bash scripts/check_trusted_runner.sh
```

The script checks local tools and environment variables. It does not access MLflow or deploy models.

## 4. Run an offline check manually

Open **Actions -> Offline checks -> Run workflow**. This run cannot promote anything.

A push or pull request also runs the workflow. Download `offline-evidence` to inspect:

- JUnit test results
- benchmark manifest and CSV
- challenger decision JSON
- Docker API smoke evidence

## 5. Validate and promote a candidate

Open **Actions -> Trusted candidate -> Run workflow** and provide:

- immutable registry version
- MLflow run ID
- SHA-256 model digest
- `deploy=true` only after validation approval
- `bootstrap=true` only for an approved first champion

Recommended sequence:

1. Run with `deploy=false`.
2. Review `candidate-validation/check.json`.
3. Confirm the candidate is isolated, exact and digest-matched.
4. Approve the `candidate-validation` environment.
5. Set `deploy=true` and approve the `production` environment.
6. Review `promotion/deploy.json` and the serving API health.

The workflow refuses a rejected candidate and refuses promotion if the serving model or registry aliases change during evaluation.

## 6. Rollback

Use the same trusted workflow with the last promoted registry reference and the dedicated rollback command:

```bash
poetry run python -m src.gate rollback \
  --version VERSION \
  --run-id RUN_ID \
  --digest SHA256 \
  --report reports/rollback.json
```

Rollback only through the approved production runner with `PIPELINE_WORKSPACE`, `SERVING_ROOT` and `SERVING_API` configured.
