# Infra Anomaly MLOps

An end-to-end MLOps pipeline that learns what "normal" looks like for Linux servers and flags abnormal behavior (CPU spikes, memory pressure, filling disks). It is validated by injecting real failures into virtual machines and measuring how fast they are detected.

**Stack:** Vagrant (VMware Fusion), Prometheus, Grafana, Docker Compose, scikit-learn, MLflow, FastAPI, Bash, Python.

<!-- TODO: add a demo GIF here (failure injected -> ANOMALY in monitor -> alert Firing in Prometheus) -->

## Why this project

A model is only useful if it is deployed, monitored and kept up to date. This project applies DevOps practices to a small ML service that watches infrastructure I built myself:

- two real Linux servers (VMs) provisioned as code,
- a monitoring stack (Prometheus + Grafana) running in containers,
- an anomaly detector trained on their normal behavior, tracked with MLflow and served through an API,
- the API itself monitored like any production service,
- failure injection to measure detection quality instead of assuming it.

**How a verdict becomes an alert:**

1. `monitor.py` reads the latest metrics of each server from Prometheus every 15 seconds.
2. It sends them to the API (`POST /predict`), which answers `normal` or `anomaly` with a score.
3. The API publishes the verdict as a Prometheus gauge, `anomaly_flag{server="..."}` (1 = anomaly, 0 = normal).
4. Prometheus scrapes the API and evaluates the alert rules. If the flag stays at 1 for 30 seconds, the alert goes from *Pending* to *Firing*.

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Virtualization | Vagrant + VMware Fusion | Two Ubuntu 22.04 (arm64) VMs: `web01` (Nginx), `db01` (MariaDB) |
| Provisioning | Bash (`scripts/provision.sh`) | Installs Node Exporter, Nginx, MariaDB, stress-ng |
| Metrics | Node Exporter + Prometheus | CPU, memory, disk, load, network |
| Dashboards | Grafana (dashboard 1860) | Server and service visualization |
| ML | scikit-learn | Isolation Forest + z-score baseline |
| Experiment tracking | MLflow (SQLite backend) | Parameters, metrics, model versions |
| Serving | FastAPI + Uvicorn + Pydantic | `/predict`, `/health`, `/reload`, `/metrics` |
| Containers | Docker + Docker Compose | Prometheus, Grafana, API |
| Dependencies | Poetry | Locked dependencies for the API, training scripts and tests |
| Tests | pytest | API smoke test with the bundled model |
| Failure injection | stress-ng, fallocate | CPU, memory and disk incidents |

## Repository structure

```
.
├── Vagrantfile                      # the two VMs
├── docker-compose.yml               # Prometheus, Grafana, API
├── Dockerfile                       # API image
├── pyproject.toml                   # API, training and development dependencies
├── poetry.lock                      # resolved versions for local runs and Docker
├── api/
│   └── main.py                      # FastAPI service + Prometheus metrics
├── src/
│   ├── collect_metrics.py           # Prometheus -> data/metrics.csv
│   ├── train.py                     # training, MLflow tracking, model export
│   ├── monitor.py                   # live metrics -> /predict -> logs/monitor.csv
│   └── measure_detection.py         # failures vs verdicts -> results table
├── scripts/
│   ├── provision.sh                 # VM provisioning
│   ├── generate_load.sh             # light random activity (non-flat "normal")
│   ├── inject_failure.sh            # cpu | mem | disk failures
│   └── run_series.sh                # runs a series of failures with calm pauses
├── prometheus/
│   ├── prometheus.yml               # scrape jobs + rule files
│   └── alert.rules.yml              # alert rules
├── grafana/provisioning/datasources/prometheus.yml
├── tests/                           # pytest
└── models/current/                  # bundled model and metadata
```

## Data and model

**Features** (one row per server per minute, 8 columns):

| Feature | Meaning |
|---|---|
| `cpu_pct` | CPU busy percentage (2-minute average) |
| `mem_pct` | Memory used (based on `MemAvailable`) |
| `disk_pct` | Root filesystem used |
| `load1` | 1-minute load average |
| `net_rx_kbps`, `net_tx_kbps` | Network traffic (2-minute average) |
| `is_web01`, `is_db01` | One-hot encoding of the server |

**Training** (`src/train.py`):

- **Time-based split:** the first 80% of each server's data trains the model, the most recent 20% tests it (no shuffling, since the model must predict the future).
- **Baseline:** a z-score rule (flag a row if any metric is more than 4 standard deviations from the server's usual value).
- **Model:** `Pipeline(StandardScaler, IsolationForest(n_estimators=200, contamination=0.01))`. It learns only from normal data, with no labeled failures.
- **First evaluation:** synthetic anomalies are injected into the test set to compute recall, precision, F1, ROC-AUC and false-alarm rate. These are provisional; the real evaluation uses injected failures (below).
- **MLflow:** each run logs parameters and metrics, and registers the model as `infra-anomaly-detector` with a version number.
- **Export:** training writes a candidate to `models/candidate/`. The API reads its configured `MODEL_DIR` (normally `models/current/`) at startup and on `POST /reload`.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Verdict for one server's metrics: `{"server","anomaly","score","model_version"}` |
| `/health` | GET | Service status, whether a model is loaded, model version |
| `/reload` | POST | Load the newest model from disk without restarting |
| `/metrics` | GET | Prometheus metrics of the service itself |
| `/docs` | GET | Interactive documentation (Swagger UI) |

Invalid input returns `422` (for example CPU above 100 or an unknown server). No loaded model returns `503`.

**Metrics exposed by the API:**

| Metric | Type | Meaning |
|---|---|---|
| `anomaly_flag{server}` | Gauge | 1 if the latest verdict was an anomaly, else 0 |
| `anomaly_score{server}` | Gauge | Latest anomaly score (higher = more abnormal) |
| `anomaly_predictions_total{server,result}` | Counter | Predictions made |
| `anomaly_prediction_seconds` | Histogram | Prediction latency |
| `anomaly_model_loaded` | Gauge | 1 if a model is loaded |

## Quick start

### Local development

Use Python 3.11–3.14 and Poetry 2.5.3. From the repository root:

```bash
pipx install poetry==2.5.3  # once, if Poetry is missing
poetry install
poetry run python -m pytest -q
poetry run uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to try the bundled model. Only load joblib files from trusted sources. Stop Uvicorn before starting the same API port with Docker.

`poetry install` includes the `training` and `dev` groups. The Docker build installs only the main dependencies from the same lockfile. Keep `scikit-learn` compatible with the serialized model when updating dependencies.

### Full monitoring lab

The original VM setup uses VMware Fusion, Vagrant with the `vagrant-vmware-desktop` plugin, the Vagrant VMware Utility and Docker Desktop on an Apple Silicon Mac. The collection and training commands below replace the sample CSV and bundled model files.

On Linux, install KVM/libvirt, Vagrant and the `vagrant-libvirt` plugin, then select the provider with `VAGRANT_DEFAULT_PROVIDER=libvirt vagrant up`. The same two guests use the private `192.168.56.0/24` addresses; configure host routing/firewall access from Prometheus before collecting. Resource limits remain one vCPU and 1 GiB RAM per VM. Verify with `vagrant status` and Node Exporter `/metrics`; stop with `vagrant halt`, and remove only this disposable lab with `vagrant destroy`. macOS continues to use VMware Fusion; do not run both providers against the same VM state directory.

```bash
# 1. Servers
vagrant up --provider=vmware_desktop
curl -s http://192.168.56.11:9100/metrics | head -3          # Node Exporter answers

# 2. Monitoring stack and API
docker compose up -d --build
# Prometheus: http://localhost:9090   Grafana: http://localhost:3000 (admin/admin)

# 3. Collect normal data (let it run for 2-3 days for a meaningful model)
nohup bash scripts/generate_load.sh > /dev/null 2>&1 &
poetry run python src/collect_metrics.py --hours 72

# 4. Train a candidate; the API continues serving its configured model
poetry run python src/train.py
curl -s localhost:8000/health

# 5. Watch the servers live (keep this terminal open)
poetry run python src/monitor.py
```

To inspect training runs, start `poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db` in a separate terminal and open `http://localhost:5000`.

For offline development, run `poetry install` and `bash scripts/check.sh`. To enable the same pre-commit checks locally, run `git config core.hooksPath .githooks`. Produce a benchmark without a registry or live services:

```bash
poetry run python src/train.py --benchmark-only --seed 42 --out /tmp/infra-benchmark
bash scripts/image_smoke.sh
```

The benchmark reserves the latest 20% of each server's samples. It writes labeled cases and a versioned manifest with SHA-256 fingerprints. Unmodified controls are assumed normal; observed anomaly rate is reported separately because the source has no ground-truth incident labels.

### Scheduled collection and candidate training

Run the Prefect fixture pipeline with its own temporary loopback server, SQLite registry and artifact directory. No Prometheus, Docker or external registry is needed:

```bash
workspace=$(mktemp -d)
poetry run python -m src.orchestrate fixture --workspace "$workspace"
poetry run python -m src.orchestrate fixture --workspace "$workspace"   # same version and run ID
```

Inspect the returned run in `poetry run mlflow ui --backend-store-uri "sqlite:///$workspace/registry.db" --port 15001`. Its `candidate/` artifacts contain the filtered source, labeled benchmark, manifest, model, and digest-bearing metadata. The fixture is historical; freshness checks apply only to live collections and training. To exclude known incidents, pass `--incidents /path/to/incidents.csv` (`vm,start_utc,duration_s`, timestamps with timezone).

For **opt-in live operation**, use a separate Compose project. Set `PIPELINE_PROM_URL` to a URL reachable **from the runner**, and `PIPELINE_INCIDENTS` to the absolute path of the lab incident CSV (use a header-only file when there are no known incidents). Then:

```bash
docker compose -f compose.pipeline.yml up --build -d
docker compose -f compose.pipeline.yml logs runner
docker compose -f compose.pipeline.yml down
```

Prefect UI: `http://localhost:14200`; MLflow UI: `http://localhost:15000`. The runner serves both schedules: collection every hour at `:00` and training Sundays at `02:15` UTC. First collection requests 24 hours; subsequent queries overlap the previous watermark. Live collection requires at least 95% coverage per server and samples within five minutes. Training requires at least 100 clean rows per server and a snapshot no older than 75 minutes. Incomplete scrapes leave the last snapshot intact. One shared POSIX workspace per registry serializes writers; reruns reuse the registered candidate. The named volumes persist after `down`. Neither schedule promotes a model.

## Observability and drift review

The API exports bounded per-server prediction count, latency, anomaly-rate and last-prediction metrics. The opt-in `OPS_METRICS_FILE` textfile output records collection/training success and release outcomes; set it only to a directory already configured for a Prometheus Node Exporter textfile collector. Drift reports can emit a separate textfile metric. These outputs are disabled unless configured. The files under `observability/` are reference examples and are not mounted into or applied to the current local services.

Compare a versioned training reference with a recent sample CSV (both need `timestamp`, `server` and the model feature columns; at least 100 rows per server):

```bash
poetry run python -m src.drift \\
  --reference /path/to/versioned-reference.csv \\
  --current /path/to/recent-samples.csv \\
  --state .local/drift-state.json --report .local/drift-report.json \\
  --metrics .local/drift.prom
```

Run daily from an approved scheduler. The default recommendation threshold is PSI ≥ 0.2 for at least 30% of features on two consecutive daily runs, followed by a seven-day cooldown. Persistent drift is a recommendation for review, not an automatic training or promotion. `--incidents incidents.csv` suppresses a recommendation during an active incident; `--outage` suppresses during an outage. The implementation uses PSI, not Evidently: the available Evidently release failed to import against the locked Pandas version. Pipeline and deployment events remain visible in their Prefect/MLflow records and release journal as well as optional textfile metrics. No dashboard, alert rule or notification route is enabled by these example files.

The safe Alertmanager example discards notifications. To opt in to Telegram, create a private config from `observability/alertmanager-telegram.example.yml`, replace the chat ID, and mount the bot token from a secret file; never commit the token or test by sending a live alert. Do not replace the active local config without a separate approval.

## Failure injection and measurement

Detection quality is measured, not assumed. With `monitor.py` running in another terminal:

```bash
scripts/inject_failure.sh cpu web01 120      # also: mem, disk ; any VM ; duration in seconds
scripts/run_series.sh                         # several failures with calm pauses in between
poetry run python src/measure_detection.py    # results table
```

| Script | Role |
|---|---|
| `inject_failure.sh` | Creates a real incident inside a VM and records its start time in `logs/injections.csv` |
| `monitor.py` | Records every verdict in `logs/monitor.csv` |
| `measure_detection.py` | Compares the two files: detected or not, detection time, and the false-alarm rate outside failure windows |

The injector and the monitor are independent: the model is never told a failure is coming.

For the guarded reliability suite, first inspect the complete offline plan; this command does not contact Vagrant, guests, the API or the host:

```bash
bash scripts/reliability.sh --dry-run --target web01 --target db01
```

A live run is only for VMs provisioned from this repository and explicitly allowlisted, tagged, disposable targets. It requires `--execute`, one `--allow-target` per target, and a running Vagrant guest with `/etc/infra-anomaly-lab`, `stress-ng`, `tc` and at least 2 GiB free on `/`. Each scenario is limited to 120 seconds and separated by at least 180 seconds. Guest commands install cleanup traps for temporary disk/network changes and exporter restart. API outage is listed in the dry-run plan but deliberately not executed because this repository has no isolated API-fault lab. Do not use the script against the host, existing services or non-lab VMs.

After an approved manual run, export recorded results as CSV or JSON with `poetry run python -m src.measure_detection --format csv --out reports/reliability.csv` or `--format json --out reports/reliability.json`. Unrun scenario/server pairs are marked `unmeasured`; alert delay and recovery time still require separate Prometheus/Alertmanager observations. The script was dry-run tested only here; no VM was faulted.

### Results

Measured on a small lab (two mostly idle 1-vCPU VMs, 15-second checks). Detection times have a resolution of about 15 seconds.

| Scenario | Server | Detected | Detection time | Runs |
|---|---|---|---|---|
| CPU saturation (95%) | web01 | yes | ~23 s | 1 |
| Memory pressure (70% of free RAM) | web01 | yes | 30 s | 1 |
| Disk fill (15% of the disk) | web01 | not measured yet | - | 0 |
| CPU saturation | db01 | not measured yet | - | 0 |

**False alarms during normal operation:** 18 alerts out of 2,820 checks (0.6%). A single anomalous check does not fire an alert, because the alert rule requires the flag to stay at 1 for 30 seconds.

<!-- TODO: update this table after the full failure series, and add the number of runs per scenario -->

## Alerting

Alert rules live in `prometheus/alert.rules.yml` and are evaluated by Prometheus. Their state is visible at `http://localhost:9090/alerts` (Inactive, Pending, Firing).

| Alert | Condition | Meaning |
|---|---|---|
| `ServerAnomalyDetected` | `anomaly_flag == 1` for 30 s | The model considers a server abnormal |
| `AnomalyModelNotLoaded` | `anomaly_model_loaded == 0` for 1 m | The API has no model: the detector is blind |
| `NoPredictionsReceived` | no predictions for 2 m | `monitor.py` is stopped: nothing is watching |
| `NodeExporterDown` | `up{job="node"} == 0` for 1 m | A server is unreachable |

**Current status:** the existing local Prometheus rules remain active; the additional rules, dashboard and Alertmanager examples in `observability/` are not applied. Notification delivery is not enabled. Telegram requires a private secret file and explicit operator configuration.

## Known limitations

- **Small, very flat dataset.** The VMs are almost idle (CPU around 1%), so the model is sensitive and the training set is small. More days of data and more varied load would give a more robust model.
- **Few runs per scenario.** Detection times come from single runs and have about 15 s resolution. They are indicative, not statistics.
- **Isolation Forest scores saturate.** It tells you a point is outside the normal range, not by how much: a CPU at 95% scores about the same as one at 55%. A z-score rule is actually better on an isolated extreme spike; the Isolation Forest is more useful for unusual combinations of metrics.
- **Detection delay.** CPU and network metrics are 2-minute averages, so they rise gradually after a failure starts, and the verdict returns to `normal` 1-2 minutes after it ends. The 30 s alert delay adds to it.
- **Synthetic first evaluation.** The initial scores in MLflow use injected fake anomalies in the test set; the failure-injection results are the real measurement.
- **The flag keeps the latest verdict.** If `monitor.py` stops while `anomaly_flag` is 1, it stays at 1 until the next prediction; `NoPredictionsReceived` exists to catch this.
- **Single-node lab.** Two VMs on one laptop, not a production environment.

## GitHub Actions and protected promotion

The **Offline checks** workflow runs on pushes, pull requests and manual dispatch. It is a public-safe CI run: it uses fixtures and disposable images, uploads no credentials and never promotes a model.

The **Trusted candidate** workflow validates and optionally promotes an exact MLflow registry version on matching self-hosted runners. It uses `candidate-validation` and `production` GitHub environments; see `docs/github-promotion.md` for environment variables, runner labels, approval sequence and rollback.

Before registering a trusted runner, run:

```bash
bash scripts/check_trusted_runner.sh
```

The check is local and read-only. It validates tools and required MLflow configuration, but never reads model secrets or deploys an artifact.

## Roadmap

- [x] VMs as code, monitoring stack, data export
- [x] Training with MLflow tracking and a baseline comparison
- [x] FastAPI service with Prometheus metrics, tests, Docker
- [x] Live monitor, failure injection, detection measurement
- [x] Alert rules evaluated in Prometheus
- [ ] Complete the failure series (disk, repeats, db01) and update the results table
- [ ] Notifications with Alertmanager (Telegram or Slack)
- [ ] Retrain on 2-3 days of data (model v2) and compare with v1 in MLflow
- [ ] Hybrid detector (z-score as a second opinion) if single-metric failures are missed
- [ ] Scheduled retraining (`scripts/retrain.sh`)
- [ ] CI with GitHub Actions (ruff, pytest, shellcheck, Docker build)

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `node_exporter` fails with "Start request repeated too quickly" | Wrong-architecture binary (amd64 on an arm64 VM) | Remove `/usr/local/bin/node_exporter`, `systemctl reset-failed node_exporter`, run `vagrant provision` |
| VMware error "Cannot open the disk ... Directory not empty" | Stale `.lck` lock after an unclean shutdown | `find .vagrant -name "*.lck" -exec rm -rf {} +`, then `vagrant up` |
| Prometheus target `api:8000` down ("no such host") | The `api` container is not running | `docker compose ps -a`, `docker compose logs api` |
| `/health` shows `model_loaded: false` | Missing or incompatible model | Verify `MODEL_DIR` points to the bundled or approved model, then `curl -X POST localhost:8000/reload` |
| `measure_detection.py` shows `-` for the score | The monitor was not running during the failure | Re-run the failure with `monitor.py` open |

## Author

Mariem Smadhi. IT support engineer moving toward systems administration and DevOps.
