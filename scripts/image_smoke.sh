#!/usr/bin/env bash
set -eu
image="infra-anomaly-check-$$"
container=""
cleanup() {
    if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null; fi
    docker image rm "$image" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker build -q -t "$image" .
container=$(docker run -d --network none -v "$PWD/models/current:/app/models/current:ro" "$image")
for ((i=0; i<30; i++)); do
    if docker exec "$container" python -c '
import json
from urllib.request import urlopen
assert json.load(urlopen("http://localhost:8000/health", timeout=2))["model_loaded"]
payload = dict(server="db01", cpu_pct=5, mem_pct=20, disk_pct=30, load1=1, net_rx_kbps=2, net_tx_kbps=2)
from urllib.request import Request
req = Request("http://localhost:8000/predict", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
assert isinstance(json.load(urlopen(req, timeout=2))["anomaly"], bool)
' 2>/dev/null; then exit 0; fi
    sleep 1
done
docker logs "$container"
exit 1
