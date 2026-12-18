"""Export server metrics from Prometheus to a CSV file."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import requests

PROM = "http://localhost:9090"

QUERIES = {
    "cpu_pct": '100 - avg by (instance_name) (rate(node_cpu_seconds_total{mode="idle"}[2m])) * 100',
    "mem_pct": "(1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes) * 100",
    "disk_pct": '(1 - node_filesystem_avail_bytes{mountpoint="/"} / node_filesystem_size_bytes{mountpoint="/"}) * 100',
    "load1": "node_load1",
    "net_rx_kbps": 'sum by (instance_name) (rate(node_network_receive_bytes_total{device!="lo"}[2m])) / 1024',
    "net_tx_kbps": 'sum by (instance_name) (rate(node_network_transmit_bytes_total{device!="lo"}[2m])) / 1024',
}


def query_range(query, start, end, step, url=PROM):
    r = requests.get(
        f"{url.rstrip('/')}/api/v1/query_range",
        params={"query": query, "start": start.timestamp(), "end": end.timestamp(), "step": step},
        timeout=60,
    )
    r.raise_for_status()
    body = r.json()
    if body["status"] != "success":
        raise RuntimeError(body)
    rows = []
    for series in body["data"]["result"]:
        server = series["metric"].get("instance_name", "unknown")
        for ts, value in series["values"]:
            rows.append((pd.to_datetime(ts, unit="s", utc=True), server, float(value)))
    return rows


def collect(start, end, step=60, url=PROM):
    if step <= 0 or start >= end:
        raise ValueError("A positive step and nonempty time interval are required")
    chunk = timedelta(hours=6)  # small requests, Prometheus limits points per query

    frames = []
    for name, query in QUERIES.items():
        rows, t = [], start
        while t < end:
            chunk_end = min(t + chunk, end)
            rows += query_range(query, t, chunk_end, step, url)
            steps = int((chunk_end - t).total_seconds() // step) + 1
            t += timedelta(seconds=steps * step)
        df = pd.DataFrame(rows, columns=["timestamp", "server", name])
        if df.duplicated(["timestamp", "server"]).any():
            raise ValueError(f"Ambiguous {name} series for a server and timestamp")
        frames.append(df)

    data = frames[0]
    for df in frames[1:]:
        data = data.merge(df, on=["timestamp", "server"], how="outer")
    return data.sort_values(["server", "timestamp"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=72)
    parser.add_argument("--step", type=int, default=60)
    parser.add_argument("--url", default=PROM)
    parser.add_argument("--out", default="data/metrics.csv")
    args = parser.parse_args()
    end = datetime.now(timezone.utc)
    data = collect(end - timedelta(hours=args.hours), end, args.step, args.url)
    if data.empty or data.isna().any().any() or set(data.server) != {"web01", "db01"}:
        raise ValueError("Incomplete scrape; keeping previous CSV")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, mode="w", delete=False) as staging:
        data.to_csv(staging, index=False)
    Path(staging.name).replace(out)

    print(f"Saved {len(data)} rows to {args.out}")
    print(data.groupby("server")["timestamp"].agg(["count", "min", "max"]))


if __name__ == "__main__":
    main()
