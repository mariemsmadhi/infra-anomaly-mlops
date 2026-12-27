import pandas as pd
import pytest

from src import flows
from src.pipeline import merge_snapshot
from src.train import METRICS, SERVERS


def test_live_query_resumes_from_watermark_and_rejects_gaps(tmp_path, monkeypatch):
    now = pd.Timestamp("2026-12-17T12:00:00Z")
    watermark = now - pd.Timedelta(hours=2)
    times = pd.date_range(end=watermark, periods=60, freq="min")
    rows = [
        {"timestamp": ts, "server": server, **dict.fromkeys(METRICS, 1.0)}
        for ts in times
        for server in SERVERS
    ]
    merge_snapshot(pd.DataFrame(rows), tmp_path)
    last_good = (tmp_path / "samples.csv").read_bytes()

    def incomplete_query(start, end, url):
        assert (start, end, url) == (watermark, now, "http://example.invalid")
        return pd.DataFrame(rows[:2])

    monkeypatch.setattr(flows, "collect", incomplete_query)
    with pytest.raises(ValueError, match="Incomplete live query"):
        flows.fetch_live.fn(tmp_path, "http://example.invalid", now)
    assert (tmp_path / "samples.csv").read_bytes() == last_good
