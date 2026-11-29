from fraud.serving.benchmark import percentiles, time_requests


def test_percentiles():
    stats = percentiles([float(x) for x in range(1, 101)])  # 1..100 ms
    assert stats["p50"] == 50.5
    assert 95 <= stats["p95"] <= 96
    assert stats["p50"] <= stats["p95"] <= stats["p99"]


def test_time_requests_skips_warmup(monkeypatch):
    """Only the timed requests are returned, and every request hits /predict."""
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

    class FakeSession:
        def post(self, url, json, timeout):
            calls.append(url)
            return FakeResponse()

    monkeypatch.setattr("fraud.serving.benchmark.requests.Session", FakeSession)
    latencies = time_requests("http://api", [{"Time": 0.0}], n_requests=10, warmup=3)
    assert len(latencies) == 10
    assert len(calls) == 13
    assert all(url == "http://api/predict" for url in calls)
