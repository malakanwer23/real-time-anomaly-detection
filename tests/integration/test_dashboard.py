import httpx
import pandas as pd
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from app.core.config import PROJECT_ROOT
from dashboard.api_client import BackendClient, BackendError
from dashboard.charts import break_at_gaps, confusion_matrix_chart, readings_chart


def test_client_reads_from_the_real_api(client, make_payload):
    client.post("/api/predict", json=make_payload(status="idle"))
    backend = BackendClient(client)  # TestClient is an httpx-compatible client
    assert backend.summary()["total_anomalies"] == 1
    assert backend.anomalies(sensor_id="PUMP-01")["total"] == 1
    assert backend.observations(sensor_id="PUMP-02")["total"] == 0


def test_client_passes_on_the_backend_error(client):
    with pytest.raises(BackendError, match="not running"):
        BackendClient(client).stop_stream()


def test_client_reports_an_unreachable_backend():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    backend = BackendClient(httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://test"))
    with pytest.raises(BackendError, match="not reachable"):
        backend.summary()


def test_readings_chart_marks_only_anomalies(make_observation):
    records = pd.DataFrame(
        [{**make_observation(i), "is_anomaly": i == 2, "anomaly_score": 0.1} for i in range(4)]
    )
    figure = readings_chart(records)
    markers = [trace for trace in figure.data if trace.mode == "markers"]
    assert len(markers) == 5  # one per channel
    assert all(len(trace.x) == 1 for trace in markers)


def test_chart_line_breaks_when_the_stream_was_paused(make_observation):
    steps = [0, 1, 2, 3, 500, 501]
    records = pd.DataFrame([make_observation(step) for step in steps])
    broken = break_at_gaps(records)
    assert broken["pressure"].isna().tolist() == [False] * 4 + [True] + [False] * 2


def test_confusion_matrix_puts_counts_in_the_right_cells():
    figure = confusion_matrix_chart({"tn": 90, "fp": 5, "fn": 2, "tp": 3})
    (negative_row, positive_row) = figure.data[0].text
    assert "90" in negative_row[0] and "5" in negative_row[1]
    assert "2" in positive_row[0] and "3" in positive_row[1]


@pytest.fixture
def open_dashboard(monkeypatch):
    """Return a function that renders the page against a given HTTP client."""

    def render(http_client) -> AppTest:
        monkeypatch.setattr(BackendClient, "connect", lambda _url: BackendClient(http_client))
        streamlit.cache_resource.clear()
        page = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "streamlit_app.py"), default_timeout=30)
        return page.run()

    return render


def test_page_shows_the_totals_from_the_backend(client, open_dashboard, make_payload):
    client.post("/api/predict", json=make_payload(status="idle"))
    page = open_dashboard(client)
    values = {metric.label: metric.value for metric in page.metric}
    assert not page.exception
    assert values["Observations processed"] == "1"
    assert values["Anomalies detected"] == "1"
    assert values["Stream"] == "Stopped"


def test_page_shows_an_error_when_the_backend_is_down(open_dashboard):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    page = open_dashboard(httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://test"))
    assert not page.exception
    assert "not reachable" in page.error[0].value
