"""Monitoring dashboard. Start it from the project root with:

python -m streamlit run dashboard/streamlit_app.py
"""

import os
from datetime import UTC, datetime, timedelta

import pandas as pd
import streamlit as st

from app.processing.schema import READING_COLUMNS, UNITS
from dashboard import charts
from dashboard.api_client import BackendClient, BackendError

REFRESH_SECONDS = 2
TIME_RANGES = {
    "Last 15 minutes": timedelta(minutes=15),
    "Last hour": timedelta(hours=1),
    "Last 24 hours": timedelta(days=1),
    "All time": None,
}
CUSTOM_RANGE = "Custom range"
TABLE_COLUMNS = {
    "timestamp": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
    "sensor_id": "Sensor",
    "status": "Status",
    "anomaly_score": st.column_config.NumberColumn("Score", format="%.3f"),
    **{
        column: st.column_config.NumberColumn(f"{column.capitalize()} ({UNITS[column]})", format="%.2f")
        for column in READING_COLUMNS
    },
}


@st.cache_resource
def get_backend() -> BackendClient:
    """Share one HTTP client between reruns."""
    return BackendClient.connect(os.environ.get("API_BASE_URL", "http://127.0.0.1:8000"))


def to_frame(items: list[dict]) -> pd.DataFrame:
    """Turn API records into a table with real timestamps."""
    frame = pd.DataFrame(items)
    if not frame.empty:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    return frame


def stream_controls(backend: BackendClient) -> None:
    """Sidebar controls for the simulator."""
    st.sidebar.header("Simulation")
    status = backend.stream_status()
    running = status["running"]
    interval = st.sidebar.slider(
        "Seconds between observations", 0.1, 10.0, 1.0, 0.1, disabled=running, help="Stop to change this."
    )
    if running:
        st.sidebar.write(f"Running, one tick every {status['interval_seconds']:g} s")
    start_column, stop_column = st.sidebar.columns(2)
    if start_column.button("Start", type="primary", disabled=running, width="stretch"):
        backend.start_stream(interval)
        st.rerun()
    if stop_column.button("Stop", disabled=not running, width="stretch"):
        backend.stop_stream()
        st.rerun()
    st.sidebar.caption(
        "All data is simulated. Each tick advances the pumps by 10 simulated seconds, whatever the interval."
    )


@st.fragment(run_every=REFRESH_SECONDS)
def overview() -> None:
    """Totals and stream state. Refreshes by itself."""
    backend = get_backend()
    try:
        summary, stream = backend.summary(), backend.stream_status()
    except BackendError as error:
        st.error(str(error))
        return
    latest = summary["latest_timestamp"]
    cards = st.columns(4)
    cards[0].metric("Observations processed", f"{summary['total_observations']:,}")
    cards[1].metric("Anomalies detected", f"{summary['total_anomalies']:,}")
    cards[2].metric("Stream", "Running" if stream["running"] else "Stopped")
    cards[3].metric(
        "Latest observation (UTC)", datetime.fromisoformat(latest).strftime("%H:%M:%S") if latest else "None"
    )
    if stream["last_error"]:
        st.warning(f"The simulator cannot reach the backend: {stream['last_error']}")
    if stream["observations_dropped"]:
        st.warning(f"{stream['observations_dropped']} observations were dropped after repeated failures.")


@st.fragment(run_every=REFRESH_SECONDS)
def live_monitoring() -> None:
    """Latest readings of one sensor. Refreshes by itself."""
    backend = get_backend()
    try:
        sensors = backend.summary()["sensor_ids"]
        if not sensors:
            st.info("No observations yet. Start the simulation in the sidebar.")
            return
        left, right = st.columns(2)
        default = sensors.index("PUMP-01") if "PUMP-01" in sensors else 0
        sensor = left.selectbox("Sensor", sensors, index=default, key="live_sensor")
        limit = right.select_slider("Observations shown", [50, 100, 200, 500], value=200)
        records = to_frame(backend.observations(sensor_id=sensor, limit=limit)["items"])
    except BackendError as error:
        st.error(str(error))
        return
    st.plotly_chart(charts.readings_chart(records), width="stretch", key="live_chart")
    with st.expander("Latest observations as a table"):
        st.dataframe(
            records[["is_anomaly", *TABLE_COLUMNS]].head(20),
            column_config={"is_anomaly": "Anomaly", **TABLE_COLUMNS},
            hide_index=True,
            width="stretch",
        )


def choose_time_range() -> tuple[str, datetime | None, datetime | None]:
    """Let the user pick a preset or a custom range in UTC."""
    choice = st.selectbox("Time range", [*TIME_RANGES, CUSTOM_RANGE], index=1)
    now = datetime.now(UTC)
    if choice != CUSTOM_RANGE:
        span = TIME_RANGES[choice]
        return choice, (now - span if span else None), None
    # The keys make Streamlit keep the user's values between reruns.
    start = st.datetime_input("From (UTC)", now.replace(tzinfo=None) - timedelta(hours=1), key="range_start")
    end = st.datetime_input("To (UTC)", now.replace(tzinfo=None), key="range_end")
    return f"{start} to {end}", start.replace(tzinfo=UTC), end.replace(tzinfo=UTC)


def anomaly_analysis(backend: BackendClient) -> None:
    """History of detected anomalies, with filters and a detail view."""
    sensors = backend.summary()["sensor_ids"]
    left, middle, right = st.columns([2, 2, 1])
    chosen = left.selectbox("Sensor", ["All sensors", *sensors], key="history_sensor")
    with middle:
        range_label, start, end = choose_time_range()
    right.space("small")
    refresh = right.button("Refresh", width="stretch")

    # Load fresh data on every rerun, unless a row is selected. New anomalies
    # would otherwise shift the rows under the user's selection.
    filters = (chosen, range_label)
    if refresh or st.session_state.get("history_filters") != filters:
        # A new key gives the table a new identity, which clears its selection.
        st.session_state["history_version"] = st.session_state.get("history_version", 0) + 1
        st.session_state["history_filters"] = filters
    table_key = f"history_table_{st.session_state['history_version']}"
    if not st.session_state.get(table_key, {}).get("selection", {}).get("rows"):
        st.session_state["history_page"] = backend.anomalies(
            None if chosen == "All sensors" else chosen, start, end
        )
    page = st.session_state["history_page"]
    anomalies = to_frame(page["items"])
    if anomalies.empty:
        st.info("No anomalies match these filters.")
        return
    shown = f"the latest {len(anomalies):,} of " if page["total"] > len(anomalies) else ""
    st.caption(f"Showing {shown}{page['total']:,} detected anomalies. Scores above 0 count as anomalies.")
    st.plotly_chart(charts.score_chart(anomalies), width="stretch")

    st.markdown("Select a row to see the readings around it.")
    selection = st.dataframe(
        anomalies[list(TABLE_COLUMNS)],
        column_config=TABLE_COLUMNS,
        hide_index=True,
        width="stretch",
        height=260,
        on_select="rerun",
        selection_mode="single-row",
        key=table_key,
    )
    rows = selection["selection"]["rows"]
    if rows and rows[0] < len(anomalies):
        anomaly_detail(backend, anomalies.iloc[rows[0]])


def anomaly_detail(backend: BackendClient, record: pd.Series) -> None:
    """One anomaly together with the readings before and after it."""
    moment = record["timestamp"]
    st.subheader(f"{record['sensor_id']} at {moment:%Y-%m-%d %H:%M:%S} UTC")
    st.write(
        f"Status **{record['status']}**, score **{record['anomaly_score']:.3f}**, "
        f"observation {record['observation_id']}, model `{record['model_version']}`"
    )
    until = backend.observations(record["sensor_id"], end=moment.to_pydatetime(), limit=40)["items"]
    after = backend.observations(
        record["sensor_id"], moment.to_pydatetime(), moment.to_pydatetime() + timedelta(minutes=1), limit=500
    )["items"]
    around = to_frame(until + after).drop_duplicates("observation_id")
    st.plotly_chart(charts.readings_chart(around, highlight=moment), width="stretch", key="detail_chart")


def model_performance(backend: BackendClient) -> None:
    """Results of the offline evaluation."""
    report = backend.metrics()
    algorithms, dataset = report["algorithms"], report["dataset"]
    st.caption(
        f"Offline evaluation on {dataset['evaluation_rows']:,} held-out simulated rows, "
        f"{dataset['evaluation_anomaly_rate']:.1%} of them anomalous. "
        f"Run at {report['evaluated_at'][:16].replace('T', ' ')} UTC. "
        "These figures do not describe the live stream, which has no labels."
    )
    left, right = st.columns(2)
    left.markdown("**Detection quality**")
    left.plotly_chart(charts.quality_chart(algorithms), width="stretch")
    right.markdown("**Recall by anomaly type**")
    right.plotly_chart(charts.recall_by_type_chart(algorithms), width="stretch")

    for column, (key, result) in zip(st.columns(2), algorithms.items(), strict=True):
        column.markdown(f"**Confusion matrix: {charts.ALGORITHM_NAMES[key]}**")
        column.plotly_chart(charts.confusion_matrix_chart(result["confusion_matrix"]), width="stretch")

    st.markdown("**Algorithm comparison**")
    table = {
        charts.ALGORITHM_NAMES[key]: {
            "Precision": f"{result['precision']:.3f}",
            "Recall": f"{result['recall']:.3f}",
            "F1": f"{result['f1']:.3f}",
            "ROC-AUC": "n/a" if result["roc_auc"] is None else f"{result['roc_auc']:.3f}",
            "Median time per observation": f"{result['speed']['single_median_ms']:.1f} ms",
            "One at a time": f"{result['speed']['single_per_second']:.0f} obs/s",
            "In bulk": f"{result['speed']['batch_per_second']:,.0f} obs/s",
        }
        for key, result in algorithms.items()
    }
    st.table(pd.DataFrame(table).T)
    st.caption("Speed was measured on the machine that ran the evaluation, without HTTP or database time.")


def main() -> None:
    """Lay out the page."""
    st.set_page_config(page_title="Anomaly Monitoring", layout="wide")
    st.title("Pump telemetry monitoring")
    backend = get_backend()
    try:
        stream_controls(backend)
        overview()
        live, history, model = st.tabs(
            ["Live monitoring", "Anomaly analysis", "Model performance"], on_change="rerun"
        )
        with live:
            live_monitoring()
        with history:
            anomaly_analysis(backend)
        with model:
            model_performance(backend)
    except BackendError as error:
        st.error(f"{error}. Check that the API is running, then reload this page.")


main()
