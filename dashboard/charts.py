"""Plotly figures. Each function turns backend data into one chart."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.processing.schema import READING_COLUMNS, UNITS

NORMAL_COLOR = "#257de0"
SECOND_COLOR = "#f47230"
ANOMALY_COLOR = "#dc3c3d"
TEXT_COLOR = "#666666"
GRID_COLOR = "#ececec"
BLUES = ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0f4a96"]

ALGORITHM_NAMES = {"isolation_forest": "Isolation Forest", "lof": "Local Outlier Factor"}
ALGORITHM_COLORS = {"isolation_forest": NORMAL_COLOR, "lof": SECOND_COLOR}


def _style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"color": TEXT_COLOR},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    figure.update_xaxes(gridcolor=GRID_COLOR, zeroline=False)
    figure.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    return figure


def break_at_gaps(records: pd.DataFrame, factor: float = 10.0) -> pd.DataFrame:
    """Insert an empty row into long pauses, so no line is drawn across them."""
    steps = records["timestamp"].diff()
    after_gap = steps > steps.median() * factor
    fillers = records.loc[after_gap, ["timestamp"]] - pd.Timedelta(microseconds=1)
    return pd.concat([records, fillers]).sort_values("timestamp")


def readings_chart(records: pd.DataFrame, highlight: pd.Timestamp | None = None) -> go.Figure:
    """One sensor's readings over time, one panel per channel.

    Anomalies are red crosses, so they differ from normal points by shape too.
    """
    figure = make_subplots(rows=len(READING_COLUMNS), cols=1, shared_xaxes=True, vertical_spacing=0.03)
    ordered = records.sort_values("timestamp")
    anomalies = ordered[ordered["is_anomaly"]]
    ordered = break_at_gaps(ordered)
    for row, column in enumerate(READING_COLUMNS, start=1):
        unit = UNITS[column]
        figure.add_trace(
            go.Scatter(
                x=ordered["timestamp"],
                y=ordered[column],
                mode="lines",
                line={"color": NORMAL_COLOR, "width": 2},
                name="Reading",
                showlegend=row == 1,
                hovertemplate=f"%{{y:.2f}} {unit}<extra>{column}</extra>",
            ),
            row=row,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=anomalies["timestamp"],
                y=anomalies[column],
                mode="markers",
                marker={"color": ANOMALY_COLOR, "size": 9, "symbol": "x"},
                name="Detected anomaly",
                showlegend=row == 1,
                customdata=anomalies["anomaly_score"],
                hovertemplate=f"%{{y:.2f}} {unit}, score %{{customdata:.3f}}<extra>anomaly</extra>",
            ),
            row=row,
            col=1,
        )
        figure.update_yaxes(title_text=f"{column.capitalize()}<br>({unit})", row=row, col=1)
    if highlight is not None:
        figure.add_vline(x=highlight, line={"color": TEXT_COLOR, "width": 1.5, "dash": "dash"})
    figure.update_xaxes(title_text="Time (UTC)", row=len(READING_COLUMNS), col=1)
    figure.update_layout(hovermode="x")
    return _style(figure, height=720)


def score_chart(anomalies: pd.DataFrame) -> go.Figure:
    """Scores of detected anomalies over time."""
    figure = go.Figure(
        go.Scatter(
            x=anomalies["timestamp"],
            y=anomalies["anomaly_score"],
            mode="markers",
            marker={"color": ANOMALY_COLOR, "size": 9, "symbol": "x"},
            customdata=anomalies[["sensor_id", "status"]],
            hovertemplate="%{customdata[0]} (%{customdata[1]})<br>%{x}<br>score %{y:.3f}<extra></extra>",
        )
    )
    figure.update_yaxes(title_text="Anomaly score", rangemode="tozero")
    figure.update_xaxes(title_text="Time (UTC)")
    return _style(figure, height=300)


def quality_chart(algorithms: dict) -> go.Figure:
    """Precision, recall and F1 of each algorithm, side by side."""
    figure = go.Figure()
    for key, result in algorithms.items():
        values = [result["precision"], result["recall"], result["f1"]]
        figure.add_trace(_bars(["Precision", "Recall", "F1"], values, key))
    return _bar_layout(figure)


def recall_by_type_chart(algorithms: dict) -> go.Figure:
    """Share of each anomaly type that each algorithm found."""
    figure = go.Figure()
    for key, result in algorithms.items():
        by_type = result["recall_by_type"]
        labels = [f"{name.capitalize()} ({entry['rows']} rows)" for name, entry in by_type.items()]
        figure.add_trace(_bars(labels, [entry["recall"] for entry in by_type.values()], key))
    return _bar_layout(figure)


def _bars(labels: list[str], values: list[float], algorithm: str) -> go.Bar:
    return go.Bar(
        x=labels,
        y=values,
        name=ALGORITHM_NAMES[algorithm],
        marker={"color": ALGORITHM_COLORS[algorithm], "cornerradius": 4},
        text=[f"{value:.2f}" for value in values],
        textposition="outside",
        hovertemplate="%{x}: %{y:.3f}<extra>" + ALGORITHM_NAMES[algorithm] + "</extra>",
    )


def _bar_layout(figure: go.Figure) -> go.Figure:
    figure.update_layout(barmode="group", bargap=0.5, bargroupgap=0.05)
    figure.update_yaxes(range=[0, 1.12], tickvals=[0, 0.25, 0.5, 0.75, 1])
    return _style(figure, height=320)


def confusion_matrix_chart(matrix: dict) -> go.Figure:
    """Confusion matrix with counts. Colour shows the share within each true class."""
    counts = [[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]]
    shares = [[value / max(sum(row), 1) for value in row] for row in counts]
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    labels = [
        [f"{name}<br><b>{count:,}</b>" for name, count in zip(*pair, strict=True)]
        for pair in zip(names, counts, strict=True)
    ]
    figure = go.Figure(
        go.Heatmap(
            z=shares,
            x=["Predicted normal", "Predicted anomaly"],
            y=["Actually normal", "Actually anomalous"],
            text=labels,
            texttemplate="%{text}",
            colorscale=[[i / (len(BLUES) - 1), color] for i, color in enumerate(BLUES)],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=2,
            ygap=2,
            hovertemplate="%{y}, %{x}: %{z:.1%} of the row<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed")
    return _style(figure, height=280)
