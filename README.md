# Real-time anomaly detection for cooling pumps

A pump drawing 8 A might be running normally. If the same pump reports that it’s idle, that reading deserves a closer look. This project streams readings from four simulated pumps, scores each observation and records alerts for review.

[Run locally](#quick-start) · [Evaluation report](docs/evaluation_results.md) · [API reference](docs/api.md) · [System design](docs/architecture.md)

![Streamlit dashboard showing live pump telemetry and anomaly scores](docs/screenshots/live.png)

[Inspect flagged readings](docs/screenshots/anomalies.png) · [View model performance](docs/screenshots/model.png)

## Which faults did the models catch?

Isolation Forest detected **all 72 contextual anomalies** in the evaluation period. Local Outlier Factor did better on isolated spikes. Both models missed most readings during sustained faults, where a gradual drift can start inside the normal range.

![Recall for Isolation Forest and Local Outlier Factor respectively. Contextual 100% and 47.2%, point 60.6% and 87.9%, collective 27.1% and 25.6%.](docs/recall.svg)

The models trained on the first 12,000 readings without labels. The next 8,000 contained 341 anomalous readings. Scores below count individual readings, so a single fault can contribute multiple rows.

| Algorithm | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest | 0.676 | 0.490 | 0.568 | 0.951 |
| Local Outlier Factor | 0.294 | 0.422 | 0.347 | 0.750 |

At the default 3% contamination setting, Isolation Forest flagged 167 anomalous readings and missed 174. Of its 80 false alarms, 66 followed a change in pump status. Temperature takes time to catch up with a change in load.

These measurements come from a [simulated dataset](data/sample/pump_telemetry.csv). Performance on physical equipment remains untested. See the [methodology](docs/methodology.md) for the evaluation protocol.

## Quick start

With Docker Compose installed, run these commands.

```bash
git clone https://github.com/malakanwer23/real-time-anomaly-detection.git
cd real-time-anomaly-detection
docker compose up --build --wait
```

Open the [dashboard](http://localhost:8501), press **Start** and watch the first readings arrive. The [interactive API](http://localhost:8000/docs) runs on port 8000. Use `docker compose down` to stop both services while keeping the stored data.

## Architecture

```mermaid
flowchart TD
    SIM[Simulator] -->|POST /api/predict/batch| API[FastAPI routes]
    UI[Streamlit dashboard] -->|HTTP| API
    API --> SVC[Detection service]
    SVC --> PRE[Preprocessor] --> MODEL[Isolation Forest]
    SVC --> REPO[Repository]
    REPO --> DB[(SQLite)]
    TRAIN[Training] --> ART[Model artifact] --> SVC
    EVAL[Evaluation] --> REP[JSON report] --> API
```

[docs/architecture.md](docs/architecture.md) covers the modules and the design decisions.

## Data generation

Each pump switches between `idle`, `running` and `high_load`. The status and a slowly wandering load set the current. Current heats the pump with a delay and lowers the voltage, while pressure and vibration follow the load. Every channel also has measurement noise.

| Fault type | Length | Example |
|---|---|---|
| Point | 1 step | Voltage spike |
| Contextual | 3 to 8 steps | Running-level current while the status says idle |
| Collective | 20 to 40 steps | Slow vibration drift, or a frozen sensor |

The sample dataset (`data/sample/pump_telemetry.csv`) has 20,033 rows, including missing readings and duplicate records left in on purpose. Its last two columns, `is_anomaly` and `anomaly_type`, are ground truth. The API rejects any observation that contains them.

## Data processing

1. Check columns, types and physical limits. Blank unusable readings and drop unusable rows.
2. Remove duplicates by sensor and timestamp.
3. Fill short gaps from the sensor's own past, then from the median for its status.
4. Express each reading as a deviation from the normal value for its status.
5. Add three summary features that look at the last 12 steps or across all channels.

Medians and spreads come from training rows only. [docs/methodology.md](docs/methodology.md) explains the features, both algorithms and the evaluation.

## Python setup without Docker

Requires Python 3.11.

```bash
git clone https://github.com/malakanwer23/real-time-anomaly-detection.git
cd real-time-anomaly-detection
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.bootstrap        # trains both models and evaluates them, under a minute
```

Settings can be changed in a `.env` file. Copy `.env.example` to start.

### Start the API and dashboard

Start the API in one terminal:

```bash
uvicorn app.main:app
```

Start the dashboard in a second one:

```bash
python -m streamlit run dashboard/streamlit_app.py
```

Open http://localhost:8501 and press **Start**. Swagger UI is at http://localhost:8000/docs. Stop each process with Ctrl+C.

Run the API as a single process, without `--workers`, because the simulator lives in its memory.

The simulator can also run as a separate program. The dashboard then shows its data, but the stream status and controls do not apply to it.

```bash
python -m simulator.stream_generator --interval 0.5
```

### Other commands

| Command | Purpose |
|---|---|
| `python -m scripts.generate_data --seed 7 --output data/generated/seed7.csv` | Generate another dataset |
| `python -m ml.training` | Train both models |
| `python -m ml.evaluation --write-docs` | Evaluate and update the results page |
| `python -m ml.feature_study` | Compare feature sets on development data |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Tests use temporary databases and a fake HTTP transport. They never touch `var/monitoring.db` and need no running server.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Database and model state |
| GET | `/api/metrics` | Offline evaluation report |
| POST | `/api/predict` | Score one observation |
| POST | `/api/predict/batch` | Score up to 1,000 observations |
| GET | `/api/anomalies` | Detected anomalies, with filters |
| GET | `/api/observations` | Processed observations, with filters |
| GET | `/api/summary` | Totals for the dashboard |
| GET | `/api/stream/status` | Simulator state and counters |
| POST | `/api/stream/start` | Start the simulator |
| POST | `/api/stream/stop` | Stop the simulator |

[docs/api.md](docs/api.md) has example requests and responses.

## Database

```mermaid
erDiagram
    models ||--o{ predictions : produces
    observations ||--|| predictions : receives
    observations {
        int id PK
        text sensor_id "unique with timestamp"
        text timestamp
        real temperature
        real pressure
        real voltage
        real current
        real vibration
        text status
        text received_at
    }
    predictions {
        int id PK
        int observation_id FK "unique"
        int model_id FK
        int is_anomaly
        real anomaly_score
        text predicted_at
    }
    models {
        int id PK
        text version "unique"
        text algorithm
        text parameters "JSON"
        text trained_at
        int training_rows
    }
```

## Limitations

- The data is simulated. Results on real equipment would differ, probably for the worse, because real sensors fail in ways this simulator does not model.
- The training and evaluation periods come from the same simulator settings. The project does not test what happens when normal behaviour changes over time.
- The model misses about three of four rows inside collective faults.
- Status changes cause most false alarms, because temperature needs a few minutes to follow the new load.
- The contamination setting is an assumption about how common faults are. On real data it would be a guess.
- Speed was measured on one machine, without network or database time.
- The API has no authentication and Docker publishes it on localhost only. SQLite and the in-memory simulator limit it to one process.

## Future improvements

- Model the expected temperature after a status change, which targets the main source of false alarms
- Raise one alarm per fault instead of one per row, and evaluate by fault event
- Detect when the stream no longer resembles the training data
- Test the pipeline on a public dataset from real equipment

## License

[MIT](LICENSE)
