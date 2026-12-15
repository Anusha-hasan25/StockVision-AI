# StockVision AI

**Intelligent Market Insights. Data-Driven Forecasting.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM%20%7C%20GRU-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-NeonDB%20Ready-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Node.js](https://img.shields.io/badge/Express.js-Frontend-339933?logo=node.js&logoColor=white)](https://expressjs.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

StockVision AI is a full-stack equity forecasting and market intelligence platform combining TensorFlow/Keras deep learning (`LSTM`, `GRU`, and `LSTM-GRU` hybrid models), automated financial ETL pipelines, PostgreSQL (with NeonDB compatibility), market-aware APScheduler jobs, a FastAPI REST backend, and an Express.js + Chart.js dark financial analytics dashboard.

> **Financial Disclaimer:** StockVision AI provides experimental machine learning forecasts for educational and analytical purposes. Forecasts are uncertain estimates, not guarantees of future market performance. This platform does not provide personalized investment advice or execute trades.

---

## Screenshots

### Market Intelligence Dashboard
![Market Overview Dashboard](docs/screenshots/market-overview.png)

### Stock Forecasting, 95% Empirical Confidence Bands & Investment Signals
![Stock Forecasting and Investment Signals](docs/screenshots/stock-forecasting-signals.png)

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Supported Markets & Equities](#supported-markets--equities)
- [Machine Learning Methodology](#machine-learning-methodology)
- [Quantitative Investment Signals & Prediction Stats](#quantitative-investment-signals--prediction-stats)
- [Sample Out-of-Sample Results](#sample-out-of-sample-results)
- [Database Schema](#database-schema)
- [REST API Reference](#rest-api-reference)
- [Quick Start](#quick-start)
- [Environment Variables](#environment-variables)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Key Capabilities

- **Multi-Architecture Deep Learning:** Trains and benchmarks `LSTM`, `GRU`, and `LSTM-GRU` models per equity; automatically promotes the lowest held-out **test RMSE** architecture.
- **Direct 10-Trading-Session Forecasting:** Sequence-to-vector forecasting (no recursive error compounding) with market-specific trading calendars that skip weekends and US/PSX holidays.
- **Empirical Prediction Uncertainty Bands:** Computes 68% and 95% forecast intervals directly from each model's measured per-horizon out-of-sample test RMSE (`±1.0×` and `±1.96×`).
- **Quantitative Investment Signals:** Transparent 100-point multi-factor research score combining forecast momentum, out-of-sample model reliability, technical alignment (`SMA 14/50`, `RSI 14`, `MACD`), and historical risk (`volatility`, `1Y max drawdown`, `Daily VaR 95%`).
- **Automated Idempotent ETL:** Extracts OHLCV data via `yfinance`, validates and deduplicates bars while preserving exchange-local trading dates (`America/New_York` and `Asia/Karachi`), calculates technical indicators, and performs idempotent PostgreSQL upserts.
- **Market-Aware Scheduling:** APScheduler refreshes Global stocks every 15 minutes *only during US trading hours*, refreshes PSX daily after close (`16:05 PKT`), and separates weekly model retraining from ingestion.
- **12-View Dark Financial Dashboard:** Market Overview, Global Stocks (`USD`), Pakistan Stock Market (`PKR` / `PKT`), Stock Forecasting, Investment Signals, Technical Analysis, Prediction History (with CSV export), Model Performance, Portfolio Watchlist, ETL Monitoring, System Health, and Settings.
- **Configuration-Driven & Secured:** Add stocks via `backend/config/stocks_config.json` or protected `PUT /api/config` (`X-API-Key`).

---

## Architecture

```mermaid
flowchart LR
    YF["Yahoo Finance (yfinance)"] --> ETL["ETL Pipeline (etl/)"]
    SCHED["APScheduler (Market-Hours Guarded)"] --> ETL
    SCHED -->|"Weekly Retrain"| ML["Deep Learning Engine (LSTM / GRU / Hybrid)"]
    ETL --> PG[("PostgreSQL / NeonDB")]
    ML --> ART["Artifacts (.keras + .joblib)"]
    ML --> PG
    ART --> ETL
    PG --> API["FastAPI Backend (:8000)"]
    SCHED --> API
    API --> EXP["Express.js Server (:3000)"]
    EXP --> UI["Dark Financial Dashboard (Chart.js)"]
```

FastAPI is the single authoritative API and data layer; Express.js serves static assets and transparently proxies `/api/*` without duplicating business logic. See [docs/architecture.md](docs/architecture.md) for details.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | HTML5, CSS3 (Dark Financial Theme, Inter, tabular numerals), Vanilla JS, Chart.js 4 |
| **Web Server** | Node.js, Express.js, Helmet, Compression, `/api/*` Reverse Proxy |
| **Backend API** | Python 3.11, FastAPI, Pydantic v2, Uvicorn, Swagger UI (`/docs`) |
| **Database** | PostgreSQL (NeonDB compatible), SQLAlchemy 2.x, Alembic Migrations, Psycopg2 |
| **Deep Learning** | TensorFlow / Keras (`.keras`), LSTM, GRU, LSTM-GRU, Scikit-learn, NumPy, Pandas, Joblib |
| **Market Data & ETL** | `yfinance`, Wilder RSI(14), SMA(14), SMA(50), EMA(12/26), MACD(12,26,9) |
| **Scheduling** | APScheduler (`coalesce=True`, `max_instances=1`, graceful shutdown) |
| **Testing** | Pytest, FastAPI TestClient, offline deterministic mock market fixtures |

---

## Supported Markets & Equities

| Market | Exchange | Currency | Timezone | Initial Symbols |
|---|---|---|---|---|
| **Global** | NASDAQ | `USD` | `America/New_York` | `AAPL`, `GOOGL`, `MSFT` |
| **Pakistan** | PSX | `PKR` | `Asia/Karachi` | `OGDC.KA`, `LUCK.KA`, `HUBC.KA` |

> **Data Availability Note (`HUBC.KA`):** During live Yahoo Finance verification, `HUBC.KA` returned empty/delisted responses across all lookback periods. StockVision AI retains the symbol in configuration and displays an honest **"No Data"** state rather than fabricating prices or silently substituting another equity.

---

## Machine Learning Methodology

1. **Input Features (8):** `Open`, `High`, `Low`, `Close`, `Volume`, `RSI(14)`, `SMA(14)`, `SMA(50)`.
2. **Leak-Free Chronological Split:** Strictly ordered `70%` train / `15%` validation / `15%` test — never randomly shuffled. Both `feature_scaler` and `target_scaler` (`StandardScaler`) are fitted **exclusively on training rows**.
3. **Direct Multi-Step Output:** `60`-session input window → `10`-session relative-return vector, inverse-transformed back into native currency (`USD` or `PKR`).
4. **Training Controls:** Reproducible random seeds, Huber loss, gradient clipping (`clipnorm=1.0`), `EarlyStopping(restore_best_weights=True)`, and `ReduceLROnPlateau`.
5. **Evaluation:** Out-of-sample `MAE`, `RMSE`, `MAPE`, `R²`, `Directional Accuracy`, per-horizon error (`T+1`–`T+10`), residual distribution, loss curves, and chronological backtest series.

---

## Quantitative Investment Signals & Prediction Stats

Every tracked stock is scored transparently out of **100 points**:

| Factor | Weight | Inputs |
|---|---:|---|
| **Forecast Momentum** | 35 pts | 10-session expected return, positive-session persistence, signal-to-noise ratio |
| **Model Reliability** | 25 pts | Out-of-sample `R²`, `MAPE`, and `Directional Accuracy` |
| **Technical Alignment** | 25 pts | Price vs `SMA(14)` / `SMA(50)`, `RSI(14)` zone, `MACD` vs signal |
| **Risk & Drawdown Profile** | 15 pts | Annualized volatility, 1-year maximum drawdown, daily 95% VaR |

Guardrails ensure a stock with low model conviction is never rated top-bullish, and equities lacking verified market data are flagged **Do Not Invest — No Data**.

---

## Sample Out-of-Sample Results

Measured on held-out chronological test windows (5 years of historical bars):

| Symbol | Market | Currency | Active Model | Test RMSE | Test MAE | Test MAPE | Test R² | Dir. Acc. |
|---|---|---|---|---:|---:|---:|---:|---:|
| **AAPL** | GLOBAL | USD | `LSTM` | `10.97` | `8.29` | `2.65%` | `0.8305` | `55.85%` |
| **GOOGL** | GLOBAL | USD | `LSTM_GRU` | `18.90` | `13.88` | `4.13%` | `0.6466` | `51.75%` |
| **MSFT** | GLOBAL | USD | `LSTM_GRU` | `24.99` | `16.80` | `3.70%` | `0.8020` | `54.15%` |
| **OGDC.KA** | PAKISTAN | PKR | `LSTM` | `10.70` | `7.62` | `2.41%` | `0.3175` | `53.75%` |
| **LUCK.KA** | PAKISTAN | PKR | `GRU` | `19.50` | `14.48` | `3.36%` | `0.2741` | `42.84%` |
| **HUBC.KA** | PAKISTAN | PKR | *Unavailable* | — | — | — | — | — |

---

## Database Schema

Managed via Alembic ([001_initial_schema.py](backend/database/migrations/versions/001_initial_schema.py)):

- `stocks` — Tracked equity metadata (`symbol`, `company_name`, `market`, `exchange`, `currency`, `sector`)
- `stock_prices` — Validated OHLCV bars, unique on `(stock_id, timestamp)`
- `technical_indicators` — `rsi_14`, `sma_14`, `sma_50`, `ema_12`, `ema_26`, `macd`, `macd_signal`, unique on `(stock_id, timestamp)`
- `models` — Registered architectures, versions, artifact paths, and JSON out-of-sample evaluation metrics
- `predictions` — Forecast batches with explicit UTC `generated_at` and `forecast_date`, unique on `(stock_id, model_id, generated_at, forecast_date)`
- `etl_logs` — Pipeline execution telemetry and error logs
- `watchlist_items` — Persisted analytical portfolio watchlist

---

## REST API Reference

Interactive Swagger UI is served at `http://127.0.0.1:8000/docs`.

| Group | Endpoints | Auth |
|---|---|---|
| **System** | `GET /api/health`, `GET /api/status`, `GET /api/overview` | Public |
| **Stocks** | `GET /api/stocks`, `GET /api/stocks/{symbol}`, `GET /api/stocks/{symbol}/history`, `GET /api/stocks/{symbol}/indicators` | Public |
| **Forecasts** | `GET /api/forecasts`, `GET /api/forecasts/{symbol}`, `GET /api/forecasts/{symbol}/history`, `GET /api/predictions/history`, `GET /api/predictions/export` | Public |
| **Insights** | `GET /api/insights/signals`, `GET /api/insights/signals/{symbol}` | Public |
| **Models** | `GET /api/models`, `GET /api/models/{symbol}/performance` | Public |
| **Watchlist** | `GET /api/watchlist`, `POST /api/watchlist`, `DELETE /api/watchlist/{symbol}` | Public |
| **ETL** | `GET /api/etl/status`, `GET /api/etl/history`, `POST /api/etl/run` | `POST` requires `X-API-Key` |
| **Config** | `GET /api/config`, `PUT /api/config` | `PUT` requires `X-API-Key` |

---

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- PostgreSQL (local or [NeonDB](https://neon.tech))

### 1. Clone & Configure Environment
```bash
git clone https://github.com/<your-username>/StockVisionAI.git
cd StockVisionAI
cp .env.example .env
# Edit .env with your PostgreSQL/NeonDB DATABASE_URL and a strong ADMIN_API_KEY
```

### 2. Install Python Dependencies & Run Migrations
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
alembic upgrade head
```

### 3. Ingest Historical Data & Train Models
```bash
python -c "from etl.pipeline import run_etl_pipeline; print(run_etl_pipeline(period='5y', generate_forecasts=False))"
python -c "from ml.training.trainer import train_all_configured_stocks; print(train_all_configured_stocks(epochs=25))"
```
You can also run the reproducible notebooks in [`notebooks/global_stock_training.ipynb`](notebooks/global_stock_training.ipynb) and [`notebooks/pakistan_stock_training.ipynb`](notebooks/pakistan_stock_training.ipynb).

### 4. Launch Backend & Frontend
```bash
# Terminal 1 — FastAPI Backend (:8000)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Express.js Frontend (:3000)
cd frontend
npm install
npm start
```
Open `http://127.0.0.1:3000` in your browser.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | — | PostgreSQL or NeonDB connection URL (`sslmode=require` supported) |
| `YAHOO_FINANCE_ENABLED` | `true` | Enable/disable live `yfinance` extraction |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI bind host and port |
| `FRONTEND_PORT` | `3000` | Express.js web server port |
| `BACKEND_API_URL` | `http://127.0.0.1:8000` | FastAPI proxy target for Express |
| `MODEL_DIRECTORY` | `ml/artifacts` | Directory for `.keras` models and `.joblib` scaler bundles |
| `ADMIN_API_KEY` | — | Secret key required in `X-API-Key` header for `POST /api/etl/run` & `PUT /api/config` |
| `SCHEDULER_ENABLED` | `true` | Enable/disable APScheduler background jobs |
| `GLOBAL_REFRESH_MINUTES` | `15` | Global equities refresh cadence during US market hours |
| `PAKISTAN_REFRESH_HOURS` | `24` | PSX equities refresh interval (`Asia/Karachi`) |

---

## Testing

```bash
pytest -v tests/
```

All 14 automated tests run completely offline using deterministic mock market fixtures and an isolated in-memory SQLite database, covering OHLCV extraction, exchange-local date preservation, RSI/SMA/MACD math, ETL idempotency, leak-free chronological splits, inverse scaling, holiday/weekend calendar skipping, `.keras`/`.joblib` serialization, prediction timestamp persistence, watchlist CRUD, insights signals, API auth guards, and APScheduler job separation.

---

## Project Structure

```text
StockVisionAI/
├── backend/
│   ├── main.py
│   ├── api/            # FastAPI routes, Pydantic schemas, X-API-Key security
│   ├── config/         # Pydantic settings & stocks_config.json
│   ├── database/       # SQLAlchemy engine, repository, Alembic migrations
│   ├── models/         # ORM models
│   └── services/       # Analytics & quantitative investment signal services
├── frontend/
│   ├── server.js       # Express static server + transparent /api/* proxy
│   └── public/         # Dark financial dashboard (HTML, CSS, JS, Chart.js)
├── ml/
│   ├── preprocessing/  # Chronological splits, leak-free scalers, market calendars
│   ├── training/       # LSTM, GRU, LSTM-GRU architectures & comparison trainer
│   ├── evaluation/     # Out-of-sample metrics, residuals, backtest series
│   ├── inference/      # Production multi-step predictor
│   └── artifacts/      # Saved .keras models & scaler_bundle.joblib (gitignored)
├── etl/                # extract.py, transform.py, load.py, pipeline.py
├── scheduler/          # Market-aware APScheduler jobs & lifecycle manager
├── notebooks/          # global_stock_training.ipynb, pakistan_stock_training.ipynb
├── tests/              # Offline pytest suite
└── docs/               # Architecture notes & dashboard screenshots
```

---

## Known Limitations

- **Yahoo Finance Licensing & Availability:** `yfinance` is an unofficial, rate-limited interface intended for personal/educational analysis and is not licensed for commercial redistribution or brokerage execution. Certain international tickers (e.g., `HUBC.KA`) may return empty/delisted data.
- **Modest Predictive Skill:** Financial time series are noisy and non-stationary; out-of-sample directional accuracy ranges roughly `41%–56%` across tracked symbols, and models rely solely on historical OHLCV-derived features without news, earnings, or macroeconomic inputs.
- **Static Holiday Lists:** Market holidays in `stocks_config.json` cover 2026–2027 and do not automatically compute lunar-calendar PSX holidays (e.g., Eid).
- **Authentication Scope:** Administrative endpoints use a single shared `ADMIN_API_KEY`; add full user/OAuth authentication before deploying publicly.

---

## License

MIT License — see [LICENSE](LICENSE).
