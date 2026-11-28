# ML System: FastAPI + Docker + Streamlit + MLflow

An end-to-end ML system for the classic **Iris** dataset:

- **Model** — Logistic Regression that predicts the Iris species (`setosa`, `versicolor`, `virginica`) from four flower measurements.
- **MLflow** — experiment tracking (parameters, metrics, artifacts) and the Model Registry.
- **FastAPI** — REST API that serves predictions.
- **Streamlit** — web interface for users.
- **Docker / Docker Compose** — containerized deployment of the API and the frontend.

## Architecture

```
            ┌────────────────────┐
            │  train_mlflow.py   │  experiments → MLflow Tracking + Model Registry
            └─────────┬──────────┘
                      │ best model → model.joblib
                      ▼
┌──────────────┐  HTTP  ┌──────────────────┐
│  Streamlit   │ ─────► │  FastAPI /predict │
│  :8501       │ ◄───── │  :8000            │
└──────────────┘  JSON  └──────────────────┘
```

## Project structure

```
├── train.py               # trains the final model (used inside Docker)
├── train_mlflow.py        # MLflow experiments + Model Registry
├── main.py                # FastAPI application
├── model.joblib           # saved model (created by train.py / train_mlflow.py)
├── requirements.txt       # API dependencies
├── requirements-mlflow.txt
├── Dockerfile             # API container
├── docker-compose.yml     # API + frontend together
├── frontend/
│   ├── app.py             # Streamlit app
│   ├── requirements.txt
│   └── Dockerfile
└── screenshots/
```

## 1. MLflow: experiment tracking and Model Registry

```bash
pip install -r requirements-mlflow.txt
python train_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000.

`train_mlflow.py`:

- creates the MLflow experiment **`iris-classification`**;
- trains 4 runs with different regularization `C` (0.01, 0.1, 1, 10);
- logs **parameters** (`model_type`, `C`, `max_iter`), **metrics** (`accuracy`, `f1_macro`, `precision_macro`, `recall_macro`) and **artifacts** (`model.joblib` and the MLflow model with signature);
- registers the best run in the **Model Registry** as **`iris-classifier`** (a new version on every run) and gives it the alias **`champion`**;
- saves the best model to `model.joblib` for the API.

| Run | C | Accuracy | F1 (macro) |
|-----|------|------|------|
| logreg_C=0.01 | 0.01 | 0.800 | 0.780 |
| logreg_C=0.1 | 0.1 | 0.967 | 0.967 |
| logreg_C=1.0 | 1.0 | 0.967 | 0.967 |
| **logreg_C=10.0** | **10.0** | **1.000** | **1.000** |

The best value, `C=10.0`, is also used in `train.py`, which retrains the model inside the Docker image.

## 2. FastAPI service

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check: `{"message": "ML API is running"}` |
| POST | `/predict` | Predicted species for the given features |
| GET | `/docs` | Swagger documentation |

Request:

```json
{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```

Response:

```json
{"prediction": 0, "class_name": "setosa", "probability": 0.978}
```

Run locally:

```bash
pip install fastapi uvicorn
uvicorn main:app --reload
```

## 3. Streamlit frontend

The user moves sliders for the four measurements and presses **Predict**; the app calls `POST /predict` and shows the species and confidence.

Run locally (with the API already running):

```bash
pip install streamlit requests
streamlit run frontend/app.py
```

Open http://localhost:8501.

## 4. Run everything with Docker Compose

```bash
docker compose up --build
```

- Streamlit: http://localhost:8501
- API docs: http://localhost:8000/docs

Stop with `Ctrl+C`, then `docker compose down`.
