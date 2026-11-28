"""Train several Iris models, track them with MLflow and register the best one.

Run:   python train_mlflow.py
View:  mlflow ui --backend-store-uri sqlite:///mlflow.db   ->  http://127.0.0.1:5000
"""
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

TRACKING_URI = "sqlite:///mlflow.db"     # local database for runs and the Model Registry
EXPERIMENT_NAME = "iris-classification"
MODEL_NAME = "iris-classifier"           # name in the Model Registry

# Hyperparameter settings to compare (one MLflow run each)
PARAM_GRID = [
    {"C": 0.01, "max_iter": 1000},
    {"C": 0.1, "max_iter": 1000},
    {"C": 1.0, "max_iter": 1000},
    {"C": 10.0, "max_iter": 1000},
]

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

best = {"f1": -1.0}

for params in PARAM_GRID:
    with mlflow.start_run(run_name=f"logreg_C={params['C']}") as run:
        model = LogisticRegression(**params, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "precision_macro": precision_score(y_test, y_pred, average="macro"),
            "recall_macro": recall_score(y_test, y_pred, average="macro"),
        }

        # 1) parameters  2) metrics  3) artifacts
        mlflow.log_params({"model_type": "LogisticRegression", **params})
        mlflow.log_metrics(metrics)

        joblib.dump(model, "model.joblib")
        mlflow.log_artifact("model.joblib")               # the saved model file
        mlflow.sklearn.log_model(                          # MLflow-format model
            sk_model=model,
            name="model",
            signature=infer_signature(X_train, y_pred),
            input_example=X_train[:3],
        )

        print(f"C={params['C']:<5} accuracy={metrics['accuracy']:.3f} f1={metrics['f1_macro']:.3f}")

        if metrics["f1_macro"] > best["f1"]:
            best = {"f1": metrics["f1_macro"], "run_id": run.info.run_id,
                    "params": params, "model": model}

# Model Registry: register the best run's model under a name -> gets a new version
result = mlflow.register_model(f"runs:/{best['run_id']}/model", MODEL_NAME)

client = MlflowClient()
client.update_model_version(
    name=MODEL_NAME,
    version=result.version,
    description=f"LogisticRegression C={best['params']['C']}, f1_macro={best['f1']:.3f}",
)
client.set_registered_model_alias(MODEL_NAME, "champion", result.version)

# Save the best model for the FastAPI service
joblib.dump(best["model"], "model.joblib")

print(f"\nBest run: {best['run_id']} (C={best['params']['C']}, f1={best['f1']:.3f})")
print(f"Registered '{MODEL_NAME}' version {result.version} with alias 'champion'")
print("Best model saved to model.joblib")
