import json, os
from pathlib import Path
import joblib
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "artifacts" / "data"
MODEL_DIR = ROOT / "deployment"
REPORT_DIR = ROOT / "artifacts" / "reports"

def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train.drop(columns="ProdTaken"), train["ProdTaken"].astype(int)
    X_test, y_test = test.drop(columns="ProdTaken"), test["ProdTaken"].astype(int)

    numeric = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical = X_train.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(random_state=42, class_weight="balanced")),
    ])
    grid = {
        "classifier__n_estimators": [150, 250],
        "classifier__max_depth": [None, 12, 20],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
    }
    search = GridSearchCV(pipeline, grid, scoring="f1", cv=3, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_test)
    prob = best.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
    }
    
    if MLFLOW_AVAILABLE:
        # Use SQLite instead of the legacy file-based tracking backend
        default_tracking_uri = f"sqlite:///{ROOT / 'mlflow.db'}"

        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            default_tracking_uri
        )

        mlflow.set_tracking_uri(tracking_uri)

        mlflow.set_experiment("VisitWithUs-Wellness-Purchase")

        with mlflow.start_run():
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                sk_model=best,
                name="best_pipeline",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ]
            )

        # Save model independently of MLflow
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best, MODEL_DIR / "best_model.pkl")

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        (REPORT_DIR / "metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )

        (REPORT_DIR / "best_params.json").write_text(
            json.dumps(search.best_params_, indent=2)
        )

        (REPORT_DIR / "classification_report.txt").write_text(
            classification_report(y_test, pred)
        )

        print("Best parameters:", search.best_params_)
        print("Test metrics:", metrics)
        print("Saved model:", MODEL_DIR / "best_model.pkl")

    else:
        print(
            "MLflow unavailable locally; "
            "parameters and metrics saved as JSON."
        )

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best, MODEL_DIR / "best_model.pkl")

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        (REPORT_DIR / "metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )

        (REPORT_DIR / "best_params.json").write_text(
            json.dumps(search.best_params_, indent=2)
        )

        (REPORT_DIR / "classification_report.txt").write_text(
            classification_report(y_test, pred)
        )

        print("Best parameters:", search.best_params_)
        print("Test metrics:", metrics)
        print("Saved model:", MODEL_DIR / "best_model.pkl")


if __name__ == "__main__":
    main()
