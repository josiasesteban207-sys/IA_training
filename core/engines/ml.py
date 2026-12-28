"""Classical scikit-learn training adapter for numeric CSV datasets.

The adapter is deliberately opt-in: it performs no work until the registry
receives an approved TrainingRequest. Dataset paths and artifact directories
must be supplied explicitly by the caller.
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

from core.engines.contracts import TrainingRequest, TrainingResult


class SklearnMLEngine:
    """Train a small, auditable set of classical ML estimators."""

    family = "ml"

    _CLASSIFIERS = {"logistic_regression", "random_forest"}
    _REGRESSORS = {"ridge", "random_forest"}

    def validate(self, request: TrainingRequest) -> None:
        config = request.config
        if request.target.mode != "local":
            raise NotImplementedError(
                "SklearnMLEngine solo admite ejecución local; el runner remoto aún no está implementado."
            )
        task = config.get("task")
        estimator = config.get("estimator")
        dataset_path = config.get("dataset_path")
        target_column = config.get("target_column")
        artifact_dir = config.get("artifact_dir")

        if task not in {"classification", "regression"}:
            raise ValueError("task debe ser classification o regression.")
        allowed = self._CLASSIFIERS if task == "classification" else self._REGRESSORS
        if estimator not in allowed:
            raise ValueError(
                f"Estimator {estimator!r} no permitido para la tarea {task!r}. "
                f"Opciones: {', '.join(sorted(allowed))}."
            )
        if not isinstance(dataset_path, (str, Path)) or not str(dataset_path).strip():
            raise ValueError("Debes indicar dataset_path explícitamente.")
        if not Path(dataset_path).expanduser().is_file():
            raise FileNotFoundError(f"No existe el dataset: {dataset_path}")
        if not isinstance(target_column, str) or not target_column.strip():
            raise ValueError("target_column debe ser el nombre de una columna.")
        if not isinstance(artifact_dir, (str, Path)) or not str(artifact_dir).strip():
            raise ValueError("Debes indicar artifact_dir explícitamente.")

        test_size = config.get("test_size", 0.2)
        if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
            raise TypeError("test_size debe ser numérico.")
        if not 0.05 <= float(test_size) <= 0.5:
            raise ValueError("test_size debe estar entre 0.05 y 0.5.")

        experiment_id = request.experiment_id
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", experiment_id):
            raise ValueError("experiment_id contiene caracteres no permitidos.")

        artifact_path = Path(artifact_dir).expanduser() / f"{experiment_id}.joblib"
        if artifact_path.exists() and not bool(config.get("overwrite_artifact", False)):
            raise FileExistsError(
                f"El artefacto ya existe: {artifact_path}. "
                "Usa otro experiment_id o autoriza overwrite_artifact."
            )

        self._load_csv(Path(dataset_path).expanduser(), target_column, task)

    @staticmethod
    def _load_csv(path: Path, target_column: str, task: str):
        import numpy as np

        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or target_column not in reader.fieldnames:
                raise ValueError(f"No se encontró la columna objetivo {target_column!r}.")
            feature_columns = [name for name in reader.fieldnames if name != target_column]
            if not feature_columns:
                raise ValueError("El dataset debe contener al menos una característica.")
            rows = list(reader)

        if len(rows) < 10:
            raise ValueError("Se requieren al menos 10 filas para separar train y test.")

        features = []
        targets = []
        for row_number, row in enumerate(rows, start=2):
            try:
                features.append([
                    float(row[name]) if row[name] not in (None, "") else float("nan")
                    for name in feature_columns
                ])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Característica no numérica en la fila {row_number}; "
                    "esta primera versión requiere features numéricas."
                ) from error
            raw_target = row.get(target_column)
            if raw_target is None or not raw_target.strip():
                raise ValueError(f"Objetivo vacío en la fila {row_number}.")
            if task == "regression":
                try:
                    targets.append(float(raw_target))
                except ValueError as error:
                    raise ValueError(
                        f"Objetivo de regresión no numérico en la fila {row_number}."
                    ) from error
            else:
                targets.append(raw_target.strip())

        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float if task == "regression" else str)
        if not np.isfinite(x).any(axis=0).all():
            raise ValueError("Hay columnas de características sin ningún valor finito.")
        if task == "regression" and not np.isfinite(y).all():
            raise ValueError("El objetivo de regresión contiene valores no finitos.")
        if task == "classification" and len(set(y.tolist())) < 2:
            raise ValueError("La clasificación requiere al menos dos clases.")
        return x, y, feature_columns

    def train(self, request: TrainingRequest) -> TrainingResult:
        import joblib
        import numpy as np
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        config = request.config
        task = str(config["task"])
        estimator_name = str(config["estimator"])
        dataset_path = Path(str(config["dataset_path"])).expanduser()
        artifact_dir = Path(str(config["artifact_dir"])).expanduser()
        artifact_path = artifact_dir / f"{request.experiment_id}.joblib"
        if artifact_path.exists() and not bool(config.get("overwrite_artifact", False)):
            raise FileExistsError(
                f"El artefacto ya existe: {artifact_path}. "
                "Usa otro experiment_id o autoriza overwrite_artifact."
            )
        x, y, feature_columns = self._load_csv(
            dataset_path, str(config["target_column"]), task
        )

        test_size = float(config.get("test_size", 0.2))
        random_state = int(config.get("random_state", 42))
        stratify = None
        if task == "classification":
            _, counts = np.unique(y, return_counts=True)
            test_count = math.ceil(len(y) * test_size)
            train_count = len(y) - test_count
            if counts.min() >= 2 and test_count >= len(counts) and train_count >= len(counts):
                stratify = y

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=random_state, stratify=stratify
        )

        if task == "classification" and estimator_name == "logistic_regression":
            from sklearn.linear_model import LogisticRegression
            estimator = LogisticRegression(
                max_iter=int(config.get("max_iter", 1000)),
                random_state=random_state,
            )
            scale = True
        elif task == "classification":
            from sklearn.ensemble import RandomForestClassifier
            estimator = RandomForestClassifier(
                n_estimators=int(config.get("n_estimators", 200)),
                random_state=random_state,
                n_jobs=int(config.get("n_jobs", -1)),
            )
            scale = False
        elif estimator_name == "ridge":
            from sklearn.linear_model import Ridge
            estimator = Ridge(alpha=float(config.get("alpha", 1.0)))
            scale = True
        else:
            from sklearn.ensemble import RandomForestRegressor
            estimator = RandomForestRegressor(
                n_estimators=int(config.get("n_estimators", 200)),
                random_state=random_state,
                n_jobs=int(config.get("n_jobs", -1)),
            )
            scale = False

        steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("estimator", estimator))
        model = Pipeline(steps)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        if task == "classification":
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
                "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            }
        else:
            mse = float(mean_squared_error(y_test, predictions))
            metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(math.sqrt(mse)),
                "r2": float(r2_score(y_test, predictions)),
            }

        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "task": task,
                "estimator": estimator_name,
                "feature_columns": feature_columns,
                "target_column": str(config["target_column"]),
                "experiment_id": request.experiment_id,
            },
            artifact_path,
        )
        return TrainingResult(
            experiment_id=request.experiment_id,
            model_family="ml",
            status="completed",
            metrics=metrics,
            artifacts=(str(artifact_path.resolve()),),
            metadata={
                "task": task,
                "estimator": estimator_name,
                "dataset_path": str(dataset_path.resolve()),
                "train_rows": int(len(x_train)),
                "test_rows": int(len(x_test)),
                "feature_count": len(feature_columns),
                "random_state": random_state,
                "framework": "scikit-learn",
            },
        )
