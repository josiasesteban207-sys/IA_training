"""Supervised local ML training UI using the existing engine registry."""
import csv
import uuid
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from core.engines.contracts import TrainingRequest
from core.engines.ml import SklearnMLEngine
from core.engines.registry import TrainingEngineRegistry
from core.experiment_tracker import ExperimentTracker
from core.runtime.execution import ExecutionTarget


class _TrainingWorker(QThread):
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, request: TrainingRequest):
        super().__init__()
        self.request = request

    def run(self):
        try:
            registry = TrainingEngineRegistry()
            registry.register(SklearnMLEngine())
            result = registry.run(self.request)
            self.finished_result.emit(result)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class TrainingCenterPage(QWidget):
    def __init__(self):
        super().__init__()
        self.dataset_path = None
        self.worker = None
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 26, 28, 28)
        title = QLabel("Training Center")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Ejecución local supervisada. Esta primera integración habilita ML tabular; DL y LLM conservan sus motores y requieren formularios especializados.")
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        form = QFormLayout()
        self.family = QComboBox()
        self.family.addItems(["ML · scikit-learn"])
        self.task = QComboBox()
        self.task.addItem("Clasificación", "classification")
        self.task.addItem("Regresión", "regression")
        self.estimator = QComboBox()
        self.target_column = QComboBox()
        self.dataset_label = QLabel("Ningún CSV seleccionado")
        self.dataset_label.setObjectName("Muted")
        self.dataset_label.setWordWrap(True)
        self.artifact_dir = QLineEdit(str(Path("artifacts") / "desktop_runs"))
        self.test_size = QComboBox()
        self.test_size.addItems(["0.2", "0.25", "0.3"])
        form.addRow("Motor", self.family)
        form.addRow("Tarea", self.task)
        form.addRow("Estimador", self.estimator)
        form.addRow("Columna objetivo", self.target_column)
        form.addRow("Dataset CSV", self.dataset_label)
        form.addRow("Carpeta de artefactos", self.artifact_dir)
        form.addRow("Separación de prueba", self.test_size)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        self.choose_button = QPushButton("Seleccionar CSV")
        self.run_button = QPushButton("Preparar entrenamiento")
        self.run_button.setEnabled(False)
        buttons.addWidget(self.choose_button)
        buttons.addWidget(self.run_button)
        layout.addLayout(buttons)
        self.approval = QCheckBox("Autorizo iniciar este entrenamiento local con el dataset seleccionado.")
        layout.addWidget(self.approval)
        self.status = QLabel("Sin trabajos activos. No se ejecuta nada al abrir esta pantalla.")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)
        self.task.currentIndexChanged.connect(self._update_estimators)
        self.choose_button.clicked.connect(self.choose_dataset)
        self.run_button.clicked.connect(self.start_training)
        self._update_estimators()

    def _update_estimators(self):
        task = self.task.currentData()
        self.estimator.clear()
        self.estimator.addItems(
            ["logistic_regression", "random_forest"] if task == "classification"
            else ["ridge", "random_forest"]
        )

    def choose_dataset(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Seleccionar dataset CSV", "", "CSV (*.csv)")
        if not filename:
            return
        try:
            with Path(filename).open("r", encoding="utf-8-sig", newline="") as stream:
                headers = next(csv.reader(stream), [])
        except (OSError, UnicodeError, csv.Error) as error:
            QMessageBox.critical(self, "CSV no válido", str(error))
            return
        if len(headers) < 2:
            QMessageBox.warning(self, "CSV incompleto", "El CSV necesita al menos dos columnas.")
            return
        self.dataset_path = Path(filename)
        self.dataset_label.setText(str(self.dataset_path))
        self.target_column.clear()
        self.target_column.addItems(headers)
        self.run_button.setEnabled(True)

    def start_training(self):
        if not self.dataset_path or not self.approval.isChecked():
            QMessageBox.warning(self, "Falta autorización", "Selecciona un CSV y marca la autorización explícita.")
            return
        experiment_id = "desktop-" + uuid.uuid4().hex[:12]
        config = {
            "task": self.task.currentData(),
            "estimator": self.estimator.currentText(),
            "dataset_path": str(self.dataset_path),
            "target_column": self.target_column.currentText(),
            "artifact_dir": self.artifact_dir.text().strip(),
            "test_size": float(self.test_size.currentText()),
        }
        request = TrainingRequest(
            experiment_id=experiment_id,
            model_family="ml",
            config=config,
            target=ExecutionTarget(mode="local", device="cpu"),
            approved=True,
            data_transfer_authorized=False,
        )
        try:
            SklearnMLEngine().validate(request)
        except Exception as error:
            QMessageBox.critical(self, "Validación fallida", str(error))
            return
        confirm = QMessageBox.question(
            self, "Confirmar entrenamiento",
            f"Se ejecutará {config['estimator']} para {config['task']} en CPU local.\n"
            f"Dataset: {self.dataset_path}\nArtefacto: {config['artifact_dir']}\\{experiment_id}.joblib\n\n"
            "El proceso leerá el CSV y escribirá un artefacto nuevo. ¿Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        self.run_button.setEnabled(False)
        self.choose_button.setEnabled(False)
        self.status.setText("Entrenamiento local en ejecución…")
        self.worker = _TrainingWorker(request)
        self.worker.finished_result.connect(self._on_success)
        self.worker.failed.connect(self._on_failure)
        self.worker.start()

    def _on_success(self, result):
        record_error = None
        try:
            ExperimentTracker().registrar(
                tarea=str(result.metadata.get("task", "training")),
                modelo=str(result.metadata.get("estimator", result.model_family)),
                dataset=str(result.metadata.get("dataset_path", "")),
                metricas=dict(result.metrics),
                parametros={"experiment_id": result.experiment_id, "model_family": result.model_family},
                artefactos={"model": result.artifacts[0]} if result.artifacts else {},
                estado="completado",
            )
        except Exception as error:
            record_error = str(error)
        self.status.setText("Entrenamiento completado." if not record_error else f"Entrenamiento completado; fallo al registrar historial: {record_error}")
        self.output.setPlainText(
            f"ID: {result.experiment_id}\nEstado: {result.status}\n"
            f"Métricas: {dict(result.metrics)}\nArtefactos: {list(result.artifacts)}\n"
            f"Metadatos: {dict(result.metadata)}"
        )
        self.run_button.setEnabled(True)
        self.choose_button.setEnabled(True)

    def _on_failure(self, message):
        self.status.setText("Entrenamiento fallido.")
        self.output.setPlainText(message)
        self.run_button.setEnabled(True)
        self.choose_button.setEnabled(True)
