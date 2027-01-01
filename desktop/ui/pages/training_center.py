"""Supervised local ML training UI with automatic MLP architecture planning."""
import csv
import uuid
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from core.engines.contracts import TrainingRequest
from core.engines.ml import SklearnMLEngine
from core.engines.registry import TrainingEngineRegistry
from core.experiment_tracker import ExperimentTracker
from core.planning.architecture_recommender import recommend_tabular_mlp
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
        self._architecture_recommendation_valid = False
        root = create_page_layout(self)
        title = QLabel("Training Center")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Ejecución local supervisada. ML tabular admite regresión, clasificación "
            "y MLP con arquitectura sugerida. DL y LLM conservan sus motores "
            "especializados y aún requieren formularios dedicados."
        )
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        add_page_header_widgets(root, "MODEL TRAINING", title, subtitle)
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        section = QLabel("CONFIGURACIÓN DEL TRABAJO")
        section.setObjectName("SectionEyebrow")
        layout.addWidget(section)
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(11)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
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
        self.auto_architecture = QCheckBox("Seleccionar capas ocultas automáticamente")
        self.auto_architecture.setChecked(True)
        self.hidden_layers = QLineEdit("64,32")
        self.architecture_status = QLabel("La arquitectura automática se calcula al seleccionar un CSV.")
        self.architecture_status.setObjectName("Muted")
        self.architecture_status.setWordWrap(True)
        form.addRow("Motor", self.family)
        form.addRow("Tarea", self.task)
        form.addRow("Estimador", self.estimator)
        form.addRow("Columna objetivo", self.target_column)
        form.addRow("Dataset CSV", self.dataset_label)
        form.addRow("Arquitectura MLP", self.auto_architecture)
        form.addRow("Capas ocultas (unidades)", self.hidden_layers)
        form.addRow("", self.architecture_status)
        form.addRow("Carpeta de artefactos", self.artifact_dir)
        form.addRow("Separación de prueba", self.test_size)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        self.choose_button = QPushButton("Seleccionar CSV")
        self.choose_button.setObjectName("SecondaryAction")
        self.run_button = QPushButton("Preparar entrenamiento")
        self.run_button.setObjectName("PrimaryAction")
        self.run_button.setEnabled(False)
        buttons.addWidget(self.choose_button)
        buttons.addWidget(self.run_button)
        layout.addLayout(buttons)
        approval_heading = QLabel("AUTORIZACIÓN Y EJECUCIÓN")
        approval_heading.setObjectName("SectionEyebrow")
        layout.addWidget(approval_heading)
        self.approval = QCheckBox(
            "Autorizo iniciar este entrenamiento local con el dataset seleccionado."
        )
        layout.addWidget(self.approval)
        self.status = QLabel("Sin trabajos activos. No se ejecuta nada al abrir esta pantalla.")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        output_heading = QLabel("SALIDA TÉCNICA")
        output_heading.setObjectName("SectionEyebrow")
        layout.addWidget(output_heading)
        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)
        self.task.currentIndexChanged.connect(self._update_estimators)
        self.estimator.currentIndexChanged.connect(self._update_architecture_controls)
        self.target_column.currentIndexChanged.connect(self._recommend_mlp_architecture)
        self.auto_architecture.toggled.connect(self._update_architecture_controls)
        self.choose_button.clicked.connect(self.choose_dataset)
        self.run_button.clicked.connect(self.start_training)
        self._update_estimators()
        self._update_architecture_controls()

    def _update_estimators(self):
        task = self.task.currentData()
        self.estimator.clear()
        self.estimator.addItems(
            ["logistic_regression", "random_forest", "mlp"] if task == "classification"
            else ["ridge", "random_forest", "mlp"]
        )
        self._update_architecture_controls()

    def _update_architecture_controls(self, *_args):
        is_mlp = self.estimator.currentText() == "mlp"
        self.auto_architecture.setVisible(is_mlp)
        self.hidden_layers.setVisible(is_mlp)
        self.architecture_status.setVisible(is_mlp)
        self.hidden_layers.setEnabled(is_mlp and not self.auto_architecture.isChecked())
        if is_mlp and self.auto_architecture.isChecked():
            self._recommend_mlp_architecture()

    def _recommend_mlp_architecture(self, *_args):
        if (
            not self.dataset_path
            or self.estimator.currentText() != "mlp"
            or not self.auto_architecture.isChecked()
        ):
            self._architecture_recommendation_valid = False
            return
        target = self.target_column.currentText().strip()
        if not target:
            return
        try:
            samples = 0
            classes = set()
            with self.dataset_path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or target not in reader.fieldnames:
                    raise ValueError("No se encontró la columna objetivo seleccionada.")
                features = len(reader.fieldnames) - 1
                for row in reader:
                    samples += 1
                    if self.task.currentData() == "classification":
                        value = row.get(target)
                        if value is not None:
                            classes.add(value)
                            if len(classes) > 1000:
                                raise ValueError(
                                    "Hay más de 1000 clases; configura las capas manualmente."
                                )
            outputs = max(2, len(classes)) if self.task.currentData() == "classification" else 1
            recommendation = recommend_tabular_mlp(
                samples=max(1, samples),
                features=max(1, features),
                outputs=outputs,
                task=self.task.currentData(),
            )
            if not recommendation.hidden_layers:
                raise ValueError("El presupuesto no permite capas ocultas; elige otro estimador.")
            self.hidden_layers.setText(",".join(str(width) for width in recommendation.hidden_layers))
            self.architecture_status.setText(
                f"Propuesta: {self.hidden_layers.text()} · "
                f"{recommendation.estimated_parameters:,} parámetros estimados · "
                f"confianza heurística {recommendation.confidence}."
            )
            self._architecture_recommendation_valid = True
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            self._architecture_recommendation_valid = False
            self.architecture_status.setText(f"No se pudo recomendar automáticamente: {error}")

    def choose_dataset(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar dataset CSV", "", "CSV (*.csv)"
        )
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
        self._recommend_mlp_architecture()

    def _selected_hidden_layers(self) -> tuple[int, ...]:
        values = tuple(
            int(part.strip())
            for part in self.hidden_layers.text().split(",")
            if part.strip()
        )
        if not values or any(value <= 0 for value in values):
            raise ValueError("Indica capas ocultas como enteros positivos separados por comas.")
        return values

    def start_training(self):
        if not self.dataset_path or not self.approval.isChecked():
            QMessageBox.warning(
                self, "Falta autorización",
                "Selecciona un CSV y marca la autorización explícita."
            )
            return
        estimator_name = self.estimator.currentText()
        config = {
            "task": self.task.currentData(),
            "estimator": estimator_name,
            "dataset_path": str(self.dataset_path),
            "target_column": self.target_column.currentText(),
            "artifact_dir": self.artifact_dir.text().strip(),
            "test_size": float(self.test_size.currentText()),
        }
        if estimator_name == "mlp":
            if self.auto_architecture.isChecked():
                self._recommend_mlp_architecture()
                if not self._architecture_recommendation_valid:
                    QMessageBox.warning(
                        self, "Arquitectura no disponible",
                        "No se pudo generar una propuesta válida. Revisa el dataset o configura las capas manualmente.",
                    )
                    return
            try:
                config["hidden_layer_sizes"] = self._selected_hidden_layers()
            except ValueError as error:
                QMessageBox.warning(self, "Arquitectura MLP no válida", str(error))
                return
            config["max_parameters"] = 2_000_000
            config["max_iter"] = 300
            config["early_stopping"] = True

        experiment_id = "desktop-" + uuid.uuid4().hex[:12]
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
        architecture_note = (
            f"\nCapas ocultas: {config['hidden_layer_sizes']}"
            if estimator_name == "mlp" else ""
        )
        confirm = QMessageBox.question(
            self, "Confirmar entrenamiento",
            f"Se ejecutará {config['estimator']} para {config['task']} en CPU local."
            f"{architecture_note}\nDataset: {self.dataset_path}"
            f"\nArtefacto: {config['artifact_dir']}\\{experiment_id}.joblib\n\n"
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
                parametros={
                    "experiment_id": result.experiment_id,
                    "model_family": result.model_family,
                    "training_metadata": dict(result.metadata),
                },
                artefactos={"model": result.artifacts[0]} if result.artifacts else {},
                estado="completado",
            )
        except Exception as error:
            record_error = str(error)
        convergence_warnings = result.metadata.get("convergence_warnings", [])
        if record_error:
            status_text = f"Entrenamiento completado; fallo al registrar historial: {record_error}"
        elif convergence_warnings:
            status_text = "Entrenamiento completado con advertencias de convergencia. Revisa los metadatos."
        else:
            status_text = "Entrenamiento completado."
        self.status.setText(status_text)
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
