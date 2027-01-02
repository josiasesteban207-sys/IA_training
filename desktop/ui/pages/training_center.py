"""Unified supervised training workspace for ML, DL and local LLM SFT."""
from __future__ import annotations

import csv
import uuid
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
    QTextEdit, QVBoxLayout, QWidget,
)

from core.engines.contracts import TrainingRequest
from core.engines.dl import PyTorchDLEngine
from core.engines.llm import LocalLLMSFTEngine
from core.engines.ml import SklearnMLEngine
from core.engines.registry import TrainingEngineRegistry
from core.experiment_tracker import ExperimentTracker
from core.planning.architecture_recommender import recommend_tabular_mlp
from core.runtime.execution import ExecutionTarget
from desktop.ui.components import add_page_header_widgets, create_page_layout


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
            registry.register(PyTorchDLEngine())
            registry.register(LocalLLMSFTEngine())
            self.finished_result.emit(registry.run(self.request))
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class TrainingCenterPage(QWidget):
    """One UI surface with family-specific forms and explicit run approval."""

    def __init__(self):
        super().__init__()
        self.worker = None
        self.dataset_path: Path | None = None
        self.dl_dataset_path: Path | None = None
        self.llm_dataset_path: Path | None = None
        self.model_path: Path | None = None
        self._architecture_recommendation_valid = False

        root = create_page_layout(self)
        title = QLabel("Training Center")
        subtitle = QLabel(
            "Entrenamiento local supervisado para ML tabular, DL de imágenes y "
            "ajuste SFT de LLM locales. Cada familia expone sus propios parámetros."
        )
        add_page_header_widgets(root, "MODEL TRAINING", title, subtitle)

        selector_panel, selector_layout = self._panel("FAMILIA DEL MODELO")
        selector_form = QFormLayout()
        self.family = QComboBox()
        self.family.addItem("Machine Learning · scikit-learn", "ml")
        self.family.addItem("Deep Learning · PyTorch CNN", "dl")
        self.family.addItem("Large Language Model · LoRA SFT", "llm")
        selector_form.addRow("Motor de entrenamiento", self.family)
        selector_layout.addLayout(selector_form)
        root.addWidget(selector_panel)

        self.ml_panel, ml_layout = self._panel("CONFIGURACIÓN ML · DATOS TABULARES")
        ml_form = QFormLayout()
        self.task = QComboBox()
        self.task.addItem("Clasificación", "classification")
        self.task.addItem("Regresión", "regression")
        self.estimator = QComboBox()
        self.target_column = QComboBox()
        self.dataset_label = QLabel("Ningún CSV seleccionado")
        self.dataset_label.setObjectName("Muted")
        self.dataset_label.setWordWrap(True)
        self.auto_architecture = QCheckBox("Recomendar capas ocultas automáticamente")
        self.auto_architecture.setChecked(True)
        self.hidden_layers = QLineEdit("64,32")
        self.architecture_status = QLabel("La propuesta se calcula al seleccionar un CSV.")
        self.architecture_status.setObjectName("Muted")
        self.architecture_status.setWordWrap(True)
        self.test_size = QComboBox()
        self.test_size.addItems(["0.2", "0.25", "0.3"])
        ml_form.addRow("Tarea", self.task)
        ml_form.addRow("Estimador", self.estimator)
        ml_form.addRow("Columna objetivo", self.target_column)
        ml_form.addRow("Dataset", self.dataset_label)
        ml_form.addRow("Arquitectura MLP", self.auto_architecture)
        ml_form.addRow("Capas ocultas", self.hidden_layers)
        ml_form.addRow("", self.architecture_status)
        ml_form.addRow("Separación de prueba", self.test_size)
        ml_layout.addLayout(ml_form)
        self.choose_csv_button = QPushButton("Seleccionar CSV")
        self.choose_csv_button.setObjectName("SecondaryAction")
        ml_layout.addWidget(self.choose_csv_button)
        root.addWidget(self.ml_panel)

        self.dl_panel, dl_layout = self._panel("CONFIGURACIÓN DL · CLASIFICACIÓN DE IMÁGENES")
        dl_form = QFormLayout()
        self.dl_dataset_label = QLabel("Ninguna carpeta seleccionada")
        self.dl_dataset_label.setObjectName("Muted")
        self.dl_dataset_label.setWordWrap(True)
        self.dl_architecture = QComboBox()
        self.dl_architecture.addItem("Baseline CNN v1 · compatible", "baseline_cnn_v1")
        self.dl_architecture.addItem("Compact CNN v2 · configurable", "compact_cnn_v2")
        self.dl_channels = QLineEdit("32,64,128")
        self.dl_channels.setPlaceholderText("Ej. 24,48,96")
        self.dl_batch_norm = QCheckBox("Activar Batch Normalization")
        self.dl_batch_norm.setChecked(True)
        self.dl_dropout = self._double_spin(0.0, 0.79, 0.25, 2, 0.05)
        self.dl_image_size = self._spin(16, 512, 64, 8)
        self.dl_epochs = self._spin(1, 500, 5)
        self.dl_batch_size = self._spin(1, 512, 16)
        self.dl_learning_rate = self._double_spin(0.000001, 1.0, 0.001, 6, 0.001)
        self.dl_precision = QComboBox()
        self.dl_precision.addItem("Automática", "auto")
        self.dl_precision.addItem("FP32", "float32")
        self.dl_precision.addItem("FP16 · CUDA", "float16")
        self.dl_precision.addItem("BF16", "bfloat16")
        dl_form.addRow("Dataset ImageFolder", self.dl_dataset_label)
        dl_form.addRow("Arquitectura", self.dl_architecture)
        dl_form.addRow("Canales CNN", self.dl_channels)
        dl_form.addRow("Normalización", self.dl_batch_norm)
        dl_form.addRow("Dropout", self.dl_dropout)
        dl_form.addRow("Resolución", self.dl_image_size)
        dl_form.addRow("Épocas", self.dl_epochs)
        dl_form.addRow("Batch size", self.dl_batch_size)
        dl_form.addRow("Learning rate", self.dl_learning_rate)
        dl_form.addRow("Precisión", self.dl_precision)
        dl_layout.addLayout(dl_form)
        self.dl_preview = QTextEdit()
        self.dl_preview.setObjectName("TechnicalOutput")
        self.dl_preview.setReadOnly(True)
        self.dl_preview.setMaximumHeight(125)
        dl_layout.addWidget(self.dl_preview)
        self.choose_dl_button = QPushButton("Seleccionar carpeta de imágenes")
        self.choose_dl_button.setObjectName("SecondaryAction")
        dl_layout.addWidget(self.choose_dl_button)
        self.dl_architecture.currentIndexChanged.connect(self._update_dl_controls)
        self.dl_channels.textChanged.connect(self._update_dl_preview)
        self.dl_batch_norm.toggled.connect(self._update_dl_preview)
        self.dl_dropout.valueChanged.connect(self._update_dl_preview)
        root.addWidget(self.dl_panel)

        self.llm_panel, llm_layout = self._panel("CONFIGURACIÓN LLM · SUPERVISED FINE-TUNING")
        llm_form = QFormLayout()
        self.model_label = QLabel("Ningún modelo local seleccionado")
        self.model_label.setObjectName("Muted")
        self.model_label.setWordWrap(True)
        self.llm_dataset_label = QLabel("Ningún JSONL seleccionado")
        self.llm_dataset_label.setObjectName("Muted")
        self.llm_dataset_label.setWordWrap(True)
        self.llm_targets = QLineEdit("q_proj,v_proj")
        self.llm_rank = self._spin(1, 256, 8)
        self.llm_alpha = self._spin(1, 512, 16)
        self.llm_dropout = self._double_spin(0.0, 0.79, 0.05, 2, 0.01)
        self.llm_max_length = self._spin(8, 32768, 1024, 64)
        self.llm_epochs = self._spin(1, 100, 1)
        self.llm_batch_size = self._spin(1, 64, 1)
        self.llm_accumulation = self._spin(1, 256, 1)
        self.llm_learning_rate = self._double_spin(0.0000001, 0.1, 0.0002, 7, 0.0001)
        self.llm_gradient_checkpointing = QCheckBox("Activar gradient checkpointing")
        self.llm_gradient_checkpointing.setChecked(True)
        self.llm_device = QComboBox()
        self.llm_device.addItem("Automático", "auto")
        self.llm_device.addItem("CPU", "cpu")
        self.llm_device.addItem("CUDA", "cuda")
        llm_form.addRow("Modelo base local", self.model_label)
        llm_form.addRow("Dataset conversacional", self.llm_dataset_label)
        llm_form.addRow("Módulos LoRA", self.llm_targets)
        llm_form.addRow("LoRA rank", self.llm_rank)
        llm_form.addRow("LoRA alpha", self.llm_alpha)
        llm_form.addRow("LoRA dropout", self.llm_dropout)
        llm_form.addRow("Longitud máxima", self.llm_max_length)
        llm_form.addRow("Épocas", self.llm_epochs)
        llm_form.addRow("Batch size", self.llm_batch_size)
        llm_form.addRow("Gradient accumulation", self.llm_accumulation)
        llm_form.addRow("Learning rate", self.llm_learning_rate)
        llm_form.addRow("Memoria", self.llm_gradient_checkpointing)
        llm_form.addRow("Dispositivo", self.llm_device)
        llm_layout.addLayout(llm_form)
        llm_buttons = QHBoxLayout()
        self.choose_model_button = QPushButton("Seleccionar modelo local")
        self.choose_model_button.setObjectName("SecondaryAction")
        self.choose_llm_button = QPushButton("Seleccionar JSONL")
        self.choose_llm_button.setObjectName("SecondaryAction")
        llm_buttons.addWidget(self.choose_model_button)
        llm_buttons.addWidget(self.choose_llm_button)
        llm_layout.addLayout(llm_buttons)
        root.addWidget(self.llm_panel)

        execution_panel, execution_layout = self._panel("EJECUCIÓN Y CONTROL")
        execution_form = QFormLayout()
        self.artifact_dir = QLineEdit(str(Path("artifacts") / "desktop_runs"))
        execution_form.addRow("Carpeta de artefactos", self.artifact_dir)
        execution_layout.addLayout(execution_form)
        self.approval = QCheckBox(
            "Autorizo iniciar el entrenamiento local con los datos y parámetros seleccionados."
        )
        execution_layout.addWidget(self.approval)
        self.run_button = QPushButton("Validar y preparar entrenamiento")
        self.run_button.setObjectName("PrimaryAction")
        self.run_button.setEnabled(False)
        execution_layout.addWidget(self.run_button)
        self.status = QLabel("Sin trabajos activos. Abrir esta pantalla no inicia procesos.")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)
        execution_layout.addWidget(self.status)
        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(120)
        execution_layout.addWidget(self.output)
        root.addWidget(execution_panel, 1)

        self.family.currentIndexChanged.connect(self._update_family)
        self.task.currentIndexChanged.connect(self._update_estimators)
        self.estimator.currentIndexChanged.connect(self._update_architecture_controls)
        self.target_column.currentIndexChanged.connect(self._recommend_mlp_architecture)
        self.auto_architecture.toggled.connect(self._update_architecture_controls)
        self.choose_csv_button.clicked.connect(self.choose_csv)
        self.choose_dl_button.clicked.connect(self.choose_dl_dataset)
        self.choose_model_button.clicked.connect(self.choose_model)
        self.choose_llm_button.clicked.connect(self.choose_llm_dataset)
        self.run_button.clicked.connect(self.start_training)
        self._update_estimators()
        self._update_family()
        self._update_dl_controls()
        self._refresh_run_enabled()

    @staticmethod
    def _panel(title: str):
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 18, 22, 20)
        layout.setSpacing(13)
        heading = QLabel(title)
        heading.setObjectName("SectionEyebrow")
        layout.addWidget(heading)
        return panel, layout

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int, step: int = 1) -> QSpinBox:
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(value)
        control.setSingleStep(step)
        control.setMinimumHeight(36)
        return control

    @staticmethod
    def _double_spin(minimum: float, maximum: float, value: float, decimals: int, step: float) -> QDoubleSpinBox:
        control = QDoubleSpinBox()
        control.setRange(minimum, maximum)
        control.setDecimals(decimals)
        control.setValue(value)
        control.setSingleStep(step)
        control.setMinimumHeight(36)
        return control

    def _update_family(self, *_args):
        family = self.family.currentData()
        self.ml_panel.setVisible(family == "ml")
        self.dl_panel.setVisible(family == "dl")
        self.llm_panel.setVisible(family == "llm")
        self.run_button.setText({
            "ml": "Validar y preparar entrenamiento ML",
            "dl": "Validar y preparar entrenamiento DL",
            "llm": "Validar y preparar ajuste LLM",
        }.get(family, "Validar entrenamiento"))
        self._refresh_run_enabled()

    def _refresh_run_enabled(self):
        family = self.family.currentData()
        ready = (
            self.dataset_path is not None if family == "ml" else
            self.dl_dataset_path is not None if family == "dl" else
            self.model_path is not None and self.llm_dataset_path is not None if family == "llm" else
            False
        )
        self.run_button.setEnabled(bool(ready))

    def _update_estimators(self, *_args):
        task = self.task.currentData()
        self.estimator.clear()
        self.estimator.addItems(
            ["logistic_regression", "random_forest", "mlp"] if task == "classification"
            else ["ridge", "random_forest", "mlp"]
        )
        self._update_architecture_controls()

    def _update_architecture_controls(self, *_args):
        is_mlp = self.estimator.currentText() == "mlp"
        for control in (self.auto_architecture, self.hidden_layers, self.architecture_status):
            control.setVisible(is_mlp)
        self.hidden_layers.setEnabled(is_mlp and not self.auto_architecture.isChecked())
        if is_mlp and self.auto_architecture.isChecked():
            self._recommend_mlp_architecture()

    def _recommend_mlp_architecture(self, *_args):
        if not self.dataset_path or self.estimator.currentText() != "mlp" or not self.auto_architecture.isChecked():
            self._architecture_recommendation_valid = False
            return
        target = self.target_column.currentText().strip()
        if not target:
            return
        try:
            samples, classes = 0, set()
            with self.dataset_path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or target not in reader.fieldnames:
                    raise ValueError("No se encontró la columna objetivo seleccionada.")
                features = len(reader.fieldnames) - 1
                for row in reader:
                    samples += 1
                    if self.task.currentData() == "classification":
                        classes.add(row.get(target))
                        if len(classes) > 1000:
                            raise ValueError("Hay más de 1000 clases; configura las capas manualmente.")
            outputs = max(2, len(classes)) if self.task.currentData() == "classification" else 1
            recommendation = recommend_tabular_mlp(
                samples=max(1, samples), features=max(1, features),
                outputs=outputs, task=self.task.currentData(),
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

    def choose_csv(self):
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
        self._recommend_mlp_architecture()
        self._refresh_run_enabled()

    def choose_dl_dataset(self):
        filename = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta ImageFolder")
        if filename:
            self.dl_dataset_path = Path(filename)
            self.dl_dataset_label.setText(str(self.dl_dataset_path))
            self._refresh_run_enabled()

    def choose_model(self):
        filename = QFileDialog.getExistingDirectory(self, "Seleccionar directorio de modelo causal local")
        if filename:
            self.model_path = Path(filename)
            self.model_label.setText(str(self.model_path))
            self._refresh_run_enabled()

    def choose_llm_dataset(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar dataset conversacional", "", "JSONL (*.jsonl)"
        )
        if filename:
            self.llm_dataset_path = Path(filename)
            self.llm_dataset_label.setText(str(self.llm_dataset_path))
            self._refresh_run_enabled()

    def _selected_hidden_layers(self) -> tuple[int, ...]:
        values = tuple(int(part.strip()) for part in self.hidden_layers.text().split(",") if part.strip())
        if not values or any(value <= 0 for value in values):
            raise ValueError("Indica capas ocultas como enteros positivos separados por comas.")
        return values

    def _update_dl_controls(self, *_args):
        compact = self.dl_architecture.currentData() == "compact_cnn_v2"
        for control in (self.dl_channels, self.dl_batch_norm, self.dl_dropout):
            control.setVisible(compact)
        self._update_dl_preview()

    def _update_dl_preview(self, *_args):
        if self.dl_architecture.currentData() == "baseline_cnn_v1":
            layers = [
                "Input RGB", "Conv2d 3→16 · ReLU · MaxPool2d",
                "Conv2d 16→32 · ReLU · MaxPool2d",
                "Conv2d 32→64 · ReLU", "AdaptiveAvgPool2d → Flatten",
                "Linear 64→clases",
            ]
        else:
            try:
                channels = [int(item.strip()) for item in self.dl_channels.text().split(",") if item.strip()]
                if not 2 <= len(channels) <= 5 or any(width < 8 or width > 512 for width in channels):
                    raise ValueError
            except ValueError:
                self.dl_preview.setPlainText(
                    "Topología pendiente: introduce entre 2 y 5 canales enteros de 8 a 512."
                )
                return
            layers = ["Input RGB"]
            previous = 3
            for index, width in enumerate(channels, 1):
                parts = [f"Conv2d {previous}→{width}"]
                if self.dl_batch_norm.isChecked():
                    parts.append("BatchNorm2d")
                parts.extend(("ReLU", "MaxPool2d"))
                layers.append(f"Bloque {index}: " + " · ".join(parts))
                previous = width
            layers.append("AdaptiveAvgPool2d → Flatten")
            if self.dl_dropout.value() > 0:
                layers.append(f"Dropout p={self.dl_dropout.value():.2f}")
            layers.append(f"Linear {previous}→clases")
        self.dl_preview.setPlainText(
            "TOPOLOGÍA CNN · RESUMEN\n" + "\n".join(f"{index:02d}. {layer}" for index, layer in enumerate(layers))
        )

    def _build_request(self) -> TrainingRequest:
        family = self.family.currentData()
        artifact_dir = self.artifact_dir.text().strip()
        if not artifact_dir:
            raise ValueError("Indica una carpeta de artefactos.")
        experiment_id = "desktop-" + uuid.uuid4().hex[:12]
        config = {"artifact_dir": artifact_dir}

        if family == "ml":
            estimator = self.estimator.currentText()
            config.update({
                "task": self.task.currentData(),
                "estimator": estimator,
                "dataset_path": str(self.dataset_path),
                "target_column": self.target_column.currentText(),
                "test_size": float(self.test_size.currentText()),
            })
            if estimator == "mlp":
                if self.auto_architecture.isChecked():
                    self._recommend_mlp_architecture()
                    if not self._architecture_recommendation_valid:
                        raise ValueError("No existe una propuesta MLP válida para este dataset.")
                config.update({
                    "hidden_layer_sizes": self._selected_hidden_layers(),
                    "max_parameters": 2_000_000,
                    "max_iter": 300,
                    "early_stopping": True,
                })
            engine, device = SklearnMLEngine(), "cpu"
        elif family == "dl":
            architecture = self.dl_architecture.currentData()
            config.update({
                "task": "image_classification",
                "dataset_dir": str(self.dl_dataset_path),
                "architecture": architecture,
                "epochs": self.dl_epochs.value(),
                "batch_size": self.dl_batch_size.value(),
                "image_size": self.dl_image_size.value(),
                "learning_rate": self.dl_learning_rate.value(),
                "precision": self.dl_precision.currentData(),
            })
            if architecture == "compact_cnn_v2":
                try:
                    channels = [int(value.strip()) for value in self.dl_channels.text().split(",") if value.strip()]
                except ValueError as error:
                    raise ValueError("Canales CNN deben ser enteros separados por comas.") from error
                config.update({
                    "architecture_channels": channels,
                    "architecture_batch_norm": self.dl_batch_norm.isChecked(),
                    "architecture_dropout": self.dl_dropout.value(),
                })
            engine, device = PyTorchDLEngine(), "auto"
        elif family == "llm":
            modules = [item.strip() for item in self.llm_targets.text().split(",") if item.strip()]
            config.update({
                "model_dir": str(self.model_path),
                "dataset_path": str(self.llm_dataset_path),
                "artifact_dir": str(Path(artifact_dir) / f"{experiment_id}_adapter"),
                "target_modules": modules,
                "lora_rank": self.llm_rank.value(),
                "lora_alpha": self.llm_alpha.value(),
                "lora_dropout": self.llm_dropout.value(),
                "max_length": self.llm_max_length.value(),
                "epochs": self.llm_epochs.value(),
                "batch_size": self.llm_batch_size.value(),
                "gradient_accumulation_steps": self.llm_accumulation.value(),
                "learning_rate": self.llm_learning_rate.value(),
                "gradient_checkpointing": self.llm_gradient_checkpointing.isChecked(),
                "device": self.llm_device.currentData(),
            })
            engine, device = LocalLLMSFTEngine(), self.llm_device.currentData()
        else:
            raise ValueError("Familia de entrenamiento desconocida.")

        request = TrainingRequest(
            experiment_id=experiment_id,
            model_family=family,
            config=config,
            target=ExecutionTarget(mode="local", device=device),
            approved=True,
            data_transfer_authorized=False,
        )
        engine.validate(request)
        return request

    def start_training(self):
        if not self.approval.isChecked():
            QMessageBox.warning(self, "Falta autorización", "Marca la autorización explícita antes de continuar.")
            return
        try:
            request = self._build_request()
        except Exception as error:
            QMessageBox.critical(self, "Validación fallida", f"{type(error).__name__}: {error}")
            return
        family = request.model_family.upper()
        confirm = QMessageBox.question(
            self, "Confirmar entrenamiento",
            f"Se iniciará un trabajo {family} local.\n"
            f"ID: {request.experiment_id}\n"
            f"Artefactos: {request.config['artifact_dir']}\n\n"
            "Se leerán los datos seleccionados y se escribirán artefactos nuevos. "
            "Los modelos existentes no se reemplazan. ¿Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        self.run_button.setEnabled(False)
        self.status.setText(f"Entrenamiento {family} en ejecución…")
        self.output.clear()
        self.worker = _TrainingWorker(request)
        self.worker.finished_result.connect(self._on_success)
        self.worker.failed.connect(self._on_failure)
        self.worker.start()

    def _on_success(self, result):
        record_error = None
        try:
            ExperimentTracker().registrar(
                tarea=str(result.metadata.get("task", result.model_family)),
                modelo=str(result.metadata.get("estimator", result.metadata.get("architecture", result.model_family))),
                dataset=str(result.metadata.get("dataset_path", result.metadata.get("dataset_dir", result.metadata.get("dataset_file_name", "")))),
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
        self.status.setText(
            "Entrenamiento completado." if not record_error
            else f"Entrenamiento completado; error al registrar historial: {record_error}"
        )
        self.output.setPlainText(
            f"ID: {result.experiment_id}\nFamilia: {result.model_family}\n"
            f"Estado: {result.status}\nMétricas: {dict(result.metrics)}\n"
            f"Artefactos: {list(result.artifacts)}\nMetadatos: {dict(result.metadata)}"
        )
        self.run_button.setEnabled(True)

    def _on_failure(self, message):
        self.status.setText("Entrenamiento fallido. Revisa el diagnóstico.")
        self.output.setPlainText(message)
        self.run_button.setEnabled(True)
