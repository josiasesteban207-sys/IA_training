"""Evaluation UI backed by the existing EvaluationEngine and policy gate."""
import csv
from pathlib import Path

from desktop.ui.components import add_page_header_widgets, create_page_layout
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from core.evaluation_engine import EvaluationEngine
from core.evaluation_policy import EvaluationPolicy, EvaluationPolicyEngine


class EvaluationPage(QWidget):
    def __init__(self):
        super().__init__()
        self.csv_path = None
        root = create_page_layout(self)
        title = QLabel("Evaluation")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Evaluación reproducible desde un CSV de etiquetas reales y predicciones. No carga ni ejecuta artefactos de modelos.")
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        add_page_header_widgets(root, "MODEL QUALITY", title, subtitle)
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(13)
        section = QLabel("PARÁMETROS DE EVALUACIÓN")
        section.setObjectName("SectionEyebrow")
        layout.addWidget(section)
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(11)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.task = QComboBox()
        self.task.addItem("Clasificación", "classification")
        self.task.addItem("Regresión", "regression")
        self.real_column = QComboBox()
        self.pred_column = QComboBox()
        self.threshold = QComboBox()
        self.threshold.addItems(["0.80", "0.85", "0.90", "0.95"])
        form.addRow("Tipo de tarea", self.task)
        form.addRow("Columna de valores reales", self.real_column)
        form.addRow("Columna de predicciones", self.pred_column)
        form.addRow("Umbral objetivo (F1/R²)", self.threshold)
        layout.addLayout(form)
        self.file_label = QLabel("Ningún CSV seleccionado")
        self.file_label.setObjectName("Muted")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        self.choose_button = QPushButton("Seleccionar CSV de evaluación")
        self.choose_button.setObjectName("SecondaryAction")
        self.evaluate_button = QPushButton("Evaluar")
        self.evaluate_button.setObjectName("PrimaryAction")
        self.evaluate_button.setEnabled(False)
        actions = QHBoxLayout()
        actions.setSpacing(9)
        actions.addWidget(self.choose_button)
        actions.addWidget(self.evaluate_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        output_heading = QLabel("RESULTADO Y POLÍTICA")
        output_heading.setObjectName("SectionEyebrow")
        layout.addWidget(output_heading)
        self.output = QTextEdit()
        self.output.setObjectName("TechnicalOutput")
        self.output.setReadOnly(True)
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)
        self.choose_button.clicked.connect(self.choose_file)
        self.evaluate_button.clicked.connect(self.evaluate)

    def choose_file(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Seleccionar CSV de evaluación", "", "CSV (*.csv)")
        if not filename:
            return
        try:
            with Path(filename).open("r", encoding="utf-8-sig", newline="") as stream:
                headers = next(csv.reader(stream), [])
        except (OSError, UnicodeError, csv.Error) as error:
            QMessageBox.critical(self, "CSV no válido", str(error))
            return
        if len(headers) < 2:
            QMessageBox.warning(self, "CSV incompleto", "Se requieren dos columnas.")
            return
        self.csv_path = Path(filename)
        self.file_label.setText(str(self.csv_path))
        self.real_column.clear()
        self.pred_column.clear()
        self.real_column.addItems(headers)
        self.pred_column.addItems(headers)
        if len(headers) > 1:
            self.pred_column.setCurrentIndex(1)
        self.evaluate_button.setEnabled(True)

    def evaluate(self):
        if not self.csv_path or self.real_column.currentText() == self.pred_column.currentText():
            QMessageBox.warning(self, "Configuración incorrecta", "Selecciona dos columnas distintas.")
            return
        try:
            with self.csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            actual = [row[self.real_column.currentText()] for row in rows]
            predicted = [row[self.pred_column.currentText()] for row in rows]
            if not actual or any(value is None or value == "" for value in actual + predicted):
                raise ValueError("El CSV contiene datos vacíos o no tiene filas.")
            engine = EvaluationEngine()
            threshold = float(self.threshold.currentText())
            if self.task.currentData() == "classification":
                result = engine.evaluar_clasificacion(actual, predicted, objetivo_f1=threshold)
                policy = EvaluationPolicy(
                    nombre="Desktop F1 macro",
                    metricas_minimas={"f1_macro": threshold},
                    metricas_criticas=["f1_macro"],
                )
            else:
                actual = [float(value) for value in actual]
                predicted = [float(value) for value in predicted]
                result = engine.evaluar_regresion(actual, predicted, objetivo_r2=threshold)
                policy = EvaluationPolicy(
                    nombre="Desktop R2",
                    metricas_minimas={"r2": threshold},
                    metricas_criticas=["r2"],
                )
            decision = EvaluationPolicyEngine().evaluar(result, policy)
        except Exception as error:
            QMessageBox.critical(self, "Evaluación fallida", str(error))
            return
        self.output.setPlainText(
            f"Tarea: {result.tarea}\nMétricas: {result.metricas}\n"
            f"Decisión de política: {decision.estado}\n"
            f"Criterios: {decision.metricas_cumplidas}\n"
            f"Recomendaciones: {result.recomendaciones + decision.recomendaciones}\n"
            f"Matriz de confusión: {result.matriz_confusion}"
        )
