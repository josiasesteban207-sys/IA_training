"""ONNX model inspection and persistent catalog integration."""
from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QTextEdit, QVBoxLayout, QWidget,
)

from core.model_registry import ModelRegistry
from core.visualization.neural_field import OnnxModelAdapter


class ModelStudioPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.snapshot = None
        self.model_path: Path | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 26, 28, 28)
        title = QLabel("Model Studio")
        title.setObjectName("PageTitle")
        subtitle = QLabel("Inspección ONNX con validación de grafo y parámetros reales. No ejecuta inferencia.")
        subtitle.setObjectName("Muted")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)
        root.addSpacing(16)

        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        actions = QHBoxLayout()
        self.open_button = QPushButton("Abrir modelo ONNX")
        self.inspect_button = QPushButton("Inspeccionar modelo")
        self.inspect_button.setEnabled(False)
        self.export_button = QPushButton("Exportar snapshot JSON")
        self.export_button.setEnabled(False)
        self.register_button = QPushButton("Registrar modelo")
        self.register_button.setEnabled(False)
        for button in (self.open_button, self.inspect_button, self.export_button, self.register_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.path_label = QLabel("Ningún modelo seleccionado")
        self.path_label.setObjectName("Muted")
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("La inspección del grafo y sus dimensiones aparecerá aquí.")
        layout.addWidget(self.output, 1)
        root.addWidget(panel, 1)

        self.open_button.clicked.connect(self.choose_model)
        self.inspect_button.clicked.connect(self.inspect_model)
        self.export_button.clicked.connect(self.export_snapshot)
        self.register_button.clicked.connect(self.register_model)

    def choose_model(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar modelo ONNX", "", "Modelos ONNX (*.onnx)"
        )
        if not filename:
            return
        self.model_path = Path(filename)
        self.path_label.setText(str(self.model_path))
        self.inspect_button.setEnabled(True)
        self.output.clear()
        self.snapshot = None
        self.export_button.setEnabled(False)
        self.register_button.setEnabled(False)

    def inspect_model(self) -> None:
        if self.model_path is None:
            return
        try:
            self.snapshot = OnnxModelAdapter(max_nodes_per_layer=64, max_edges=5000).capture(self.model_path)
        except Exception as error:
            QMessageBox.critical(self, "No se pudo inspeccionar", str(error))
            return
        snapshot = self.snapshot
        self.output.setPlainText(
            f"Framework: ONNX\nArquitectura: {snapshot.architecture}\n"
            f"Capas: {len(snapshot.layers)}\nNodos: {len(snapshot.nodes)}\n"
            f"Conexiones: {len(snapshot.edges)}\n"
            f"Parámetros representados: {sum(1 for edge in snapshot.edges if edge.get('weight_status') == 'captured')}\n"
            f"SHA-256: {snapshot.provenance.get('model_sha256', 'no disponible')}\n\n"
            "Las activaciones no se inventan ni se ejecutan en esta inspección. "
            "Los pesos representados proceden de parámetros almacenados en el grafo."
        )
        self.export_button.setEnabled(True)
        self.register_button.setEnabled(True)

    def export_snapshot(self) -> None:
        if self.snapshot is None:
            return
        default_name = f"{self.model_path.stem if self.model_path else 'model'}_snapshot.json"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Exportar snapshot", default_name, "JSON (*.json)"
        )
        if not filename:
            return
        try:
            Path(filename).write_text(self.snapshot.to_json(), encoding="utf-8")
        except OSError as error:
            QMessageBox.critical(self, "Error al exportar", str(error))
            return
        QMessageBox.information(self, "Snapshot exportado", f"Archivo guardado en:\n{filename}")

    def register_model(self) -> None:
        if self.snapshot is None or self.model_path is None:
            return
        try:
            registry = ModelRegistry("models")
            record = registry.registrar(
                nombre=self.model_path.stem,
                framework="ONNX",
                arquitectura=self.snapshot.architecture,
                dataset="no asignado",
                version="1.0",
                metricas={},
                ruta_modelo=str(self.model_path.resolve()),
            )
        except Exception as error:
            QMessageBox.critical(self, "No se pudo registrar", str(error))
            return
        QMessageBox.information(self, "Modelo registrado", f"Modelo #{record.id} guardado en el catálogo local.")
