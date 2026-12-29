"""Conservative, advisory training strategy based on available resources."""
from dataclasses import dataclass, field
import math


@dataclass
class TrainingStrategy:
    tipo_entrenamiento: str
    framework: str
    modelo: str
    estrategia: str
    dispositivo: str
    batch_size: int
    epochs: int
    learning_rate: float
    precision_objetivo: float
    num_workers: int
    guardar_checkpoint: bool
    usar_early_stopping: bool
    precision_mixta: bool
    optimizar_hiperparametros: bool
    recomendaciones: list[str] = field(default_factory=list)


class TrainingStrategyPlanner:
    @staticmethod
    def _validate(
        tipo_entrenamiento, framework, modelo, dispositivo, gpu_vram,
        ram_disponible, nucleos_cpu, tamano_dataset, precision_objetivo,
    ):
        for value, name in (
            (tipo_entrenamiento, "tipo_entrenamiento"),
            (framework, "framework"),
            (modelo, "modelo"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} debe ser texto no vacío.")
        if tipo_entrenamiento not in {"ml", "dl"}:
            if tipo_entrenamiento == "hibrido":
                raise NotImplementedError("El entrenamiento híbrido permanece deshabilitado.")
            raise ValueError("tipo_entrenamiento debe ser 'ml' o 'dl'.")
        expected_framework = {"ml": "scikit-learn", "dl": "pytorch"}[tipo_entrenamiento]
        if framework.strip().lower() != expected_framework:
            raise ValueError(
                f"{tipo_entrenamiento.upper()} requiere framework "
                f"{expected_framework!r}; se recibió {framework!r}."
            )
        if dispositivo not in {"cpu", "cuda"}:
            raise ValueError("dispositivo debe ser 'cpu' o 'cuda'.")
        for value, name in ((gpu_vram, "gpu_vram"), (ram_disponible, "ram_disponible")):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} debe ser numérico.")
            try:
                finite_value = float(value)
            except OverflowError as error:
                raise ValueError(f"{name} debe ser finito y no negativo.") from error
            if not math.isfinite(finite_value) or value < 0:
                raise ValueError(f"{name} debe ser finito y no negativo.")
        if isinstance(nucleos_cpu, bool) or not isinstance(nucleos_cpu, int) or nucleos_cpu < 1:
            raise ValueError("nucleos_cpu debe ser un entero positivo.")
        if isinstance(tamano_dataset, bool) or not isinstance(tamano_dataset, int) or tamano_dataset < 0:
            raise ValueError("tamano_dataset debe ser un entero no negativo.")
        if isinstance(precision_objetivo, bool) or not isinstance(precision_objetivo, (int, float)):
            raise ValueError("precision_objetivo debe ser numérica.")
        try:
            finite_precision = float(precision_objetivo)
        except OverflowError as error:
            raise ValueError("precision_objetivo debe ser finita y estar entre 0 y 1.") from error
        if not math.isfinite(finite_precision) or not 0 <= precision_objetivo <= 1:
            raise ValueError("precision_objetivo debe ser finita y estar entre 0 y 1.")
        if dispositivo == "cuda" and (tipo_entrenamiento != "dl" or gpu_vram <= 0):
            raise ValueError("CUDA requiere DL y VRAM disponible confirmada mayor que cero.")
        if tipo_entrenamiento == "dl" and dispositivo != "cuda":
            raise ValueError("DL requiere un dispositivo CUDA confirmado.")

    def crear_estrategia(
        self, tipo_entrenamiento, framework, modelo, dispositivo, gpu_vram,
        ram_disponible, nucleos_cpu, tamano_dataset, precision_objetivo=0.90,
    ):
        self._validate(
            tipo_entrenamiento, framework, modelo, dispositivo, gpu_vram,
            ram_disponible, nucleos_cpu, tamano_dataset, precision_objetivo,
        )
        recomendaciones = []
        epochs = 30
        learning_rate = 0.001
        num_workers = 4 if nucleos_cpu >= 8 else 2 if nucleos_cpu >= 4 else 1
        optimizar_hiperparametros = False

        if dispositivo == "cuda":
            # These are conservative heuristics, not memory guarantees.
            batch_size = 4 if gpu_vram < 4 else 8 if gpu_vram < 8 else 16
            precision_mixta = True
            recomendaciones.append(
                "El batch se estima con VRAM libre observada; monitoriza la memoria durante la ejecución."
            )
        else:
            batch_size = 8
            precision_mixta = False
            recomendaciones.append("El entrenamiento se realizará utilizando CPU.")

        if tamano_dataset < 5000:
            estrategia, epochs = "dataset_pequeno", 20
        elif tamano_dataset < 50000:
            estrategia, epochs = "dataset_medio", 30
        else:
            estrategia, epochs = "dataset_grande", 50

        if precision_objetivo >= 0.95:
            epochs += 20
            optimizar_hiperparametros = True
            recomendaciones.append(
                "El objetivo de precisión es alto; debe validarse con evaluación independiente."
            )

        if ram_disponible < 4:
            batch_size = min(batch_size, 2 if dispositivo == "cuda" else 4)
            num_workers = 1
            recomendaciones.append("RAM disponible baja: se reduce la carga estimada.")
        elif ram_disponible < 8:
            batch_size = min(batch_size, 4 if dispositivo == "cuda" else 8)
            recomendaciones.append("RAM moderada: se limita el tamaño del batch.")

        return TrainingStrategy(
            tipo_entrenamiento=tipo_entrenamiento,
            framework=framework,
            modelo=modelo,
            estrategia=estrategia,
            dispositivo=dispositivo,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            precision_objetivo=float(precision_objetivo),
            num_workers=num_workers,
            guardar_checkpoint=True,
            usar_early_stopping=True,
            precision_mixta=precision_mixta,
            optimizar_hiperparametros=optimizar_hiperparametros,
            recomendaciones=recomendaciones,
        )
