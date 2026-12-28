"""Motor principal para entrenamiento tabular ML y DL."""
from core.training_mode import TrainingMode
from core.trainers.ml_trainer import MLTrainer
from core.trainers.dl_trainer import DLTrainer


class TrainerEngine:
    def entrenar(self, modo: TrainingMode, X, y):
        if not isinstance(modo, TrainingMode):
            raise TypeError("modo debe ser una instancia de TrainingMode.")

        print("\n🚀 AI TRAINER ENGINE")
        print(f"Modo seleccionado: {modo.value}")

        if modo == TrainingMode.ML:
            return MLTrainer().entrenar(X, y, "models/modelo_ml.pkl")

        if modo == TrainingMode.DL:
            return DLTrainer().entrenar(X, y, "models/modelo_dl.pth")

        if modo == TrainingMode.HYBRID:
            raise NotImplementedError(
                "El entrenamiento híbrido está en fase experimental. "
                "Usa ML o DL hasta completar su validación independiente."
            )

        raise ValueError("Selecciona un modo compatible: ML o DL.")
