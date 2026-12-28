"""Motor de entrenamiento PyTorch con minibatches y validación."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class PyTorchTrainingResult:
    modelo: Any
    predicciones: Any
    historial: list[dict[str, float]]
    dispositivo: str
    precision_mixta: bool = False
    estado: str = "completado"


class PyTorchTrainingEngine:
    def __init__(self) -> None:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch no está instalado. Instala torch.") from error
        self.torch = torch
        self.dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.modelo = None

    def entrenar(
        self,
        modelo: Any,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any | None = None,
        epochs: int = 10,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        callback_progreso: Callable[..., None] | None = None,
        mixed_precision: bool | None = None,
    ) -> PyTorchTrainingResult:
        torch = self.torch
        if epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("epochs y batch_size deben ser positivos y learning_rate > 0.")

        x_train = torch.as_tensor(np.asarray(X_train), dtype=torch.float32)
        y_train_tensor = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
        x_test = torch.as_tensor(np.asarray(X_test), dtype=torch.float32)
        if len(x_train) != len(y_train_tensor) or len(x_train) == 0:
            raise ValueError("X_train/y_train están vacíos o tienen longitudes distintas.")
        if len(x_test) == 0:
            raise ValueError("X_test no puede estar vacío.")
        if y_test is not None and len(y_test) != len(x_test):
            raise ValueError("X_test/y_test tienen longitudes distintas.")
        if x_test.ndim != x_train.ndim or x_test.shape[1:] != x_train.shape[1:]:
            raise ValueError("X_test debe tener la misma forma de muestra que X_train.")
        if x_train.ndim == 2:
            pass  # modelos tabulares
        elif x_train.ndim != 4:
            raise ValueError("X debe ser tabular (N,F) o imagen (N,C,H,W).")

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_train, y_train_tensor),
            batch_size=batch_size, shuffle=True, num_workers=0,
            pin_memory=self.dispositivo.type == "cuda",
        )
        modelo = modelo.to(self.dispositivo)
        self.modelo = modelo
        criterio = torch.nn.CrossEntropyLoss()
        optimizador = torch.optim.Adam(modelo.parameters(), lr=learning_rate)
        use_amp = self.dispositivo.type == "cuda" if mixed_precision is None else (
            bool(mixed_precision) and self.dispositivo.type == "cuda"
        )
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        historial: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            modelo.train()
            loss_total, muestras, aciertos = 0.0, 0, 0
            for xb, yb in loader:
                xb = xb.to(self.dispositivo)
                yb = yb.to(self.dispositivo)
                optimizador.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.dispositivo.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    logits = modelo(xb)
                    loss = criterio(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizador)
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
                scaler.step(optimizador)
                scaler.update()
                count = int(yb.size(0))
                loss_total += float(loss.item()) * count
                muestras += count
                aciertos += int((logits.argmax(1) == yb).sum().item())

            row = {
                "epoch": float(epoch),
                "loss": loss_total / max(muestras, 1),
                "accuracy": aciertos / max(muestras, 1),
            }
            historial.append(row)
            if callback_progreso is not None:
                callback_progreso(epoch=epoch, epochs_total=epochs, metricas=row.copy())

        modelo.eval()
        predicciones: list[np.ndarray] = []
        with torch.inference_mode():
            test_loader = torch.utils.data.DataLoader(
                x_test, batch_size=batch_size, shuffle=False, num_workers=0
            )
            for xb in test_loader:
                logits = modelo(xb.to(self.dispositivo))
                predicciones.append(logits.argmax(dim=1).cpu().numpy())
        predictions = np.concatenate(predicciones) if predicciones else np.array([], dtype=np.int64)
        return PyTorchTrainingResult(
            modelo=modelo, predicciones=predictions, historial=historial,
            dispositivo=str(self.dispositivo), precision_mixta=use_amp,
            estado="completado",
        )
