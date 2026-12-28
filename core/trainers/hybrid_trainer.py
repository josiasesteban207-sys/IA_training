"""El entrenador híbrido anterior se conserva deshabilitado.

La versión previa entrenaba sobre el conjunto completo antes de separar
train/test, lo que introducía fuga de datos. No debe utilizarse para
producir modelos ni métricas hasta implementar una partición común.
"""


class HybridTrainer:
    def __init__(self) -> None:
        self.device = "cuda"

    def entrenar(self, *args, **kwargs):
        raise NotImplementedError(
            "HybridTrainer está deshabilitado: la implementación anterior "
            "tenía fuga de datos. Usa MLTrainer o DLTrainer."
        )
