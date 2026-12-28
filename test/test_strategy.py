"""Prueba manual de selección automática de estrategia."""
from core.strategy_selector import StrategySelector
from core.training_mode import TrainingMode


def main() -> None:
    selector = StrategySelector()
    cases = [
        ("Texto", "Responder preguntas sobre psicología"),
        ("Imagen", "Detectar enfermedades en plantas"),
        ("Datos", "Predecir producción agrícola"),
        ("Imagen", "Clasificar fotografías de plantas"),
    ]

    for kind, objective in cases:
        strategy = selector.seleccionar(
            modo=TrainingMode.AUTO,
            tipo_ia=kind,
            objetivo=objective,
        )
        print("\n" + "=" * 50)
        print(f"Tipo: {kind}")
        print(f"Objetivo: {objective}")
        print(f"Estrategia: {strategy.nombre}")
        print(f"Frameworks: {', '.join(strategy.frameworks)}")
        print(f"Nivel de recursos: {strategy.nivel_recursos}")
        print(f"Tiempo estimado: {strategy.tiempo_estimado}")
        print(f"GPU recomendada: {strategy.gpu_recomendada}")
        print(strategy.descripcion)


if __name__ == "__main__":
    main()
