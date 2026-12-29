"""Build an advisory training plan using measured available resources."""
from dataclasses import dataclass
import math
from numbers import Real

from core.training_strategy import TrainingStrategyPlanner


@dataclass
class TrainingPlan:
    decision: object
    estrategia: object


class TrainingPlanner:
    def __init__(self, decision_engine, strategy_planner=None):
        self.decision_engine = decision_engine
        self.strategy_planner = strategy_planner or TrainingStrategyPlanner()

    def crear_plan(
        self,
        tipo_tarea,
        modelo,
        tamano_dataset,
        precision_objetivo=0.90,
        permitir_hibrido=False,
    ):
        decision = self.decision_engine.decidir(
            tipo_tarea=tipo_tarea,
            tamano_dataset=tamano_dataset,
            precision_objetivo=precision_objetivo,
            permitir_hibrido=permitir_hibrido,
        )

        hardware = self.decision_engine.hardware
        resources = self.decision_engine.resources

        # Never substitute total VRAM for free VRAM: the latter is the
        # capacity that can actually be considered by a new training job.
        if decision.dispositivo == "cuda":
            available_vram = getattr(resources, "vram_disponible_gb", None)
            if isinstance(available_vram, bool) or not isinstance(available_vram, Real):
                raise RuntimeError(
                    "Planificación DL bloqueada: no se pudo confirmar la VRAM disponible."
                )
            try:
                gpu_vram = float(available_vram)
            except (OverflowError, TypeError, ValueError) as error:
                raise RuntimeError(
                    "Planificación DL bloqueada: la VRAM disponible no es válida."
                ) from error
            if not math.isfinite(gpu_vram) or gpu_vram <= 0:
                raise RuntimeError(
                    "Planificación DL bloqueada: la VRAM disponible no es válida."
                )
        else:
            gpu_vram = 0.0

        available_ram = None
        for candidate in (
            getattr(resources, "ram_disponible_gb", None),
            getattr(hardware, "ram_disponible_gb", None),
        ):
            if isinstance(candidate, bool) or not isinstance(candidate, Real):
                continue
            try:
                numeric_ram = float(candidate)
            except (OverflowError, TypeError, ValueError):
                continue
            if math.isfinite(numeric_ram) and numeric_ram > 0.0:
                available_ram = numeric_ram
                break

        if available_ram is None:
            raise RuntimeError(
                "Planificación bloqueada: no se pudo confirmar RAM disponible válida."
            )

        estrategia = self.strategy_planner.crear_estrategia(
            tipo_entrenamiento=decision.tipo_entrenamiento,
            framework=decision.framework,
            modelo=modelo,
            dispositivo=decision.dispositivo,
            gpu_vram=gpu_vram,
            ram_disponible=available_ram,
            nucleos_cpu=hardware.nucleos_logicos,
            tamano_dataset=tamano_dataset,
            precision_objetivo=precision_objetivo,
        )

        return TrainingPlan(decision=decision, estrategia=estrategia)
