"""Consola principal de AI_TRAINER."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(command: list[str]) -> int:
    result = subprocess.run(command, cwd=ROOT, check=False)
    return int(result.returncode)


def entrenar_emociones() -> None:
    print("\nEntrenamiento FER-2013 para GISAM")
    dataset = input("Ruta del dataset [Enter = caché KaggleHub]: ").strip()
    epochs_text = input("Épocas [30]: ").strip()
    batch_text = input("Batch size [64]: ").strip()
    workers_text = input("Workers de datos [2]: ").strip()
    device = input("Dispositivo (auto/cuda/cpu) [auto]: ").strip().lower() or "auto"

    command = [sys.executable, str(ROOT / "train_facial_emotion.py")]
    if dataset:
        command += ["--dataset", dataset]
    command += [
        "--epochs", epochs_text or "30",
        "--batch-size", batch_text or "64",
        "--num-workers", workers_text or "2",
        "--device", device,
    ]
    code = _run(command)
    if code:
        print(f"El entrenamiento terminó con código {code}. Revisa el error anterior.")


def descargar_dataset() -> None:
    script = ROOT / "core" / "trainers" / "fer2013.py"
    code = _run([sys.executable, str(script)])
    if code:
        print(f"La descarga terminó con código {code}. Revisa KaggleHub y tu acceso al dataset.")


def validar_dataset() -> None:
    from core.dataset_validator import DatasetValidator
    default = Path.home() / ".cache" / "kagglehub" / "datasets" / "msambare" / "fer2013" / "versions" / "1"
    supplied = input(f"Ruta del dataset [{default}]: ").strip()
    report = DatasetValidator().validar(supplied or default)
    print("\nVALIDACIÓN:", "CORRECTA" if report.valid else "CON PROBLEMAS")
    print(f"Train: {report.train_images} imágenes | Test: {report.test_images} imágenes")
    for error in report.errors:
        print("-", error)
    if report.corrupt_images:
        print(f"Imágenes corruptas: {len(report.corrupt_images)}")
    if report.unsupported_files:
        print(f"Archivos no compatibles: {len(report.unsupported_files)}")


def ver_experimentos() -> None:
    from core.experiment_tracker import ExperimentTracker
    tracker = ExperimentTracker(ROOT / "runs" / "experiments.jsonl")
    records = tracker.listar(limit=10)
    if not records:
        print("\nTodavía no hay experimentos registrados.")
        return
    print("\nÚLTIMOS EXPERIMENTOS")
    for record in records:
        metrics = record.get("metricas", {})
        print(
            f"- {record.get('created_at', '')[:19]} | "
            f"{record.get('modelo', 'modelo')} | "
            f"{record.get('estado', 'desconocido')} | "
            f"accuracy={metrics.get('test_accuracy', metrics.get('accuracy', 'N/D'))} | "
            f"macro-F1={metrics.get('test_macro_f1', 'N/D')}"
        )


def investigar() -> None:
    from processing.research.researcher import AIResearcher
    tema = input("\n¿Sobre qué tema quieres investigar?: ").strip()
    if not tema:
        print("Debes escribir un tema.")
        return
    researcher = AIResearcher()
    try:
        resultados = researcher.investigar(tema)
    except RuntimeError as error:
        print(f"No se pudo completar la investigación: {error}")
        return
    for numero, resultado in enumerate(resultados, start=1):
        print(f"{numero}. {resultado.titulo}")
        print(f"   {resultado.url}")
        if resultado.descripcion:
            print(f"   {resultado.descripcion}")
    if researcher.errors:
        print(f"\nAviso: {len(researcher.errors)} consulta(s) no pudieron completarse.")


def main() -> None:
    while True:
        print("\n" + "=" * 56)
        print("                    AI_TRAINER")
        print("=" * 56)
        print("1. Entrenar modelo facial de GISAM")
        print("2. Descargar FER-2013 desde KaggleHub")
        print("3. Validar dataset FER-2013")
        print("4. Investigar un tema")
        print("5. Ejecutar pruebas automatizadas")
        print("6. Ver historial de experimentos")
        print("7. Salir")
        option = input("Selecciona una opción: ").strip()
        try:
            if option == "1":
                entrenar_emociones()
            elif option == "2":
                descargar_dataset()
            elif option == "3":
                validar_dataset()
            elif option == "4":
                investigar()
            elif option == "5":
                _run([sys.executable, "-m", "pytest", "-q"])
            elif option == "6":
                ver_experimentos()
            elif option == "7":
                print("Hasta luego.")
                return
            else:
                print("Opción no válida.")
        except (ImportError, RuntimeError, ValueError, OSError) as error:
            print(f"No se pudo completar la operación: {error}")


if __name__ == "__main__":
    main()
