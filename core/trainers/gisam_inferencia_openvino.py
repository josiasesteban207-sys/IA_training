"""
Inferencia facial de GISAM con OpenVINO.
Usa NPU cuando se solicita y es compatible; permite CPU y AUTO como alternativas.

Entrada esperada: ONNX exportado por el entrenador de GISAM:
  models_mejorado/face_emotion.onnx
Preprocesamiento: imagen en escala de grises, 48x48, valores [0, 1].
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
import openvino as ov

LABELS = (
    "angry", "disgust", "fear", "happy",
    "sad", "surprise", "neutral",
)


def preprocess(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        image = image.convert("L").resize((48, 48))
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array[None, None, :, :]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta el modelo de emociones de GISAM con OpenVINO."
    )
    parser.add_argument(
        "--model", type=Path,
        default=Path("models_mejorado/face_emotion.onnx"),
        help="Ruta al modelo ONNX exportado por el entrenador.",
    )
    parser.add_argument("--image", type=Path, required=True,
                        help="Imagen de rostro para probar.")
    parser.add_argument(
        "--device", choices=("NPU", "CPU", "AUTO:NPU,CPU"),
        default="AUTO:NPU,CPU",
        help="NPU fuerza NPU; CPU usa CPU; AUTO:NPU,CPU prioriza selección automática.",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            f"No encuentro el modelo: {args.model}. "
            "Primero ejecuta el entrenador para generar el ONNX."
        )
    if not args.image.is_file():
        raise FileNotFoundError(f"No encuentro la imagen: {args.image}")

    core = ov.Core()
    print("Dispositivos OpenVINO detectados:", ", ".join(core.available_devices))

    requested = args.device
    if requested == "NPU" and "NPU" not in core.available_devices:
        raise RuntimeError(
            "OpenVINO no detecta una NPU. Comprueba el controlador Intel NPU "
            "y la instalación de OpenVINO; prueba --device CPU para verificar el modelo."
        )

    model = core.read_model(str(args.model))
    compiled = core.compile_model(model, requested)
    infer_request = compiled.create_infer_request()

    input_tensor = preprocess(args.image)
    start = time.perf_counter()
    result = infer_request.infer({compiled.input(0): input_tensor})
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    logits = np.asarray(next(iter(result.values()))).reshape(-1)
    if logits.size != len(LABELS):
        raise ValueError(
            f"El modelo devolvió {logits.size} salidas; se esperaban {len(LABELS)}."
        )

    # Softmax estable para presentar puntuaciones comparables.
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.exp(shifted).sum()
    order = np.argsort(probs)[::-1]

    print(f"\nDispositivo solicitado: {requested}")
    try:
        print("Dispositivo(s) de ejecución:", compiled.get_property("EXECUTION_DEVICES"))
    except Exception:
        print("Dispositivo de ejecución: consulta el registro de OpenVINO.")
    print(f"Tiempo de inferencia (sin carga inicial): {elapsed_ms:.2f} ms")
    print("Predicciones:")
    for idx in order[:3]:
        print(f"  {LABELS[int(idx)]:8s} {probs[idx] * 100:6.2f}%")
    print(
        "\nNota: estas puntuaciones son salidas del clasificador, "
        "no una lectura fiable del estado emocional real de una persona."
    )


if __name__ == "__main__":
    main()
