"""Descarga opcional del dataset FER-2013 mediante KaggleHub."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Descarga FER-2013 y comprueba su estructura.")
    parser.add_argument("--dataset", default="msambare/fer2013", help="Identificador KaggleHub")
    args = parser.parse_args()

    try:
        import kagglehub
    except ImportError as error:
        raise SystemExit("Falta kagglehub. Ejecuta: pip install kagglehub") from error

    location = Path(kagglehub.dataset_download(args.dataset)).resolve()
    print(f"Dataset descargado en: {location}")
    expected = (location / "train", location / "test")
    missing = [str(path) for path in expected if not path.is_dir()]
    if missing:
        print("No se encontró la estructura ImageFolder esperada:")
        for path in missing:
            print(f" - {path}")
        print("Inspecciona el contenido y adapta --dataset a la carpeta correcta.")
        return 2

    print("Estructura train/test encontrada.")
    print("Usa esta ruta con: python train_facial_emotion.py --dataset \"{}\"".format(location))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
