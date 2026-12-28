
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

# 1. Definir la ruta del modelo
ruta = Path(
    r"C:\Users\User\AI_TRAINER\core\trainers"
    r"\models_mejorado\face_emotion.onnx"
)

# 2. Comprobar que el archivo existe
if not ruta.is_file():
    raise FileNotFoundError(
        f"No se encontró el modelo ONNX:\n{ruta}"
    )

# 3. Validar la estructura del modelo
modelo = onnx.load(str(ruta))
onnx.checker.check_model(modelo)
print("OK: estructura ONNX válida.")

# 4. Crear la sesión de inferencia
sesion = ort.InferenceSession(
    str(ruta),
    providers=["CPUExecutionProvider"]
)

entrada_modelo = sesion.get_inputs()[0]
nombre_entrada = entrada_modelo.name

print("Entrada:", nombre_entrada)
print("Forma esperada:", entrada_modelo.shape)
print("Proveedor activo:", sesion.get_providers())

# 5. Ejecutar una prueba con una imagen sintética
imagen = np.zeros((1, 1, 48, 48), dtype=np.float32)

salidas = sesion.run(
    None,
    {nombre_entrada: imagen}
)

for i, salida in enumerate(salidas):
    print(
        f"Salida {i}: forma={salida.shape}, "
        f"tipo={salida.dtype}"
    )

    if not np.isfinite(salida).all():
        raise ValueError("La salida contiene valores no finitos.")

print("OK: inferencia ONNX completada.")
print("Nota: la imagen sintética solo comprueba el funcionamiento técnico.")
