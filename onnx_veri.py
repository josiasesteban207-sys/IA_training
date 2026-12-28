
from pathlib import Path
import onnx

ruta = Path(
    r"C:\Users\User\AI_TRAINER\core\trainers"
    r"\models_mejorado\face_emotion.onnx"
)

if not ruta.is_file():
    raise FileNotFoundError(f"No se encuentra el modelo: {ruta}")

modelo = onnx.load(str(ruta))
onnx.checker.check_model(modelo)

print("ONNX válido: comprobación estructural correcta.")
print("Entradas:")

for entrada in modelo.graph.input:
    dimensiones = []
    for dim in entrada.type.tensor_type.shape.dim:
        dimensiones.append(
            dim.dim_value if dim.dim_value > 0
            else dim.dim_param or "dinámica"
        )
    print(f"  {entrada.name}: {dimensiones}")

print("Salidas:")

for salida in modelo.graph.output:
    dimensiones = []
    for dim in salida.type.tensor_type.shape.dim:
        dimensiones.append(
            dim.dim_value if dim.dim_value > 0
            else dim.dim_param or "dinámica"
        )
    print(f"  {salida.name}: {dimensiones}")
