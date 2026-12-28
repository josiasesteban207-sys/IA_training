# Estado del proyecto AI_TRAINER

## Estado general

**Entorno, pruebas, entrenamiento y exportación FER-2013 completados.** El reentrenamiento se ejecutó en la RTX 3000 Ada y se generó un candidato ONNX validado. Se conservan los artefactos del modelo anterior; ninguno se reemplazó automáticamente.

## Entorno verificado

- Python 3.12.10
- PyTorch 2.15.0+cu132
- torchvision 0.29.2+cu132
- CUDA disponible
- GPU NVIDIA RTX 3000 Ada Laptop, 8 GB VRAM
- ONNX y ONNX Runtime instalados y operativos
- scikit-learn, Pillow, pytest y psutil instalados

## Dataset FER-2013

Validación estructural y lectura de imágenes: correcta.

- Train: 28.709 imágenes
- Test: 7.178 imágenes
- Total: 35.887 imágenes
- Clases: angry, disgust, fear, happy, sad, surprise, neutral

## Validación automatizada

- `compileall`: aprobado
- `pytest`: 9 pruebas aprobadas
- Menú principal: probado
- Validador de dataset: aprobado sobre el dataset FER-2013
- Motor PyTorch: probado con datos sintéticos y CUDA
- ONNX Checker: aprobado
- Inferencia ONNX Runtime: aprobada
- Paridad PyTorch/ONNX: aprobada con tolerancia documentada

## Artefactos generados

En `models_mejorado/`:

- `face_emotion_best.pth`: mejor checkpoint de validación, época 37
- `face_emotion_final.pth`: pesos con métricas de test
- `face_emotion.onnx`: modelo exportado para inferencia
- `training_report.json`: métricas, historial y matriz de confusión

En `runs/experiments.jsonl`:

- Experimento registrado: `454ebd333a01435fb3c31926dfc34c44`

## Comparación con el modelo anterior

| Métrica | Anterior | Candidato nuevo |
|---|---:|---:|
| Accuracy test | 59.68% | 58.61% |
| Macro-F1 test | 0.4989 | 0.5297 |
| F1 disgust | 0.0351 | 0.3815 |
| F1 fear | 0.3038 | 0.2405 |

El nuevo modelo mejora macro-F1 y la clase minoritaria `disgust`, pero pierde algo de accuracy y empeora `fear`. Ambos se conservan. La decisión de integración en GISAM debe considerar qué métrica es prioritaria; no se sustituye el modelo actual sin una prueba de integración.

## Cambios de ingeniería

- Punto de entrada `train_facial_emotion.py` reparado.
- Menú principal con descarga, validación, entrenamiento, pruebas e historial.
- Detector de hardware corregido y sin importación temprana de PyTorch.
- Validador no destructivo de datasets ImageFolder.
- Entrenamiento PyTorch con validación de formas, gradient clipping y AMP opcional en CUDA.
- DataLoader configurable, workers persistentes y transferencia asíncrona a GPU.
- Exportación ONNX con ONNX Checker, prueba ONNX Runtime y comparación numérica.
- Registro JSONL de experimentos para entrenamiento FER y pipeline ML/DL.
- Configuración central en `config/settings.py`.
- Modo híbrido deshabilitado de forma explícita: la implementación anterior tenía fuga de datos entre entrenamiento y prueba.
- Scripts `run.ps1`, `run_tests.ps1` y `finalize_facial_emotion.py`.

## Limitaciones

La expresión facial no demuestra el estado emocional real ni es un diagnóstico. FER-2013 tiene límites de diversidad y calidad de etiquetas. En GISAM, la salida debe mostrarse como estimación opcional, nunca como hecho sobre una persona.
