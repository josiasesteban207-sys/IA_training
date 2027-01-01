# AI_TRAINER

Plataforma multimodelo para preparar datasets, entrenar, evaluar, optimizar, registrar y exportar modelos de Machine Learning, Deep Learning y LLM. GISAM es un caso de uso, no el límite del proyecto. La rama de trabajo `feature/integracion-general-modulos-entrenamiento` contiene el rediseño de escritorio 2.0 Preview y el trabajo inicial de integración; no representa todavía un release estable. La arquitectura contempla ejecución local y remota supervisada, con selección automática o manual de hardware. Incluye un flujo especializado FER-2013 para GISAM. Consulta `docs/MULTIMODEL_ARCHITECTURE.md` para la arquitectura objetivo, `PROJECT_STATUS.md` para el estado del proyecto y `MODEL_CARD.md` para comparar los modelos y revisar sus limitaciones.

## AI_TRAINER 2.0 Preview

Consulta `docs/AI_TRAINER_2_0_RELEASE_CRITERIA.md` para los límites actuales por familia, la política de ingesta, el modo de investigación offline y los criterios exigidos para declarar una versión estable. Dataset Manager incorpora preflight local de archivos y compatibilidad con familias de motor. Training Center puede entrenar MLP tabular con capas sugeridas automáticamente y presupuesto de parámetros, además de los estimadores clásicos. Model Studio permite exportar la topología propuesta al Neural Visualizer; ese snapshot no contiene pesos ni activaciones entrenadas. El visor ONNX sigue siendo una herramienta de inspección/interoperabilidad, no un motor de entrenamiento.


## Estado y alcance

- ML tabular con scikit-learn.
- Deep Learning con PyTorch y selección automática de CPU/CUDA/MPS.
- Arquitectura objetivo para motores ML, Deep Learning y LLM, con ejecución local/remota desacoplada.
- Entrenador FER-2013 de siete clases para GISAM.
- Validación no destructiva de datasets ImageFolder.
- Exportación ONNX y reporte de evaluación.
- Seguimiento de hardware, recursos, experimentos y checkpoints en los módulos `core/`.
- Ledger durable de ejecución supervisada con journal append-only, cadena SHA-256 y recuperación sin reintentos automáticos.
- Evaluador de preparación de plataforma de solo lectura, con estados agregados y huella reproducible.

El modo híbrido está en fase experimental y no se presenta como flujo de producción. Los modelos faciales son clasificadores de patrones visuales, no detectores fiables del estado emocional interno ni herramientas clínicas.

## 1. Preparar el entorno

En PowerShell, desde la raíz del proyecto:

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
uv pip install --python .venv\\Scripts\\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv\\Scripts\\python.exe -r requirements.txt
```

El comando usa wheels CUDA 13.2. Si tu controlador requiere otra variante, selecciona la combinación compatible en https://pytorch.org/get-started/locally/. Después verifica:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Si CUDA devuelve `False`, el programa puede funcionar en CPU, pero el entrenamiento será más lento. AI_TRAINER incluye detección de hardware reutilizable en `core/runtime/device.py`; la ejecución remota está definida como etapa arquitectónica y todavía no hay un proveedor remoto conectado.

## 2. Dataset FER-2013

El entrenador utiliza el formato de carpetas `ImageFolder`, no el CSV original. La estructura esperada es:

```text
dataset/
  train/
    angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
  test/
    angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
```

Cada clase debe contener imágenes. El flujo especializado utiliza imágenes en escala de grises de 48×48 y conserva el orden de etiquetas:

`angry, disgust, fear, happy, sad, surprise, neutral`.

El valor predeterminado busca el dataset descargado por KaggleHub en su caché. Si no lo tienes, instala `kagglehub` (incluido en requirements) y ejecuta:

```powershell
python -c "import kagglehub; print(kagglehub.dataset_download('msambare/fer2013'))"
```

Copia la ruta que devuelve como argumento `--dataset` si no coincide con la ruta predeterminada.

Antes de entrenar, valida el dataset:

```powershell
python app.py
# Opción 2
```

También puedes validar desde código con `DatasetValidator().validar(ruta)`.

## 3. Entrenamiento GISAM

```powershell
python train_facial_emotion.py --epochs 30 --batch-size 64 --num-workers 2 --device auto
```

Ejemplo indicando ruta y GPU:

```powershell
python train_facial_emotion.py --dataset "C:\\ruta\\fer2013" --epochs 30 --batch-size 64 --num-workers 2 --device cuda
```

Prueba corta de funcionamiento (no sirve para medir calidad final):

```powershell
python train_facial_emotion.py --epochs 1 --max-train 256 --max-eval 128 --batch-size 16
```

No uses los límites `--max-train` ni `--max-eval` en un entrenamiento real.

Si ya existe un checkpoint y solo necesitas recalcular métricas y validar ONNX sin volver a entrenar:

```powershell
python finalize_facial_emotion.py --output models_mejorado --device cuda
```

## 4. Salidas

El directorio indicado por `--output` (por defecto `models_mejorado/`) recibe:

- `face_emotion_best.pth`: checkpoint de mejor pérdida de validación.
- `face_emotion_final.pth`: pesos seleccionados y evaluados en test.
- `face_emotion.onnx`: modelo exportado para inferencia, entrada `[N,1,48,48]`, salida de siete logits.
- `training_report.json`: historial, accuracy, macro-F1, métricas por clase y matriz de confusión.

El preprocesamiento esperado es grayscale, resize 48×48 y valores float32 en [0,1]. GISAM debe aplicar softmax a los logits. Verifica esta interfaz antes de integrar un modelo nuevo.

## 5. Ejecutar la aplicación y las pruebas

```powershell
python app.py
python -m pytest -q

# Atajos PowerShell (sin cambiar la política global)
powershell -NoProfile -ExecutionPolicy Bypass -File ./run.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File ./run_tests.ps1
```

El menú permite entrenar, descargar FER-2013, validar el dataset, investigar, ejecutar pruebas y consultar el historial. Los experimentos quedan registrados en `runs/experiments.jsonl`.

## 6. Calidad y limitaciones conocidas

El informe del modelo FER-2013 que ya existe en `core/trainers/models/` registra una línea base de **59.68% de accuracy** y **0.4989 de macro-F1** en test. La clase `disgust` tuvo un F1 aproximado de 0.035, por lo que el resultado no debe tratarse como un modelo final de producción. Se conservan los artefactos existentes y no se sustituyen automáticamente.

- No se incluye un dataset FER-2013 por su tamaño, licencia y origen externo.
- Los pesos que ya existan son artefactos previos, no prueba de que el entorno actual esté listo para reentrenar.
- No se debe reemplazar el modelo usado por GISAM sin comparar accuracy, macro-F1, métricas por clase y compatibilidad ONNX.
- FER-2013 presenta desbalance entre clases y limitaciones de diversidad. Una accuracy global alta puede ocultar un rendimiento pobre en clases minoritarias.
- La expresión facial no demuestra cómo se siente una persona. No uses la salida para diagnosticar, etiquetar o tomar decisiones importantes sobre usuarios.
- No subas imágenes personales ni datos sensibles a servicios externos sin consentimiento y una base legítima.

## 7. Diagnóstico rápido

```powershell
python -c "import torch, torchvision, onnx, onnxruntime; print('torch',torch.__version__,'torchvision',torchvision.__version__,'onnx',onnx.__version__,'ort',onnxruntime.__version__,'cuda',torch.cuda.is_available())"
```

Si PyTorch y torchvision no son compatibles, reinstala ambos siguiendo el selector oficial de PyTorch. Para CUDA, no instales una build CPU por accidente.

## Historial de evaluaciones LLM

Consulta [docs/LLM_EVALUATION_HISTORY.md](docs/LLM_EVALUATION_HISTORY.md) para persistencia verificable de evaluaciones, análisis longitudinal, huellas de reproducibilidad y resúmenes de gobernanza.

## Inteligencia evaluativa LLM

Consulta [docs/LLM_EVALUATION_INTELLIGENCE.md](docs/LLM_EVALUATION_INTELLIGENCE.md) para detección de regresiones, umbrales históricos, intervalos de confianza bootstrap y alertas para revisión humana.

## Análisis por segmentos LLM

Consulta [docs/LLM_EVALUATION_SLICES.md](docs/LLM_EVALUATION_SLICES.md) para análisis estratificado, diferencias entre grupos, intervalos bootstrap ajustados y señales para revisión humana.

## Robustez de evaluaciones LLM

Consulta [docs/LLM_EVALUATION_ROBUSTNESS.md](docs/LLM_EVALUATION_ROBUSTNESS.md) para analizar estabilidad por caso, dispersión entre ejecuciones repetidas y señales de revisión humana.

## Calibración y confiabilidad de puntuaciones LLM

Consulta [docs/LLM_EVALUATION_CALIBRATION.md](docs/LLM_EVALUATION_CALIBRATION.md) para métricas de error frente a referencias humanas, curvas de confiabilidad, señales de sobreconfianza y subconfianza, y reportes consolidados de revisión humana.

## Monitorización de drift en evaluaciones LLM

Consulta [docs/LLM_EVALUATION_DRIFT.md](docs/LLM_EVALUATION_DRIFT.md) para perfiles de distribución de puntuaciones, métricas PSI y Jensen-Shannon, detección temporal de cambios persistentes e informes de revisión humana.


## Autonomous Data Intelligence (ADI)

Consulta [docs/ADI_AUTONOMOUS_DATA_INTELLIGENCE.md](docs/ADI_AUTONOMOUS_DATA_INTELLIGENCE.md) para el diseño de adquisición y preparación de datos con autonomía supervisada de Nivel 2, salvaguardas, separación del Training Manager y transición limpia basada en evidencia hacia Nivel 3. El núcleo inicial de gobernanza está implementado en `core/data_intelligence/adi.py`: preflight local, evaluación de políticas, aprobación ligada al hash, persistencia de decisiones y auditoría encadenada. La integración con adquisición web y los validadores semánticos por motor siguen pendientes.

## Automatización supervisada

Consulta [docs/SUPERVISED_AUTOMATION.md](docs/SUPERVISED_AUTOMATION.md) para políticas allowlist, planes dry-run, aprobación humana ligada al hash del plan, ejecución idempotente mediante adaptadores explícitos y rollback condicionado. El módulo no ejecuta comandos ni despliega modelos por su cuenta.

## Workflows de automatización supervisada

Consulta [docs/AUTOMATION_WORKFLOWS.md](docs/AUTOMATION_WORKFLOWS.md) para definición de workflows DAG, compilación de planes dry-run, aprobación humana por paso y orquestación secuencial fail-fast.

## Coordinación durable de workflows

Consulta [docs/DURABLE_WORKFLOW_EXECUTION.md](docs/DURABLE_WORKFLOW_EXECUTION.md) para la integración de workflows DAG con el journal durable, registro previo a cada acción, conciliación por paso y recuperación que nunca reanuda ni reintenta automáticamente.

## Preparación y observabilidad de plataforma

Consulta [docs/PLATFORM_READINESS.md](docs/PLATFORM_READINESS.md) para agregar estados declarados de los subsistemas, identificar bloqueos y advertencias y generar informes reproducibles sin ejecutar acciones.

## Monitorización longitudinal de segmentos LLM

Consulta [docs/LLM_EVALUATION_SLICE_MONITORING.md](docs/LLM_EVALUATION_SLICE_MONITORING.md) para crear snapshots agregados, seguir cambios entre ejecuciones y generar señales de revisión humana sin retener prompts ni respuestas.
