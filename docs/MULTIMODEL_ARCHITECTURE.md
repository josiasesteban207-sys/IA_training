# AI_TRAINER: arquitectura multimodelo y ejecución híbrida

## Visión

AI_TRAINER es una plataforma independiente de cualquier aplicación consumidora. Su núcleo coordina datasets, experimentos, evaluación, checkpoints y registro de modelos. Los motores especializados implementan ML, Deep Learning, LLM y, posteriormente, modelos generativos. GISAM será uno de los consumidores, no el propietario del núcleo.

## Familias de modelos

- **ML clásico:** scikit-learn, XGBoost y LightGBM para datos tabulares, clasificación, regresión y clustering.
- **Deep Learning:** PyTorch para visión, audio, series temporales y Transformers.
- **LLM:** Transformers y ajuste eficiente LoRA/QLoRA sobre modelos preentrenados.
- **Generativos:** etapa posterior, con requisitos de datos y cómputo explícitos.

Cada motor implementará contratos comunes de configuración, entrenamiento, evaluación, serialización y metadatos. Los detalles propios de cada familia no deben filtrarse al orquestador central.

## Ejecución híbrida

1. **Local:** ejecución en el equipo del usuario.
2. **Remota:** envío de trabajos a un runner/servidor previamente configurado y autorizado. El contrato remoto debe admitir estado, logs, cancelación, artefactos, límites de recursos y autenticación.
3. **Selección:** el usuario puede elegir local/remoto o solicitar recomendación según recursos y requisitos del trabajo. No se enviarán datasets a terceros por defecto.

La ejecución remota es una interfaz de arquitectura y una fase de implementación posterior. No se afirma que ya exista un proveedor remoto conectado.

## Hardware local

- `auto`: CUDA si PyTorch la detecta y puede usarla; si no, MPS disponible; si no, CPU.
- `cuda`: falla con un mensaje claro si la build de PyTorch o el entorno no ofrecen CUDA utilizable.
- `mps`: falla si el backend MPS no está disponible.
- `cpu`: fuerza CPU.

La presencia física de una GPU no basta. Se debe comprobar el controlador, la compatibilidad de CUDA y la build instalada de PyTorch. La detección usa torch.cuda.is_available() como comprobación operativa, no una suposición basada en el nombre del hardware.

## ONNX

ONNX es un formato/interfaz de intercambio, no una familia de modelos ni un motor de entrenamiento. Se usa en la etapa de exportación e inferencia cuando la arquitectura sea compatible. Cada exportación debe guardar metadatos de entrada/salida y validar la equivalencia numérica dentro de tolerancias definidas. ONNX Runtime CPU y sus variantes aceleradas se tratarán como runtimes de inferencia separados.

## Automatización supervisada (Nivel 3)

AI_TRAINER puede proponer experimentos, ejecutar trabajos dentro de límites definidos, comparar métricas y recomendar candidatos. La promoción, publicación o sustitución de modelos requiere aprobación humana. Los límites deben incluir tiempo, memoria, GPU, almacenamiento y presupuesto remoto.

## Seguridad y privacidad

- No subir datasets ni artefactos a un runner remoto sin selección explícita.
- Usar credenciales fuera del repositorio y conexiones autenticadas.
- Registrar origen, versión y hash de datasets y modelos.
- Mantener separación entre experimentos y artefactos aprobados.
- Permitir cancelar trabajos y limpiar recursos.
- No sobrescribir artefactos existentes sin una opción explícita.

## Etapas

1. Núcleo y contratos comunes; detección de hardware local.
2. Motor ML clásico.
3. Motor Deep Learning y adaptadores de dispositivo.
4. Registro y exportación ONNX con pruebas de equivalencia.
5. Motor LLM con LoRA/QLoRA y evaluación específica.
6. Adaptador remoto y gestión de trabajos distribuidos.
7. Optimización, monitorización y centro de control.

La secuencia puede solaparse, pero el runner remoto se conectará después de definir los contratos y la política de datos. Esto evita acoplar el producto a un proveedor.

## Resource Intelligence (fase inicial)

La gestión de recursos se implementa en módulos independientes:

- core/storage: inspección de unidades, reserva mínima de espacio y estructura de carpetas no destructiva.
- core/telemetry: captura puntual de CPU, RAM y memoria CUDA cuando los sensores están disponibles.
- core/planning: cálculo de pasos, estimación temporal calibrada por piloto/throughput y almacenamiento declarado.
- core/planning/forecast_report.py: informe JSON con series listas para gráficos de uso actual, picos previstos y escenarios de duración.

Las estimaciones temporales permanecen sin valor cuando no existe calibración suficiente. No se inventan tiempos ni picos de memoria a partir del tamaño del dataset. Esta fase no inicia trabajos, borra datos, pausa procesos ni transfiere archivos. La aprobación humana y los límites de ejecución siguen siendo obligatorios para la futura integración con el orquestador.

## Contrato común de motores

El paquete `core/engines` define una interfaz independiente del framework:

- `TrainingRequest`: identifica experimento, familia, configuración y destino.
- `TrainingEngine`: contrato de adaptadores con `validate()` y `train()`.
- `TrainingResult`: normaliza estado, métricas, artefactos y metadatos.
- `TrainingEngineRegistry`: registra motores explícitamente y despacha por familia.

El registro exige aprobación explícita antes de invocar un motor. Si el destino es remoto, también exige autorización explícita de transferencia de datos. La validación de configuración ocurre antes del entrenamiento.

## Motor ML clásico: integración actual

`SklearnMLEngine` implementa la familia `ml` para datasets CSV con características numéricas:

- Clasificación: regresión logística, Random Forest y MLPClassifier.
- Regresión: Ridge, Random Forest y MLPRegressor.
- MLP: capas ocultas configurables, recomendación automática heurística y límite explícito de parámetros.
- Imputación de valores faltantes en características; escalado en modelos lineales y MLP.
- Métricas de clasificación: accuracy, F1 macro y F1 ponderado.
- Métricas de regresión: MAE, RMSE y R².
- Artefactos serializados con joblib, incluyendo pipeline, columnas y metadatos de arquitectura.

Training Center solicita dataset, columna objetivo y carpeta de artefactos. Para MLP puede sugerir anchura/profundidad desde el número de muestras, características y clases; el usuario puede desactivar la sugerencia y configurar capas manualmente. El motor vuelve a calcular los parámetros y rechaza arquitecturas por encima del presupuesto configurado. La sugerencia no es una garantía de precisión. No descarga datos, no explora carpetas automáticamente y no sobrescribe un artefacto existente salvo autorización explícita. Las características categóricas y el preprocesamiento avanzado quedan para una siguiente iteración. El motor ML no utiliza CUDA porque estos estimadores de scikit-learn se ejecutan en CPU; CUDA se aprovecha en los adaptadores PyTorch/Deep Learning y LLM.

## Motor Deep Learning: PyTorch (primera implementación)

`PyTorchDLEngine` agrega una primera ruta de entrenamiento supervisado para clasificación de imágenes:

- Dataset explícito en formato ImageFolder: una subcarpeta por clase, con imágenes dentro.
- Carga diferida de imágenes mediante PIL, sin exigir torchvision.
- CNN base `baseline_cnn_v1`, con tamaño de entrada configurable.
- Separación determinista de entrenamiento y validación por clase.
- Métricas de validación: pérdida, accuracy y F1 macro.
- Selección del mejor checkpoint por menor pérdida de validación.
- Integración con `detect_device`, `resolve_precision`, autocast y GradScaler compartidos.
- Metadatos de dispositivo, precisión, clases, época seleccionada y memoria CUDA.
- Escritura temporal y reemplazo atómico del checkpoint; no sobrescribe por defecto.

La primera versión es un baseline para clasificación de imágenes, no un entrenador universal de arquitecturas arbitrarias ni un motor LLM. Acepta ejecución local únicamente. Si se solicita un destino remoto, falla explícitamente en lugar de ejecutar localmente de forma silenciosa. La ejecución remota sigue pendiente de un runner real y autenticado.

Configuración mínima: `dataset_dir`, `artifact_dir`, `epochs`, `batch_size`, `image_size` y `precision`. El experimento debe contar con aprobación humana antes de que el registro invoque el motor.


### Resource Intelligence en el motor DL

Antes de iniciar un experimento de clasificación de imágenes, el motor calcula los pasos por época, los pasos totales, el tamaño real de los archivos de imagen y una aproximación conservadora del espacio requerido para el checkpoint. Comprueba el espacio libre disponible en el volumen de destino y se niega a comenzar si no alcanza para guardar el artefacto estimado.

La duración queda sin calibrar hasta contar con un piloto o throughput histórico. La RAM y la VRAM previstas permanecen como desconocidas: no se deducen del tamaño del dataset. Al terminar, el motor registra la duración observada y el pico de VRAM medido cuando se ejecuta en CUDA. El espacio libre y las mediciones son capturas puntuales, no garantías para toda la ejecución.


### Calibración histórica local

El motor DL mantiene un historial JSONL local de mediciones mínimas: firma del modelo, dispositivo, precisión, tamaño de imagen, batch size, workers, pasos, duración y pico de VRAM. No registra rutas ni contenidos de datasets. La firma debe coincidir exactamente para reutilizar una medición, evitando mezclar resultados de CPU/GPU, precisión o configuraciones distintas.

Se requieren al menos tres ejecuciones comparables antes de estimar duración con la mediana del throughput; con menos muestras el pronóstico permanece sin calibrar. El historial es append-only y no elimina ejecuciones previas. La escritura de telemetría es secundaria: si falla, el entrenamiento ya completado conserva su artefacto y devuelve una advertencia en metadatos.


El cálculo de pasos utiliza la partición real de entrenamiento después de separar validación por clase, de modo que el pronóstico no cuente imágenes reservadas para validación como pasos de optimización. La firma de calibración también distingue arquitectura, dispositivo, precisión, tamaño de imagen, batch size y workers.


## Resource Intelligence 2.0

La medición de recursos se separa del motor para que otros adaptadores puedan reutilizarla:

1. **Resource Monitor:** captura periódica de CPU del proceso/sistema, RSS del proceso, RAM disponible/total, espacio libre del volumen y métricas CUDA disponibles. Los sensores no disponibles se representan como `null`, nunca como cero inventado.
2. **Experiment Telemetry:** persiste resúmenes JSONL append-only por experimento. El registro evita rutas y contenidos de datasets; el usuario puede elegir `resource_telemetry_path`. No se borran automáticamente registros ni artefactos.
3. **Resource Intelligence:** compara estimaciones disponibles con picos observados, informa desviaciones y produce recomendaciones explicables. Si RAM/VRAM no tienen estimación previa, el resultado es `unknown`, no una comparación ficticia.
4. **Experiment Analyzer:** incorpora recomendaciones y anomalías en el resultado normalizado del experimento. Esta primera versión no cambia batch size, precisión, límites, procesos ni configuración automáticamente.

En el motor DL, el intervalo de muestreo se configura con `telemetry_interval_seconds` (por defecto 1 segundo). El historial de recursos se guarda por defecto en `artifact_dir/telemetry/resource_runs.jsonl`; se puede cambiar con `resource_telemetry_path`. La telemetría no contiene rutas ni imágenes del dataset. Las métricas CPU/RAM dependen de psutil; la memoria CUDA depende de que PyTorch exponga el backend CUDA. El pico de VRAM es la asignación máxima reportada por PyTorch para el proceso, no el uso total de la GPU por todos los procesos.


## Experiment Intelligence: etapas 5 a 8

5. **Comparador histórico:** `compare_experiments` resume mediana y mejor observación disponible de duración, velocidad y memoria. Filtra por familia para evitar clasificaciones engañosas entre tareas incompatibles.
6. **Optimización supervisada:** `propose_training_config` genera una propuesta de configuración. Solo considera reducir batch size cuando recibe señales explícitas de presión de RAM/VRAM. No ejecuta entrenamientos ni aplica cambios.
7. **Sesión en tiempo real:** `LiveResourceSession` expone muestras recientes e historial inmutable mientras el monitor está activo.
8. **Centro de control:** `build_resource_dashboard` produce una vista de solo lectura con línea temporal y comparación agregada, lista para conectarse a una interfaz gráfica.

Las propuestas del optimizador son recomendaciones, no autorizaciones de ejecución. Incluso si se indica aprobación al generar la propuesta, el entrenamiento requiere una nueva `TrainingRequest` aprobada por el usuario en el registro de motores. Ningún servicio de estas etapas borra artefactos, modifica datasets o promociona modelos.


## Experiment Intelligence: etapas 9 a 13

9. **Procedencia de datasets:** `core.datasets.provenance` genera manifiestos deterministas con rutas relativas, tamaño y SHA-256 por archivo. Omite enlaces simbólicos para evitar recorrer ubicaciones externas. El manifiesto se guarda localmente solo cuando se solicita; no copia ni transmite los datos. El motor DL puede incluir un resumen de procedencia mediante `record_dataset_manifest=True` o guardar el manifiesto con `dataset_manifest_path`.
10. **Reproducibilidad:** `apply_reproducibility` fija semillas disponibles de Python, NumPy y PyTorch. `environment_fingerprint` registra versiones de software y plataforma sin credenciales ni rutas personales. La reproducibilidad bit a bit entre hardware y controladores distintos no está garantizada. En DL se registra semilla, modo determinista y entorno dentro del checkpoint.
11. **Registro de artefactos:** `ArtifactRegistry` cataloga artefactos por SHA-256, familia, experimento y métricas. La promoción exige `approved=True`, vuelve a verificar el hash y conserva un historial append-only. No elimina versiones anteriores ni despliega modelos.
12. **Puertas de evaluación:** `evaluate_candidate` comprueba umbrales y, si se configura, mejora mínima frente a una línea base. Los valores ausentes o no finitos fallan de forma cerrada. Un resultado apto solo permite revisión humana; no promociona ni despliega.
13. **Linaje:** `ExperimentLineageStore` registra relaciones padre-hijo, permite consultar ancestros y rechaza ciclos o relaciones duplicadas. No almacena datos de datasets.

El comparador histórico también agrupa por familia cuando no se solicita un filtro, evitando combinar métricas incompatibles. El consumo de almacenamiento se cuenta una sola vez y los deltas negativos no se interpretan como espacio consumido.

Estas cinco etapas agregan trazabilidad y controles de calidad. No equivalen a un motor LLM, exportación ONNX, servidor remoto ni interfaz gráfica, que continúan como trabajo posterior.


## LLM Foundation: etapas 14 a 18

14. **Dataset conversacional:** `core.llm.chat_dataset.inspect_chat_jsonl` valida JSONL con mensajes `system`, `user` y `assistant`, turnos alternados y respuesta final del asistente. Devuelve conteos y metadatos, no el contenido de las conversaciones. No admite mensajes de herramientas en esta primera versión.
15. **Tokenizador local:** `core.llm.local_model.load_local_tokenizer` usa Transformers con `local_files_only=True` y `trust_remote_code=False`. No descarga modelos ni ejecuta código remoto. Requiere que Transformers y los archivos del tokenizador ya estén instalados localmente.
16. **Inspección de modelos locales:** `inspect_local_model` lee `config.json`, identifica archivos de pesos y estima su tamaño sin deserializarlos. Solo inspecciona el directorio indicado; no busca modelos automáticamente ni carga pesos.
17. **Planificación LoRA/QLoRA:** `estimate_lora_memory` calcula componentes aproximados de memoria para pesos base, adaptadores, gradientes, estados del optimizador y una aproximación de activaciones. Es una estimación de planificación, no una garantía de que el modelo quepa en VRAM. Se necesita un piloto medido para validar el consumo real.
18. **Evaluación textual inicial:** `evaluate_text_pairs` calcula coincidencia exacta y F1 léxico por tokens sobre predicciones y referencias alineadas. No mide comprensión ni calidad semántica; los resultados requieren revisión humana.

Estas etapas forman la base de datos, inspección, planificación y evaluación para LLM. **Todavía no existe un motor de fine-tuning LLM**: faltan la carga controlada de arquitectura/pesos, integración de PEFT/LoRA, bucle de entrenamiento, checkpoints, evaluación con benchmark y pruebas en GPU. El motor no debe declararse disponible hasta completar y validar esos componentes.


## LLM SFT local: etapas 19 a 23

19. **Carga causal local:** `load_local_causal_lm` carga arquitecturas decoder-only desde un directorio elegido, con `local_files_only=True` y `trust_remote_code=False`. La primera versión admite CPU y CUDA; no activa MPS, descarga pesos ni ejecuta código del repositorio del modelo.
20. **Preparación conversacional:** `build_sft_examples` renderiza conversaciones mediante el `chat_template` del tokenizador y produce secuencias de IDs. El collator rellena lotes y excluye el padding de la pérdida con `-100`.
21. **Adaptadores PEFT:** `attach_lora_adapter` conecta LoRA y exige que el usuario enumere los módulos objetivo. PEFT es dependencia opcional y no se infieren nombres de módulos automáticamente.
22. **Motor SFT supervisado:** `LocalLLMSFTEngine` conecta modelo, tokenizador, dataset, LoRA y Transformers Trainer. Se registra en el contrato común como familia `llm`; requiere aprobación, destino local y rutas explícitas. Los destinos remotos se rechazan.
23. **Artefacto de adaptador:** al terminar, guarda el adaptador LoRA y el tokenizador en un directorio nuevo mediante una etapa temporal y un movimiento final. No sobrescribe destinos existentes. Los checkpoints intermedios de Trainer están desactivados en esta versión; todavía no hay reanudación de entrenamiento.

**Limitaciones importantes de esta primera versión SFT:** la pérdida se calcula sobre toda la conversación y solo se enmascara el padding, no se separan los tokens de usuario de los del asistente. La preparación del dataset se realiza en memoria. No hay QLoRA/4-bit, cuantización, evaluación automática de benchmark, recuperación desde checkpoint ni estimación de VRAM específica para LLM. El motor requiere `torch`, `transformers`, `accelerate` y `peft` instalados por el usuario; no los instala ni descarga modelos. Antes de entrenar modelos grandes, debe realizarse un piloto pequeño y revisar el consumo real de RAM/VRAM. Las pruebas de esta etapa validan contratos, preparación de datos y seguridad; no sustituyen una ejecución real con un modelo compatible.


## LLM Resource Intelligence: etapas 24 a 28

24. **Perfil de modelo:** el planificador inspecciona los metadatos y tamaños de pesos locales sin deserializarlos. Usa el conteo de parámetros declarado si existe; si no, marca explícitamente que usa una aproximación derivada del tamaño de pesos.
25. **Preflight de memoria:** build_llm_resource_plan estima memoria de LoRA con margen conservador y la compara con RAM disponible o VRAM libre. Si faltan dimensiones arquitectónicas, el estado queda review_required; si la estimación supera la capacidad utilizable, queda blocked.
26. **Presupuesto de ejecución:** enforce_llm_resource_limits comprueba los límites explícitos de RAM y almacenamiento definidos en ExecutionTarget. No ajusta automáticamente batch size, precisión ni límites.
27. **Monitor durante SFT:** LocalLLMSFTEngine toma muestras de CPU, RAM, almacenamiento y CUDA mientras Trainer ejecuta el entrenamiento. Los sensores ausentes siguen siendo desconocidos.
28. **Telemetría de LLM:** al terminar, el motor compara preflight con observaciones y agrega un registro JSONL append-only. Si falla la telemetría, conserva el adaptador entrenado y devuelve una advertencia.

El preflight no carga pesos ni inicia entrenamiento. La estimación LoRA es deliberadamente aproximada: no conoce todos los detalles de atención, kernels, fragmentación, memoria de otros procesos ni el consumo del tokenizador. ready_with_caution significa que las mediciones disponibles no contradicen el presupuesto, no que el entrenamiento esté garantizado. review_required bloquea el motor por defecto; solo puede continuar si el usuario configura explícitamente allow_unverified_preflight=True. Un resultado blocked nunca se puede omitir mediante esa opción. El entrenamiento sigue necesitando aprobación humana independiente.

## SFT: pérdida exclusiva sobre respuestas del asistente

La preparación SFT exige que el `chat_template` local devuelva `assistant_masks` mediante `return_assistant_tokens_mask=True`. La plantilla debe delimitar los turnos del asistente con bloques `{% generation %}...{% endgeneration %}`. El dataset conserva IDs, atención y máscara por ejemplo; el collator asigna `-100` a tokens de usuario, sistema y padding. Así, la pérdida se calcula solo sobre tokens que la plantilla identifica como salida del asistente.

Si la plantilla no soporta máscaras o no marca ningún token del asistente, la preparación falla antes de cargar el modelo o iniciar el entrenamiento. No existe un fallback silencioso a pérdida sobre toda la conversación. Los ejemplos se truncan de forma alineada para no desfasar IDs y máscara. La compatibilidad de esta API depende de la versión de Transformers instalada y debe comprobarse en el entorno local antes de un entrenamiento real.

### Auditoría del dataset SFT

Cada ejemplo conserva un indicador de truncamiento alineado con sus IDs y máscara. `summarize_sft_examples` genera conteos de muestras, tokens totales, tokens supervisados del asistente, proporción de supervisión, longitudes y ejemplos truncados. El resumen no retiene texto ni rutas del dataset y queda asociado a los metadatos del experimento. No se descartan ejemplos ni se altera el dataset automáticamente.

## Compatibilidad de modelo, tokenizador y adaptadores LoRA: etapas 34 a 38

34. **Vocabulario verificable:** antes de conectar LoRA, el motor compara la longitud del tokenizador y los IDs de tokens especiales con las filas reales de los embeddings del modelo. Una discrepancia bloquea el entrenamiento.
35. **Tokens especiales:** BOS, EOS, PAD y UNK se validan cuando existen. Un ID fuera del rango de embeddings se considera incompatible.
36. **Inspección de adaptadores:** `inspect_lora_adapter` lee únicamente `adapter_config.json`, exige `peft_type=LORA`, `task_type=CAUSAL_LM`, módulos objetivo y referencia al modelo base. No deserializa pesos.
37. **Arquitectura declarada:** `validate_adapter_base_compatibility` compara `model_type` y arquitecturas cuando el manifiesto del adaptador dispone de esos campos. La ruta del modelo base no se considera prueba de identidad binaria.
38. **Puerta previa al SFT:** `LocalLLMSFTEngine` ejecuta la comprobación modelo-tokenizador antes de conectar LoRA y guarda el informe de compatibilidad en los metadatos del experimento.

Estas comprobaciones reducen errores de vocabulario y de configuración, pero no certifican que dos directorios contengan exactamente los mismos pesos. Para una verificación fuerte de identidad será necesario registrar y comparar hashes de los archivos de configuración y pesos del modelo base. La inspección de un adaptador no lo carga ni ejecuta inferencia.


## LLM Benchmark Intelligence: etapas 44 a 47

44. **Inspección de benchmark reservado:** `inspect_benchmark_jsonl` valida JSONL con `prompt` y `reference`, exige texto no vacío e IDs opcionales únicos. Devuelve conteos y bytes examinados, nunca el texto ni la ruta absoluta. El benchmark debe ser un conjunto separado de entrenamiento y mantenerse sin contaminación de los datos usados para ajustar el modelo.
45. **Comparación pareada:** `compare_benchmark_outputs` compara baseline y candidato sobre las mismas referencias y en el mismo orden. Calcula métricas léxicas globales y F1 por caso, sin conservar prompts ni respuestas generadas.
46. **Evidencia estadística:** `bootstrap_paired_delta` calcula un intervalo percentil reproducible sobre diferencias pareadas de F1 macro. `compare_benchmark_outputs_with_confidence` permite marcar un candidato como elegible para revisión solo si el límite inferior supera la mejora mínima configurada. El intervalo es evidencia descriptiva, no garantía de generalización. El cálculo limita el producto entre número de remuestreos y casos para evitar cargas desproporcionadas.
47. **Informe durable:** `save_benchmark_report` escribe JSON de forma atómica y no reemplaza informes previos salvo `overwrite=True`. Recibe un informe ya sanitizado y valida serialización, no privacidad: el llamador debe excluir prompts, referencias, respuestas generadas, credenciales y metadatos sensibles. Los informes registran alcance léxico, incertidumbre y la obligación de revisión humana.

Esta etapa no genera respuestas ni carga modelos: recibe salidas producidas por un proceso autorizado y compara los resultados. La calidad semántica, factualidad, seguridad, sesgos y utilidad requieren evaluación humana o evaluadores adicionales validados. Una mejora léxica no implica una mejora general del modelo. El resultado nunca promociona ni despliega automáticamente un adaptador.


## LLM Semantic Evaluation Contracts: etapas 48 a 51

48. **Evaluadores intercambiables:** `EvaluationCase`, `EvaluationResult` y el protocolo `Evaluator` definen un contrato para evaluadores deterministas, locales, remotos o revisión humana. `run_evaluation` valida IDs, dimensiones y puntuaciones finitas entre 0 y 1. El informe conserva únicamente IDs opacos, puntuaciones y códigos controlados; no copia prompts, respuestas, referencias ni evidencia textual. No se incluye un juez LLM preconfigurado ni se descargan modelos.
49. **Auditoría de evidencia y contradicciones:** `build_evidence_audit` agrega etiquetas explícitas `supported`, `unsupported` y `unverified`, además de estados de contradicción `none`, `present` y `unreviewed`. Las etiquetas las aporta un evaluador o revisor; la función no descubre contradicciones ni verifica hechos automáticamente. Solo conserva conteos y número de elementos de evidencia, nunca el texto de evidencia.
50. **Consistencia entre ejecuciones:** `summarize_run_consistency` compara varias ejecuciones del mismo evaluador sobre los mismos casos y dimensiones. Informa medias, rangos y dispersión entre ejecuciones; la tolerancia es un umbral descriptivo configurable, no una garantía estadística ni una prueba de calidad.
51. **Comparación multidimensional:** `compare_evaluation_reports` calcula diferencias candidato menos baseline por dimensión, exigiendo el mismo evaluador, casos y dimensiones. Los resultados se presentan para revisión humana y no autorizan promoción ni despliegue.

Los contratos permiten conectar posteriormente un juez semántico, pero no lo implementan ni certifican su fiabilidad. Un evaluador remoto requerirá una integración explícita, autenticación, consentimiento y controles de transferencia de datos. Los scores automáticos pueden contener errores o sesgos; deben calibrarse frente a revisión humana y nunca tratarse como verdad objetiva. La plataforma no toma decisiones automáticas sobre modelos.



## LLM Evaluation Governance: etapas 52 a 55

52. **Calibración de evaluadores:** `calibrate_evaluator` compara puntuaciones de un evaluador con etiquetas humanas sobre los mismos casos. Informa error absoluto medio y sesgo firmado medio. Si la muestra no alcanza el mínimo configurado, el estado permanece `review_required`. La calibración mide concordancia con las referencias humanas disponibles; no convierte al evaluador en una fuente de verdad.

53. **Auditoría de disparidad entre grupos:** `detect_group_bias` resume medias y tamaños de muestra para grupos definidos explícitamente por el responsable del benchmark. Solo señala una disparidad cuando todos los grupos alcanzan el mínimo de muestra y la brecha supera el umbral configurado. Una brecha no demuestra causalidad ni constituye por sí sola una evaluación legal o integral de equidad. La selección de atributos y la interpretación requieren revisión humana y contexto legítimo.

54. **Evaluación adversarial controlada:** `summarize_adversarial_audit` agrega resultados etiquetados (`pass`, `fail`, `not_tested`), categorías y severidades de pruebas ya ejecutadas. No genera instrucciones adversariales, no almacena sus contenidos y no interpreta automáticamente la causa de un fallo. La cobertura distingue pruebas ejecutadas de las no probadas; los fallos requieren análisis humano.

55. **Gobernanza y trazabilidad:** `build_governance_record` crea un registro de revisión humana con identificadores, huella del dataset, decisión controlada, código de justificación y hash SHA-256 encadenable al registro anterior. El registro es una estructura preparada para almacenamiento append-only, no un almacén persistente por sí mismo. Incluso `approved_for_review` no promociona ni despliega modelos.

La huella `dataset_fingerprint` debe ser un SHA-256 hexadecimal de 64 caracteres, en minúsculas, con el prefijo opcional `sha256:`. `verify_governance_record` recalcula el hash canónico del contenido y detecta cambios en los campos cubiertos por el registro. Esta comprobación verifica integridad del registro recibido, pero no demuestra que exista el registro anterior ni que el almacenamiento sea realmente append-only; esas garantías corresponden al repositorio persistente.

Las cuatro etapas no ejecutan jueces remotos, no verifican automáticamente la justicia de un sistema, no generan pruebas de ataque y no sustituyen políticas organizacionales. Los identificadores y huellas deben ser opacos y no contener datos personales. La promoción y el despliegue continúan fuera de estas funciones y requieren controles humanos independientes.
