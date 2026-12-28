# AI_TRAINER: arquitectura multimodelo y ejecución híbrida

## Visión

AI_TRAINER es una plataforma independiente de cualquier aplicación consumidora. Su núcleo coordina datasets, experimentos, evaluación, checkpoints y registro de modelos. Los motores especializados implementan ML, DL, LLM y, posteriormente, modelos generativos. GISAM será uno de los consumidores, no el propietario del núcleo.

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

La presencia física de una GPU no basta. Se debe comprobar el controlador, la compatibilidad de CUDA y la build instalada de PyTorch. La detección usa `torch.cuda.is_available()` como comprobación operativa, no una suposición basada en el nombre del hardware.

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

## LLM SFT: máscara de pérdida por rol

La preparación SFT exige que el `chat_template` local devuelva `assistant_masks` mediante `return_assistant_tokens_mask=True`. La plantilla debe delimitar los turnos del asistente con bloques `{% generation %}...{% endgeneration %}`. El dataset conserva IDs, atención y máscara por ejemplo; el collator asigna `-100` a tokens de usuario, sistema y padding. Así, la pérdida se calcula solo sobre tokens que la plantilla identifica como salida del asistente.

Si la plantilla no soporta máscaras o no marca ningún token del asistente, la preparación falla antes de cargar el modelo o iniciar el entrenamiento. No existe un fallback silencioso a pérdida sobre toda la conversación. Los ejemplos se truncan de forma alineada para no desfasar IDs y máscara. La compatibilidad de esta API depende de la versión de Transformers instalada y debe comprobarse en el entorno local antes de un entrenamiento real.

## Estado y límites

El motor LLM sigue siendo local y supervisado. El planificador de recursos es aproximado, no una garantía; el entrenamiento necesita aprobación y una revisión de preflight. La carga remota, QLoRA real, reanudación, evaluación de benchmark, promoción automatizada y ejecución distribuida siguen pendientes. Las pruebas unitarias verifican contratos y preparación, pero no sustituyen un fine-tuning real con un modelo compatible.
