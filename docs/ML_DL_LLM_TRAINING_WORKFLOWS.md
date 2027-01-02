# ML, DL y LLM en Training Center

## Familias disponibles

| Familia | Datos de entrada | Arquitectura / método | Salida |
|---|---|---|---|
| ML | CSV tabular con columna objetivo | scikit-learn; regresión, clasificación y MLP | Modelo joblib, métricas y metadatos |
| DL | ImageFolder: una carpeta por clase | PyTorch CNN baseline o compact configurable | Checkpoint PyTorch, reporte JSON de arquitectura y métricas de validación |
| LLM | JSONL conversacional y modelo causal local | SFT local con adaptadores LoRA | Adaptador, tokenizer, fingerprint y architecture.json |

## DL: CNN configurable

- `baseline_cnn_v1` conserva la topología existente por compatibilidad.
- `compact_cnn_v2` permite 2 a 5 bloques convolucionales.
- Cada ancho de canal debe estar entre 8 y 512.
- BatchNorm y Dropout son configurables.
- El preflight estima parámetros y almacenamiento; la resolución debe soportar las operaciones de pooling.
- El entrenamiento inicial sigue limitado a clasificación de imágenes. No representa soporte universal para audio, vídeo o series temporales.
- El checkpoint incluye un reporte JSON de arquitectura que puede abrirse desde Neural Visualizer.

## LLM: Transformer y LoRA

- El modelo base debe existir localmente.
- No se descargan pesos ni se ejecuta código remoto.
- El dataset debe estar en JSONL conversacional compatible con el constructor SFT.
- El reporte de arquitectura describe campos disponibles del config y cuenta parámetros totales, congelados y entrenables después de adjuntar LoRA.
- La topología base no se modifica. LoRA agrega parámetros entrenables de adaptación.
- Se guarda `architecture.json` junto al adaptador.

## Autorización y seguridad

- La pantalla no inicia entrenamientos al abrirse.
- Cada trabajo requiere autorización explícita y confirmación final.
- Los artefactos nuevos no reemplazan modelos existentes.
- La investigación web no se convierte en entrenamiento automáticamente.
- Las estimaciones de recursos no garantizan que un trabajo pueda completarse; la memoria disponible y las dependencias reales se vuelven a comprobar durante el preflight.

## Validación pendiente

La integración de interfaz requiere CI y una revisión visual en Windows. Los formularios no deben considerarse validados visualmente hasta ejecutar la aplicación con las dependencias reales.
