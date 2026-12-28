# Emotion V2: evaluación equilibrada y promoción supervisada

## Objetivo

Mejorar la evaluación de modelos de clasificación facial sin sustituir automáticamente
los artefactos actuales ni confundir accuracy con calidad equilibrada por clase.

## Cambios de esta rama

- El motor de evaluación conserva `f1` como F1 ponderado por compatibilidad.
- `EvaluationResult.aprobado` también conserva su criterio histórico de F1 ponderado; las decisiones de promoción equilibrada se hacen explícitamente con `EvaluationPolicyEngine` y `f1_macro`.
- Añade `f1_macro` y `f1_weighted` explícitos.
- Añade balanced accuracy y reporte detallado por clase.
- La política de evaluación reconoce explícitamente las métricas nuevas.
- El entrenador registra macro-F1 en cada época y, por defecto, selecciona el checkpoint por macro-F1 de validación; la pérdida de validación desempata.
- `--selection-metric val_loss` permite reproducir el criterio anterior y comparar ambos métodos sin cambiar el resto del experimento.
- El scheduler sigue usando pérdida de validación para ajustar el learning rate; selección de checkpoint y scheduler son decisiones independientes.
- Las métricas personalizadas mantienen el comportamiento previo de la política: se interpretan como métricas donde un valor mayor es mejor.

## Protocolo experimental

1. Congelar el baseline actual y registrar commit, semilla, configuración y hashes del dataset.
2. Dividir entrenamiento/validación de forma estratificada. No usar test para seleccionar hiperparámetros.
3. Comparar una variable por experimento: pesos actuales, focal loss y muestreo ponderado.

### Estrategias disponibles en el entrenador

- `--imbalance-strategy class_weighted`: entropía cruzada con pesos por clase inversamente proporcionales a la raíz de la frecuencia. Es el comportamiento predeterminado actual.
- `--imbalance-strategy focal_loss`: Focal Loss multiclass con `alpha` por clase y `gamma` configurable mediante `--focal-gamma` (predeterminado 2.0).
- `--imbalance-strategy weighted_sampler`: muestreo con reemplazo y pesos inversamente proporcionales a la frecuencia; la pérdida no aplica pesos adicionales.
- `--imbalance-strategy none`: entropía cruzada sin reponderación, como control.

Ejecutar cada estrategia con la misma semilla, partición, arquitectura y presupuesto de épocas. Cambiar solo la estrategia entre ejecuciones. El test permanece reservado hasta elegir el candidato final. Cada experimento usa una carpeta de salida distinta; el entrenador rechaza sobrescribir artefactos existentes salvo que se indique explícitamente `--overwrite-output`.

Ejemplos desde la raíz del repositorio:

```powershell
python -m core.trainers.train_facial_emotion_gisam --imbalance-strategy class_weighted --selection-metric macro_f1 --seed 42 --output runs/class_weighted
python -m core.trainers.train_facial_emotion_gisam --imbalance-strategy focal_loss --focal-gamma 2.0 --selection-metric macro_f1 --seed 42 --output runs/focal_loss
python -m core.trainers.train_facial_emotion_gisam --imbalance-strategy weighted_sampler --selection-metric macro_f1 --seed 42 --output runs/weighted_sampler
```
4. Mantener arquitectura fija al comparar estrategias de balanceo.
5. Después comparar arquitectura con la mejor estrategia de balanceo validada.
6. Seleccionar candidatos usando macro F1 de validación y límites mínimos por clase definidos antes del experimento.
7. Evaluar test una sola vez para el candidato final y publicar accuracy, balanced accuracy, macro/weighted F1, métricas por clase y matriz de confusión.
8. No promover automáticamente un candidato. Requiere revisión y aprobación humana.

## Criterio de selección

No existe un umbral universal de accuracy. Para FER-2013 se deben reportar
las siete clases por separado. Un aumento de macro F1 no compensa automáticamente
una caída severa de recall en una emoción prioritaria. Registrar ambas cosas.

## Límites de uso

Las etiquetas describen expresiones visibles en FER-2013, no estados emocionales internos.
No usar predicciones para diagnóstico, vigilancia, disciplina, selección ni decisiones
importantes sobre personas. En GISAM, la salida debe ser opcional, incierta y corregible
por el usuario; evitar almacenar imágenes faciales o inferencias personales sin una
base clara de consentimiento y retención.
