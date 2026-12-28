# Emotion V2: evaluación equilibrada y promoción supervisada

## Objetivo

Mejorar la evaluación de modelos de clasificación facial sin sustituir automáticamente
los artefactos actuales ni confundir accuracy con calidad equilibrada por clase.

## Cambios de esta rama

- El motor de evaluación conserva `f1` como F1 ponderado por compatibilidad.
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
