# Model Card: EmotionCNN FER-2013 para GISAM

## Identificación

- Nombre: EmotionCNN FER-2013 Balanced Candidate
- Artefactos: `models_mejorado/face_emotion_final.pth` y `models_mejorado/face_emotion.onnx`
- Mejor época: 37 de 40
- Dataset: FER-2013, distribución ImageFolder `train/` y `test/`
- Etiquetas, en orden fijo: `angry, disgust, fear, happy, sad, surprise, neutral`

## Interfaz

- Entrada: tensor `float32 [N, 1, 48, 48]`
- Preprocesamiento: convertir a escala de grises, redimensionar a 48×48 y convertir a tensor en rango [0,1]
- Salida: siete logits en el orden de etiquetas
- Para obtener puntuaciones normalizadas, GISAM debe aplicar softmax sobre la última dimensión

## Evaluación en test

| Métrica | Modelo anterior | Candidato equilibrado |
|---|---:|---:|
| Accuracy | 59.68% | 58.61% |
| Macro-F1 | 0.4989 | 0.5297 |
| angry F1 | 0.4878 | 0.4880 |
| disgust F1 | 0.0351 | 0.3815 |
| fear F1 | 0.3038 | 0.2405 |
| happy F1 | 0.8387 | 0.8271 |
| sad F1 | 0.4888 | 0.4692 |
| surprise F1 | 0.7519 | 0.7306 |
| neutral F1 | 0.5861 | 0.5707 |

El candidato pierde 1.07 puntos porcentuales de accuracy, pero mejora macro-F1 en 0.0308 y eleva notablemente el F1 de `disgust`. La mejora global de macro-F1 refleja un reparto más equilibrado entre clases, aunque `fear` sigue siendo una clase débil.

**Decisión:** conservar ambos modelos. El candidato equilibrado es una alternativa razonable cuando importa el rendimiento entre todas las clases; el modelo anterior conserva mejor accuracy global. No se reemplaza automáticamente el modelo que GISAM ya utiliza.

## Validación técnica

- ONNX Checker: aprobado
- Inferencia con ONNX Runtime CPU: aprobada
- Comparación numérica PyTorch/ONNX: aprobada
- Tolerancia de paridad: rtol=0.005, atol=0.0005
- Entrada dinámica por lote y siete logits de salida

## Uso responsable y limitaciones

FER-2013 contiene etiquetas de expresiones faciales y no permite conocer con certeza el estado emocional interno de una persona. La predicción puede fallar por iluminación, pose, calidad de cámara, diferencias individuales, contexto y sesgos del dataset.

No usar para diagnóstico, vigilancia, evaluación de estudiantes, decisiones disciplinarias, selección, acceso a servicios ni decisiones importantes sobre personas. En GISAM, presentar la salida como una estimación opcional y permitir que el usuario la ignore o corrija. No guardar imágenes faciales ni predicciones personales sin consentimiento claro y una política de retención adecuada.
