# Gestor de Analistas

## Propósito

`AnalystManager` coordina seis pasadas deterministas de análisis sobre una
colección compartida de fuentes candidatas. No crea seis LLM independientes.

## Modos

- **targeted**: fundamentos, conceptos principales, aplicaciones y límites.
- **technical**: arquitectura, algoritmos, datos, métricas, benchmarks y reproducibilidad.

## Roles y resultados

1. **Investigación**: cantidad y diversidad de dominios, URLs y procedencia de fuentes.
2. **Conceptual**: ideas léxicas del tema, términos recurrentes y coincidencias de fuentes.
3. **Técnico**: fuentes cuyos metadatos contienen términos técnicos relevantes.
4. **Crítico**: descripciones ausentes, concentración de dominios y vacíos de verificación.
5. **Comparativo**: localiza metadatos con términos de métricas y benchmarks, sin declarar ganadores.
6. **Síntesis**: consolida cobertura, preguntas pendientes y conclusiones provisionales.

Cada hallazgo incluye URLs de evidencia cuando corresponde. El análisis de esta
versión es lexical y determinista, no una interpretación semántica ni una revisión
de contenido completo.

## Seguridad y límites

- La búsqueda web está desactivada por defecto.
- DuckDuckGo sigue siendo el proveedor existente, sin API de pago.
- Las fuentes se etiquetan `candidate_unverified`.
- No se verifica la identidad de autores, fecha, calidad editorial o veracidad de afirmaciones.
- No se descargan documentos ni se ejecuta contenido externo.
- `training_eligible` siempre es `false`; no hay ingestión automática en ML/DL/LLM.
- No se consume GPU ni se instancian modelos LLM para los seis roles.

## API

```python
from processing.research.analyst_manager import AnalystManager

manager = AnalystManager()
report = manager.investigate(
    "arquitecturas Transformer eficientes",
    mode="technical",
    data_type="LLM",
    search_web=False,
)
payload = report.to_dict()
```

Para consultar DuckDuckGo, pasar `search_web=True` explícitamente.
