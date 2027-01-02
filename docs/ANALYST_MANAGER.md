# Gestor de Analistas

## Propósito

`AnalystManager` coordina seis funciones de análisis sobre un conjunto compartido
de fuentes candidatas. Es un coordinador de flujo, no seis modelos LLM independientes.

## Modos

- **targeted**: conceptos principales, fundamentos, aplicaciones y limitaciones.
- **technical**: métodos, algoritmos, arquitecturas, benchmarks, métricas e implementación.

## Roles

1. Investigación: localiza y organiza fuentes.
2. Conceptual: extrae términos candidatos y señala relaciones por validar.
3. Técnico: identifica los aspectos técnicos que deben documentarse.
4. Crítico: señala vacíos, sesgos y contradicciones pendientes.
5. Comparativo: define condiciones necesarias para comparar alternativas.
6. Síntesis: consolida conclusiones provisionales y preguntas abiertas.

## Seguridad y límites de la primera versión

- La búsqueda web está desactivada por defecto.
- DuckDuckGo sigue siendo el proveedor existente, sin API de pago.
- Las fuentes tienen estado `candidate_unverified`.
- La extracción de ideas es léxica y determinista, no semántica.
- No se verifican afirmaciones ni se descargan documentos.
- `training_eligible` siempre es `false`: no hay transferencia automática a ML/DL/LLM.
- La ejecución de roles no crea agentes LLM ni consume GPU.

## API mínima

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

Para habilitar consultas web, pasar `search_web=True` explícitamente.
