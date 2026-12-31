# AI_TRAINER Desktop

## Primera entrega

Interfaz de escritorio independiente en `desktop/`. Conserva `app.py` como consola existente y no modifica los motores de `core/`. No inicia entrenamientos ni carga modelos automáticamente.

## Instalar

```powershell
python -m pip install -r requirements-desktop.txt
```

## Ejecutar

```powershell
python -m desktop.main
```

## Incluye

- Ventana redimensionable y navegación lateral dark/blue.
- Dashboard con lectura local de CPU y RAM.
- Detección de PyTorch sin importarlo ni inicializar CUDA.
- Páginas base para modelos, entrenamiento, datasets, evaluación, visualización y ajustes.
- Marcadores explícitos para módulos que todavía no están conectados.

## Siguiente fase

Añadir pruebas de humo en Windows, conectar los servicios existentes mediante workers Qt, incorporar monitorización GPU no bloqueante y conectar el Neural Field Visualizer desde su rama de desarrollo. Esta primera entrega no afirma que esos flujos estén integrados.
