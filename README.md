# Backend — Simulador y Celda ABB IRB 140

Servidor Flask + Socket.IO para cinemática, control IRC5 (puerto `5001`), IDE Python/RAPID y visión artificial de la celda de clasificación.

## Instalación

Requiere Python 3.10+.

```bash
pip install -r requirements.txt
pip install torch torchvision git+https://github.com/openai/CLIP.git
```

> El modelo `ViT-B-32.pt` (~337 MB) se descarga automáticamente en `weights/` la primera vez que se ejecuta el clasificador CLIP.

## Ejecución

```bash
python main.py
```

El servidor escucha en `http://localhost:5000`.

## Visión y calibración

- **Clasificador principal (`clasificador_celda.py`)**: segmentación por diferencia de fondo en espacio Lab (`fondo_celda.jpg`) + clasificación con CLIP `ViT-B/32` y ejemplos guardados en `ejemplos_vision.json` (`Plastico`, `Metal`, `Carton`, `Otros`).
- **Calibración ArUco (`calibracion_vision.json`)**: soporta modo cuadro exacto y modo desviado exterior-a-exterior (`DICT_4X4_50`, IDs `0..3`), además de configurar la posición de la mesa respecto al robot (`distancia_x_mm`, `desfase_y_mm`, `altura_z_mm`).
- Si cambias de cámara o mueves físicamente la mesa/tapete en otra PC, abre la pestaña **Visión** en el frontend para recalibrar los 4 ArUco y capturar un nuevo `fondo_celda.jpg`.

## Ciclo de clasificación (`python_workspace/python/`)

- `main.py` / `main_celda.py`: ciclo principal con detección estabilizada (5 muestras), proyección 3D en tiempo real al visor, asignación de slots de depósito sin solapamiento, validación previa de IK/alcance y conexión IRC5 persistente (detener el script no cierra el socket con RobotStudio).
- `coordenadas.py`: transformación mesa → robot (`ROTACION_MESA_DEG = -90`), validación de alcance articular y asignación de depósitos.
- `movimientos.py`: `MoveJ` / `MoveL` con alineación de orientación `q6` al ángulo de la pieza y control de pinza (`io_wifi.py`).
