from datetime import datetime
import os
import time

from conexion import conectar_celda
from coordenadas import asignar_punto_deposito, obtener_depositos_robot, obtener_piezas_estables
from movimientos import ir_a_home, recoger_y_depositar

LOG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "capturas", "ultimo_ciclo.log"))


def _log(msg, limpiar=False):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    linea = f"[{ts}] {msg}"
    print(linea)
    modo = "w" if limpiar else "a"
    with open(LOG_PATH, modo, encoding="utf-8") as f:
        f.write(linea + "\n")


def ejecutar_ciclo_clasificacion(
    modelo="clasificador_celda_clip",
    espera_sin_piezas_sec=1.0,
    reintentos_vacios=8,
    velocidad=100.0,
):
    robot = None
    vision = None
    clasificadas = 0
    intentos_vacios = 0
    ocupados_por_zona = {}
    t_inicio = time.perf_counter()
    _log("=== Inicio de ciclo de clasificacion ===", limpiar=True)

    try:
        robot, vision = conectar_celda(modelo=modelo, exigir_calibracion=True)
        depositos, area = obtener_depositos_robot(vision)
        if not depositos:
            raise RuntimeError("No hay zonas de deposito configuradas en /vision.")
        _log(f"Depositos activos: {list(depositos.keys())}")
        if area:
            _log(f"Area de clasificacion: {area}")

        # Pausa YOLO mientras el robot va a HOME para liberar CPU a RobotStudio
        vision.seleccionar_modelo("ninguno")
        _log("Moviendo a HOME...")
        ir_a_home(robot, speed=velocidad)
        _log("HOME alcanzado.")

        vision.seleccionar_modelo(modelo)
        time.sleep(0.6)

        while intentos_vacios < reintentos_vacios:
            piezas = obtener_piezas_estables(vision)
            vision.proyectar_3d([
                {
                    "id": i + 1,
                    "clase": p["clase"],
                    "posicion_mm": p["robot_agarre_mm"][:2],
                    "radio_mm": p.get("radio_mm"),
                    "tamano_mm": p.get("tamano_mm"),
                }
                for i, p in enumerate(piezas)
            ])
            if not piezas:
                intentos_vacios += 1
                _log(f"Sin piezas en area ({intentos_vacios}/{reintentos_vacios})...")
                time.sleep(espera_sin_piezas_sec)
                continue

            intentos_vacios = 0
            pieza = piezas[0]
            destino_id = pieza["zona_destino"]
            deposito = depositos.get(destino_id) or depositos.get("otros")
            if deposito is None:
                raise RuntimeError(f"Falta configurar la zona '{destino_id}' (ni existe 'otros').")

            lista_ocupados = ocupados_por_zona.setdefault(deposito["id"], [])
            deposito_slot, registro_slot = asignar_punto_deposito(deposito, pieza, lista_ocupados)

            t_pieza = time.perf_counter()
            _log(
                f"Pieza -> {pieza['clase']} ({pieza['confianza']:.2f}) | "
                f"Mesa {pieza['mesa_mm']} mm (ang {pieza.get('angulo_robot_deg', 0.0)}°) | "
                f"Robot {pieza['robot_agarre_mm']} -> Deposito '{deposito_slot['id']}' slot #{deposito_slot['slot_idx']} {deposito_slot['robot_mm']}"
            )

            vision.seleccionar_modelo("ninguno")
            try:
                if recoger_y_depositar(robot, pieza, deposito_slot, speed=velocidad):
                    lista_ocupados.append(registro_slot)
                    clasificadas += 1
                    _log(f"Pieza #{clasificadas} depositada en {time.perf_counter() - t_pieza:.2f} s")
            finally:
                vision.seleccionar_modelo(modelo)
                time.sleep(0.6)

        vision.seleccionar_modelo("ninguno")
        ir_a_home(robot, speed=velocidad)
        total_s = time.perf_counter() - t_inicio
        _log(f"Ciclo terminado | Piezas clasificadas: {clasificadas} | Tiempo total: {total_s:.2f} s")

    except KeyboardInterrupt:
        _log("Ciclo detenido por el usuario.")
    except Exception as e:
        _log(f"ERROR: {e}")
        raise
    finally:
        if vision is not None:
            try:
                vision.seleccionar_modelo(modelo)
            except Exception:
                pass
        if robot is not None:
            if not os.environ.get("IRC5_BACKEND_PROXY"):
                robot.disconnect()
                _log("Robot desconectado.")
            else:
                _log("Conexion IRC5 conservada para reutilizar.")


if __name__ == "__main__":
    ejecutar_ciclo_clasificacion()
