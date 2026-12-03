import json
import os
import time
import urllib.request

from abb_irc5 import IRC5ClientError, RobotClient
from vision_cliente import VisionClient


def conectar_robot(host="127.0.0.1", port=5001, modo="SIMULATED", timeout=3.0):
    proxy = os.environ.get("IRC5_BACKEND_PROXY", "").strip()
    if proxy:
        try:
            with urllib.request.urlopen(f"{proxy}/api/connection/status", timeout=1.5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            if st.get("is_connected"):
                host = st.get("host", host)
                port = int(st.get("port", port))
                modo = st.get("mode", modo)
        except Exception:
            pass

    robot = RobotClient(host=host, port=port, timeout=timeout, mode=modo)
    if modo == "CONNECTED_PHYSICAL":
        robot.arm_physical_writes()

    res = robot.connect()
    if not res.get("success"):
        raise RuntimeError(res.get("error", "No se pudo conectar al controlador IRC5."))

    estado = robot.get_status().get("data")
    if isinstance(estado, dict) and estado.get("ready_to_move") is False:
        robot.disconnect()
        raise RuntimeError(f"Robot bloqueado: {estado.get('blockers')}")

    return robot


def conectar_vision(modelo="yolov8s-worldv2-reciclaje.pt", exigir_calibracion=True):
    vision = VisionClient()
    st = vision.obtener_estado().get("vision", {})

    if not st.get("activa"):
        st = vision.configurar_camara(fuente="camara_fisica", indice_camara=0, activa=True).get("vision", {})
        time.sleep(1.5)

    if modelo and st.get("modelo_activo") != modelo:
        st = vision.seleccionar_modelo(modelo).get("vision", {})
        time.sleep(1.5)

    if exigir_calibracion and not st.get("calibracion_homografia", {}).get("valida"):
        raise RuntimeError("La mesa no esta calibrada. Ejecuta 'Calibrar ArUco' en /vision.")

    return vision


def conectar_celda(modelo="yolov8s-worldv2-reciclaje.pt", exigir_calibracion=True):
    robot = conectar_robot()
    try:
        vision = conectar_vision(modelo=modelo, exigir_calibracion=exigir_calibracion)
    except Exception:
        robot.disconnect()
        raise
    return robot, vision


if __name__ == "__main__":
    robot = None
    try:
        robot, vision = conectar_celda(exigir_calibracion=False)
        st_robot = robot.get_status().get("data", {})
        st_vis = vision.obtener_estado().get("vision", {})
        print(f"Robot OK | Modo: {st_robot.get('mode')} | Motores: {st_robot.get('motors')}")
        print(f"Joints: {robot.get_joints().get('data')}")
        print(
            f"Vision OK | Modelo: {st_vis.get('modelo_activo')} | "
            f"Calibrada: {st_vis.get('calibracion_homografia', {}).get('valida')}"
        )
    except (IRC5ClientError, Exception) as e:
        print("Error de conexion:", e)
    finally:
        if robot is not None:
            robot.disconnect()
