import json
import os
import urllib.request

from abb_irc5 import IRC5ClientError, RobotClient

HOST = "127.0.0.1"
PORT = 5001
MODO = "SIMULATED"
VEL = 50.0
ZONA = "z10"

PUNTOS = [
    [10.0, 0.0, 0.0, 0.0, 20.0, 0.0],
    [10.0, 10.0, -10.0, 0.0, 25.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]


def conectar():
    host, port, modo = HOST, PORT, MODO
    proxy = os.environ.get("IRC5_BACKEND_PROXY", "").strip()

    # Reutiliza el socket del panel web si ya esta conectado para no abrir otro enlace TCP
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

    robot = RobotClient(host=host, port=port, timeout=3.0, mode=modo)
    if modo == "CONNECTED_PHYSICAL":
        robot.arm_physical_writes()

    res = robot.connect()
    if not res.get("success"):
        raise RuntimeError(res.get("error", "No se pudo conectar"))
    return robot


def main():
    robot = conectar()
    try:
        estado = robot.get_status().get("data")
        if isinstance(estado, dict):
            print(f"Modo: {estado.get('mode')} | Motores: {estado.get('motors')} | Vel: {estado.get('speed_override')}%")
            if estado.get("ready_to_move") is False:
                print("Bloqueado:", estado.get("blockers"))
                return

        print("Joints iniciales:", robot.get_joints().get("data"))

        r_home = robot.move_preset("HOME", speed=VEL, physical_confirmed=True)
        print("HOME:", r_home.get("data"))

        r_mov = robot.move_joints([10.0, 0.0, 0.0, 0.0, 20.0, 0.0], speed=VEL, physical_confirmed=True)
        print("MoveJ:", r_mov.get("data"))

        r_ruta = robot.move_path(PUNTOS, speed=VEL, zone=ZONA, physical_confirmed=True)
        print("Ruta fluida:", r_ruta.get("data"))

        print("Joints finales:", robot.get_joints().get("data"))
    except IRC5ClientError as e:
        print("Error IRC5:", e)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
