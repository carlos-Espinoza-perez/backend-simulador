import json
import os
import urllib.request

from abb_irc5 import IRC5ClientError, RobotClient
from robot_connection.safety_validator import SafetyValidationError, SafetyValidator

HOST = "127.0.0.1"
PORT = 5001
MODO = "SIMULATED"
VEL = 50.0
ZONA = "z10"

DI = ["di_pieza_presente", "di_robot_listo", "di_pinza_abierta", "di_pinza_cerrada"]
DO = ["do_valvula_aire", "do_pinza_actuar", "do_indicador_verde", "do_indicador_rojo"]

RUTA = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [10.0, 0.0, 0.0, 0.0, 20.0, 0.0],
    [10.0, 10.0, -10.0, 0.0, 25.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]


def _get_json(url):
    with urllib.request.urlopen(url, timeout=1.5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def conectar():
    host, port, modo = HOST, PORT, MODO
    proxy = os.environ.get("IRC5_BACKEND_PROXY", "").strip()

    # Reutiliza el socket del panel web si ya esta conectado para no abrir otro enlace TCP
    if proxy:
        try:
            st = _get_json(f"{proxy}/api/connection/status")
            if st.get("is_connected"):
                host = st.get("host", host)
                port = int(st.get("port", port))
                modo = st.get("mode", modo)
        except Exception:
            pass

    robot = RobotClient(host=host, port=port, timeout=3.0, mode=modo)
    di_ok = set(SafetyValidator.DEFAULT_ALLOWED_DI) | set(DI)
    do_ok = set(SafetyValidator.DEFAULT_ALLOWED_DO) | set(DO)
    if proxy:
        try:
            for s in _get_json(f"{proxy}/api/virtual_io/signals").get("signals", []):
                (di_ok if s.get("type") == "DI" else do_ok).add(s["name"])
        except Exception:
            pass

    robot.sync_validator_signals(allowed_di=di_ok, allowed_do=do_ok)
    if modo == "CONNECTED_PHYSICAL":
        robot.arm_physical_writes()

    res = robot.connect()
    if not res.get("success"):
        raise RuntimeError(res.get("error", "No se pudo conectar"))
    return robot


def main():
    robot = conectar()
    try:
        print("PING:", robot.ping().get("data"))
        estado = robot.get_status().get("data")
        print("Estado:", estado)

        for sig in DI:
            try:
                print(f"DI {sig} = {robot.get_di(sig).get('data')}")
            except (IRC5ClientError, SafetyValidationError) as e:
                print(f"DI {sig} -> {e}")

        for sig in DO:
            try:
                print(f"DO {sig} = {robot.get_do(sig).get('data')}")
            except (IRC5ClientError, SafetyValidationError) as e:
                print(f"DO {sig} -> {e}")

        if isinstance(estado, dict) and estado.get("ready_to_move") is False:
            print("Bloqueado:", estado.get("blockers"))
            return

        res = robot.move_path(RUTA, speed=VEL, zone=ZONA, physical_confirmed=True)
        print("Ruta:", res.get("data"))
        print("Joints:", robot.get_joints().get("data"))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
