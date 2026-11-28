import json
import os
import sys
import urllib.request

from abb_irc5 import IRC5ClientError, RobotClient
from robot_connection.safety_validator import SafetyValidationError, SafetyValidator

HOST = "127.0.0.1"
PORT = 5001
MODO = "SIMULATED"

DI = ["di_pieza_presente", "di_robot_listo", "di_pinza_abierta", "di_pinza_cerrada"]
DO = ["do_valvula_aire", "do_pinza_actuar", "do_indicador_verde", "do_indicador_rojo"]
DO_PRUEBA = "do_indicador_verde"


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
    do_ok = set(SafetyValidator.DEFAULT_ALLOWED_DO) | set(DO) | {DO_PRUEBA}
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


def leer_di(robot):
    valores = {}
    for sig in DI:
        try:
            val = robot.get_di(sig).get("data")
            valores[sig] = val
            print(f"DI {sig} = {val}")
        except (IRC5ClientError, SafetyValidationError) as e:
            print(f"DI {sig} -> {e}")
    return valores


def leer_do(robot):
    valores = {}
    for sig in DO:
        try:
            val = robot.get_do(sig).get("data")
            valores[sig] = val
            print(f"DO {sig} = {val}")
        except (IRC5ClientError, SafetyValidationError) as e:
            print(f"DO {sig} -> {e}")
    return valores


def modificar_do(robot, nombre, valor):
    try:
        res = robot.set_do(nombre, int(valor), physical_confirmed=True)
        leido = robot.get_do(nombre).get("data")
        print(f"DO {nombre} := {res.get('data')} (leido={leido})")
        return leido
    except (IRC5ClientError, SafetyValidationError) as e:
        print(f"DO {nombre} -> {e}")
        return None


def consola(robot):
    print("Comandos: di | do | set <do_nombre> <0|1> | salir")
    while True:
        try:
            linea = input("io> ").strip()
        except EOFError:
            break
        if not linea:
            continue
        partes = linea.split()
        cmd = partes[0].lower()

        if cmd in ("salir", "exit", "q"):
            break
        elif cmd == "di":
            leer_di(robot)
        elif cmd == "do":
            leer_do(robot)
        elif cmd == "set" and len(partes) == 3:
            try:
                modificar_do(robot, partes[1], int(partes[2]))
            except ValueError:
                print("El valor debe ser 0 o 1")
        else:
            print("Uso: di | do | set <do_nombre> <0|1> | salir")


if __name__ == "__main__":
    robot = conectar()
    try:
        if sys.stdin.isatty():
            consola(robot)
        else:
            leer_di(robot)
            antes = leer_do(robot)
            nuevo = 0 if antes.get(DO_PRUEBA) == 1 else 1
            if modificar_do(robot, DO_PRUEBA, nuevo) is not None:
                modificar_do(robot, DO_PRUEBA, 1 if nuevo == 0 else 0)
    finally:
        robot.disconnect()
