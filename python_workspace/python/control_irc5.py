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


def _get_json(url):
    with urllib.request.urlopen(url, timeout=1.5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def conectar():
    host, port, modo = HOST, PORT, MODO
    proxy = os.environ.get("IRC5_BACKEND_PROXY", "").strip()

    # Si el panel web ya tiene el socket abierto, usamos el mismo host/puerto para ir por proxy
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


def ver_di(robot):
    valores = {}
    for sig in DI:
        try:
            val = robot.get_di(sig).get("data")
            valores[sig] = val
            print(f"DI {sig} = {val}")
        except (IRC5ClientError, SafetyValidationError) as e:
            print(f"DI {sig} -> {e}")
    return valores


def ver_do(robot):
    valores = {}
    for sig in DO:
        try:
            val = robot.get_do(sig).get("data")
            valores[sig] = val
            print(f"DO {sig} = {val}")
        except (IRC5ClientError, SafetyValidationError) as e:
            print(f"DO {sig} -> {e}")
    return valores


def cambiar_do(robot, nombre, valor):
    try:
        res = robot.set_do(nombre, int(valor), physical_confirmed=True)
        leido = robot.get_do(nombre).get("data")
        print(f"DO {nombre} := {res.get('data')} (leido={leido})")
        return leido
    except (IRC5ClientError, SafetyValidationError) as e:
        print(f"DO {nombre} -> {e}")
        return None


def mover(robot, q, vel=50.0):
    res = robot.move_joints(q, speed=vel, physical_confirmed=True)
    print(f"Movimiento -> {res.get('data')}")
    return res


def mover_ruta(robot, puntos, vel=50.0, zona="z10"):
    res = robot.move_path(puntos, speed=vel, zone=zona, physical_confirmed=True)
    print(f"Ruta -> {res.get('data')}")
    return res


def consola(robot):
    print("Comandos: estado | di | do | set <do_nombre> <0|1> | mover <q1..q6> | ruta | home | salir")
    while True:
        try:
            linea = input("irc5> ").strip()
        except EOFError:
            break
        if not linea:
            continue
        partes = linea.split()
        cmd = partes[0].lower()

        try:
            if cmd in ("salir", "exit", "q"):
                break
            elif cmd == "estado":
                print(robot.get_status().get("data"))
            elif cmd == "di":
                ver_di(robot)
            elif cmd == "do":
                ver_do(robot)
            elif cmd == "set" and len(partes) == 3:
                cambiar_do(robot, partes[1], int(partes[2]))
            elif cmd == "home":
                print(robot.move_preset("HOME", speed=50.0, physical_confirmed=True).get("data"))
            elif cmd == "mover" and len(partes) == 7:
                q = [float(x) for x in partes[1:7]]
                mover(robot, q)
            elif cmd == "ruta":
                mover_ruta(robot, [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0, 0.0, 20.0, 0.0],
                    [10.0, 10.0, -10.0, 0.0, 25.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ])
            else:
                print("Uso: estado | di | do | set <do_nombre> <0|1> | mover <q1..q6> | home | salir")
        except (IRC5ClientError, SafetyValidationError, ValueError) as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    robot = conectar()
    try:
        if sys.stdin.isatty():
            consola(robot)
        else:
            ver_di(robot)
            antes = ver_do(robot)
            objetivo = "do_indicador_verde"
            nuevo = 0 if antes.get(objetivo) == 1 else 1
            if cambiar_do(robot, objetivo, nuevo) is not None:
                cambiar_do(robot, objetivo, 1 if nuevo == 0 else 0)
    finally:
        robot.disconnect()
