import json
import os
import time
import urllib.request

from abb_irc5 import IRC5ClientError, RobotClient
from robot_connection.safety_validator import SafetyValidationError, SafetyValidator

HOST = "127.0.0.1"
PORT = 5001
MODO = "SIMULATED"

DO = ["DQ0", "DQ1", "DQ2"]

# Valores de salida: DQ0 siempre en 1; DQ1 y DQ2 configurables (0 o 1)
DQ0_VALOR = 1
DQ1_VALOR = 1
DQ2_VALOR = 0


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
    di_ok = set(SafetyValidator.DEFAULT_ALLOWED_DI)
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
        for sig, val in (("DQ0", 1), ("DQ2", DQ2_VALOR)):
            try:
                res_do = robot.set_do(sig, int(val), physical_confirmed=True)
                print(f"DO {sig} := {res_do.get('data')}")
            except (IRC5ClientError, SafetyValidationError) as e:
                print(f"DO {sig} -> {e}")

        dq1_val = DQ1_VALOR
        while True:
            try:
                res_do = robot.set_do("DQ1", dq1_val, physical_confirmed=True)
                print(f"DO DQ1 := {res_do.get('data')}")
            except (IRC5ClientError, SafetyValidationError) as e:
                print(f"DO DQ1 -> {e}")
            dq1_val = 0 if dq1_val else 1
            time.sleep(5)
    except KeyboardInterrupt:
        print("Ciclo detenido por el usuario.")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
