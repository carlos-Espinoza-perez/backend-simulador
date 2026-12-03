import json
import math
import os
import threading
import time
import urllib.request

import numpy as np
from abb_irc5 import IRC5ClientError
from cinematica_directa import cinematica_directa
from cinematica_inversa import solve_ik_from_robtarget
from especificaciones_robot import ROBOTS

from coordenadas import Z_SEGURA_MM
from io_wifi import confirmar_pieza_cerca, controlar_pinza

ROBOT_ID = "ABB_IRB_140"
LIMITES_IRB140 = ROBOTS[ROBOT_ID]["limites_articulares"]
TABLA_DH_IRB140 = ROBOTS[ROBOT_ID]["tabla_dh"]
# Cuaternión [w, x, y, z] para herramienta mirando verticalmente hacia -Z
QUAT_VERTICAL = [0.0, 1.0, 0.0, 0.0]
OFFSET_TCP_Z_MM = 150.0
VELOCIDAD_MAX = 100.0
VELOCIDAD_DEFECTO = 100.0

_q_cache = None


def _ejecutar_esperando_libre(fn, reintentos=120, espera_s=0.25):
    for _ in range(reintentos):
        try:
            return fn()
        except IRC5ClientError as e:
            if "ocupado" in str(e).lower():
                time.sleep(espera_s)
                continue
            raise
    return fn()


def _enviar_visor_3d(q):
    base = (os.environ.get("IRC5_BACKEND_PROXY") or "http://127.0.0.1:5000").rstrip("/")
    req = urllib.request.Request(
        f"{base}/api/robot/mover",
        data=json.dumps({"angulos": q, "solo_visual": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=0.6).close()
    except Exception:
        pass


def _interpolar_tramos_3d(qs, speed, evento_fin):
    # IRC5_TcpServer.mod mapea speed<=50 a v50 (50 mm/s) y speed>50 a v100 (100 mm/s)
    v_mm_s = 50.0 if float(speed) <= 50.0 else 100.0
    for idx in range(len(qs) - 1):
        q_ini, q_fin = qs[idx], qs[idx + 1]
        max_delta = max(abs(b - a) for a, b in zip(q_ini, q_fin))
        if max_delta < 0.2:
            _enviar_visor_3d(q_fin)
            continue
        T_ini, _ = cinematica_directa(q_ini, TABLA_DH_IRB140)
        T_fin, _ = cinematica_directa(q_fin, TABLA_DH_IRB140)
        dist_mm = float(np.linalg.norm(T_fin[:3, 3] - T_ini[:3, 3]))
        duracion_s = max(dist_mm / v_mm_s, max_delta / 180.0, 0.35)
        pasos = max(int(duracion_s / 0.12), 3)
        dt = duracion_s / pasos
        for i in range(1, pasos + 1):
            if evento_fin.is_set():
                break
            t = i / pasos
            q_step = [round(a + (b - a) * t, 3) for a, b in zip(q_ini, q_fin)]
            _enviar_visor_3d(q_step)
            time.sleep(dt)
    _enviar_visor_3d(qs[-1])


def _obtener_q_inicial(robot):
    global _q_cache
    if _q_cache is not None:
        return list(_q_cache)
    try:
        res = _ejecutar_esperando_libre(lambda: robot.get_joints(), reintentos=6, espera_s=0.15)
        data = res.get("data")
        if isinstance(data, list) and len(data) == 6:
            _q_cache = [float(v) for v in data]
            return list(_q_cache)
    except Exception:
        pass
    _q_cache = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return list(_q_cache)


def _ejecutar_movimiento(robot, qs_destino, speed, es_home=False, zone="z10"):
    global _q_cache
    speed = min(float(speed), VELOCIDAD_MAX)
    q_ini = _obtener_q_inicial(robot)
    resultado = {}
    evento_fin = threading.Event()

    def _run_irc5():
        try:
            if es_home:
                resultado["res"] = _ejecutar_esperando_libre(
                    lambda: robot.move_preset("HOME", speed=speed, physical_confirmed=True)
                )
            elif len(qs_destino) > 1:
                resultado["res"] = _ejecutar_esperando_libre(
                    lambda: robot.move_path(qs_destino, speed=speed, zone=zone, physical_confirmed=True)
                )
            else:
                resultado["res"] = _ejecutar_esperando_libre(
                    lambda: robot.move_joints(qs_destino[0], speed=speed, physical_confirmed=True)
                )
        except Exception as exc:
            resultado["err"] = exc
        finally:
            evento_fin.set()

    hilo = threading.Thread(target=_run_irc5, daemon=True)
    hilo.start()
    _interpolar_tramos_3d([q_ini] + qs_destino, speed, evento_fin)
    hilo.join()

    if "err" in resultado:
        raise resultado["err"]
    res = resultado.get("res", {})
    if not res.get("success"):
        raise RuntimeError(res.get("error", "Fallo en movimiento IRC5"))
    _q_cache = list(qs_destino[-1])
    return res


def quat_vertical_yaw(yaw_deg=0.0):
    # R_z(yaw) * R_x(180°): mantiene herramienta vertical (-Z) rotando solo el eje de la pinza
    half = math.radians(float(yaw_deg)) * 0.5
    return [0.0, round(math.cos(half), 6), round(math.sin(half), 6), 0.0]


def calcular_ik(pos_tcp_mm, quat=QUAT_VERTICAL):
    pos_brida = [pos_tcp_mm[0], pos_tcp_mm[1], pos_tcp_mm[2] + OFFSET_TCP_Z_MM]
    res = solve_ik_from_robtarget(pos_brida, quat, LIMITES_IRB140, robot_id=ROBOT_ID)
    if not res.get("success") or not res.get("joints"):
        raise RuntimeError(f"IK sin solucion para TCP {pos_tcp_mm} (brida {pos_brida}): {res.get('message')} ({res.get('error_detail')})")
    return [round(float(v), 3) for v in res["joints"]]


def mover_a_pose(robot, pos_mm, speed=VELOCIDAD_DEFECTO, quat=QUAT_VERTICAL):
    q = calcular_ik(pos_mm, quat)
    _ejecutar_movimiento(robot, [q], speed=speed)
    return q


def mover_ruta_aerea(robot, poses_mm, speed=VELOCIDAD_DEFECTO, zone="z10", quat=QUAT_VERTICAL):
    qs = [calcular_ik(p, quat) for p in poses_mm]
    _ejecutar_movimiento(robot, qs, speed=speed, zone=zone)
    return qs


def ir_a_home(robot, speed=VELOCIDAD_DEFECTO):
    _ejecutar_movimiento(robot, [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], speed=speed, es_home=True)


def recoger_y_depositar(robot, pieza, deposito, speed=VELOCIDAD_DEFECTO):
    aprox_pick = pieza["robot_aprox_mm"]
    pick = pieza["robot_agarre_mm"]
    drop = deposito["robot_mm"]
    aprox_drop = [drop[0], drop[1], max(drop[2] + 60.0, aprox_pick[2])]
    quat_pick = quat_vertical_yaw(pieza.get("angulo_robot_deg") or 0.0)
    quat_drop = QUAT_VERTICAL

    try:
        q_aprox_pick = calcular_ik(aprox_pick, quat_pick)
        q_pick = calcular_ik(pick, quat_pick)
        q_aprox_drop = calcular_ik(aprox_drop, quat_drop)
        q_drop = calcular_ik(drop, quat_drop)
    except RuntimeError as e:
        print(f"[ALERTA] Pieza o deposito fuera de alcance/limites, omitiendo: {e}")
        return False

    controlar_pinza(False)
    _ejecutar_movimiento(robot, [q_aprox_pick], speed=speed)

    if not confirmar_pieza_cerca():
        print("Confirmacion Wi-Fi negativa: no hay pieza cerca, abortando recogida.")
        return False

    _ejecutar_movimiento(robot, [q_pick], speed=min(speed, 75.0))
    controlar_pinza(True)
    time.sleep(0.30)

    # Sube con orientacion de agarre y gira q6 hacia 0° durante el traslado para alinear en el deposito
    _ejecutar_movimiento(robot, [q_aprox_pick, q_aprox_drop, q_drop], speed=speed, zone="z20")
    controlar_pinza(False)
    time.sleep(0.20)

    _ejecutar_movimiento(robot, [q_aprox_drop], speed=speed)
    return True


if __name__ == "__main__":
    print("Este archivo solo define funciones de movimiento. Abre la pestaña 'python/main.py' y presiona Run.")
