import math
import statistics
import time

from cinematica_inversa import solve_ik_from_robtarget
from especificaciones_robot import ROBOTS

_LIMITES_IRB140 = ROBOTS["ABB_IRB_140"]["limites_articulares"]

# Referencia desde la base del IRB 140 (pedestal Z_mundo=650 mm, mesa Z_mundo=772 mm):
# ID:0 (arriba-izq) e ID:1 (arriba-der) van sobre la orilla de la mesa en X_robot=300 mm.
# Con ROTACION_MESA_DEG = -90: +Y_mesa avanza hacia +X_robot y +X_mesa va hacia -Y_robot.
DISTANCIA_ROBOT_MESA_MM = 300.0
ANCHO_HOJA_MM = 245.0
Z_MESA_MM = 122.0
ORIGEN_MESA_ROBOT_MM = (DISTANCIA_ROBOT_MESA_MM, ANCHO_HOJA_MM * 0.5, Z_MESA_MM)
ROTACION_MESA_DEG = -90.0

Z_SEGURA_MM = 160.0
Z_AGARRE_MM = 35.0
Z_DEPOSITO_MM = 45.0

CLASE_A_ZONA = {
    "Plastico": "plastico",
    "Metal": "metal",
    "Carton": "carton",
    "Otros": "otros",
}


def mesa_a_robot(x_mm, y_mm, z_mm=Z_AGARRE_MM, origen=ORIGEN_MESA_ROBOT_MM, rot_deg=ROTACION_MESA_DEG):
    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    xr = origen[0] + x_mm * c - y_mm * s
    yr = origen[1] + x_mm * s + y_mm * c
    zr = origen[2] + z_mm
    return [round(xr, 2), round(yr, 2), round(zr, 2)]


def _punto_en_poligono(x, y, poligono):
    dentro = False
    n = len(poligono)
    j = n - 1
    for i in range(n):
        xi, yi = poligono[i]
        xj, yj = poligono[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            dentro = not dentro
        j = i
    return dentro


def _origen_desde_respuesta(res):
    mesa = (res or {}).get("mesa_robot_mm") or {}
    dims = (res or {}).get("dimensiones_mm") or {}
    dist_x = float(mesa.get("distancia_x_mm", DISTANCIA_ROBOT_MESA_MM))
    desfase_y = float(mesa.get("desfase_y_mm", 0.0))
    altura_z = float(mesa.get("altura_z_mm", Z_MESA_MM))
    ancho_hoja = float(dims.get("ancho", ANCHO_HOJA_MM))
    return (dist_x, ancho_hoja * 0.5 + desfase_y, altura_z)


def obtener_depositos_robot(vision):
    res = vision.obtener_zonas()
    zonas = res.get("zonas", [])
    origen = _origen_desde_respuesta(res)
    depositos = {}
    area_clasif = None
    for z in zonas:
        zid = z.get("id", "").lower()
        if zid == "clasificacion":
            area_clasif = z.get("poligono_mm")
        elif zid in ("plastico", "metal", "carton", "otros") and z.get("centro_mm"):
            cx, cy = z["centro_mm"]
            depositos[zid] = {
                "id": zid,
                "nombre": z.get("nombre", zid),
                "centro_mm": [cx, cy],
                "poligono_mm": z.get("poligono_mm"),
                "origen_mesa_mm": list(origen),
                "robot_mm": mesa_a_robot(cx, cy, Z_DEPOSITO_MM, origen=origen),
            }
    return depositos, area_clasif


def obtener_piezas_en_area(vision, min_conf=0.25):
    res_zonas = vision.obtener_zonas()
    origen = _origen_desde_respuesta(res_zonas)
    area_clasif = next(
        (z.get("poligono_mm") for z in res_zonas.get("zonas", []) if z.get("id", "").lower() == "clasificacion"),
        None,
    )
    detecciones = vision.obtener_detecciones().get("detecciones", [])
    piezas = []

    for d in detecciones:
        centro = d.get("centro_mm")
        if not centro:
            continue
        clase = d.get("clase", "Otros")
        conf = float(d.get("confianza", 0.0))
        if clase != "Otros" and conf < min_conf:
            continue

        mx, my = float(centro[0]), float(centro[1])
        if area_clasif and len(area_clasif) >= 3:
            if not _punto_en_poligono(mx, my, area_clasif):
                continue

        ang_mesa = float(d.get("angulo_mesa_deg") or 0.0)
        ang_robot = ang_mesa + ROTACION_MESA_DEG
        while ang_robot > 90.0:
            ang_robot -= 180.0
        while ang_robot <= -90.0:
            ang_robot += 180.0

        piezas.append({
            "clase": clase,
            "zona_destino": CLASE_A_ZONA.get(clase, "otros"),
            "confianza": conf,
            "mesa_mm": [mx, my],
            "tamano_mm": d.get("tamano_mm"),
            "radio_mm": d.get("radio_mm"),
            "angulo_mesa_deg": round(ang_mesa, 1),
            "angulo_robot_deg": round(ang_robot, 1),
            "origen_mesa_mm": list(origen),
            "robot_aprox_mm": mesa_a_robot(mx, my, Z_SEGURA_MM, origen=origen),
            "robot_agarre_mm": mesa_a_robot(mx, my, Z_AGARRE_MM, origen=origen),
        })

    piezas.sort(key=lambda p: (
        1 if p["clase"] == "Otros" else 0,
        -p["confianza"],
        p["mesa_mm"][0] ** 2 + p["mesa_mm"][1] ** 2,
    ))
    return piezas


def obtener_piezas_estables(vision, muestras=5, intervalo_s=0.15, min_votos=3, min_conf=0.35):
    grupos = []
    for i in range(muestras):
        for p in obtener_piezas_en_area(vision, min_conf=min_conf):
            mx, my = p["mesa_mm"]
            destino = None
            for g in grupos:
                gx = statistics.median(item["mesa_mm"][0] for item in g)
                gy = statistics.median(item["mesa_mm"][1] for item in g)
                if math.hypot(mx - gx, my - gy) <= 25.0:
                    destino = g
                    break
            if destino is None:
                grupos.append([p])
            else:
                destino.append(p)
        if i + 1 < muestras:
            time.sleep(intervalo_s)

    estables = []
    for g in grupos:
        if len(g) < min_votos:
            continue
        mx = round(statistics.median(item["mesa_mm"][0] for item in g), 2)
        my = round(statistics.median(item["mesa_mm"][1] for item in g), 2)

        radios = [item["radio_mm"] for item in g if item.get("radio_mm") is not None]
        radio_mm = round(statistics.median(radios), 1) if radios else None
        tamanos = [item["tamano_mm"] for item in g if item.get("tamano_mm")]
        tamano_mm = (
            [
                round(statistics.median(t[0] for t in tamanos), 1),
                round(statistics.median(t[1] for t in tamanos), 1),
            ]
            if tamanos else None
        )

        # Doble angulo para promediar simetria de 180 deg sin saltos en +-90 deg
        sx = sum(math.cos(2.0 * math.radians(item.get("angulo_mesa_deg", 0.0))) for item in g)
        sy = sum(math.sin(2.0 * math.radians(item.get("angulo_mesa_deg", 0.0))) for item in g)
        ang_mesa = 0.5 * math.degrees(math.atan2(sy, sx))
        ang_robot = ang_mesa + ROTACION_MESA_DEG
        while ang_robot > 90.0:
            ang_robot -= 180.0
        while ang_robot <= -90.0:
            ang_robot += 180.0

        votos_yolo = {}
        for item in g:
            c = item["clase"]
            if c != "Otros":
                votos_yolo.setdefault(c, []).append(item["confianza"])

        clase = "Otros"
        conf = 1.0
        if votos_yolo:
            ganadora, confs = max(votos_yolo.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
            if len(confs) >= 2:
                clase = ganadora
                conf = round(sum(confs) / len(confs), 3)

        estables.append({
            "clase": clase,
            "zona_destino": CLASE_A_ZONA.get(clase, "otros"),
            "confianza": conf,
            "mesa_mm": [mx, my],
            "tamano_mm": tamano_mm,
            "radio_mm": radio_mm,
            "angulo_mesa_deg": round(ang_mesa, 1),
            "angulo_robot_deg": round(ang_robot, 1),
            "origen_mesa_mm": list(g[0].get("origen_mesa_mm") or ORIGEN_MESA_ROBOT_MM),
            "robot_aprox_mm": mesa_a_robot(mx, my, Z_SEGURA_MM, origen=tuple(g[0].get("origen_mesa_mm") or ORIGEN_MESA_ROBOT_MM)),
            "robot_agarre_mm": mesa_a_robot(mx, my, Z_AGARRE_MM, origen=tuple(g[0].get("origen_mesa_mm") or ORIGEN_MESA_ROBOT_MM)),
        })

    estables.sort(key=lambda p: (
        1 if p["clase"] == "Otros" else 0,
        -p["confianza"],
        p["mesa_mm"][0] ** 2 + p["mesa_mm"][1] ** 2,
    ))
    return estables


def _dist_2d(a, b):
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def _punto_bilineal(poligono, u, v):
    p0, p1, p2, p3 = poligono[0], poligono[1], poligono[2], poligono[3]
    x = (
        (1.0 - u) * (1.0 - v) * p0[0]
        + u * (1.0 - v) * p1[0]
        + u * v * p2[0]
        + (1.0 - u) * v * p3[0]
    )
    y = (
        (1.0 - u) * (1.0 - v) * p0[1]
        + u * (1.0 - v) * p1[1]
        + u * v * p2[1]
        + (1.0 - u) * v * p3[1]
    )
    return round(float(x), 2), round(float(y), 2)


def _es_alcanzable_ik(pos_tcp_mm):
    # Hombro IRB 140 en (70, 0, 352) mm; brida = z_tcp + 150 mm; limite fisico IK = 740 mm
    xr, yr, zt = pos_tcp_mm
    d_hombro = math.sqrt(max(math.hypot(xr, yr) - 70.0, 0.0) ** 2 + (zt + 150.0 - 352.0) ** 2)
    if d_hombro > 725.0:
        return False
    res = solve_ik_from_robtarget([xr, yr, zt + 150.0], [0.0, 1.0, 0.0, 0.0], _LIMITES_IRB140, robot_id="ABB_IRB_140")
    return bool(res.get("success"))


def asignar_punto_deposito(deposito, pieza, ocupados, margen_extra_mm=12.0):
    r_pieza = max(18.0, min(60.0, float(pieza.get("radio_mm") or 28.0)))
    origen = tuple(deposito.get("origen_mesa_mm") or ORIGEN_MESA_ROBOT_MM)
    pol = deposito.get("poligono_mm") or []
    candidatos = []

    if len(pol) == 4:
        ancho_mm = 0.5 * (_dist_2d(pol[0], pol[1]) + _dist_2d(pol[3], pol[2]))
        alto_mm = 0.5 * (_dist_2d(pol[0], pol[3]) + _dist_2d(pol[1], pol[2]))
        margen = min(max(22.0, r_pieza), min(ancho_mm, alto_mm) * 0.42)
        paso = max(55.0, r_pieza * 2.0 + margen_extra_mm)
        cols = max(1, int((ancho_mm - 2.0 * margen) // paso) + 1)
        filas = max(1, int((alto_mm - 2.0 * margen) // paso) + 1)
        u_min = margen / max(ancho_mm, 1.0)
        v_min = margen / max(alto_mm, 1.0)
        us = [0.5] if cols == 1 else [u_min + c * (1.0 - 2.0 * u_min) / (cols - 1) for c in range(cols)]
        vs = [0.5] if filas == 1 else [v_min + f * (1.0 - 2.0 * v_min) / (filas - 1) for f in range(filas)]
        for v in vs:
            for u in us:
                mx, my = _punto_bilineal(pol, u, v)
                r_pt = mesa_a_robot(mx, my, Z_DEPOSITO_MM, origen=origen)
                r_aprox = [r_pt[0], r_pt[1], max(r_pt[2] + 60.0, origen[2] + Z_SEGURA_MM)]
                alcanzable = _es_alcanzable_ik(r_pt) and _es_alcanzable_ik(r_aprox)
                dist_base = math.hypot(r_pt[0], r_pt[1])
                candidatos.append((mx, my, r_pt, alcanzable, dist_base))
    else:
        cx, cy = deposito["centro_mm"]
        for k in range(8):
            ang = k * (math.pi / 4.0)
            rad_off = 0.0 if k == 0 else (r_pieza * 2.0 + margen_extra_mm)
            mx = round(cx + rad_off * math.cos(ang), 2)
            my = round(cy + rad_off * math.sin(ang), 2)
            r_pt = mesa_a_robot(mx, my, Z_DEPOSITO_MM, origen=origen)
            r_aprox = [r_pt[0], r_pt[1], max(r_pt[2] + 60.0, origen[2] + Z_SEGURA_MM)]
            alcanzable = _es_alcanzable_ik(r_pt) and _es_alcanzable_ik(r_aprox)
            dist_base = math.hypot(r_pt[0], r_pt[1])
            candidatos.append((mx, my, r_pt, alcanzable, dist_base))

    candidatos.sort(key=lambda item: (0 if item[3] else 1, item[4]))

    elegido = None
    capa = 0
    for mx, my, _, alcanzable, _ in candidatos:
        if not alcanzable and any(c[3] for c in candidatos):
            continue
        choca = any(
            o.get("capa", 0) == 0
            and math.hypot(mx - o["mesa_mm"][0], my - o["mesa_mm"][1]) < (r_pieza + o["radio_mm"] + margen_extra_mm)
            for o in ocupados
        )
        if not choca:
            elegido = (mx, my)
            break

    if elegido is None:
        mejor = None
        for mx, my, _, alcanzable, dist_base in candidatos:
            if not alcanzable and any(c[3] for c in candidatos):
                continue
            encima = sum(
                1 for o in ocupados
                if math.hypot(mx - o["mesa_mm"][0], my - o["mesa_mm"][1]) < (r_pieza + o["radio_mm"])
            )
            if mejor is None or (encima, dist_base) < (mejor[0], mejor[1]):
                mejor = (encima, dist_base, mx, my)
        capa, _, mx, my = mejor
        elegido = (mx, my)

    z_drop = Z_DEPOSITO_MM + capa * 40.0
    deposito_slot = {
        **deposito,
        "mesa_slot_mm": [elegido[0], elegido[1]],
        "robot_mm": mesa_a_robot(elegido[0], elegido[1], z_drop, origen=origen),
        "slot_idx": len(ocupados) + 1,
        "capa": capa,
    }
    registro = {
        "mesa_mm": [elegido[0], elegido[1]],
        "radio_mm": r_pieza,
        "capa": capa,
    }
    return deposito_slot, registro


if __name__ == "__main__":
    from conexion import conectar_vision

    vision = conectar_vision(exigir_calibracion=True)
    depositos, area = obtener_depositos_robot(vision)
    piezas = obtener_piezas_en_area(vision)
    vision.proyectar_3d([
        {"id": i + 1, "clase": p["clase"], "posicion_mm": p["robot_agarre_mm"][:2]}
        for i, p in enumerate(piezas)
    ])
    print("Area clasificacion (mm):", area)
    print("Depositos:", depositos)
    print(f"Piezas en area ({len(piezas)}):", piezas)
