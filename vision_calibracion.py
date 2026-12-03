from collections import deque
import json
import os
import threading
import time
from datetime import datetime
import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request

from calibracion_coordenadas import (
    ESTADO_SIN_CALIBRAR,
    ESTADO_CONFIGURACION_INCOMPLETA,
    ESTADO_CALCULANDO,
    ESTADO_CALIBRACION_VIRTUAL_VALIDA,
    ESTADO_CALIBRACION_FISICA_PENDIENTE,
    ESTADO_CALIBRACION_FISICA_VALIDADA,
    ESTADO_CALIBRACION_INVALIDA,
    MODO_VIRTUAL,
    MODO_FISICA,
    obtener_geometria_defecto,
    calcular_esquinas_marcador_mm,
    reconstruir_cuadrilatero_mm,
    validar_geometria_placa,
    calcular_homografia_mesa,
    transformar_punto_a_mesa,
    transformar_punto_a_imagen,
)
from clasificador_celda import clasificador_celda

try:
    import gevent
    def _async_sleep(segundos):
        gevent.sleep(segundos)
except ImportError:
    def _async_sleep(segundos):
        time.sleep(segundos)

vision_bp = Blueprint("vision", __name__)

@vision_bp.after_request
def vision_bp_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, PATCH"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With, Accept, Origin"
    return response

DICCIONARIOS_ARUCO = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
}

IDS_PLACA_ESPERADOS = [0, 1, 2, 3]
VENTANA_HISTORIAL = 45
MESA_ROBOT_DEFECTO = {"distancia_x_mm": 300.0, "desfase_y_mm": 0.0, "altura_z_mm": 122.0}
ARCHIVO_CALIBRACION = os.path.join(os.path.dirname(__file__), "calibracion_vision.json")
MODELOS_VISION_DIR = os.path.join(os.path.dirname(__file__), "modelos_vision")
_DETECTORES_CACHE = {}
_MODELOS_YOLO_CACHE = {}

CRITERIO_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03)


def listar_modelos_vision():
    modelos = [
        {"id": "clasificador_celda_clip", "nombre": "Clasificador Celda (Fondo + CLIP)", "tipo": "clip"},
        {"id": "ninguno", "nombre": "Solo cámara (sin modelo)", "tipo": "ninguno"},
        {"id": "aruco", "nombre": "Marcadores ArUco (OpenCV)", "tipo": "aruco"},
    ]
    if os.path.isdir(MODELOS_VISION_DIR):
        for nombre in sorted(os.listdir(MODELOS_VISION_DIR)):
            if nombre.lower().endswith((".pt", ".onnx")):
                modelos.append({
                    "id": nombre,
                    "nombre": nombre,
                    "tipo": "yolo",
                    "ruta": os.path.join(MODELOS_VISION_DIR, nombre),
                })
    return modelos


def _obtener_modelo_yolo(ruta):
    if ruta not in _MODELOS_YOLO_CACHE:
        if "world" in os.path.basename(ruta).lower():
            from ultralytics import YOLOWorld
            modelo = YOLOWorld(ruta)
            modelo.set_classes([
                "cardboard box",
                "juice box",
                "milk carton",
                "paper cup",
                "notebook",
                "book",
                "cardboard tube",
                "plastic bottle",
                "plastic cup",
                "plastic cap",
                "ballpoint pen",
                "marker pen",
                "highlighter",
                "glue stick",
                "glue bottle",
                "plastic ruler",
                "plastic container",
                "plastic bag",
                "metal can",
                "soda can",
                "scissors",
                "keys",
                "stapler",
                "metal sharpener",
                "metal spoon",
                "coin",
                "eraser",
                "wooden pencil",
                "computer mouse",
                "smartphone",
                "eyeglasses",
                "watch",
                "headphones",
            ])
            _MODELOS_YOLO_CACHE[ruta] = modelo
        else:
            from ultralytics import YOLO
            _MODELOS_YOLO_CACHE[ruta] = YOLO(ruta)
    return _MODELOS_YOLO_CACHE[ruta]


_MAPEO_CLASES = {
    "cardboard box": "Carton",
    "juice box": "Carton",
    "milk carton": "Carton",
    "paper cup": "Carton",
    "notebook": "Carton",
    "book": "Carton",
    "cardboard tube": "Carton",
    "carton": "Carton",
    "cardboard": "Carton",
    "corrugated": "Carton",
    "paper": "Carton",
    "plastic bottle": "Plastico",
    "plastic cup": "Plastico",
    "plastic cap": "Plastico",
    "ballpoint pen": "Plastico",
    "marker pen": "Plastico",
    "highlighter": "Plastico",
    "glue stick": "Plastico",
    "glue bottle": "Plastico",
    "plastic ruler": "Plastico",
    "plastic container": "Plastico",
    "plastic bag": "Plastico",
    "plastico": "Plastico",
    "plastic": "Plastico",
    "pet": "Plastico",
    "bottle": "Plastico",
    "marker": "Plastico",
    "glue": "Plastico",
    "ruler": "Plastico",
    "metal can": "Metal",
    "soda can": "Metal",
    "scissors": "Metal",
    "keys": "Metal",
    "stapler": "Metal",
    "metal sharpener": "Metal",
    "metal spoon": "Metal",
    "coin": "Metal",
    "metal": "Metal",
    "aluminum": "Metal",
    "tin": "Metal",
    "lata": "Metal",
    "sharpener": "Metal",
    "spoon": "Metal",
    "eraser": "Otros",
    "wooden pencil": "Otros",
    "pencil": "Otros",
    "computer mouse": "Otros",
    "mouse": "Otros",
    "smartphone": "Otros",
    "eyeglasses": "Otros",
    "watch": "Otros",
    "headphones": "Otros",
}

_COLORES_CLASE_BGR = {
    "Carton": (0, 165, 255),
    "Plastico": (255, 200, 0),
    "Metal": (0, 220, 120),
    "Otros": (247, 85, 168),
}


def _normalizar_clase_material(nombre_raw):
    clave = str(nombre_raw).strip().lower()
    if clave in _MAPEO_CLASES:
        return _MAPEO_CLASES[clave]
    for k, destino in _MAPEO_CLASES.items():
        if k in clave:
            return destino
    return None


def _dibujar_detecciones_yolo(frame_bgr, detecciones):
    frame_anotado = frame_bgr.copy()
    for det in detecciones:
        x1, y1, x2, y2 = [int(v) for v in det["bbox_px"]]
        cx, cy = [int(v) for v in det["centro_px"]]
        etiqueta = det["clase"]
        conf = det["confianza"]
        texto = f"{etiqueta} {conf:.2f}"
        if "centro_mm" in det:
            mx, my = det["centro_mm"]
            ang_txt = f" {det['angulo_mesa_deg']:.0f}deg" if "angulo_mesa_deg" in det else ""
            texto += f" ({mx:.0f},{my:.0f}mm{ang_txt})"
        color = _COLORES_CLASE_BGR.get(etiqueta, (0, 220, 120))
        cv2.rectangle(frame_anotado, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame_anotado, (cx, cy), 4, color, -1)
        if "angulo_mesa_deg" in det:
            rad = np.deg2rad(float(det["angulo_mesa_deg"]))
            largo = max(14, int(min(x2 - x1, y2 - y1) * 0.4))
            dx, dy = int(np.cos(rad) * largo), int(np.sin(rad) * largo)
            cv2.line(frame_anotado, (cx - dx, cy - dy), (cx + dx, cy + dy), color, 2, cv2.LINE_AA)
        cv2.putText(
            frame_anotado,
            texto,
            (x1, max(y1 - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame_anotado


def _tamano_bbox_mm(x1, y1, x2, y2, calibracion):
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    p_izq = transformar_punto_a_mesa(x1, cy, calibracion)["punto_mesa_mm"]
    p_der = transformar_punto_a_mesa(x2, cy, calibracion)["punto_mesa_mm"]
    p_arr = transformar_punto_a_mesa(cx, y1, calibracion)["punto_mesa_mm"]
    p_aba = transformar_punto_a_mesa(cx, y2, calibracion)["punto_mesa_mm"]
    ancho_mm = float(np.hypot(p_der[0] - p_izq[0], p_der[1] - p_izq[1]))
    largo_mm = float(np.hypot(p_aba[0] - p_arr[0], p_aba[1] - p_arr[1]))
    radio_mm = float(np.clip(0.5 * np.sqrt(max(ancho_mm * largo_mm, 1.0)), 10.0, 75.0))
    return [round(ancho_mm, 1), round(largo_mm, 1)], round(radio_mm, 1)


def _angulo_rect_mesa_deg(pts_px, calibracion):
    pts_mm = [transformar_punto_a_mesa(float(p[0]), float(p[1]), calibracion)["punto_mesa_mm"] for p in pts_px]
    dx1, dy1 = pts_mm[1][0] - pts_mm[0][0], pts_mm[1][1] - pts_mm[0][1]
    dx2, dy2 = pts_mm[2][0] - pts_mm[1][0], pts_mm[2][1] - pts_mm[1][1]
    dx, dy = (dx1, dy1) if (dx1 * dx1 + dy1 * dy1) >= (dx2 * dx2 + dy2 * dy2) else (dx2, dy2)
    ang = float(np.degrees(np.arctan2(dy, dx)))
    while ang > 90.0:
        ang -= 180.0
    while ang <= -90.0:
        ang += 180.0
    return round(ang, 1)


def _angulo_roi_mesa_deg(frame_bgr, x1, y1, x2, y2, calibracion):
    h_img, w_img = frame_bgr.shape[:2]
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w_img, int(x2)), min(h_img, int(y2))
    if ix2 - ix1 < 12 or iy2 - iy1 < 12:
        return 0.0
    roi = frame_bgr[iy1:iy2, ix1:ix2]
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    mayor = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(mayor) < 150:
        return 0.0
    rect = cv2.minAreaRect(mayor)
    box = cv2.boxPoints(rect) + np.array([ix1, iy1], dtype=np.float32)
    return _angulo_rect_mesa_deg(box, calibracion)


def _ejecutar_yolo(frame_bgr, ruta_modelo, calibracion=None):
    modelo = _obtener_modelo_yolo(ruta_modelo)
    resultados = modelo(
        frame_bgr,
        verbose=False,
        conf=0.36,
        iou=0.45,
        agnostic_nms=True,
        imgsz=480,
    )
    detecciones = []
    cal_valida = bool(calibracion and calibracion.get("valida") and calibracion.get("homografia_px_a_mm"))

    for res in resultados:
        nombres = res.names or {}
        for box in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            etiqueta_raw = str(nombres.get(cls_id, cls_id))
            etiqueta = _normalizar_clase_material(etiqueta_raw)
            if etiqueta is None:
                continue

            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            det = {
                "clase": etiqueta,
                "clase_original": etiqueta_raw,
                "confianza": round(conf, 3),
                "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "centro_px": [round(cx, 1), round(cy, 1)],
            }
            if cal_valida:
                try:
                    res_mm = transformar_punto_a_mesa(cx, cy, calibracion)
                    det["centro_mm"] = res_mm["punto_mesa_mm"]
                    tamano_mm, radio_mm = _tamano_bbox_mm(x1, y1, x2, y2, calibracion)
                    det["tamano_mm"] = tamano_mm
                    det["radio_mm"] = radio_mm
                    det["angulo_mesa_deg"] = _angulo_roi_mesa_deg(frame_bgr, x1, y1, x2, y2, calibracion)
                except Exception:
                    pass
            detecciones.append(det)

    return _dibujar_detecciones_yolo(frame_bgr, detecciones), detecciones


def _detectar_otros_en_area(frame_bgr, detecciones_yolo, geometria, calibracion):
    if not calibracion or not calibracion.get("valida") or not geometria:
        return []
    dims = geometria.get("dimensiones_mm") or {}
    ancho_mm = float(dims.get("ancho", 0.0))
    alto_mm = float(dims.get("alto", 0.0))
    if ancho_mm <= 0.0 or alto_mm <= 0.0:
        return []

    zonas_geo = geometria.get("zonas_preparacion") or []
    zona_clasif = next((z for z in zonas_geo if z.get("id") == "clasificacion" and len(z.get("poligono_mm") or []) >= 3), None)
    if zona_clasif is not None:
        pol = zona_clasif["poligono_mm"]
        cx_p = sum(float(p[0]) for p in pol) / len(pol)
        cy_p = sum(float(p[1]) for p in pol) / len(pol)
        esquinas_mm = [[cx_p + 0.96 * (float(p[0]) - cx_p), cy_p + 0.96 * (float(p[1]) - cy_p)] for p in pol]
    else:
        esquinas_mm = [[5.0, 5.0], [ancho_mm - 5.0, 5.0], [ancho_mm - 5.0, alto_mm - 5.0], [5.0, alto_mm - 5.0]]
    pts_area = []
    for pt in esquinas_mm:
        try:
            pts_area.append(transformar_punto_a_imagen(pt[0], pt[1], calibracion)["punto_px"])
        except Exception:
            return []

    h_img, w_img = frame_bgr.shape[:2]
    mask = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(pts_area, dtype=np.int32).reshape((-1, 1, 2))], 255)

    # Excluye marcadores ArUco y sus etiquetas impresas debajo
    marcadores = geometria.get("marcadores") or []
    for m in marcadores:
        mcx, mcy = m.get("centro_mm", [0.0, 0.0])
        half = float(m.get("tamano_mm", 45.0)) * 0.5 + 8.0
        rect_mm = [
            [mcx - half, mcy - half],
            [mcx + half, mcy - half],
            [mcx + half, mcy + half + 10.0],
            [mcx - half, mcy + half + 10.0],
        ]
        pts_m = []
        for pt in rect_mm:
            try:
                pts_m.append(transformar_punto_a_imagen(pt[0], pt[1], calibracion)["punto_px"])
            except Exception:
                pts_m = []
                break
        if len(pts_m) == 4:
            cv2.fillPoly(mask, [np.asarray(pts_m, dtype=np.int32).reshape((-1, 1, 2))], 0)

    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    th_oscura = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 45, 14)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Umbral alto de saturacion para ignorar el tinte de iluminacion sobre el papel blanco
    th_color = cv2.inRange(hsv[:, :, 1], 75, 255)
    th = cv2.bitwise_or(th_oscura, th_color)
    th = cv2.bitwise_and(th, mask)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    area_mask = max(int(cv2.countNonZero(mask)), 1)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cajas = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 350 or area > area_mask * 0.65:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        cajas.append([x, y, x + bw, y + bh])

    # Fusiona fragmentos cercanos de un mismo objeto multicolor
    gap = 10
    fusionado = True
    while fusionado and len(cajas) > 1:
        fusionado = False
        nuevas = []
        usadas = [False] * len(cajas)
        for i in range(len(cajas)):
            if usadas[i]:
                continue
            ax1, ay1, ax2, ay2 = cajas[i]
            for j in range(i + 1, len(cajas)):
                if usadas[j]:
                    continue
                bx1, by1, bx2, by2 = cajas[j]
                if not (ax2 + gap < bx1 or bx2 + gap < ax1 or ay2 + gap < by1 or by2 + gap < ay1):
                    ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                    ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                    usadas[j] = True
                    fusionado = True
            usadas[i] = True
            nuevas.append([ax1, ay1, ax2, ay2])
        cajas = nuevas

    otros = []
    for x1, y1, x2, y2 in cajas:
        bw, bh = x2 - x1, y2 - y1
        if bw * bh > area_mask * 0.70:
            continue
        cx, cy = x1 + bw * 0.5, y1 + bh * 0.5

        cubierto = False
        for d in detecciones_yolo:
            bx1, by1, bx2, by2 = d["bbox_px"]
            if (bx1 - 15) <= cx <= (bx2 + 15) and (by1 - 15) <= cy <= (by2 + 15):
                cubierto = True
                break
        if cubierto:
            continue

        try:
            res_mm = transformar_punto_a_mesa(cx, cy, calibracion)
            mx, my = res_mm["punto_mesa_mm"]
            tamano_mm, radio_mm = _tamano_bbox_mm(float(x1), float(y1), float(x2), float(y2), calibracion)
            roi_th = th[int(y1):int(y2), int(x1):int(x2)]
            pts_nz = cv2.findNonZero(roi_th)
            if pts_nz is not None and len(pts_nz) >= 5:
                rect = cv2.minAreaRect(pts_nz)
                box = cv2.boxPoints(rect) + np.array([x1, y1], dtype=np.float32)
                angulo_mesa_deg = _angulo_rect_mesa_deg(box, calibracion)
            else:
                angulo_mesa_deg = 0.0
        except Exception:
            continue

        otros.append({
            "clase": "Otros",
            "clase_original": "no_reconocido",
            "confianza": 1.0,
            "bbox_px": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
            "centro_px": [round(float(cx), 1), round(float(cy), 1)],
            "centro_mm": [mx, my],
            "tamano_mm": tamano_mm,
            "radio_mm": radio_mm,
            "angulo_mesa_deg": angulo_mesa_deg,
        })

    return otros


def _hex_a_bgr(color_hex, defecto=(56, 189, 248)):
    if not isinstance(color_hex, str):
        return defecto
    h = color_hex.lstrip("#")
    if len(h) != 6:
        return defecto
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b, g, r)
    except ValueError:
        return defecto


def _dibujar_zonas_deposito(frame_bgr, geometria, calibracion=None):
    zonas = (geometria or {}).get("zonas_preparacion") or []
    if not zonas:
        return frame_bgr

    cal_valida = bool(calibracion and calibracion.get("valida") and calibracion.get("homografia_mm_a_px"))
    overlay = frame_bgr.copy()
    dibujo = False

    for z in zonas:
        pts_px = None
        if cal_valida and z.get("poligono_mm"):
            pts_tmp = []
            for pt in z["poligono_mm"]:
                try:
                    res = transformar_punto_a_imagen(float(pt[0]), float(pt[1]), calibracion)
                    pts_tmp.append(res["punto_px"])
                except Exception:
                    pts_tmp = []
                    break
            if len(pts_tmp) >= 3:
                pts_px = pts_tmp
        if pts_px is None and z.get("poligono_px") and len(z["poligono_px"]) >= 3:
            pts_px = z["poligono_px"]
        if not pts_px:
            continue

        arr = np.asarray(pts_px, dtype=np.int32).reshape((-1, 1, 2))
        color = _hex_a_bgr(z.get("color"))
        cv2.fillPoly(overlay, [arr], color)
        dibujo = True

    out = cv2.addWeighted(overlay, 0.16, frame_bgr, 0.84, 0) if dibujo else frame_bgr.copy()

    for z in zonas:
        pts_px = None
        if cal_valida and z.get("poligono_mm"):
            pts_tmp = []
            for pt in z["poligono_mm"]:
                try:
                    res = transformar_punto_a_imagen(float(pt[0]), float(pt[1]), calibracion)
                    pts_tmp.append(res["punto_px"])
                except Exception:
                    pts_tmp = []
                    break
            if len(pts_tmp) >= 3:
                pts_px = pts_tmp
        if pts_px is None and z.get("poligono_px") and len(z["poligono_px"]) >= 3:
            pts_px = z["poligono_px"]
        if not pts_px:
            continue

        arr = np.asarray(pts_px, dtype=np.int32).reshape((-1, 1, 2))
        color = _hex_a_bgr(z.get("color"))
        cv2.polylines(out, [arr], isClosed=True, color=color, thickness=2)

    leyenda = [
        (str(z.get("nombre") or z.get("id") or "Zona"), _hex_a_bgr(z.get("color")))
        for z in zonas
        if z.get("poligono_mm") or z.get("poligono_px")
    ]
    if leyenda:
        pad = 8
        row_h = 20
        box_w = 195
        box_h = pad * 2 + row_h * len(leyenda)
        bg = out.copy()
        cv2.rectangle(bg, (12, 12), (12 + box_w, 12 + box_h), (15, 23, 42), -1)
        out = cv2.addWeighted(bg, 0.72, out, 0.28, 0)
        cv2.rectangle(out, (12, 12), (12 + box_w, 12 + box_h), (71, 85, 105), 1)
        for idx, (nombre, color) in enumerate(leyenda):
            ry = 12 + pad + idx * row_h
            cv2.rectangle(out, (20, ry + 3), (32, ry + 15), color, -1)
            cv2.putText(out, nombre, (40, ry + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 245, 249), 1, cv2.LINE_AA)

    return out


def _obtener_detector(nombre_diccionario):
    if nombre_diccionario not in DICCIONARIOS_ARUCO:
        raise ValueError(f"Diccionario ArUco no soportado: {nombre_diccionario}")
    if nombre_diccionario not in _DETECTORES_CACHE:
        aruco_dict = cv2.aruco.getPredefinedDictionary(DICCIONARIOS_ARUCO[nombre_diccionario])
        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin = 5
        params.adaptiveThreshWinSizeMax = 29
        params.adaptiveThreshWinSizeStep = 12
        params.minMarkerPerimeterRate = 0.02
        _DETECTORES_CACHE[nombre_diccionario] = cv2.aruco.ArucoDetector(aruco_dict, params)
    return _DETECTORES_CACHE[nombre_diccionario]


def detectar_marcadores_aruco(frame_bgr, nombre_diccionario="DICT_4X4_50", devolver_metricas=False):
    t_inicio = time.perf_counter()
    detector = _obtener_detector(nombre_diccionario)
    gris_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris_full.shape[:2]

    escala_det = 0.5 if ancho >= 1280 else 1.0
    if escala_det < 1.0:
        gris_det = cv2.resize(
            gris_full,
            (int(ancho * escala_det), int(alto * escala_det)),
            interpolation=cv2.INTER_AREA,
        )
        corners_raw, ids, rechazados = detector.detectMarkers(gris_det)
        corners = []
        if ids is not None and len(ids) > 0:
            inv = 1.0 / escala_det
            for c in corners_raw:
                pts_full = (np.asarray(c, dtype=np.float32) * inv).reshape(-1, 1, 2)
                cv2.cornerSubPix(gris_full, pts_full, (5, 5), (-1, -1), CRITERIO_SUBPIX)
                corners.append(pts_full.reshape(1, 4, 2))
    else:
        corners, ids, rechazados = detector.detectMarkers(gris_full)

    frame_anotado = frame_bgr.copy()
    marcadores = []

    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(frame_anotado, corners, ids)

        for pts_marker, marker_id_arr in zip(corners, ids):
            marker_id = int(np.asarray(marker_id_arr).flat[0])
            pts = np.asarray(pts_marker).reshape(4, 2)
            esquinas = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]
            centro = [
                round(float(np.mean(pts[:, 0])), 2),
                round(float(np.mean(pts[:, 1])), 2),
            ]

            p0 = (int(pts[0][0]), int(pts[0][1]))
            cv2.circle(frame_anotado, p0, 6, (0, 165, 255), -1)
            cv2.putText(
                frame_anotado,
                f"ID:{marker_id} (E0)",
                (p0[0] + 8, p0[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            marcadores.append({
                "id": marker_id,
                "esquinas_px": esquinas,
                "centro_px": centro,
            })

        marcadores.sort(key=lambda m: m["id"])

    tiempo_ms = (time.perf_counter() - t_inicio) * 1000.0
    num_rechazados = len(rechazados) if rechazados is not None else 0

    if devolver_metricas:
        return marcadores, frame_anotado, tiempo_ms, num_rechazados
    return marcadores, frame_anotado


def calcular_homografia_y_escala(esquinas_px, ancho_mm, alto_mm, origen="manual_4_esquinas"):
    if not isinstance(esquinas_px, (list, tuple)) or len(esquinas_px) != 4:
        raise ValueError("Se requieren exactamente 4 esquinas en píxeles [[u1,v1], [u2,v2], [u3,v3], [u4,v4]].")

    pts_px = np.asarray(esquinas_px, dtype=np.float64)
    if pts_px.shape != (4, 2) or not np.all(np.isfinite(pts_px)):
        raise ValueError("Las coordenadas de las 4 esquinas deben ser pares numéricos válidos [u, v].")

    ancho_mm = float(ancho_mm)
    alto_mm = float(alto_mm)
    if ancho_mm <= 0 or alto_mm <= 0:
        raise ValueError("Las dimensiones físicas ancho_mm y alto_mm deben ser mayores a 0.")

    area_px = float(cv2.contourArea(pts_px.astype(np.float32)))
    if area_px < 100.0:
        raise ValueError("Las 4 esquinas seleccionadas son colineales o están demasiado juntas.")

    pts_mm = np.array(
        [
            [0.0, 0.0],
            [ancho_mm, 0.0],
            [ancho_mm, alto_mm],
            [0.0, alto_mm],
        ],
        dtype=np.float64,
    )

    H_px_a_mm, _ = cv2.findHomography(pts_px, pts_mm, method=0)
    if H_px_a_mm is None:
        raise ValueError("No se pudo calcular una homografía válida con los puntos indicados.")

    try:
        H_mm_a_px = np.linalg.inv(H_px_a_mm)
    except np.linalg.LinAlgError as exc:
        raise ValueError("La matriz de homografía calculada es singular (no invertible).") from exc

    pts_px_h = np.hstack([pts_px, np.ones((4, 1), dtype=np.float64)])
    proy_mm_h = (H_px_a_mm @ pts_px_h.T).T
    proy_mm = proy_mm_h[:, :2] / proy_mm_h[:, 2:3]
    err_mm = np.linalg.norm(proy_mm - pts_mm, axis=1)
    rms_mm = float(np.sqrt(np.mean(err_mm ** 2)))

    pts_mm_h = np.hstack([pts_mm, np.ones((4, 1), dtype=np.float64)])
    proy_px_h = (H_mm_a_px @ pts_mm_h.T).T
    proy_px = proy_px_h[:, :2] / proy_px_h[:, 2:3]
    err_px = np.linalg.norm(proy_px - pts_px, axis=1)
    rms_px = float(np.sqrt(np.mean(err_px ** 2)))

    lado_sup_px = float(np.linalg.norm(pts_px[1] - pts_px[0]))
    lado_der_px = float(np.linalg.norm(pts_px[2] - pts_px[1]))
    lado_inf_px = float(np.linalg.norm(pts_px[2] - pts_px[3]))
    lado_izq_px = float(np.linalg.norm(pts_px[3] - pts_px[0]))

    ancho_medio_px = max((lado_sup_px + lado_inf_px) * 0.5, 1e-6)
    alto_medio_px = max((lado_izq_px + lado_der_px) * 0.5, 1e-6)

    escala_x_mm_px = ancho_mm / ancho_medio_px
    escala_y_mm_px = alto_mm / alto_medio_px
    escala_media_mm_px = (escala_x_mm_px + escala_y_mm_px) * 0.5
    px_por_mm = 1.0 / max(escala_media_mm_px, 1e-9)

    ratio_perspectiva_h = round(max(lado_sup_px, lado_inf_px) / max(min(lado_sup_px, lado_inf_px), 1e-6), 3)
    ratio_perspectiva_v = round(max(lado_izq_px, lado_der_px) / max(min(lado_izq_px, lado_der_px), 1e-6), 3)

    return {
        "valida": True,
        "origen": origen,
        "esquinas_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts_px],
        "esquinas_mm": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts_mm],
        "dimensiones_mm": {
            "ancho": round(ancho_mm, 2),
            "alto": round(alto_mm, 2),
        },
        "lados_px": {
            "superior": round(lado_sup_px, 1),
            "derecho": round(lado_der_px, 1),
            "inferior": round(lado_inf_px, 1),
            "izquierdo": round(lado_izq_px, 1),
            "ancho_medio": round(ancho_medio_px, 1),
            "alto_medio": round(alto_medio_px, 1),
        },
        "escala": {
            "mm_por_px_x": round(escala_x_mm_px, 4),
            "mm_por_px_y": round(escala_y_mm_px, 4),
            "mm_por_px_media": round(escala_media_mm_px, 4),
            "px_por_mm_media": round(px_por_mm, 3),
            "relacion_perspectiva_h": ratio_perspectiva_h,
            "relacion_perspectiva_v": ratio_perspectiva_v,
        },
        "homografia_px_a_mm": [[round(float(v), 8) for v in fila] for fila in H_px_a_mm],
        "homografia_mm_a_px": [[round(float(v), 8) for v in fila] for fila in H_mm_a_px],
        "error_reproyeccion_px": round(rms_px, 4),
        "error_reproyeccion_mm": round(rms_mm, 4),
        "validacion_distancia": None,
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }


def transformar_puntos_px_a_mm(puntos_px, H_px_a_mm):
    pts = np.asarray(puntos_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Se requiere una lista de puntos [[u, v], ...].")
    H = np.asarray(H_px_a_mm, dtype=np.float64)
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    proy_h = (H @ pts_h.T).T
    proy = proy_h[:, :2] / proy_h[:, 2:3]
    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in proy]


def _dibujar_piezas_sinteticas(lienzo, bx0, by0, bx1, by1):
    w_placa = max(bx1 - bx0, 100)
    h_placa = max(by1 - by0, 100)

    cx_pet = int(round(bx0 + w_placa * 0.30))
    cy_pet = int(round(by0 + h_placa * 0.40))
    r_pet = max(16, int(round(min(w_placa, h_placa) * 0.055)))
    cv2.circle(lienzo, (cx_pet, cy_pet), r_pet, (215, 115, 25), -1, cv2.LINE_AA)
    cv2.circle(lienzo, (cx_pet, cy_pet), max(6, r_pet // 2), (235, 145, 55), 2, cv2.LINE_AA)

    cx_alu = int(round(bx0 + w_placa * 0.44))
    cy_alu = int(round(by0 + h_placa * 0.58))
    r_alu = max(18, int(round(min(w_placa, h_placa) * 0.062)))
    cv2.circle(lienzo, (cx_alu, cy_alu), r_alu, (132, 136, 140), -1, cv2.LINE_AA)
    cv2.circle(lienzo, (cx_alu, cy_alu), max(7, int(r_alu * 0.55)), (168, 172, 176), 3, cv2.LINE_AA)

    cx_car = float(bx0 + w_placa * 0.56)
    cy_car = float(by0 + h_placa * 0.43)
    w_car = max(32.0, w_placa * 0.11)
    h_car = max(22.0, h_placa * 0.075)
    box_car = cv2.boxPoints(((cx_car, cy_car), (w_car, h_car), 24.0))
    cv2.fillConvexPoly(lienzo, np.int32(box_car), (55, 118, 178), cv2.LINE_AA)


def generar_frame_sintetico(
    ancho=1280,
    alto=720,
    nombre_diccionario="DICT_4X4_50",
    ids_visibles=None,
    geometria=None,
    incluir_piezas=False,
):
    if ids_visibles is None:
        ids_visibles = IDS_PLACA_ESPERADOS

    aruco_dict = cv2.aruco.getPredefinedDictionary(DICCIONARIOS_ARUCO[nombre_diccionario])
    lienzo = np.full((alto, ancho, 3), (32, 38, 46), dtype=np.uint8)

    if geometria and isinstance(geometria, dict) and "dimensiones_mm" in geometria:
        ancho_mm = float(geometria["dimensiones_mm"]["ancho"])
        alto_mm = float(geometria["dimensiones_mm"]["alto"])
        escala = min((ancho * 0.72) / max(ancho_mm, 1.0), (alto * 0.72) / max(alto_mm, 1.0))
        offset_x = (ancho - ancho_mm * escala) / 2.0
        offset_y = (alto - alto_mm * escala) / 2.0
        bx0, by0 = int(round(offset_x)), int(round(offset_y))
        bx1, by1 = int(round(offset_x + ancho_mm * escala)), int(round(offset_y + alto_mm * escala))
        cv2.rectangle(lienzo, (bx0, by0), (bx1, by1), (215, 218, 222), -1)
        cv2.rectangle(lienzo, (bx0, by0), (bx1, by1), (90, 100, 110), 2)

        if incluir_piezas:
            _dibujar_piezas_sinteticas(lienzo, bx0, by0, bx1, by1)

        for m in geometria.get("marcadores", []):
            m_id = m.get("id")
            cx_mm, cy_mm = m.get("centro_mm", [0.0, 0.0])
            tam_mm = float(m.get("tamano_mm", 50.0))
            lado_px = max(16, int(round(tam_mm * escala)))
            cx_px = offset_x + cx_mm * escala
            cy_px = offset_y + cy_mm * escala
            x0 = int(round(cx_px - lado_px / 2.0))
            y0 = int(round(cy_px - lado_px / 2.0))

            if m_id not in ids_visibles:
                cv2.rectangle(lienzo, (x0, y0), (x0 + lado_px, y0 + lado_px), (160, 165, 170), 2)
                cv2.putText(
                    lienzo,
                    f"ID {m_id} OCULTO",
                    (x0 + 8, y0 + lado_px // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (100, 105, 110),
                    1,
                    cv2.LINE_AA,
                )
                continue

            img_marker = cv2.aruco.generateImageMarker(aruco_dict, m_id, lado_px)
            img_marker_bgr = cv2.cvtColor(img_marker, cv2.COLOR_GRAY2BGR)
            lienzo[y0:y0 + lado_px, x0:x0 + lado_px] = img_marker_bgr
    else:
        margen_x = int(ancho * 0.14)
        margen_y = int(alto * 0.14)
        cv2.rectangle(
            lienzo,
            (margen_x, margen_y),
            (ancho - margen_x, alto - margen_y),
            (215, 218, 222),
            -1,
        )
        cv2.rectangle(
            lienzo,
            (margen_x, margen_y),
            (ancho - margen_x, alto - margen_y),
            (90, 100, 110),
            2,
        )

        if incluir_piezas:
            _dibujar_piezas_sinteticas(lienzo, margen_x, margen_y, ancho - margen_x, alto - margen_y)

        lado_marker = min(ancho, alto) // 6
        pad = int(lado_marker * 0.25)

        posiciones_esquinas = {
            0: (margen_x + pad, margen_y + pad),
            1: (ancho - margen_x - pad - lado_marker, margen_y + pad),
            2: (ancho - margen_x - pad - lado_marker, alto - margen_y - pad - lado_marker),
            3: (margen_x + pad, alto - margen_y - pad - lado_marker),
        }

        for marker_id, (x0, y0) in posiciones_esquinas.items():
            if marker_id not in ids_visibles:
                cv2.rectangle(
                    lienzo,
                    (x0, y0),
                    (x0 + lado_marker, y0 + lado_marker),
                    (160, 165, 170),
                    2,
                )
                cv2.putText(
                    lienzo,
                    f"ID {marker_id} OCULTO",
                    (x0 + 10, y0 + lado_marker // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (100, 105, 110),
                    1,
                    cv2.LINE_AA,
                )
                continue

            img_marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, lado_marker)
            img_marker_bgr = cv2.cvtColor(img_marker, cv2.COLOR_GRAY2BGR)
            lienzo[y0:y0 + lado_marker, x0:x0 + lado_marker] = img_marker_bgr

    ORIGEN_H = np.float32([
        [0, 0],
        [ancho, 0],
        [ancho, alto],
        [0, alto],
    ])
    DESTINO_H = np.float32([
        [ancho * 0.03, alto * 0.04],
        [ancho * 0.97, alto * 0.02],
        [ancho * 0.99, alto * 0.97],
        [ancho * 0.01, alto * 0.95],
    ])
    M = cv2.getPerspectiveTransform(ORIGEN_H, DESTINO_H)
    escena = cv2.warpPerspective(
        lienzo,
        M,
        (ancho, alto),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(20, 24, 30),
    )

    return escena


def _esquinas_exteriores_aruco_px(mapa_detectados):
    faltan = [i for i in IDS_PLACA_ESPERADOS if i not in mapa_detectados]
    if faltan:
        raise ValueError(f"Para calibrar de exterior a exterior deben verse los 4 ArUcos. Faltan IDs: {faltan}")

    centros = []
    for i in IDS_PLACA_ESPERADOS:
        m = mapa_detectados[i]
        c = m.get("centro_px")
        if not c or len(c) != 2:
            esq = m.get("esquinas_px") or []
            c = [sum(p[0] for p in esq) / len(esq), sum(p[1] for p in esq) / len(esq)]
        centros.append(c)

    cx = sum(float(p[0]) for p in centros) / 4.0
    cy = sum(float(p[1]) for p in centros) / 4.0
    exteriores = []
    for i in IDS_PLACA_ESPERADOS:
        esq = mapa_detectados[i].get("esquinas_px") or []
        if len(esq) != 4:
            raise ValueError(f"Marcador ID {i} sin 4 esquinas detectadas.")
        ext = max(esq, key=lambda p: (float(p[0]) - cx) ** 2 + (float(p[1]) - cy) ** 2)
        exteriores.append([float(ext[0]), float(ext[1])])
    return exteriores


class GestorVision:
    def __init__(self):
        self._lock = threading.Lock()
        self._evento_despertar = threading.Event()
        self._evento_yolo = threading.Event()
        self._hilo = None
        self._hilo_yolo = None
        self._frame_pendiente_yolo = None
        self._ultimo_frame_bgr = None
        self._tiempo_yolo_ms = 0.0
        self._stream_id = 0

        self.activa = False
        self.fuente = "camara_fisica"
        self.indice_camara = 0
        self.diccionario = "DICT_4X4_50"
        self.modelo_activo = "clasificador_celda_clip"
        self.error_modelo = None
        self._detecciones_modelo = []
        self.resolucion = [1280, 720]
        self.autofocus = False
        self.marcadores_simulados = [0, 1, 2, 3]
        self.geometria_placa = self._cargar_geometria_disco()
        self._calibracion = self._cargar_calibracion_disco()

        self._reiniciar_acumuladores_diagnostico()
        frame_base = self._generar_frame_mensaje(
            f"Camara #{self.indice_camara} lista para iniciar",
            self.resolucion,
            color=(255, 200, 0),
        )
        ok_init, buf_init = cv2.imencode(".jpg", frame_base, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        bytes_base = buf_init.tobytes() if ok_init else None
        self._ultimo_jpeg = bytes_base
        self._ultimo_jpeg_crudo = bytes_base
        self._estado = self._crear_estado_base()

    def _crear_calibracion_vacia(self):
        geo = getattr(self, "geometria_placa", None) or obtener_geometria_defecto()
        dims = geo.get("dimensiones_mm", {"ancho": 400.0, "alto": 300.0})
        return {
            "schema_version": "2.0",
            "valida": False,
            "modo": MODO_VIRTUAL,
            "estado": ESTADO_SIN_CALIBRAR,
            "apto_para_robot": False,
            "advertencia_seguridad": "Calibración virtual de referencia. NO válida para controlar el robot físico.",
            "motivos_invalidez": ["Calibración no calculada."],
            "id_configuracion": geo.get("id_configuracion", "mesa_trabajo_defecto"),
            "unidades": geo.get("unidades", "mm"),
            "origen_sistema": geo.get("origen_sistema", "esquina_superior_izquierda"),
            "direccion_ejes": geo.get("direccion_ejes", {"eje_x": "hacia_la_derecha", "eje_y": "hacia_abajo"}),
            "dimensiones_mm": dims,
            "es_demostracion": geo.get("es_demostracion", True),
            "marcadores": geo.get("marcadores", []),
            "marcadores_esperados": [m["id"] for m in geo.get("marcadores", [])],
            "resolucion_asociada": list(self.resolucion) if hasattr(self, "resolucion") else [1280, 720],
            "es_simulacion": True,
            "fecha_calculo": None,
            "homografia_px_a_mm": None,
            "homografia_mm_a_px": None,
            "num_correspondencias": 0,
            "error_ajuste": {"rms_mm": None, "max_mm": None, "rms_px": None},
            "error_validacion_independiente": {"num_puntos_validacion": 0, "rms_mm": None, "max_mm": None, "estado": "sin_datos"},
            "escala_estimada": None,
            "zonas_preparacion": geo.get("zonas_preparacion", []),
            "origen": None,
            "esquinas_px": [],
            "esquinas_mm": [],
            "lados_px": None,
            "escala": None,
            "error_reproyeccion_px": None,
            "error_reproyeccion_mm": None,
            "validacion_distancia": None,
            "fecha": None,
        }

    def _cargar_geometria_disco(self):
        if os.path.exists(ARCHIVO_CALIBRACION):
            try:
                with open(ARCHIVO_CALIBRACION, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "geometria_placa" in data:
                    ok, _ = validar_geometria_placa(data["geometria_placa"])
                    if ok:
                        return data["geometria_placa"]
            except Exception:
                pass
        return obtener_geometria_defecto()

    def _cargar_calibracion_disco(self):
        if os.path.exists(ARCHIVO_CALIBRACION):
            try:
                with open(ARCHIVO_CALIBRACION, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    cal = data.get("calibracion", data)
                    if isinstance(cal, dict) and "valida" in cal:
                        base = self._crear_calibracion_vacia()
                        base.update(cal)
                        return base
            except Exception:
                pass
        return self._crear_calibracion_vacia()

    def _guardar_calibracion_disco(self):
        try:
            payload = {
                "schema_version": "2.0",
                "geometria_placa": self.geometria_placa,
                "calibracion": self._calibracion,
                "valida": self._calibracion.get("valida", False),
                "fecha_actualizacion": datetime.now().isoformat(timespec="seconds"),
            }
            with open(ARCHIVO_CALIBRACION, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def obtener_geometria_placa(self):
        with self._lock:
            return dict(self.geometria_placa)

    def obtener_calibracion(self):
        with self._lock:
            return dict(self._calibracion)

    def guardar_zona_deposito(self, payload):
        zona_id = str(payload.get("id", "")).strip().lower()
        if not zona_id:
            raise ValueError("Se requiere 'id' de zona.")
        poligono_px = payload.get("poligono_px")
        if not isinstance(poligono_px, list) or len(poligono_px) < 3:
            raise ValueError("Se requiere 'poligono_px' con al menos 3 puntos.")

        pts_px = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in poligono_px]
        cx_px = round(sum(p[0] for p in pts_px) / len(pts_px), 2)
        cy_px = round(sum(p[1] for p in pts_px) / len(pts_px), 2)

        with self._lock:
            cal = dict(self._calibracion)
            cal_valida = bool(cal.get("valida") and cal.get("homografia_px_a_mm"))

        pts_mm = []
        if cal_valida:
            for p in pts_px:
                res = transformar_punto_a_mesa(p[0], p[1], cal)
                pts_mm.append(res["punto_mesa_mm"])

        nueva_zona = {
            "id": zona_id,
            "nombre": str(payload.get("nombre") or zona_id.capitalize()),
            "color": str(payload.get("color") or "#38bdf8"),
            "poligono_px": pts_px,
            "centro_px": [cx_px, cy_px],
        }
        if pts_mm:
            nueva_zona["poligono_mm"] = pts_mm
            nueva_zona["centro_mm"] = [
                round(sum(p[0] for p in pts_mm) / len(pts_mm), 2),
                round(sum(p[1] for p in pts_mm) / len(pts_mm), 2),
            ]

        with self._lock:
            zonas = [z for z in self.geometria_placa.get("zonas_preparacion", []) if z.get("id") != zona_id]
            zonas.append(nueva_zona)
            self.geometria_placa["zonas_preparacion"] = zonas
            self._estado["geometria_placa"] = dict(self.geometria_placa)
            self._guardar_calibracion_disco()
        return nueva_zona

    def obtener_mesa_robot(self):
        with self._lock:
            raw = self.geometria_placa.get("mesa_robot_mm") or {}
        return {
            "distancia_x_mm": round(float(raw.get("distancia_x_mm", MESA_ROBOT_DEFECTO["distancia_x_mm"])), 2),
            "desfase_y_mm": round(float(raw.get("desfase_y_mm", MESA_ROBOT_DEFECTO["desfase_y_mm"])), 2),
            "altura_z_mm": round(float(raw.get("altura_z_mm", MESA_ROBOT_DEFECTO["altura_z_mm"])), 2),
        }

    def actualizar_mesa_robot(self, payload):
        payload = payload or {}
        limites = {
            "distancia_x_mm": (100.0, 750.0),
            "desfase_y_mm": (-500.0, 500.0),
            "altura_z_mm": (-300.0, 450.0),
        }
        actual = self.obtener_mesa_robot()
        cfg = {}
        for k, (lo, hi) in limites.items():
            val = payload.get(k, actual[k])
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
                raise ValueError(f"El valor '{k}' debe ser numérico y finito.")
            v = float(val)
            if v < lo or v > hi:
                raise ValueError(f"'{k}' fuera de rango [{lo}, {hi}] mm.")
            cfg[k] = round(v, 2)

        with self._lock:
            self.geometria_placa["mesa_robot_mm"] = cfg
            self._estado["geometria_placa"] = dict(self.geometria_placa)
            dims = dict(self.geometria_placa.get("dimensiones_mm") or {"ancho": 245.0, "alto": 145.0})
            self._guardar_calibracion_disco()
        return {"mesa_robot_mm": cfg, "dimensiones_mm": dims}

    def eliminar_zona_deposito(self, zona_id):
        with self._lock:
            zonas = [z for z in self.geometria_placa.get("zonas_preparacion", []) if z.get("id") != zona_id]
            self.geometria_placa["zonas_preparacion"] = zonas
            self._estado["geometria_placa"] = dict(self.geometria_placa)
            self._guardar_calibracion_disco()
            return list(zonas)

    def actualizar_geometria_placa(self, payload):
        ok, errores = validar_geometria_placa(payload)
        if not ok:
            raise ValueError(f"Geometría de placa inválida: {'; '.join(errores)}")

        with self._lock:
            dims_prev = self.geometria_placa.get("dimensiones_mm", {})
            dims_nuevas = payload.get("dimensiones_mm", {})
            marcs_prev = self.geometria_placa.get("marcadores", [])
            marcs_nuevos = payload.get("marcadores", [])

            cambio_geometria = (
                dims_prev.get("ancho") != dims_nuevas.get("ancho")
                or dims_prev.get("alto") != dims_nuevas.get("alto")
                or len(marcs_prev) != len(marcs_nuevos)
                or any(
                    m1.get("id") != m2.get("id")
                    or m1.get("centro_mm") != m2.get("centro_mm")
                    or m1.get("tamano_mm") != m2.get("tamano_mm")
                    for m1, m2 in zip(marcs_prev, marcs_nuevos)
                )
            )

            mesa_prev = self.geometria_placa.get("mesa_robot_mm")
            self.geometria_placa = dict(payload)
            if "mesa_robot_mm" not in self.geometria_placa and mesa_prev:
                self.geometria_placa["mesa_robot_mm"] = mesa_prev
            if cambio_geometria and self._calibracion.get("valida"):
                self._calibracion["valida"] = False
                self._calibracion["estado"] = ESTADO_CALIBRACION_INVALIDA
                self._calibracion["motivos_invalidez"] = [
                    "Geometría de la placa modificada; se requiere recalcular la calibración."
                ]
                self._calibracion["fecha_calculo"] = None

            self._calibracion["dimensiones_mm"] = dict(dims_nuevas)
            self._calibracion["marcadores"] = list(marcs_nuevos)
            self._calibracion["marcadores_esperados"] = [m["id"] for m in marcs_nuevos]
            self._estado["geometria_placa"] = dict(self.geometria_placa)
            self._estado["calibracion_virtual"] = dict(self._calibracion)
            self._estado["calibracion_homografia"] = dict(self._calibracion)
            self._estado["modo_calibracion"] = self._calibracion.get("modo", MODO_VIRTUAL)
            self._estado["estado_calibracion"] = self._calibracion.get("estado", ESTADO_SIN_CALIBRAR)
            self._guardar_calibracion_disco()

        return dict(self.geometria_placa)

    def calcular_calibracion_mesa(self, payload=None):
        payload = payload or {}
        usar_aruco = bool(payload.get("usar_aruco", True))
        val_marker_ids = payload.get("puntos_validacion_independiente_ids", [])
        modo_solicitado = payload.get("modo", MODO_VIRTUAL)

        with self._lock:
            es_sim = self.fuente == "sintetico"
            marcadores_actuales = list(self._estado.get("marcadores_detectados", []))
            geo = dict(self.geometria_placa)
            resolucion_actual = list(self._estado.get("resolucion", self.resolucion))

        if es_sim and modo_solicitado == MODO_FISICA:
            raise ValueError("No se permite declarar 'CALIBRACION_FISICA_VALIDADA' operando sobre una fuente sintética/simulada.")

        modo_final = MODO_VIRTUAL if es_sim else modo_solicitado

        if usar_aruco:
            mapa_detectados = {m["id"]: m for m in marcadores_actuales}
            lados_ext = payload.get("lados_exteriores_mm")

            if isinstance(lados_ext, dict):
                pts_ajuste_mm = reconstruir_cuadrilatero_mm(
                    float(lados_ext["arriba"]),
                    float(lados_ext["derecha"]),
                    float(lados_ext["abajo"]),
                    float(lados_ext["izquierda"]),
                    float(lados_ext["diagonal"]),
                )
                pts_ajuste_px = _esquinas_exteriores_aruco_px(mapa_detectados)
                resultado_hom = calcular_homografia_mesa(
                    correspondencias_px=pts_ajuste_px,
                    correspondencias_mm=pts_ajuste_mm,
                    modo=modo_final,
                )
                origen = "aruco_4_esquinas_exteriores"

                tam_aruco = float(lados_ext.get("tamano_aruco_mm") or 45.0)
                centros_px = []
                for m_id in IDS_PLACA_ESPERADOS:
                    m_det = mapa_detectados[m_id]
                    c = m_det.get("centro_px")
                    if not c or len(c) != 2:
                        esq = m_det["esquinas_px"]
                        c = [sum(p[0] for p in esq) / 4.0, sum(p[1] for p in esq) / 4.0]
                    centros_px.append(c)
                centros_mm = transformar_puntos_px_a_mm(centros_px, resultado_hom["homografia_px_a_mm"])
                marcadores_act = [
                    {
                        "id": m_id,
                        "centro_mm": [round(float(centros_mm[idx][0]), 2), round(float(centros_mm[idx][1]), 2)],
                        "tamano_mm": tam_aruco,
                        "orientacion_deg": 0,
                    }
                    for idx, m_id in enumerate(IDS_PLACA_ESPERADOS)
                ]
                xs = [p[0] for p in pts_ajuste_mm]
                ys = [p[1] for p in pts_ajuste_mm]
                dims_ext = {"ancho": round(max(xs) - min(xs), 2), "alto": round(max(ys) - min(ys), 2)}
                zonas_prev = [z for z in geo.get("zonas_preparacion", []) if z.get("id") != "clasificacion"]
                zonas_act = [
                    {
                        "id": "clasificacion",
                        "nombre": "Area de Clasificacion",
                        "color": "#38bdf8",
                        "poligono_mm": pts_ajuste_mm,
                        "centro_mm": [round(sum(xs) / 4.0, 2), round(sum(ys) / 4.0, 2)],
                    },
                    *zonas_prev,
                ]
                with self._lock:
                    self.geometria_placa["dimensiones_mm"] = dims_ext
                    self.geometria_placa["esquinas_exteriores_mm"] = pts_ajuste_mm
                    self.geometria_placa["lados_exteriores_mm"] = {
                        "arriba": float(lados_ext["arriba"]),
                        "derecha": float(lados_ext["derecha"]),
                        "abajo": float(lados_ext["abajo"]),
                        "izquierda": float(lados_ext["izquierda"]),
                        "diagonal": float(lados_ext["diagonal"]),
                        "tamano_aruco_mm": tam_aruco,
                    }
                    self.geometria_placa["marcadores"] = marcadores_act
                    self.geometria_placa["zonas_preparacion"] = zonas_act
                    self._estado["geometria_placa"] = dict(self.geometria_placa)
                    geo = dict(self.geometria_placa)
                if _socketio_instance is not None:
                    _socketio_instance.emit("vision_zonas_actualizadas", {"zonas": zonas_act})
            else:
                mapa_geo = {m["id"]: m for m in geo.get("marcadores", [])}

                faltantes = [m_id for m_id in mapa_geo if m_id not in mapa_detectados]
                if len(mapa_detectados) < 3 and len(faltantes) > 0:
                    raise ValueError(
                        f"Marcadores insuficientes para calcular la calibración. "
                        f"Detectados: {list(mapa_detectados.keys())}, Faltantes esperados: {faltantes}."
                    )

                pts_ajuste_px, pts_ajuste_mm = [], []
                pts_val_px, pts_val_mm = [], []

                for m_id, m_det in mapa_detectados.items():
                    if m_id not in mapa_geo:
                        continue
                    m_geo = mapa_geo[m_id]
                    esq_mm = calcular_esquinas_marcador_mm(
                        m_geo.get("centro_mm", [0, 0]),
                        m_geo.get("tamano_mm", 50.0),
                        m_geo.get("orientacion_deg", 0.0),
                    )
                    esq_px = m_det.get("esquinas_px", [])
                    if len(esq_px) != 4 or len(esq_mm) != 4:
                        continue

                    if m_id in val_marker_ids:
                        for p_px, p_mm in zip(esq_px, esq_mm):
                            pts_val_px.append(p_px)
                            pts_val_mm.append(p_mm)
                    else:
                        for p_px, p_mm in zip(esq_px, esq_mm):
                            pts_ajuste_px.append(p_px)
                            pts_ajuste_mm.append(p_mm)

                if len(pts_ajuste_px) < 4:
                    raise ValueError(
                        f"Se requieren al menos 4 puntos para ajustar la homografía (obtenidos para ajuste: {len(pts_ajuste_px)})."
                    )

                resultado_hom = calcular_homografia_mesa(
                    correspondencias_px=pts_ajuste_px,
                    correspondencias_mm=pts_ajuste_mm,
                    puntos_validacion_px=pts_val_px if pts_val_px else None,
                    puntos_validacion_mm=pts_val_mm if pts_val_mm else None,
                    modo=modo_final,
                )
                origen = "aruco_placa_virtual"
        else:
            corresp_px = payload.get("correspondencias_px") or payload.get("esquinas_px")
            corresp_mm = payload.get("correspondencias_mm")
            ancho_mm = payload.get("ancho_mm", geo.get("dimensiones_mm", {}).get("ancho", 400.0))
            alto_mm = payload.get("alto_mm", geo.get("dimensiones_mm", {}).get("alto", 300.0))

            if not corresp_mm and corresp_px and len(corresp_px) == 4:
                corresp_mm = [
                    [0.0, 0.0],
                    [float(ancho_mm), 0.0],
                    [float(ancho_mm), float(alto_mm)],
                    [0.0, float(alto_mm)],
                ]

            resultado_hom = calcular_homografia_mesa(
                correspondencias_px=corresp_px,
                correspondencias_mm=corresp_mm,
                modo=modo_final,
            )
            origen = "manual_4_esquinas"

        cal = dict(self._crear_calibracion_vacia())
        cal.update(resultado_hom)
        cal["origen"] = origen
        cal["resolucion_asociada"] = resolucion_actual
        cal["resolucion_calibracion"] = resolucion_actual
        cal["es_simulacion"] = es_sim
        cal["dimensiones_mm"] = geo.get("dimensiones_mm", {"ancho": 400.0, "alto": 300.0})
        cal["marcadores"] = geo.get("marcadores", [])
        cal["marcadores_esperados"] = [m["id"] for m in geo.get("marcadores", [])]
        cal["motivos_invalidez"] = []

        cal["esquinas_px"] = pts_ajuste_px[:4] if usar_aruco else corresp_px
        cal["esquinas_mm"] = pts_ajuste_mm[:4] if usar_aruco else corresp_mm
        cal["error_reproyeccion_px"] = resultado_hom["error_ajuste"]["rms_px"]
        cal["error_reproyeccion_mm"] = resultado_hom["error_ajuste"]["rms_mm"]
        cal["escala"] = resultado_hom.get("escala_estimada")
        cal["lados_px"] = {
            "superior": 0.0, "derecho": 0.0, "inferior": 0.0, "izquierdo": 0.0,
            "ancho_medio": round(cal["dimensiones_mm"]["ancho"] * (1.0 / max(cal["escala"]["mm_por_px_media"], 1e-6)), 1) if cal["escala"] else 0.0,
            "alto_medio": round(cal["dimensiones_mm"]["alto"] * (1.0 / max(cal["escala"]["mm_por_px_media"], 1e-6)), 1) if cal["escala"] else 0.0,
        }
        cal["fecha"] = cal["fecha_calculo"]

        with self._lock:
            self._calibracion = cal
            self._estado["calibracion_homografia"] = dict(cal)
            self._guardar_calibracion_disco()

        return dict(cal)

    def transformar_px_a_mm(self, payload):
        with self._lock:
            cal = dict(self._calibracion)
            dims = dict(self.geometria_placa.get("dimensiones_mm", {}))

        if not cal.get("valida"):
            raise ValueError("No existe una calibración activa válida.")

        if "u" in payload and "v" in payload:
            return transformar_punto_a_mesa(payload["u"], payload["v"], cal, dims)

        puntos = payload.get("puntos_px")
        if not isinstance(puntos, list) or len(puntos) == 0:
            raise ValueError("Se requiere 'u' y 'v', o una lista 'puntos_px'.")

        resultados = [transformar_punto_a_mesa(p[0], p[1], cal, dims) for p in puntos]
        return {
            "puntos_transformados": resultados,
            "calibracion_modo": cal.get("modo"),
            "unidades": "mm",
        }

    def transformar_mm_a_px(self, payload):
        with self._lock:
            cal = dict(self._calibracion)
            res = list(self.resolucion)

        if not cal.get("valida"):
            raise ValueError("No existe una calibración activa válida.")

        if "x" in payload and "y" in payload:
            return transformar_punto_a_imagen(payload["x"], payload["y"], cal, res)

        puntos = payload.get("puntos_mm")
        if not isinstance(puntos, list) or len(puntos) == 0:
            raise ValueError("Se requiere 'x' e 'y', o una lista 'puntos_mm'.")

        resultados = [transformar_punto_a_imagen(p[0], p[1], cal, res) for p in puntos]
        return {
            "puntos_transformados": resultados,
            "calibracion_modo": cal.get("modo"),
        }

    def invalidar_calibracion(self, motivo="Invalidación manual solicitada."):
        with self._lock:
            self._calibracion["valida"] = False
            self._calibracion["estado"] = ESTADO_CALIBRACION_INVALIDA
            self._calibracion["motivos_invalidez"] = [motivo]
            self._calibracion["fecha_calculo"] = None
            self._estado["calibracion_virtual"] = dict(self._calibracion)
            self._estado["calibracion_homografia"] = dict(self._calibracion)
            self._estado["modo_calibracion"] = self._calibracion.get("modo", MODO_VIRTUAL)
            self._estado["estado_calibracion"] = self._calibracion.get("estado", ESTADO_SIN_CALIBRAR)
            self._guardar_calibracion_disco()
            return dict(self._calibracion)

    def resetear_calibracion_virtual(self):
        with self._lock:
            self.geometria_placa = obtener_geometria_defecto()
            self._calibracion = self._crear_calibracion_vacia()
            self._estado["geometria_placa"] = dict(self.geometria_placa)
            self._estado["calibracion_virtual"] = dict(self._calibracion)
            self._estado["calibracion_homografia"] = dict(self._calibracion)
            self._estado["modo_calibracion"] = self._calibracion.get("modo", MODO_VIRTUAL)
            self._estado["estado_calibracion"] = self._calibracion.get("estado", ESTADO_SIN_CALIBRAR)
            self._guardar_calibracion_disco()
            return {
                "geometria_placa": dict(self.geometria_placa),
                "calibracion": dict(self._calibracion),
            }

    def calcular_calibracion_cuatro_esquinas(self, payload):
        usar_aruco = bool(payload.get("usar_aruco", False))
        ancho_mm = payload.get("ancho_mm", 220.0)
        alto_mm = payload.get("alto_mm", 140.0)

        with self._lock:
            marcadores_actuales = list(self._estado.get("marcadores_detectados", []))
            resolucion_actual = list(self._estado.get("resolucion", self.resolucion))
            es_sim = self.fuente == "sintetico"

        if usar_aruco:
            mapa = {m["id"]: m["esquinas_px"] for m in marcadores_actuales}
            faltan = [i for i in IDS_PLACA_ESPERADOS if i not in mapa]
            if faltan:
                raise ValueError(
                    f"Para auto-seleccionar con ArUco deben verse los 4 marcadores. Faltan IDs: {faltan}"
                )
            esquinas_px = [
                mapa[0][0],
                mapa[1][1],
                mapa[2][2],
                mapa[3][3],
            ]
            origen = "aruco_4_marcadores"
        else:
            esquinas_px = payload.get("esquinas_px")
            origen = "manual_4_esquinas"

        cal = calcular_homografia_y_escala(esquinas_px, ancho_mm, alto_mm, origen=origen)
        cal["schema_version"] = "2.0"
        cal["resolucion_calibracion"] = resolucion_actual
        cal["es_simulacion"] = es_sim
        cal["modo"] = MODO_VIRTUAL if es_sim else MODO_FISICA
        cal["estado"] = ESTADO_CALIBRACION_VIRTUAL_VALIDA if es_sim else ESTADO_CALIBRACION_FISICA_PENDIENTE
        cal["advertencia_seguridad"] = "Calibración virtual en entorno simulado. NO válida para control físico del robot ABB IRB 140."
        cal["motivos_invalidez"] = []
        cal["error_ajuste"] = {
            "rms_mm": cal.get("error_reproyeccion_mm", 0.0),
            "max_mm": cal.get("error_reproyeccion_mm", 0.0),
            "rms_px": cal.get("error_reproyeccion_px", 0.0),
        }
        cal["error_validacion_independiente"] = {
            "num_puntos_validacion": 0,
            "rms_mm": None,
            "max_mm": None,
            "estado": "pendiente_validacion_independiente",
        }
        cal["escala_estimada"] = cal.get("escala")
        cal["fecha_calculo"] = cal.get("fecha")

        with self._lock:
            self._calibracion = cal
            self._estado["calibracion_homografia"] = dict(cal)
            self._guardar_calibracion_disco()

        return dict(cal)

    def validar_distancia_con_homografia(self, payload):
        with self._lock:
            cal = dict(self._calibracion)

        if not cal.get("valida") or not cal.get("homografia_px_a_mm"):
            raise ValueError("Primero debes calcular la homografía con las 4 esquinas.")

        puntos_px = payload.get("puntos_px")
        if not isinstance(puntos_px, list) or len(puntos_px) not in (1, 2):
            raise ValueError("Se requiere 'puntos_px' con 1 o 2 puntos [[u1,v1], [u2,v2]].")

        puntos_mm = transformar_puntos_px_a_mm(puntos_px, cal["homografia_px_a_mm"])
        resultado = {
            "puntos_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in puntos_px],
            "puntos_mm": puntos_mm,
        }

        if len(puntos_mm) == 2:
            p1 = np.asarray(puntos_mm[0], dtype=np.float64)
            p2 = np.asarray(puntos_mm[1], dtype=np.float64)
            dist_medida_mm = float(np.linalg.norm(p2 - p1))
            dist_px = float(
                np.linalg.norm(
                    np.asarray(puntos_px[1], dtype=np.float64)
                    - np.asarray(puntos_px[0], dtype=np.float64)
                )
            )
            resultado["distancia_px"] = round(dist_px, 2)
            resultado["distancia_medida_mm"] = round(dist_medida_mm, 2)

            dist_real = payload.get("distancia_real_mm")
            if dist_real is not None and float(dist_real) > 0:
                dist_real_f = float(dist_real)
                err_abs = abs(dist_medida_mm - dist_real_f)
                err_pct = (err_abs / dist_real_f) * 100.0
                validacion = {
                    "puntos_px": resultado["puntos_px"],
                    "puntos_mm": puntos_mm,
                    "distancia_px": resultado["distancia_px"],
                    "distancia_medida_mm": round(dist_medida_mm, 2),
                    "distancia_real_mm": round(dist_real_f, 2),
                    "error_absoluto_mm": round(err_abs, 2),
                    "error_porcentual": round(err_pct, 2),
                    "fecha": datetime.now().isoformat(timespec="seconds"),
                }
                resultado["validacion"] = validacion
                with self._lock:
                    self._calibracion["validacion_distancia"] = validacion
                    self._estado["calibracion_homografia"] = dict(self._calibracion)
                    self._guardar_calibracion_disco()

        return resultado

    def resetear_calibracion_homografia(self):
        with self._lock:
            self._calibracion = self._crear_calibracion_vacia()
            self._estado["calibracion_homografia"] = dict(self._calibracion)
            self._guardar_calibracion_disco()
        return dict(self._calibracion)

    def _reiniciar_acumuladores_diagnostico(self):
        self._frames_evaluados = 0
        self._frames_completos = 0
        self._frames_parciales = 0
        self._frames_perdidos = 0
        self._ventana_4_de_4 = deque(maxlen=60)
        self._tiempos_ms = deque(maxlen=VENTANA_HISTORIAL)
        self._historial_esquinas = {m_id: deque(maxlen=VENTANA_HISTORIAL) for m_id in IDS_PLACA_ESPERADOS}

    def resetear_diagnostico(self):
        with self._lock:
            self._reiniciar_acumuladores_diagnostico()
            if "diagnostico" in self._estado:
                self._estado["diagnostico"] = self._construir_diagnostico_vacio()
        return self.obtener_estado()

    def _construir_diagnostico_vacio(self):
        return {
            "frames_evaluados": 0,
            "frames_completos": 0,
            "frames_parciales": 0,
            "frames_perdidos": 0,
            "porcentaje_cuatro_marcadores": 0.0,
            "porcentaje_reciente_cuatro_marcadores": 0.0,
            "tiempo_procesamiento_ms": {
                "actual": 0.0,
                "promedio": 0.0,
                "maximo": 0.0,
            },
            "variacion_esquinas_px": {
                "std_global_px": 0.0,
                "max_desplazamiento_px": 0.0,
                "estabilidad": "sin_datos",
                "ventana_muestras": VENTANA_HISTORIAL,
                "por_marcador": {},
            },
            "candidatos_rechazados": 0,
        }

    def _calcular_diagnostico(self, marcadores, estado_det, tiempo_ms, num_rechazados):
        self._frames_evaluados += 1
        es_completo = estado_det == "completa"
        if es_completo:
            self._frames_completos += 1
        elif estado_det == "parcial":
            self._frames_parciales += 1
        else:
            self._frames_perdidos += 1

        self._ventana_4_de_4.append(1 if es_completo else 0)
        self._tiempos_ms.append(float(tiempo_ms))

        vistos_ahora = set()
        for m in marcadores:
            m_id = m["id"]
            if m_id in self._historial_esquinas:
                vistos_ahora.add(m_id)
                self._historial_esquinas[m_id].append(np.asarray(m["esquinas_px"], dtype=np.float64))

        for m_id in IDS_PLACA_ESPERADOS:
            if m_id not in vistos_ahora and len(self._historial_esquinas[m_id]) > 0:
                self._historial_esquinas[m_id].clear()

        por_marcador = {}
        stds_globales = []
        max_globales = []

        for m_id, cola in self._historial_esquinas.items():
            n_muestras = len(cola)
            if n_muestras >= 3:
                arr = np.stack(cola, axis=0)
                media = np.mean(arr, axis=0, keepdims=True)
                desv = np.linalg.norm(arr - media, axis=2)
                std_marker = float(np.sqrt(np.mean(desv ** 2)))
                max_marker = float(np.max(desv))
                stds_globales.append(std_marker)
                max_globales.append(max_marker)
                por_marcador[str(m_id)] = {
                    "std_px": round(std_marker, 3),
                    "max_px": round(max_marker, 3),
                    "muestras": n_muestras,
                }
            elif n_muestras > 0:
                por_marcador[str(m_id)] = {
                    "std_px": 0.0,
                    "max_px": 0.0,
                    "muestras": n_muestras,
                }

        std_global = round(float(np.mean(stds_globales)), 3) if stds_globales else 0.0
        max_global = round(float(np.max(max_globales)), 3) if max_globales else 0.0

        if not stds_globales:
            estabilidad = "sin_datos"
        elif std_global < 0.75:
            estabilidad = "estable"
        elif std_global < 2.5:
            estabilidad = "moderada"
        else:
            estabilidad = "inestable"

        pct_total = (
            round((self._frames_completos / self._frames_evaluados) * 100.0, 1)
            if self._frames_evaluados > 0
            else 0.0
        )
        pct_reciente = (
            round((sum(self._ventana_4_de_4) / len(self._ventana_4_de_4)) * 100.0, 1)
            if self._ventana_4_de_4
            else 0.0
        )

        tiempos_lista = list(self._tiempos_ms)
        return {
            "frames_evaluados": self._frames_evaluados,
            "frames_completos": self._frames_completos,
            "frames_parciales": self._frames_parciales,
            "frames_perdidos": self._frames_perdidos,
            "porcentaje_cuatro_marcadores": pct_total,
            "porcentaje_reciente_cuatro_marcadores": pct_reciente,
            "tiempo_procesamiento_ms": {
                "actual": round(float(tiempo_ms), 2),
                "promedio": round(float(np.mean(tiempos_lista)), 2) if tiempos_lista else 0.0,
                "maximo": round(float(np.max(tiempos_lista)), 2) if tiempos_lista else 0.0,
            },
            "variacion_esquinas_px": {
                "std_global_px": std_global,
                "max_desplazamiento_px": max_global,
                "estabilidad": estabilidad,
                "ventana_muestras": VENTANA_HISTORIAL,
                "por_marcador": por_marcador,
            },
            "candidatos_rechazados": num_rechazados,
        }

    def _asegurar_hilo(self):
        if self._hilo is None or not self._hilo.is_alive():
            self._hilo = threading.Thread(target=self._bucle_trabajador, daemon=True)
            self._hilo.start()
        if self._hilo_yolo is None or not self._hilo_yolo.is_alive():
            self._hilo_yolo = threading.Thread(target=self._bucle_yolo, daemon=True)
            self._hilo_yolo.start()

    def _crear_estado_base(self):
        es_sim = self.fuente == "sintetico"
        return {
            "activa": self.activa,
            "fuente": self.fuente,
            "es_simulacion": es_sim,
            "apto_calibracion_fisica": False,
            "motivo_bloqueo_fisico": (
                "Modo sintético activo: solo para pruebas de interfaz y detección."
                if es_sim
                else "Calibración mesa-robot (wobj) aún no validada físicamente."
            ),
            "indice_camara": self.indice_camara,
            "diccionario": self.diccionario,
            "modelo_activo": self.modelo_activo,
            "modelos_disponibles": listar_modelos_vision(),
            "error_modelo": self.error_modelo,
            "detecciones_modelo": list(self._detecciones_modelo),
            "resolucion": list(self.resolucion),
            "autofocus": self.autofocus,
            "marcadores_esperados": list(IDS_PLACA_ESPERADOS),
            "marcadores_simulados": list(self.marcadores_simulados),
            "marcadores_detectados": [],
            "cantidad_detectados": 0,
            "ids_detectados": [],
            "ids_faltantes": list(IDS_PLACA_ESPERADOS),
            "estado_deteccion": "inactiva",
            "fps": 0.0,
            "error_camara": None,
            "ultima_actualizacion": None,
            "diagnostico": self._construir_diagnostico_vacio(),
            "geometria_placa": dict(self.geometria_placa),
            "calibracion_virtual": dict(self._calibracion),
            "calibracion_homografia": dict(self._calibracion),
            "modo_calibracion": self._calibracion.get("modo", MODO_VIRTUAL),
            "estado_calibracion": self._calibracion.get("estado", ESTADO_SIN_CALIBRAR),
        }

    def iniciar(self):
        with self._lock:
            self.activa = True
            if self.fuente == "sintetico":
                frame_init = generar_frame_sintetico(
                    ancho=self.resolucion[0],
                    alto=self.resolucion[1],
                    nombre_diccionario=self.diccionario,
                    ids_visibles=list(self.marcadores_simulados),
                    geometria=dict(self.geometria_placa),
                    incluir_piezas=True,
                )
                ok, buf = cv2.imencode(".jpg", frame_init, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    bytes_init = buf.tobytes()
                    self._ultimo_jpeg = bytes_init
                    self._ultimo_jpeg_crudo = bytes_init
            else:
                frame_espera = self._generar_frame_mensaje(
                    f"Iniciando camara fisica #{self.indice_camara}...",
                    color=(255, 200, 0),
                )
                ok, buf = cv2.imencode(".jpg", frame_espera, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    self._ultimo_jpeg = buf.tobytes()

        self._asegurar_hilo()
        self._evento_despertar.set()

    def detener(self):
        with self._lock:
            self.activa = False
            self._estado["activa"] = False
            self._estado["fps"] = 0.0
            self._estado["estado_deteccion"] = "inactiva"
        self._evento_despertar.set()

    def configurar(self, payload):
        fuente = payload.get("fuente", self.fuente)
        if fuente not in ("sintetico", "camara_fisica"):
            raise ValueError("El campo 'fuente' debe ser 'sintetico' o 'camara_fisica'.")

        diccionario = payload.get("diccionario", self.diccionario)
        if diccionario not in DICCIONARIOS_ARUCO:
            raise ValueError(
                f"Diccionario '{diccionario}' inválido. Opciones: {list(DICCIONARIOS_ARUCO.keys())}"
            )

        indice_camara = payload.get("indice_camara", self.indice_camara)
        if not isinstance(indice_camara, int) or isinstance(indice_camara, bool) or indice_camara < 0:
            raise ValueError("El campo 'indice_camara' debe ser un entero mayor o igual a 0.")

        resolucion = payload.get("resolucion", self.resolucion)
        if (
            not isinstance(resolucion, (list, tuple))
            or len(resolucion) != 2
            or not all(isinstance(v, int) and 160 <= v <= 3840 for v in resolucion)
        ):
            raise ValueError("El campo 'resolucion' debe ser [ancho, alto] en píxeles.")

        marcadores_sim = payload.get("marcadores_simulados", self.marcadores_simulados)
        if not isinstance(marcadores_sim, list) or not all(
            isinstance(m, int) and m in IDS_PLACA_ESPERADOS for m in marcadores_sim
        ):
            raise ValueError(f"'marcadores_simulados' solo admite subconjuntos de {IDS_PLACA_ESPERADOS}.")

        autofocus = bool(payload.get("autofocus", self.autofocus))
        activa = payload.get("activa", True)
        if not isinstance(activa, bool):
            raise ValueError("El campo 'activa' debe ser booleano.")

        modelo = payload.get("modelo", self.modelo_activo)
        modelos_validos = {m["id"] for m in listar_modelos_vision()}
        if modelo not in modelos_validos:
            raise ValueError(f"Modelo '{modelo}' no encontrado. Disponibles: {sorted(modelos_validos)}")

        with self._lock:
            cambio_fuente = (
                fuente != self.fuente
                or indice_camara != self.indice_camara
                or list(resolucion) != self.resolucion
            )
            self.fuente = fuente
            self.diccionario = diccionario
            self.indice_camara = indice_camara
            self.resolucion = [int(resolucion[0]), int(resolucion[1])]
            self.autofocus = autofocus
            self.marcadores_simulados = sorted(list(set(marcadores_sim)))
            self.modelo_activo = modelo
            self.error_modelo = None
            self.activa = activa
            if cambio_fuente or payload.get("reset_diagnostico"):
                self._reiniciar_acumuladores_diagnostico()
            if not activa:
                self._estado["activa"] = False
                self._estado["fps"] = 0.0
                self._estado["estado_deteccion"] = "inactiva"

        if activa:
            self._asegurar_hilo()
        self._evento_despertar.set()
        return self.obtener_estado()

    def seleccionar_modelo(self, modelo_id):
        modelos = listar_modelos_vision()
        ids = {m["id"] for m in modelos}
        if modelo_id not in ids:
            raise ValueError(f"Modelo '{modelo_id}' no encontrado. Disponibles: {sorted(ids)}")
        with self._lock:
            self.modelo_activo = modelo_id
            self.error_modelo = None
            self._detecciones_modelo = []
            self._estado["modelo_activo"] = modelo_id
            self._estado["modelos_disponibles"] = modelos
            self._estado["error_modelo"] = None
            self._estado["detecciones_modelo"] = []
        return self.obtener_estado()

    def _abrir_camara_segura(self, indice, resolucion, autofocus):
        cap = None
        try:
            cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                cap = cv2.VideoCapture(indice)

            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                return None

            for prop, val in (
                (cv2.CAP_PROP_BUFFERSIZE, 1),
                (cv2.CAP_PROP_FRAME_WIDTH, resolucion[0]),
                (cv2.CAP_PROP_FRAME_HEIGHT, resolucion[1]),
                (cv2.CAP_PROP_FPS, 30),
                (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
                (cv2.CAP_PROP_AUTOFOCUS, 1 if autofocus else 0),
            ):
                try:
                    cap.set(prop, val)
                except Exception:
                    pass

            return cap
        except Exception:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return None

    def _cerrar_camara_segura(self, cap):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _emitir_piezas_3d(self, dets, geo):
        if _socketio_instance is None:
            return
        mesa = geo.get("mesa_robot_mm") or {}
        dims = geo.get("dimensiones_mm") or {}
        dist_x = float(mesa.get("distancia_x_mm", 300.0))
        desfase_y = float(mesa.get("desfase_y_mm", 0.0))
        ancho = float(dims.get("ancho", 245.0))
        oy = ancho * 0.5 + desfase_y
        pol = None
        for z in geo.get("zonas_deposito") or []:
            if z.get("id") == "clasificacion" and len(z.get("poligono_mm") or []) >= 3:
                pol = z["poligono_mm"]
                break
        piezas = []
        for i, d in enumerate(dets):
            cm = d.get("centro_mm")
            if not cm or len(cm) < 2:
                continue
            xm, ym = float(cm[0]), float(cm[1])
            if pol:
                dentro = False
                j = len(pol) - 1
                for k, (xk, yk) in enumerate(pol):
                    xj, yj = pol[j]
                    if ((yk > ym) != (yj > ym)) and (xm < (xj - xk) * (ym - yk) / ((yj - yk) or 1e-9) + xk):
                        dentro = not dentro
                    j = k
                if not dentro:
                    continue
            piezas.append({
                "id": i + 1,
                "clase": d.get("clase", "Otros"),
                "posicion_mm": [round(dist_x + ym, 2), round(oy - xm, 2)],
                "radio_mm": d.get("radio_mm"),
                "tamano_mm": d.get("tamano_mm"),
            })
        _socketio_instance.emit("vision_procesada", {
            "timestamp": time.time(),
            "piezas_detectadas": len(piezas),
            "piezas": piezas,
        })

    def _bucle_yolo(self):
        t_emit_prev = 0.0
        while True:
            self._evento_yolo.wait(timeout=0.5)
            self._evento_yolo.clear()

            with self._lock:
                activa = self.activa
                modelo_activo = self.modelo_activo
                frame = self._frame_pendiente_yolo
                self._frame_pendiente_yolo = None
                cal_actual = dict(self._calibracion)
                geo_actual = dict(self.geometria_placa)

            if not activa or modelo_activo in ("ninguno", "aruco") or frame is None:
                continue

            t_m0 = time.perf_counter()
            try:
                if modelo_activo == "clasificador_celda_clip":
                    dets = clasificador_celda.detectar_y_clasificar(frame, geo_actual, cal_actual)
                else:
                    ruta_modelo = os.path.join(MODELOS_VISION_DIR, modelo_activo)
                    _, raw_dets = _ejecutar_yolo(frame, ruta_modelo, cal_actual)
                    area_frame = float(frame.shape[0] * frame.shape[1])
                    dets = []
                    for d in raw_dets:
                        x1, y1, x2, y2 = d["bbox_px"]
                        if (x2 - x1) * (y2 - y1) > area_frame * 0.60:
                            continue
                        if d.get("tamano_mm") and max(d["tamano_mm"]) > 320.0:
                            continue
                        dets.append(d)
                    dets.extend(_detectar_otros_en_area(frame, dets, geo_actual, cal_actual))
                dt_ms = round((time.perf_counter() - t_m0) * 1000.0, 2)
                with self._lock:
                    if self.modelo_activo == modelo_activo:
                        self._detecciones_modelo = dets
                        self.error_modelo = None
                        self._tiempo_yolo_ms = dt_ms
                ahora = time.perf_counter()
                if ahora - t_emit_prev >= 0.5:
                    t_emit_prev = ahora
                    self._emitir_piezas_3d(dets, geo_actual)
            except Exception as e:
                with self._lock:
                    self.error_modelo = str(e)
            _async_sleep(0.05)

    def _bucle_trabajador(self):
        cap_actual = None
        cfg_cam_activa = None
        error_camara = None
        t_prev = time.perf_counter()
        fps_suavizado = 0.0
        t_reintento_cam = 0.0
        modelo_yolo_prev = None

        while True:
            with self._lock:
                activa = self.activa
                fuente = self.fuente
                indice = self.indice_camara
                resolucion = list(self.resolucion)
                autofocus = self.autofocus
                diccionario = self.diccionario
                modelo_activo = self.modelo_activo
                simulados = list(self.marcadores_simulados)
                cal_actual = dict(self._calibracion)
                geo_dibujo = dict(self.geometria_placa)

            if not activa:
                if cap_actual is not None:
                    self._cerrar_camara_segura(cap_actual)
                    cap_actual = None
                    cfg_cam_activa = None
                self._evento_despertar.wait(timeout=0.5)
                self._evento_despertar.clear()
                continue

            if fuente == "sintetico":
                if cap_actual is not None:
                    self._cerrar_camara_segura(cap_actual)
                    cap_actual = None
                    cfg_cam_activa = None
                with self._lock:
                    geo_actual = dict(self.geometria_placa)
                frame = generar_frame_sintetico(
                    ancho=resolucion[0],
                    alto=resolucion[1],
                    nombre_diccionario=diccionario,
                    ids_visibles=simulados,
                    geometria=geo_actual,
                    incluir_piezas=True,
                )
                error_camara = None
            else:
                cfg_deseada = (indice, resolucion[0], resolucion[1], autofocus)
                ahora_cam = time.perf_counter()
                necesita_abrir = cap_actual is None and (ahora_cam - t_reintento_cam >= 2.0)
                if cfg_cam_activa != cfg_deseada or necesita_abrir:
                    self._cerrar_camara_segura(cap_actual)
                    frame_init = self._generar_frame_mensaje(
                        f"Abriendo camara USB #{indice} ({resolucion[0]}x{resolucion[1]} MJPG)...",
                        resolucion,
                        color=(255, 200, 0),
                    )
                    self._actualizar_frame_y_estado(frame_init, [], 0.0, None, 0.0, 0, contar_diagnostico=False)
                    cap_actual = self._abrir_camara_segura(indice, resolucion, autofocus)
                    cfg_cam_activa = cfg_deseada
                    t_reintento_cam = time.perf_counter()
                    t_prev = time.perf_counter()
                    fps_suavizado = 0.0
                    if cap_actual is None:
                        error_camara = (
                            f"No se pudo abrir la cámara física #{indice}. "
                            "Prueba otro índice (#0, #1) o verifica que no esté ocupada."
                        )

                if cap_actual is None:
                    with self._lock:
                        geo_actual = dict(self.geometria_placa)
                    frame = generar_frame_sintetico(
                        ancho=resolucion[0],
                        alto=resolucion[1],
                        nombre_diccionario=diccionario,
                        ids_visibles=simulados,
                        geometria=geo_actual,
                        incluir_piezas=True,
                    )
                    error_camara = (
                        f"Cámara física #{indice} no detectada. Operando en modo sintético de respaldo."
                    )
                    self._actualizar_frame_y_estado(frame, [], 0.0, error_camara, 0.0, 0, contar_diagnostico=False)
                    time.sleep(0.05)
                    continue

                try:
                    ok, frame_leido = cap_actual.read()
                except Exception:
                    ok, frame_leido = False, None

                if not ok or frame_leido is None:
                    error_camara = f"Sin señal de video en cámara #{indice}."
                    frame = self._generar_frame_mensaje(
                        error_camara, resolucion, color=(80, 80, 255)
                    )
                    self._actualizar_frame_y_estado(frame, [], 0.0, error_camara, 0.0, 0, contar_diagnostico=False)
                    time.sleep(0.2)
                    continue

                frame = frame_leido
                error_camara = None

            marcadores = []
            detecciones_modelo = []
            frame_anotado = frame
            tiempo_ms = 0.0
            num_rechazados = 0
            error_modelo = None

            if modelo_activo != modelo_yolo_prev:
                with self._lock:
                    self._detecciones_modelo = []
                    self._frame_pendiente_yolo = None
                    self.error_modelo = None
                modelo_yolo_prev = modelo_activo

            if modelo_activo == "aruco":
                try:
                    marcadores, frame_anotado, tiempo_ms, num_rechazados = detectar_marcadores_aruco(
                        frame, diccionario, devolver_metricas=True
                    )
                except Exception as e:
                    frame_anotado = frame.copy()
                    error_camara = str(e)
            elif modelo_activo != "ninguno":
                with self._lock:
                    if self._frame_pendiente_yolo is None:
                        self._frame_pendiente_yolo = frame.copy()
                        self._evento_yolo.set()
                    detecciones_modelo = list(self._detecciones_modelo)
                    tiempo_ms = self._tiempo_yolo_ms
                frame_anotado = _dibujar_detecciones_yolo(frame, detecciones_modelo)

            frame_anotado = _dibujar_zonas_deposito(frame_anotado, geo_dibujo, cal_actual)

            t_actual = time.perf_counter()
            dt = max(t_actual - t_prev, 1e-4)
            t_prev = t_actual
            fps_inst = 1.0 / dt
            fps_suavizado = (
                fps_inst if fps_suavizado == 0.0 else (0.75 * fps_suavizado + 0.25 * fps_inst)
            )

            self._actualizar_frame_y_estado(
                frame_anotado,
                marcadores,
                fps_suavizado,
                error_camara,
                tiempo_ms,
                num_rechazados,
                contar_diagnostico=True,
                frame_crudo=frame,
            )
            if fuente == "sintetico":
                time.sleep(0.03)

    def _generar_frame_mensaje(self, mensaje, resolucion=None, color=(80, 80, 255)):
        ancho, alto = resolucion if resolucion else self.resolucion
        img = np.full((alto, ancho, 3), (20, 20, 28), dtype=np.uint8)
        cv2.putText(
            img,
            mensaje,
            (40, alto // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        return img

    def _actualizar_frame_y_estado(
        self,
        frame_anotado,
        marcadores,
        fps,
        error_camara,
        tiempo_ms=0.0,
        num_rechazados=0,
        contar_diagnostico=True,
        frame_crudo=None,
    ):
        h, w = frame_anotado.shape[:2]
        if w > 1280:
            frame_stream = cv2.resize(frame_anotado, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
        else:
            frame_stream = frame_anotado

        ok, buffer = cv2.imencode(".jpg", frame_stream, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        jpeg_bytes = buffer.tobytes() if ok else None

        jpeg_crudo_bytes = None
        if frame_crudo is not None:
            ok_c, buf_c = cv2.imencode(".jpg", frame_crudo, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_c:
                jpeg_crudo_bytes = buf_c.tobytes()

        ids_detectados = [m["id"] for m in marcadores]
        ids_esperados_visibles = [i for i in IDS_PLACA_ESPERADOS if i in ids_detectados]
        ids_faltantes = [i for i in IDS_PLACA_ESPERADOS if i not in ids_detectados]

        if error_camara:
            estado_det = "error_camara"
        elif len(ids_esperados_visibles) == len(IDS_PLACA_ESPERADOS):
            estado_det = "completa"
        elif len(ids_esperados_visibles) > 0:
            estado_det = "parcial"
        else:
            estado_det = "perdida"

        with self._lock:
            if not self.activa:
                return
            es_sim = self.fuente == "sintetico"
            if jpeg_bytes is not None:
                self._ultimo_jpeg = jpeg_bytes
            if jpeg_crudo_bytes is not None:
                self._ultimo_jpeg_crudo = jpeg_crudo_bytes
            if frame_crudo is not None:
                self._ultimo_frame_bgr = frame_crudo.copy()

            if contar_diagnostico and not error_camara:
                diagnostico = self._calcular_diagnostico(
                    marcadores, estado_det, tiempo_ms, num_rechazados
                )
            else:
                diagnostico = self._estado.get("diagnostico", self._construir_diagnostico_vacio())

            self._estado = {
                "activa": self.activa,
                "fuente": self.fuente,
                "es_simulacion": es_sim,
                "apto_calibracion_fisica": False,
                "motivo_bloqueo_fisico": (
                    "Modo sintético activo: solo para pruebas de interfaz y detección."
                    if es_sim
                    else "Calibración mesa-robot (wobj) aún no validada físicamente."
                ),
                "indice_camara": self.indice_camara,
                "diccionario": self.diccionario,
                "modelo_activo": self.modelo_activo,
                "modelos_disponibles": listar_modelos_vision(),
                "error_modelo": self.error_modelo,
                "detecciones_modelo": list(self._detecciones_modelo),
                "resolucion": [w, h],
                "autofocus": self.autofocus,
                "marcadores_esperados": list(IDS_PLACA_ESPERADOS),
                "marcadores_simulados": list(self.marcadores_simulados),
                "marcadores_detectados": marcadores,
                "cantidad_detectados": len(marcadores),
                "ids_detectados": ids_detectados,
                "ids_faltantes": ids_faltantes,
                "estado_deteccion": estado_det,
                "fps": round(float(fps), 1),
                "error_camara": error_camara,
                "ultima_actualizacion": datetime.now().isoformat(timespec="seconds"),
                "diagnostico": diagnostico,
                "geometria_placa": dict(self.geometria_placa),
                "calibracion_virtual": dict(self._calibracion),
                "calibracion_homografia": dict(self._calibracion),
                "modo_calibracion": self._calibracion.get("modo", MODO_VIRTUAL),
                "estado_calibracion": self._calibracion.get("estado", ESTADO_SIN_CALIBRAR),
            }

    def obtener_estado(self):
        with self._lock:
            st = dict(self._estado)
        st["clasificador"] = clasificador_celda.obtener_resumen()
        return st

    def obtener_contexto_frame(self):
        with self._lock:
            frame = self._ultimo_frame_bgr.copy() if self._ultimo_frame_bgr is not None else None
            cal = dict(self._calibracion)
            geo = dict(self.geometria_placa)
        return frame, geo, cal

    def obtener_jpeg(self, crudo=False):
        with self._lock:
            if crudo and self._ultimo_jpeg_crudo is not None:
                return self._ultimo_jpeg_crudo
            return self._ultimo_jpeg


gestor_vision = GestorVision()


@vision_bp.route("/api/vision/estado", methods=["GET"])
def obtener_estado_vision():
    return jsonify({
        "success": True,
        "vision": gestor_vision.obtener_estado(),
        "diccionarios_disponibles": list(DICCIONARIOS_ARUCO.keys()),
    })


@vision_bp.route("/api/vision/modelos", methods=["GET"])
def endpoint_listar_modelos_vision():
    modelos = listar_modelos_vision()
    return jsonify({
        "success": True,
        "modelo_activo": gestor_vision.modelo_activo,
        "modelos": modelos,
    })


@vision_bp.route("/api/vision/modelo", methods=["POST"])
def endpoint_seleccionar_modelo_vision():
    data = request.get_json(silent=True) or {}
    modelo = data.get("modelo")
    if not modelo or not isinstance(modelo, str):
        return jsonify({"success": False, "error": "Se requiere el campo 'modelo'."}), 400
    try:
        estado = gestor_vision.seleccionar_modelo(modelo)
        return jsonify({
            "success": True,
            "modelo_activo": estado["modelo_activo"],
            "modelos": estado["modelos_disponibles"],
            "vision": estado,
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@vision_bp.route("/api/vision/detecciones", methods=["GET"])
def endpoint_obtener_detecciones_modelo():
    estado = gestor_vision.obtener_estado()
    return jsonify({
        "success": True,
        "modelo_activo": estado.get("modelo_activo", "ninguno"),
        "error_modelo": estado.get("error_modelo"),
        "detecciones": estado.get("detecciones_modelo", []),
    })


@vision_bp.route("/api/vision/fondo/capturar", methods=["POST"])
def endpoint_capturar_fondo_vision():
    frame, _, _ = gestor_vision.obtener_contexto_frame()
    try:
        resumen = clasificador_celda.capturar_fondo(frame)
        return jsonify({"success": True, "clasificador": resumen})
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@vision_bp.route("/api/vision/fondo/borrar", methods=["POST"])
def endpoint_borrar_fondo_vision():
    resumen = clasificador_celda.borrar_fondo()
    return jsonify({"success": True, "clasificador": resumen})


@vision_bp.route("/api/vision/ejemplos", methods=["GET", "POST", "DELETE"])
def endpoint_ejemplos_vision():
    if request.method == "GET":
        return jsonify({"success": True, **clasificador_celda.obtener_resumen()})

    if request.method == "DELETE":
        clase = (request.get_json(silent=True) or {}).get("clase")
        resumen = clasificador_celda.limpiar_ejemplos(clase=clase)
        return jsonify({"success": True, "clasificador": resumen})

    data = request.get_json(silent=True) or {}
    clase = data.get("clase")
    etiqueta = data.get("etiqueta", "")
    frame, geo, cal = gestor_vision.obtener_contexto_frame()
    if frame is None:
        return jsonify({"success": False, "error": "No hay frame de cámara activo."}), 400

    objetos = clasificador_celda.localizar_objetos(frame, geo, cal)
    if not objetos:
        return jsonify({"success": False, "error": "Coloca un objeto dentro del Área de Clasificación antes de enseñarlo."}), 400

    try:
        resumen = clasificador_celda.guardar_ejemplo(frame, objetos[0]["bbox_px"], clase, etiqueta=etiqueta)
        return jsonify({"success": True, "clasificador": resumen})
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@vision_bp.route("/api/vision/mesa-robot", methods=["GET", "POST"])
def endpoint_mesa_robot():
    if request.method == "GET":
        geo = gestor_vision.obtener_geometria_placa()
        return jsonify({
            "success": True,
            "mesa_robot_mm": gestor_vision.obtener_mesa_robot(),
            "dimensiones_mm": geo.get("dimensiones_mm", {"ancho": 245.0, "alto": 145.0}),
        })

    data = request.get_json(silent=True) or {}
    try:
        res = gestor_vision.actualizar_mesa_robot(data)
        if _socketio_instance is not None:
            _socketio_instance.emit("vision_mesa_actualizada", res)
        return jsonify({"success": True, **res})
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@vision_bp.route("/api/vision/zonas", methods=["GET", "POST"])
def endpoint_zonas_deposito():
    if request.method == "GET":
        geo = gestor_vision.obtener_geometria_placa()
        return jsonify({
            "success": True,
            "zonas": geo.get("zonas_preparacion", []),
            "mesa_robot_mm": gestor_vision.obtener_mesa_robot(),
            "dimensiones_mm": geo.get("dimensiones_mm", {"ancho": 245.0, "alto": 145.0}),
        })

    data = request.get_json(silent=True) or {}
    try:
        zona = gestor_vision.guardar_zona_deposito(data)
        zonas = gestor_vision.obtener_geometria_placa().get("zonas_preparacion", [])
        if _socketio_instance is not None:
            _socketio_instance.emit("vision_zonas_actualizadas", {"zonas": zonas})
        return jsonify({
            "success": True,
            "zona": zona,
            "zonas": zonas,
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@vision_bp.route("/api/vision/zonas/<zona_id>", methods=["DELETE"])
def endpoint_eliminar_zona_deposito(zona_id):
    zonas = gestor_vision.eliminar_zona_deposito(zona_id)
    if _socketio_instance is not None:
        _socketio_instance.emit("vision_zonas_actualizadas", {"zonas": zonas})
    return jsonify({"success": True, "zonas": zonas})


@vision_bp.route("/api/vision/proyectar-3d", methods=["POST"])
def endpoint_proyectar_3d():
    data = request.get_json(silent=True) or {}
    piezas = data.get("piezas", [])
    if _socketio_instance is not None:
        _socketio_instance.emit("vision_procesada", {
            "timestamp": time.time(),
            "piezas_detectadas": len(piezas),
            "piezas": piezas,
        })
    return jsonify({"success": True, "piezas_proyectadas": len(piezas)})


@vision_bp.route("/api/vision/diagnostico/reset", methods=["POST"])
def resetear_diagnostico_vision():
    return jsonify({
        "success": True,
        "vision": gestor_vision.resetear_diagnostico(),
    })


@vision_bp.route("/api/vision/homografia/calcular", methods=["POST"])
def endpoint_calcular_homografia():
    try:
        data = request.get_json(silent=True) or {}
        cal = gestor_vision.calcular_calibracion_cuatro_esquinas(data)
        return jsonify({
            "success": True,
            "calibracion": cal,
            "vision": gestor_vision.obtener_estado(),
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error calculando homografía: {str(e)}"}), 500


@vision_bp.route("/api/vision/homografia/validar", methods=["POST"])
def endpoint_validar_distancia():
    try:
        data = request.get_json(silent=True) or {}
        res = gestor_vision.validar_distancia_con_homografia(data)
        return jsonify({
            "success": True,
            "resultado": res,
            "vision": gestor_vision.obtener_estado(),
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error validando distancia: {str(e)}"}), 500


@vision_bp.route("/api/vision/homografia/reset", methods=["POST"])
def endpoint_reset_homografia():
    cal = gestor_vision.resetear_calibracion_homografia()
    return jsonify({
        "success": True,
        "calibracion": cal,
        "vision": gestor_vision.obtener_estado(),
    })


@vision_bp.route("/api/vision/configurar", methods=["POST"])
def configurar_vision():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Se requiere un cuerpo JSON válido.",
            }), 400

        nuevo_estado = gestor_vision.configurar(data)
        return jsonify({
            "success": True,
            "vision": nuevo_estado,
        })
    except ValueError as ve:
        return jsonify({
            "success": False,
            "error": str(ve),
        }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Error interno en configuración de visión: {str(e)}",
        }), 500


@vision_bp.route("/api/vision/frame", methods=["GET"])
def obtener_frame_individual():
    if not gestor_vision.activa:
        gestor_vision.iniciar()
    crudo = request.args.get("crudo", "0") in ("1", "true", "True")
    jpeg = gestor_vision.obtener_jpeg(crudo=crudo)
    if jpeg is None:
        return Response(status=204)
    resp = Response(jpeg, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@vision_bp.route("/api/vision/capturar", methods=["POST"])
def capturar_frame():
    if not gestor_vision.activa:
        gestor_vision.iniciar()
    jpeg = gestor_vision.obtener_jpeg()
    if jpeg is None:
        return jsonify({"success": False, "error": "No hay fotograma disponible de la camara"}), 503

    workspace_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python_workspace", "capturas")
    os.makedirs(workspace_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"captura_{ts}.jpg"
    filepath = os.path.join(workspace_dir, filename)
    with open(filepath, "wb") as f:
        f.write(jpeg)

    return jsonify({
        "success": True,
        "filename": filename,
        "rel_path": f"capturas/{filename}"
    })


@vision_bp.route("/api/vision/iniciar", methods=["POST"])
def endpoint_iniciar_vision():
    gestor_vision.iniciar()
    return jsonify({"success": True, "vision": gestor_vision.obtener_estado()})


@vision_bp.route("/api/vision/detener", methods=["POST"])
def endpoint_detener_vision():
    gestor_vision.detener()
    return jsonify({"success": True, "vision": gestor_vision.obtener_estado()})


@vision_bp.route("/api/vision/stream", methods=["GET"])
def stream_video():
    if not gestor_vision.activa:
        gestor_vision.iniciar()

    def generar():
        ultimo_enviado = None
        try:
            while gestor_vision.activa:
                jpeg = gestor_vision.obtener_jpeg()
                if jpeg is not None and jpeg is not ultimo_enviado:
                    ultimo_enviado = jpeg
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                _async_sleep(0.03)
        except (GeneratorExit, ConnectionResetError, BrokenPipeError, Exception):
            pass

    resp = Response(
        generar(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    return resp


@vision_bp.route("/api/vision/calibracion/geometria", methods=["GET", "POST"])
def endpoint_geometria_calibracion():
    if request.method == "GET":
        return jsonify({
            "success": True,
            "geometria": gestor_vision.obtener_geometria_placa(),
        })
    try:
        data = request.get_json(silent=True) or {}
        geo = gestor_vision.actualizar_geometria_placa(data)
        return jsonify({
            "success": True,
            "geometria": geo,
            "vision": gestor_vision.obtener_estado(),
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error actualizando geometría: {str(e)}"}), 500


@vision_bp.route("/api/vision/calibracion/calcular", methods=["POST"])
def endpoint_calcular_calibracion_virtual():
    try:
        data = request.get_json(silent=True) or {}
        cal = gestor_vision.calcular_calibracion_mesa(data)
        return jsonify({
            "success": True,
            "calibracion": cal,
            "vision": gestor_vision.obtener_estado(),
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error en cálculo de calibración: {str(e)}"}), 500


@vision_bp.route("/api/vision/calibracion/transformar/px-a-mm", methods=["POST"])
def endpoint_transformar_px_a_mm():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Se requiere un cuerpo JSON con coordenadas de imagen."}), 400
        res = gestor_vision.transformar_px_a_mm(data)
        return jsonify({
            "success": True,
            "resultado": res,
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error en transformación px->mm: {str(e)}"}), 500


@vision_bp.route("/api/vision/calibracion/transformar/mm-a-px", methods=["POST"])
def endpoint_transformar_mm_a_px():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Se requiere un cuerpo JSON con coordenadas de mesa en mm."}), 400
        res = gestor_vision.transformar_mm_a_px(data)
        return jsonify({
            "success": True,
            "resultado": res,
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Error en transformación mm->px: {str(e)}"}), 500


@vision_bp.route("/api/vision/calibracion/guardar", methods=["POST"])
def endpoint_guardar_calibracion():
    try:
        gestor_vision._guardar_calibracion_disco()
        return jsonify({
            "success": True,
            "mensaje": "Configuración y calibración guardadas exitosamente en disco.",
            "calibracion": gestor_vision.obtener_calibracion(),
            "geometria": gestor_vision.obtener_geometria_placa(),
        })
    except Exception as e:
        return jsonify({"success": False, "error": f"Error guardando calibración: {str(e)}"}), 500


@vision_bp.route("/api/vision/calibracion/invalidar", methods=["POST"])
def endpoint_invalidar_calibracion():
    try:
        data = request.get_json(silent=True) or {}
        motivo = data.get("motivo", "Invalidación manual solicitada.")
        cal = gestor_vision.invalidar_calibracion(motivo)
        return jsonify({
            "success": True,
            "calibracion": cal,
            "vision": gestor_vision.obtener_estado(),
        })
    except Exception as e:
        return jsonify({"success": False, "error": f"Error invalidando calibración: {str(e)}"}), 500


@vision_bp.route("/api/vision/calibracion/reset", methods=["POST"])
def endpoint_reset_calibracion_virtual():
    try:
        res = gestor_vision.resetear_calibracion_virtual()
        return jsonify({
            "success": True,
            "resultado": res,
            "vision": gestor_vision.obtener_estado(),
        })
    except Exception as e:
        return jsonify({"success": False, "error": f"Error al reiniciar calibración: {str(e)}"}), 500


_ULTIMA_IMAGEN_PROCESADA = None
_socketio_instance = None

def register_vision_socketio(sio):
    global _socketio_instance
    _socketio_instance = sio

@vision_bp.route("/api/vision/procesada", methods=["GET", "POST"])
def endpoint_imagen_procesada():
    global _ULTIMA_IMAGEN_PROCESADA
    capturas_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python_workspace", "capturas")

    if request.method == "POST":
        if "file" in request.files:
            _ULTIMA_IMAGEN_PROCESADA = request.files["file"].read()
        elif request.data:
            _ULTIMA_IMAGEN_PROCESADA = request.data
        if _ULTIMA_IMAGEN_PROCESADA:
            os.makedirs(capturas_dir, exist_ok=True)
            with open(os.path.join(capturas_dir, "ultima_deteccion.jpg"), "wb") as f:
                f.write(_ULTIMA_IMAGEN_PROCESADA)
            if _socketio_instance is not None:
                piezas_cnt = request.args.get("piezas", None)
                piezas_meta = None
                meta_path = os.path.join(capturas_dir, "ultima_deteccion.json")
                if os.path.isfile(meta_path):
                    try:
                        with open(meta_path, "r", encoding="utf-8") as mf:
                            piezas_meta = json.load(mf)
                    except Exception:
                        piezas_meta = None
                payload_ws = {
                    "timestamp": time.time(),
                    "piezas_detectadas": int(piezas_cnt) if piezas_cnt is not None else (len(piezas_meta) if piezas_meta else 0),
                }
                if piezas_meta is not None:
                    payload_ws["piezas"] = piezas_meta
                _socketio_instance.emit("vision_procesada", payload_ws)
        return jsonify({"success": True})

    det_path = os.path.join(capturas_dir, "ultima_deteccion.jpg")
    if os.path.exists(det_path):
        try:
            with open(det_path, "rb") as f:
                _ULTIMA_IMAGEN_PROCESADA = f.read()
        except OSError:
            pass

    if _ULTIMA_IMAGEN_PROCESADA is None:
        frame = gestor_vision.obtener_jpeg()
        if frame:
            _ULTIMA_IMAGEN_PROCESADA = frame
        else:
            return Response(status=204)

    resp = Response(_ULTIMA_IMAGEN_PROCESADA, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@vision_bp.route("/api/vision/detectar", methods=["POST"])
def endpoint_detectar_objetos():
    if not gestor_vision.activa:
        gestor_vision.iniciar()
    jpeg = gestor_vision.obtener_jpeg(crudo=True)
    if jpeg is None:
        time.sleep(0.3)
        jpeg = gestor_vision.obtener_jpeg(crudo=True)
    if jpeg is None:
        return jsonify({"success": False, "error": "No hay fotograma de camara disponible"}), 503

    arr = np.frombuffer(jpeg, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"success": False, "error": "Fallo al decodificar imagen"}), 500

    req_data = request.get_json(silent=True) or {}
    criterio = req_data.get("criterio", "proximidad")

    py_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python_workspace", "python")
    import sys
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)

    from detector import detectar_piezas, dibujar_detecciones

    cal = gestor_vision.obtener_calibracion()
    cal["geometria_placa"] = gestor_vision.obtener_geometria_placa()

    piezas_raw = detectar_piezas(frame, calibracion=cal, criterio=criterio)
    anotada = dibujar_detecciones(frame, piezas_raw, calibracion=cal)

    piezas = []
    for p in piezas_raw:
        item = {}
        for k, v in p.items():
            if k in ("crop", "mascara") or isinstance(v, np.ndarray):
                continue
            item[k] = list(v) if isinstance(v, tuple) else v
        piezas.append(item)

    ok, buf = cv2.imencode(".jpg", anotada, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if ok:
        global _ULTIMA_IMAGEN_PROCESADA
        _ULTIMA_IMAGEN_PROCESADA = buf.tobytes()
        capturas_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python_workspace", "capturas")
        os.makedirs(capturas_dir, exist_ok=True)
        with open(os.path.join(capturas_dir, "ultima_deteccion.jpg"), "wb") as f:
            f.write(_ULTIMA_IMAGEN_PROCESADA)
        with open(os.path.join(capturas_dir, "ultima_deteccion.json"), "w", encoding="utf-8") as mf:
            json.dump(piezas, mf, ensure_ascii=False, indent=2)

        if _socketio_instance is not None:
            _socketio_instance.emit("vision_procesada", {
                "timestamp": time.time(),
                "piezas_detectadas": len(piezas),
                "piezas": piezas
            })

    return jsonify({"success": True, "piezas_detectadas": len(piezas), "piezas": piezas})


