import json
import os
import threading

import clip
import cv2
import numpy as np
from PIL import Image
import torch

from calibracion_coordenadas import transformar_punto_a_imagen, transformar_punto_a_mesa

FONDO_PATH = os.path.join(os.path.dirname(__file__), "fondo_celda.jpg")
EJEMPLOS_PATH = os.path.join(os.path.dirname(__file__), "ejemplos_vision.json")

CLASES_VALIDAS = ("Plastico", "Carton", "Metal", "Otros")

PROMPTS_CLASE = {
    "Plastico": [
        "a top-down photo of a clear plastic water bottle on a table",
        "a top-down photo of a plastic cup or bottle cap on a table",
        "a top-down photo of a plastic pen, marker, highlighter or glue stick on a table",
        "a top-down photo of a plastic container or plastic ruler on a table",
    ],
    "Carton": [
        "a top-down photo of a brown cardboard box on a table",
        "a top-down photo of a juice box or milk carton on a table",
        "a top-down photo of a paper notebook, book or cardboard packaging on a table",
    ],
    "Metal": [
        "a top-down photo of a metal soda can or aluminum can on a table",
        "a top-down photo of metal scissors, keys, metal ruler or stapler on a table",
        "a top-down photo of a shiny metallic object or tin can on a table",
    ],
    "Otros": [
        "a top-down photo of a rubber eraser or wooden pencil on a table",
        "a top-down photo of a computer mouse, smartphone, glasses or headphones on a table",
        "a top-down photo of a miscellaneous classroom object on a table",
    ],
}

_clip_lock = threading.Lock()
_clip_estado = {"model": None, "preprocess": None, "text_feats": None, "prompt_clases": []}


def _cargar_clip():
    with _clip_lock:
        if _clip_estado["model"] is not None:
            return _clip_estado

        model, preprocess = clip.load("ViT-B/32", device="cpu")
        model.eval()

        prompts = []
        prompt_clases = []
        for clase in CLASES_VALIDAS:
            for p in PROMPTS_CLASE[clase]:
                prompts.append(p)
                prompt_clases.append(clase)

        tokens = clip.tokenize(prompts)
        with torch.no_grad():
            feats = model.encode_text(tokens).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)

        _clip_estado["model"] = model
        _clip_estado["preprocess"] = preprocess
        _clip_estado["text_feats"] = feats.cpu().numpy().astype(np.float32)
        _clip_estado["prompt_clases"] = prompt_clases
        return _clip_estado


def _recortar_con_margen(frame_bgr, bbox_px, margen_frac=0.25, min_px=18):
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_px]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    mx = max(min_px, int(bw * margen_frac))
    my = max(min_px, int(bh * margen_frac))
    rx1, ry1 = max(0, int(x1) - mx), max(0, int(y1) - my)
    rx2, ry2 = min(w, int(x2) + mx), min(h, int(y2) + my)
    if rx2 <= rx1 or ry2 <= ry1:
        return frame_bgr
    return frame_bgr[ry1:ry2, rx1:rx2]


def extraer_embedding_crop(crop_bgr):
    st = _cargar_clip()
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img_t = st["preprocess"](Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        feat = st["model"].encode_image(img_t).float()
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.squeeze(0).cpu().numpy().astype(np.float32)


def _tamano_y_angulo_mm(x1, y1, x2, y2, pts_contorno, calibracion):
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    p_izq = transformar_punto_a_mesa(x1, cy, calibracion)["punto_mesa_mm"]
    p_der = transformar_punto_a_mesa(x2, cy, calibracion)["punto_mesa_mm"]
    p_arr = transformar_punto_a_mesa(cx, y1, calibracion)["punto_mesa_mm"]
    p_aba = transformar_punto_a_mesa(cx, y2, calibracion)["punto_mesa_mm"]
    ancho_mm = float(np.hypot(p_der[0] - p_izq[0], p_der[1] - p_izq[1]))
    largo_mm = float(np.hypot(p_aba[0] - p_arr[0], p_aba[1] - p_arr[1]))
    radio_mm = float(np.clip(0.5 * np.sqrt(max(ancho_mm * largo_mm, 1.0)), 10.0, 75.0))

    ang = 0.0
    if pts_contorno is not None and len(pts_contorno) >= 5:
        rect = cv2.minAreaRect(pts_contorno)
        box = cv2.boxPoints(rect) + np.array([x1, y1], dtype=np.float32)
        pts_mm = [transformar_punto_a_mesa(float(p[0]), float(p[1]), calibracion)["punto_mesa_mm"] for p in box]
        dx1, dy1 = pts_mm[1][0] - pts_mm[0][0], pts_mm[1][1] - pts_mm[0][1]
        dx2, dy2 = pts_mm[2][0] - pts_mm[1][0], pts_mm[2][1] - pts_mm[1][1]
        dx, dy = (dx1, dy1) if (dx1 * dx1 + dy1 * dy1) >= (dx2 * dx2 + dy2 * dy2) else (dx2, dy2)
        ang = float(np.degrees(np.arctan2(dy, dx)))
        while ang > 90.0:
            ang -= 180.0
        while ang <= -90.0:
            ang += 180.0

    return [round(ancho_mm, 1), round(largo_mm, 1)], round(radio_mm, 1), round(ang, 1)


class ClasificadorCelda:
    def __init__(self):
        self._lock = threading.Lock()
        self._fondo_bgr = self._cargar_fondo_disco()
        self._ejemplos = self._cargar_ejemplos_disco()

    def _cargar_fondo_disco(self):
        if os.path.isfile(FONDO_PATH):
            img = cv2.imread(FONDO_PATH)
            if img is not None:
                return img
        return None

    def _cargar_ejemplos_disco(self):
        if not os.path.isfile(EJEMPLOS_PATH):
            return []
        try:
            with open(EJEMPLOS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                validos = []
                for item in data:
                    if item.get("clase") in CLASES_VALIDAS and isinstance(item.get("emb"), list):
                        validos.append({
                            "clase": item["clase"],
                            "etiqueta": str(item.get("etiqueta") or ""),
                            "emb": np.asarray(item["emb"], dtype=np.float32),
                        })
                return validos
        except Exception:
            pass
        return []

    def _guardar_ejemplos_disco(self):
        serial = [
            {
                "clase": e["clase"],
                "etiqueta": e["etiqueta"],
                "emb": [round(float(v), 6) for v in e["emb"].tolist()],
            }
            for e in self._ejemplos
        ]
        with open(EJEMPLOS_PATH, "w", encoding="utf-8") as f:
            json.dump(serial, f, ensure_ascii=False)

    def capturar_fondo(self, frame_bgr):
        if frame_bgr is None:
            raise ValueError("No hay frame de cámara disponible para capturar el fondo.")
        copia = frame_bgr.copy()
        cv2.imwrite(FONDO_PATH, copia)
        with self._lock:
            self._fondo_bgr = copia
        return self.obtener_resumen()

    def borrar_fondo(self):
        with self._lock:
            self._fondo_bgr = None
        if os.path.isfile(FONDO_PATH):
            try:
                os.remove(FONDO_PATH)
            except OSError:
                pass
        return self.obtener_resumen()

    def obtener_resumen(self):
        with self._lock:
            conteo = {c: 0 for c in CLASES_VALIDAS}
            for e in self._ejemplos:
                if e["clase"] in conteo:
                    conteo[e["clase"]] += 1
            return {
                "fondo_capturado": self._fondo_bgr is not None,
                "ejemplos_por_clase": conteo,
                "total_ejemplos": len(self._ejemplos),
            }

    def guardar_ejemplo(self, frame_bgr, bbox_px, clase, etiqueta=""):
        if clase not in CLASES_VALIDAS:
            raise ValueError(f"Clase inválida '{clase}'. Usa una de: {CLASES_VALIDAS}")
        crop = _recortar_con_margen(frame_bgr, bbox_px)
        emb = extraer_embedding_crop(crop)
        with self._lock:
            self._ejemplos.append({
                "clase": clase,
                "etiqueta": str(etiqueta or clase.lower()),
                "emb": emb,
            })
            self._guardar_ejemplos_disco()
        return self.obtener_resumen()

    def limpiar_ejemplos(self, clase=None):
        with self._lock:
            if clase:
                self._ejemplos = [e for e in self._ejemplos if e["clase"] != clase]
            else:
                self._ejemplos = []
            self._guardar_ejemplos_disco()
        return self.obtener_resumen()

    def localizar_objetos(self, frame_bgr, geometria, calibracion):
        if frame_bgr is None or not calibracion or not calibracion.get("valida") or not geometria:
            return []

        dims = geometria.get("dimensiones_mm") or {}
        ancho_mm = float(dims.get("ancho", 0.0))
        alto_mm = float(dims.get("alto", 0.0))
        zonas_geo = geometria.get("zonas_preparacion") or []
        zona_clasif = next((z for z in zonas_geo if z.get("id") == "clasificacion" and len(z.get("poligono_mm") or []) >= 3), None)

        if zona_clasif is not None:
            pol = zona_clasif["poligono_mm"]
            cx_p = sum(float(p[0]) for p in pol) / len(pol)
            cy_p = sum(float(p[1]) for p in pol) / len(pol)
            # Encoge 3% para evitar falsos bordes del contorno exterior de la hoja
            esquinas_mm = [[cx_p + 0.97 * (float(p[0]) - cx_p), cy_p + 0.97 * (float(p[1]) - cy_p)] for p in pol]
        elif ancho_mm > 0.0 and alto_mm > 0.0:
            esquinas_mm = [[5.0, 5.0], [ancho_mm - 5.0, 5.0], [ancho_mm - 5.0, alto_mm - 5.0], [5.0, alto_mm - 5.0]]
        else:
            return []

        pts_area = []
        for pt in esquinas_mm:
            try:
                pts_area.append(transformar_punto_a_imagen(pt[0], pt[1], calibracion)["punto_px"])
            except Exception:
                return []

        h_img, w_img = frame_bgr.shape[:2]
        mask_area = np.zeros((h_img, w_img), dtype=np.uint8)
        cv2.fillPoly(mask_area, [np.asarray(pts_area, dtype=np.int32).reshape((-1, 1, 2))], 255)

        for m in geometria.get("marcadores") or []:
            mcx, mcy = m.get("centro_mm", [0.0, 0.0])
            half = float(m.get("tamano_mm", 45.0)) * 0.5 + 10.0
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
                cv2.fillPoly(mask_area, [np.asarray(pts_m, dtype=np.int32).reshape((-1, 1, 2))], 0)

        area_mask = int(cv2.countNonZero(mask_area))
        if area_mask < 500:
            return []

        with self._lock:
            fondo = self._fondo_bgr.copy() if self._fondo_bgr is not None else None

        lab_act = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

        if fondo is not None and fondo.shape == frame_bgr.shape:
            lab_bg = cv2.cvtColor(cv2.GaussianBlur(fondo, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
            diff_ab = np.hypot(lab_act[:, :, 1] - lab_bg[:, :, 1], lab_act[:, :, 2] - lab_bg[:, :, 2])
            diff_l = np.abs(lab_act[:, :, 0] - lab_bg[:, :, 0])

            edges_act = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 45, 130)
            edges_bg = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(fondo, cv2.COLOR_BGR2GRAY), (3, 3), 0), 45, 130)
            edges_bg_dil = cv2.dilate(edges_bg, np.ones((7, 7), np.uint8))
            bordes_nuevos = cv2.bitwise_and(edges_act, cv2.bitwise_not(edges_bg_dil))

            th_color = np.where((diff_ab > 14.0) | (diff_l > 26.0), 255, 0).astype(np.uint8)
            th_color = cv2.morphologyEx(th_color, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            th = cv2.bitwise_or(th_color, bordes_nuevos)
        else:
            px_area = lab_act[mask_area > 0]
            med_l, med_a, med_b = np.median(px_area[:, 0]), np.median(px_area[:, 1]), np.median(px_area[:, 2])
            diff_ab = np.hypot(lab_act[:, :, 1] - med_a, lab_act[:, :, 2] - med_b)
            diff_l = np.abs(lab_act[:, :, 0] - med_l)
            th = np.where((diff_ab > 14.0) | (diff_l > 26.0), 255, 0).astype(np.uint8)
            th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        th = cv2.bitwise_and(th, mask_area)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cajas = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 350 or area > area_mask * 0.60:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            cajas.append([x, y, x + bw, y + bh])

        # Fusiona piezas pegadas (<=4px) o fragmentos pequenos alineados (ej. tapon + botella)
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
                    dx = max(0, max(ax1, bx1) - min(ax2, bx2))
                    dy = max(0, max(ay1, by1) - min(ay2, by2))
                    cerca_pegados = (dx <= 4 and dy <= 4)
                    min_dim = min(ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1)
                    ov_x = max(0, min(ax2, bx2) - max(ax1, bx1)) / max(1, min(ax2 - ax1, bx2 - bx1))
                    ov_y = max(0, min(ay2, by2) - max(ay1, by1)) / max(1, min(ay2 - ay1, by2 - by1))
                    frag_alineado = (min_dim <= 65) and ((ov_y >= 0.6 and dx <= 55) or (ov_x >= 0.6 and dy <= 55))
                    if cerca_pegados or frag_alineado:
                        ax1, ay1 = min(ax1, bx1), min(ay1, by1)
                        ax2, ay2 = max(ax2, bx2), max(ay2, by2)
                        usadas[j] = True
                        fusionado = True
                usadas[i] = True
                nuevas.append([ax1, ay1, ax2, ay2])
            cajas = nuevas

        objetos = []
        for x1, y1, x2, y2 in cajas:
            bw, bh = x2 - x1, y2 - y1
            if bw * bh > area_mask * 0.65:
                continue
            cx, cy = x1 + bw * 0.5, y1 + bh * 0.5
            try:
                mx, my = transformar_punto_a_mesa(cx, cy, calibracion)["punto_mesa_mm"]
                roi_th = th[int(y1):int(y2), int(x1):int(x2)]
                pts_nz = cv2.findNonZero(roi_th)
                tamano_mm, radio_mm, ang_deg = _tamano_y_angulo_mm(
                    float(x1), float(y1), float(x2), float(y2), pts_nz, calibracion
                )
            except Exception:
                continue

            if max(tamano_mm) > 320.0:
                continue

            objetos.append({
                "bbox_px": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                "centro_px": [round(float(cx), 1), round(float(cy), 1)],
                "centro_mm": [mx, my],
                "tamano_mm": tamano_mm,
                "radio_mm": radio_mm,
                "angulo_mesa_deg": ang_deg,
                "area_px": bw * bh,
            })

        objetos.sort(key=lambda o: -o["area_px"])
        return objetos[:6]

    def clasificar_crop(self, crop_bgr):
        emb = extraer_embedding_crop(crop_bgr)

        with self._lock:
            ejemplos = list(self._ejemplos)

        if ejemplos:
            mejor_por_clase = {}
            for e in ejemplos:
                sim = float(np.dot(emb, e["emb"]))
                c = e["clase"]
                if c not in mejor_por_clase or sim > mejor_por_clase[c][0]:
                    mejor_por_clase[c] = (sim, e["etiqueta"])
            clase_ej, (sim_ej, etiq_ej) = max(mejor_por_clase.items(), key=lambda kv: kv[1][0])
            if sim_ej >= 0.78:
                return clase_ej, round(sim_ej, 3), f"ejemplo:{etiq_ej}"

        st = _cargar_clip()
        sims = st["text_feats"] @ emb
        max_clase = {c: -1.0 for c in CLASES_VALIDAS}
        for idx, c in enumerate(st["prompt_clases"]):
            val = float(sims[idx])
            if val > max_clase[c]:
                max_clase[c] = val

        scores = np.array([max_clase[c] * 22.0 for c in CLASES_VALIDAS], dtype=np.float64)
        scores -= np.max(scores)
        probs = np.exp(scores) / np.sum(np.exp(scores))
        best_i = int(np.argmax(probs))
        best_prob = float(probs[best_i])
        best_clase = CLASES_VALIDAS[best_i] if best_prob >= 0.35 else "Otros"
        return best_clase, round(best_prob, 3), "clip_zero_shot"

    def detectar_y_clasificar(self, frame_bgr, geometria, calibracion):
        objetos = self.localizar_objetos(frame_bgr, geometria, calibracion)
        detecciones = []
        for obj in objetos:
            crop = _recortar_con_margen(frame_bgr, obj["bbox_px"])
            clase, conf, origen = self.clasificar_crop(crop)
            detecciones.append({
                "clase": clase,
                "clase_original": origen,
                "confianza": conf,
                "bbox_px": obj["bbox_px"],
                "centro_px": obj["centro_px"],
                "centro_mm": obj["centro_mm"],
                "tamano_mm": obj["tamano_mm"],
                "radio_mm": obj["radio_mm"],
                "angulo_mesa_deg": obj["angulo_mesa_deg"],
            })
        return detecciones


clasificador_celda = ClasificadorCelda()
