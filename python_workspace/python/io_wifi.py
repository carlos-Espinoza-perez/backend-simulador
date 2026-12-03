import json
import os
import urllib.error
import urllib.request

# Configurar las URLs reales del modulo Wi-Fi (ESP32) cuando se conecte en el laboratorio
PINZA_WIFI_URL = ""
SENSOR_WIFI_URL = ""
TIMEOUT_WIFI_SEC = 2.5


def _detectar_client_id():
    partes = os.path.abspath(__file__).replace("\\", "/").split("/")
    if "users" in partes:
        idx = partes.index("users")
        if idx + 1 < len(partes):
            return partes[idx + 1]
    return ""


def _actualizar_pinza_3d(cerrar):
    base = (os.environ.get("IRC5_BACKEND_PROXY") or "http://127.0.0.1:5000").rstrip("/")
    val = 1 if cerrar else 0
    headers = {"Content-Type": "application/json"}
    cid = _detectar_client_id()
    if cid:
        headers["X-Client-ID"] = cid
    for sig, v in (("DQ2", val), ("DQ0", val), ("DQ1", val)):
        req = urllib.request.Request(
            f"{base}/api/virtual_io/signal/update",
            data=json.dumps({"name": sig, "value": v, "sync_controller": False}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=0.6).close()
        except Exception:
            pass


def controlar_pinza(cerrar, url=PINZA_WIFI_URL):
    accion = "cerrar" if cerrar else "abrir"
    _actualizar_pinza_3d(cerrar)
    if not url:
        print(f"[WIFI-SIM] Pinza -> {accion}")
        return {"success": True, "simulado": True, "accion": accion}

    payload = json.dumps({"accion": accion, "estado": 1 if cerrar else 0}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_WIFI_SEC) as resp:
            cuerpo = resp.read().decode("utf-8", errors="ignore").strip()
            return {"success": True, "accion": accion, "respuesta": cuerpo}
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise RuntimeError(f"Error Wi-Fi al {accion} pinza en {url}: {e}") from e


def confirmar_pieza_cerca(url=SENSOR_WIFI_URL):
    if not url:
        print("[WIFI-SIM] Sensor confirmacion -> SI")
        return True

    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_WIFI_SEC) as resp:
            raw = resp.read().decode("utf-8", errors="ignore").strip()
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise RuntimeError(f"Error Wi-Fi al leer sensor en {url}: {e}") from e

    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for clave in ("presente", "pieza", "cerca", "ok", "confirmado", "valor"):
                if clave in data:
                    val = data[clave]
                    if isinstance(val, bool):
                        return val
                    if isinstance(val, (int, float)):
                        return val > 0
                    return str(val).strip().lower() in ("si", "sí", "true", "1", "yes")
        elif isinstance(data, bool):
            return data
        elif isinstance(data, (int, float)):
            return data > 0
    except json.JSONDecodeError:
        pass

    return raw.lower() in ("si", "sí", "true", "1", "yes", "ok")


if __name__ == "__main__":
    print("Sensor:", confirmar_pieza_cerca())
    print("Cerrar:", controlar_pinza(True))
    print("Abrir:", controlar_pinza(False))
