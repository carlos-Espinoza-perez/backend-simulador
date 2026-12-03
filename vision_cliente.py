import json
import os
import urllib.error
import urllib.request


class VisionClient:
    """Cliente ligero para controlar la cámara, seleccionar modelos y leer detecciones desde Python."""

    def __init__(self, base_url=None, timeout=3.0):
        url = base_url or os.environ.get("IRC5_BACKEND_PROXY") or "http://127.0.0.1:5000"
        self.base_url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, path, method="GET", payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {e.code} en {path}: {body}") from e

    def listar_modelos(self):
        return self._request("/api/vision/modelos")

    def seleccionar_modelo(self, modelo):
        return self._request("/api/vision/modelo", method="POST", payload={"modelo": modelo})

    def obtener_estado(self):
        return self._request("/api/vision/estado")

    def obtener_detecciones(self):
        return self._request("/api/vision/detecciones")

    def configurar_camara(self, fuente="camara_fisica", indice_camara=0, activa=True, modelo=None):
        payload = {"fuente": fuente, "indice_camara": indice_camara, "activa": activa}
        if modelo is not None:
            payload["modelo"] = modelo
        return self._request("/api/vision/configurar", method="POST", payload=payload)

    def calibrar_mesa(self):
        self.seleccionar_modelo("aruco")
        res = self._request("/api/vision/calibracion/calcular", method="POST", payload={"usar_aruco": True})
        self._request("/api/vision/calibracion/guardar", method="POST", payload={})
        return res

    def obtener_zonas(self):
        return self._request("/api/vision/zonas")

    def proyectar_3d(self, piezas):
        return self._request("/api/vision/proyectar-3d", method="POST", payload={"piezas": piezas})
