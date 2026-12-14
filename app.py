# ============================================================
# Web app klasifikasi kerapian sepatu (Flask)
# Endpoint:
#   GET  /         -> halaman web (upload / ambil foto / kamera live)
#   POST /predict  -> form-data 'image' -> JSON hasil prediksi
#   GET  /health   -> cek server hidup
# ============================================================
import os
import base64
import ipaddress
import json
import urllib.parse
import urllib.request
import cv2
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

import fitur as F

MODEL_PATH = os.environ.get("MODEL_PATH", "model_terbaik.joblib")
AMBANG_YAKIN = float(os.environ.get("AMBANG_YAKIN", "0.60"))

ESP32_URL_DEFAULT = os.environ.get("ESP32_URL", "http://192.168.4.1")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # maks 10 MB per upload

try:
    bundle = joblib.load(MODEL_PATH)
    model, scaler, fitur_cols = bundle["model"], bundle["scaler"], bundle["features"]
    nama_model = bundle.get("nama_model", type(model).__name__)
except Exception as e:  # versi scikit-learn beda / file model tidak ada
    raise SystemExit(
        f"Gagal memuat model '{MODEL_PATH}': {e}\n"
        "Pastikan model_terbaik.joblib ada dan versi scikit-learn di "
        "requirements.txt SAMA dengan saat training."
    )


def prediksi_bgr(bgr):
    rgb, gray = F.dari_frame(bgr)
    wajib, tambahan = F.ekstrak_semua(rgb, gray)
    X = pd.DataFrame([{**wajib, **tambahan}])[fitur_cols]
    proba = model.predict_proba(scaler.transform(X))[0]
    proba = {str(k): float(v) for k, v in zip(model.classes_, proba)}
    label = max(proba, key=proba.get)
    return {
        "label": label,
        "yakin": proba[label],
        "tidak_yakin": proba[label] < AMBANG_YAKIN,
        "proba": proba,
        "model": nama_model,
    }


# ---------------- ESP32-CAM (firmware ESP32 TIDAK diubah) ----------------
def url_esp32_valid(url):
    """Hanya izinkan http ke IP jaringan lokal atau shoesense-cam.local
    (mencegah server dipakai untuk mengakses alamat internet sembarangan)."""
    try:
        p = urllib.parse.urlparse(url)
        host = p.hostname
    except ValueError:
        return False
    if p.scheme != "http" or not host:
        return False
    if host == "shoesense-cam.local":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private and not ip.is_loopback


def esp32_get(base, path, timeout=5, maks=5 * 1024 * 1024):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as r:
        return r.read(maks)


def ambil_base():
    base = (request.values.get("url") or ESP32_URL_DEFAULT).strip()
    return base if url_esp32_valid(base) else None


@app.after_request
def cors(resp):
    """Izinkan halaman statis (GitHub Pages) memanggil API prediksi."""
    if request.path in ("/predict", "/health"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


@app.get("/")
def index():
    return render_template("index.html", ambang=AMBANG_YAKIN, model=nama_model,
                           esp32_url=ESP32_URL_DEFAULT)


@app.get("/esp32/status")
def esp32_status():
    base = ambil_base()
    if base is None:
        return jsonify(error="Alamat ESP32 tidak valid (harus http://IP-lokal)."), 400
    try:
        return jsonify(json.loads(esp32_get(base, "/status", timeout=3)))
    except Exception as e:
        return jsonify(error=f"ESP32 tidak terjangkau: {e}"), 502


@app.post("/esp32/predict")
def esp32_predict():
    base = ambil_base()
    if base is None:
        return jsonify(error="Alamat ESP32 tidak valid (harus http://IP-lokal)."), 400
    try:
        jpeg = esp32_get(base, "/capture")
    except Exception as e:
        return jsonify(error=f"Gagal ambil foto dari ESP32: {e}"), 502
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="Respons ESP32 bukan gambar yang valid."), 502

    hasil = prediksi_bgr(bgr)
    hasil["gambar"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()

    # Opsional: LED ESP32 menyala jika berantakan (best-effort)
    if request.values.get("led") == "1":
        nyala = "berantakan" in hasil["label"].lower() and not hasil["tidak_yakin"]
        try:
            esp32_get(base, f"/led?state={'on' if nyala else 'off'}", timeout=2)
            hasil["led"] = "on" if nyala else "off"
        except Exception:
            hasil["led"] = "gagal"
    return jsonify(hasil)


@app.get("/health")
def health():
    return jsonify(status="ok", model=nama_model)


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="Kirim file dengan nama field 'image'."), 400
    data = np.frombuffer(f.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="File bukan gambar yang valid."), 400
    return jsonify(prediksi_bgr(bgr))


if __name__ == "__main__":  # hanya untuk tes lokal tanpa Docker
    app.run(host="0.0.0.0", port=8085, debug=False)
