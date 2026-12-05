# ============================================================
# Web app klasifikasi kerapian sepatu (Flask)
# Endpoint:
#   GET  /         -> halaman web (upload / ambil foto / kamera live)
#   POST /predict  -> form-data 'image' -> JSON hasil prediksi
#   GET  /health   -> cek server hidup
# ============================================================
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

import fitur as F

MODEL_PATH = os.environ.get("MODEL_PATH", "model_terbaik.joblib")
AMBANG_YAKIN = float(os.environ.get("AMBANG_YAKIN", "0.60"))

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


@app.get("/")
def index():
    return render_template("index.html", ambang=AMBANG_YAKIN, model=nama_model)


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
