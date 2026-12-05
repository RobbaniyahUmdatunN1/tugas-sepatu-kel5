# ============================================================
# PSD - Deteksi RAPI / BERANTAKAN secara real-time dari kamera
#
# Pemakaian:
#   python psd_realtime.py            -> kamera nomor 0 (webcam laptop)
#   python psd_realtime.py 1          -> kamera nomor 1 (mis. HP via DroidCam/Iriun)
#   python psd_realtime.py http://192.168.1.5:8080/video   -> stream URL (IP Webcam)
#
# Tombol:  q = keluar | r = putar 90 derajat | s = simpan screenshot
# ============================================================
import sys
import time
import threading
from collections import deque

import cv2
import joblib
import pandas as pd

import fitur as F

MODEL_PATH = "model_terbaik.joblib"
AMBANG_YAKIN = 0.60     # di bawah ini ditampilkan "TIDAK YAKIN"
JEDA_PREDIKSI = 0.5     # detik antar prediksi
JUMLAH_SMOOTH = 5       # rata-rata N prediksi terakhir (biar tidak berkedip)

# ---------------- sumber kamera ----------------
sumber = sys.argv[1] if len(sys.argv) > 1 else "0"
if sumber.isdigit():
    sumber = int(sumber)
    cap = cv2.VideoCapture(sumber, cv2.CAP_DSHOW) if sys.platform == "win32" \
        else cv2.VideoCapture(sumber)
else:
    cap = cv2.VideoCapture(sumber)

if not cap.isOpened():
    sys.exit(f"Kamera/stream '{sumber}' tidak bisa dibuka. "
             "Coba nomor kamera lain (0, 1, 2) atau cek URL-nya.")

bundle = joblib.load(MODEL_PATH)
model, scaler, fitur_cols = bundle["model"], bundle["scaler"], bundle["features"]

# ---------------- thread prediksi (supaya video tidak patah-patah) ----------------
frame_terbaru = None
lock = threading.Lock()
hasil_proba = deque(maxlen=JUMLAH_SMOOTH)
berjalan = True


def worker():
    while berjalan:
        with lock:
            frame = None if frame_terbaru is None else frame_terbaru.copy()
        if frame is None:
            time.sleep(0.05)
            continue
        try:
            rgb, gray = F.dari_frame(frame)
            wajib, tambahan = F.ekstrak_semua(rgb, gray)
            X = pd.DataFrame([{**wajib, **tambahan}])[fitur_cols]
            proba = model.predict_proba(scaler.transform(X))[0]
            hasil_proba.append(dict(zip(model.classes_, proba)))
        except Exception as e:  # jangan sampai thread mati
            print("Error prediksi:", e)
        time.sleep(JEDA_PREDIKSI)


threading.Thread(target=worker, daemon=True).start()

# ---------------- loop tampilan ----------------
putar = 0
rotasi = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
          cv2.ROTATE_90_COUNTERCLOCKWISE]

while True:
    ok, frame = cap.read()
    if not ok:
        print("Gagal membaca frame, stream terputus.")
        break
    if rotasi[putar] is not None:
        frame = cv2.rotate(frame, rotasi[putar])

    with lock:
        frame_terbaru = frame

    tampil = frame.copy()
    if hasil_proba:
        kelas = list(hasil_proba[0].keys())
        rata = {k: sum(p[k] for p in hasil_proba) / len(hasil_proba) for k in kelas}
        label = max(rata, key=rata.get)
        yakin = rata[label]

        if yakin < AMBANG_YAKIN:
            teks, warna = f"TIDAK YAKIN ({label} {yakin * 100:.0f}%)", (0, 200, 255)
        else:
            teks = f"{label.upper()} ({yakin * 100:.0f}%)"
            warna = (0, 0, 255) if "berantakan" in label.lower() else (0, 180, 0)

        cv2.rectangle(tampil, (0, 0), (tampil.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(tampil, teks, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, warna, 2)
        detail = " | ".join(f"{k}: {v * 100:.0f}%" for k, v in rata.items())
        cv2.putText(tampil, detail, (10, tampil.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    else:
        cv2.putText(tampil, "Menghitung...", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    cv2.imshow("PSD - Deteksi Kerapian (q=keluar, r=putar, s=simpan)", tampil)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k == ord("r"):
        putar = (putar + 1) % 4
    elif k == ord("s"):
        nama = f"snapshot_{int(time.time())}.jpg"
        cv2.imwrite(nama, tampil)
        print("Tersimpan:", nama)

berjalan = False
cap.release()
cv2.destroyAllWindows()
