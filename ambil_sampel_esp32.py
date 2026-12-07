# ============================================================
# Ambil foto sampel dari ESP32-CAM untuk menambah dataset
# (supaya model lebih cocok dengan karakter kamera ESP32).
#
# Laptop harus tersambung ke Wi-Fi ShoeSense-CAM.
# Contoh:
#   python ambil_sampel_esp32.py rapi 25
#   python ambil_sampel_esp32.py berantakan 25 --jeda 3
# Foto disimpan ke  datasets/<kelas>/esp32_001.jpg dst.
# Atur posisi/sepatu di antara pengambilan; ada jeda (detik).
# ============================================================
import argparse
import os
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("kelas", help="nama folder kelas, mis. rapi / berantakan")
ap.add_argument("jumlah", type=int, nargs="?", default=25)
ap.add_argument("--jeda", type=float, default=3.0, help="detik antar foto")
ap.add_argument("--url", default="http://192.168.4.1")
ap.add_argument("--dataset", default="datasets")
a = ap.parse_args()

folder = os.path.join(a.dataset, a.kelas)
os.makedirs(folder, exist_ok=True)
mulai = len([f for f in os.listdir(folder) if f.startswith("esp32_")])

for i in range(a.jumlah):
    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/capture", timeout=5) as r:
            data = r.read()
    except Exception as e:
        print(f"[{i + 1}/{a.jumlah}] gagal: {e}")
        time.sleep(a.jeda)
        continue
    path = os.path.join(folder, f"esp32_{mulai + i + 1:03d}.jpg")
    with open(path, "wb") as f:
        f.write(data)
    print(f"[{i + 1}/{a.jumlah}] tersimpan: {path}")
    time.sleep(a.jeda)
