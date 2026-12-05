# Klasifikasi Kerapian Sepatu (PSD - Kelompok 5)

Web app untuk mengklasifikasikan foto/kamera apakah susunan sepatu **rapi** atau **berantakan**.
Fitur: mean/std/skewness RGB + GLCM (energi, entropy, kontras, korelasi, homogenitas)
+ fitur tepi, LBP, dan variasi antar blok. Model dilatih dengan scikit-learn.

## Struktur
| File | Fungsi |
|---|---|
| `Dockerfile` | Membangun image + perintah menjalankan app (gunicorn) |
| `docker-compose.yml` | Menjalankan image (port 8085) |
| `requirements.txt` | Dependensi Python |
| `app.py` | Web app Flask |
| `fitur.py` | Ekstraksi fitur (sama dengan saat training) |
| `templates/index.html` | Tampilan web |
| `model_terbaik.joblib` | Model hasil training |
| `psd_ekstraksi_gambar.py` | Script training (dijalankan lokal, bukan di Docker) |

## Menjalankan
```bash
docker compose up -d --build
```
Buka `http://localhost:8085` (atau `http://IP_SERVER:8085`).

Perintah lain:
```bash
docker compose logs -f      # lihat log
docker compose down         # berhenti
```

## Training ulang model
```bash
python psd_ekstraksi_gambar.py      # butuh folder dataset/<kelas>/...
```
Salin `model_terbaik.joblib` yang baru ke root project, lalu `docker compose up -d --build`.
**Versi scikit-learn di `requirements.txt` harus sama dengan saat training.**

## API
`POST /predict` (form-data, field `image`) -> JSON `{label, yakin, tidak_yakin, proba, model}`
`GET /health` -> `{"status":"ok"}`

## Catatan
- Kamera live di browser butuh `localhost` atau HTTPS. Lewat HTTP biasa gunakan tombol "Ambil foto".
- Hasil paling bagus kalau sudut dan pencahayaan foto mirip data latih.
