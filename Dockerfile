# Image dasar: samakan versi Python dengan lokal (kelompok pakai 3.13)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependensi
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt

# Salin kode + model
COPY app.py fitur.py model_terbaik.joblib ./
COPY templates ./templates

# Jalankan sebagai user biasa (bukan root)
RUN useradd -m appuser
USER appuser

# Hanya 1 port yang dibuka: 8085
EXPOSE 8085

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8085/health')" || exit 1

# Cara menjalankan digabung di sini (gunicorn = server produksi untuk Flask)
CMD ["gunicorn", "-b", "0.0.0.0:8085", "-w", "2", "--timeout", "60", "app:app"]
