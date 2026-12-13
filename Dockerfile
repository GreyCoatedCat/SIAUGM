# Image server SIA UGM (CPU). Cocok untuk Hugging Face Spaces (SDK Docker), Cloud Run, Railway, VPS, dll.
# Butuh RAM sekitar 2 GB (dua model kecil: embedding + reranker).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

# Hugging Face Spaces menjalankan container sebagai UID 1000; SQLite & cache model butuh folder yang bisa ditulis.
RUN useradd -m -u 1000 user
WORKDIR /app
RUN chown user:user /app

# torch versi CPU (±200 MB, bukan ±2 GB versi CUDA)
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
# Koneksi lambat/putus-putus: tunggu lebih lama dan ulangi unduhan yang gagal.
ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    HF_HUB_DOWNLOAD_TIMEOUT=120 \
    HF_HUB_ETAG_TIMEOUT=60
COPY requirements.txt .
RUN pip install -r requirements.txt

USER user
# Unduh model embedding + reranker saat build agar server cepat siap dan tidak bergantung internet saat start.
RUN python -c "from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer as T; \
m = 'intfloat/multilingual-e5-small'; T.from_pretrained(m); AutoModel.from_pretrained(m); \
r = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'; T.from_pretrained(r); AutoModelForSequenceClassification.from_pretrained(r)"

COPY --chown=user:user . .
ENV HF_HUB_OFFLINE=1

EXPOSE 7860
CMD ["python", "app.py"]
