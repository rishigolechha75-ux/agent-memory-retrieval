FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY memret ./memret

# "bge" downloads BAAI/bge-small-en-v1.5 on first request; "hashing" needs no model
ENV MEMRET_ENCODER=bge
EXPOSE 8000
CMD ["uvicorn", "memret.api:app", "--host", "0.0.0.0", "--port", "8000"]
