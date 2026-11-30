FROM python:3.11-slim

# Build deps for dlib/face_recognition
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake \
    libopenblas-dev liblapack-dev \
    libx11-dev libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
# index.pkl is not baked in: mount it at /app/index.pkl or set INDEX_URL.

ENV PORT=8000
EXPOSE 8000
CMD ["python", "app.py"]
