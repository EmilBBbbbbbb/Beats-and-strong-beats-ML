FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY weights /app/weights
COPY beats.py /app/beats.py

# Verify offline execution with:
# docker build -t qildo-beats .
# docker run --rm --network=none -v /path/to/audio:/data qildo-beats python beats.py /data/song.wav /data/out.json
ENTRYPOINT ["python", "beats.py"]
