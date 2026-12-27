FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# CPU-only PyTorch (the default PyPI build pulls in gigabytes of CUDA)
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV MAX_STORED_ANALYSES=10 MAX_IMAGE_PIXELS=16000000

# one worker, one thread: requests queue, so memory use stays predictable
CMD exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 1 --timeout 0 app:app
