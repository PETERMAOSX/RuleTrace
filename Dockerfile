# Self-hosted demo (also works on ModelScope Studio / any Docker host).
#   docker build -t ruletrace-demo .
#   docker run --rm -p 7860:7860 -v $PWD/packs:/app/packs ruletrace-demo
# GPU: build FROM an onnxruntime-gpu capable CUDA image and install onnxruntime-gpu instead of onnxruntime.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-noto-cjk libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY demo/requirements.txt /app/demo/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r demo/requirements.txt
COPY ruletrace /app/ruletrace
COPY demo /app/demo
COPY packs /app/packs
ENV RULETRACE_PACKS=/app/packs GRADIO_SERVER_NAME=0.0.0.0 PORT=7860 HOME=/tmp
# download the pose model weights at build time so the first request is not slow
RUN python -c "from ruletrace.pose import get_model; get_model('balanced', 'cpu')" || true
EXPOSE 7860
CMD ["python", "demo/app.py"]
