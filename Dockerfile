# CPU image. For NVIDIA GPUs use Dockerfile.cuda.
#   docker build -t agentic-ai .
#   docker run -p 8000:8000 -v agentic_data:/app/data -v agentic_models:/app/models agentic-ai
FROM node:22-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# llama.cpp is compiled from source here: the prebuilt Linux CPU wheels are not reliable.
FROM python:3.12 AS llama-build
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build && rm -rf /var/lib/apt/lists/*
RUN pip wheel --no-cache-dir --no-binary llama-cpp-python --no-deps -w /wheels llama-cpp-python==0.3.19

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOST=0.0.0.0 PORT=8000 DEVICE=cpu DATA_DIR=/app/data MODELS_DIR=/app/models
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
COPY --from=llama-build /wheels /wheels
RUN pip install -r requirements.txt && pip install /wheels/llama_cpp_python-*.whl && python -c "import llama_cpp"
COPY . .
COPY --from=web /web/dist ./web/dist
VOLUME ["/app/data", "/app/models"]
EXPOSE 8000
CMD ["python", "main.py", "serve"]
