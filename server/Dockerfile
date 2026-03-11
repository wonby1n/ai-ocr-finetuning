FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app

# 시스템 패키지
RUN apt-get update && apt-get install -y \
    fonts-nanum \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python 패키지
COPY requirements.txt .
COPY server/requirements-server.txt .
RUN pip install --no-cache-dir -r requirements.txt -r requirements-server.txt

# 소스 복사
COPY scripts/ scripts/
COPY configs/ configs/
COPY server/ server/

# 파인튜닝된 모델 (빌드 시 포함하거나 볼륨 마운트로 대체)
# COPY outputs/checkpoints/ outputs/checkpoints/

EXPOSE 8000

ENV OCR_MODEL=qwen
ENV BASE_MODEL=Qwen/Qwen2.5-VL-2B-Instruct
ENV LORA_PATH=outputs/checkpoints/qwen_lora/lora_adapter
ENV USE_4BIT=true

CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
