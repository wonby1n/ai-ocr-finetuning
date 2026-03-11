#!/bin/bash
# ========================================
# 한국 운전면허증/여권 OCR 파인튜닝 파이프라인
# ========================================

set -e
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "========================================"
echo " 한국 OCR 파인튜닝 파이프라인 시작"
echo "========================================"

# ── STEP 1: 패키지 설치 ──────────────────
echo ""
echo "[1/5] 패키지 설치 중..."
pip install -r requirements.txt -q

# 한국어 폰트 설치 (Ubuntu/Debian)
if command -v apt-get &>/dev/null; then
    sudo apt-get install -y fonts-nanum 2>/dev/null || true
fi

# ── STEP 2: 합성 데이터 생성 ─────────────
echo ""
echo "[2/5] 합성 학습 데이터 생성 중..."
echo "  - 운전면허증 500개"
python scripts/data_gen/generate_driver_license.py \
    --output data/synthetic/driver_license \
    --num 500

echo "  - 여권 500개"
python scripts/data_gen/generate_passport.py \
    --output data/synthetic/passport \
    --num 500

# ── STEP 3: 데이터셋 준비 ────────────────
echo ""
echo "[3/5] HuggingFace 데이터셋 형식 변환 중..."
python scripts/data_gen/prepare_dataset.py \
    --dl-dir data/synthetic/driver_license \
    --pp-dir data/synthetic/passport \
    --output data/processed

# ── STEP 4: 파인튜닝 ─────────────────────
echo ""
echo "[4/5] 모델 파인튜닝 시작..."
echo "  GPU 메모리에 따라 모델 선택:"
echo "  - VRAM ≥ 12GB: Qwen2.5-VL-2B + QLoRA (권장)"
echo "  - VRAM < 12GB: Donut (경량)"
echo ""

# GPU 메모리 체크
VRAM_GB=0
if command -v nvidia-smi &>/dev/null; then
    VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    VRAM_GB=$((VRAM_MB / 1024))
    echo "  감지된 VRAM: ${VRAM_GB}GB"
fi

if [ "$VRAM_GB" -ge 12 ] 2>/dev/null; then
    echo "  → Qwen2.5-VL-2B + QLoRA 파인튜닝"
    python scripts/train/train_qwen_lora.py \
        --model_name_or_path "Qwen/Qwen2.5-VL-2B-Instruct" \
        --dataset_path "data/processed/ocr_dataset" \
        --use_4bit true \
        --lora_r 16 \
        --lora_alpha 32 \
        --output_dir "outputs/checkpoints/qwen_lora" \
        --num_train_epochs 3 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --warmup_ratio 0.05 \
        --lr_scheduler_type "cosine" \
        --logging_steps 10 \
        --eval_strategy "epoch" \
        --save_strategy "epoch" \
        --fp16 false \
        --bf16 true \
        --report_to "tensorboard"
else
    echo "  → Donut (경량) 파인튜닝"
    python scripts/train/train_donut.py \
        --dataset-path "data/processed/ocr_dataset" \
        --output-dir "outputs/checkpoints/donut" \
        --epochs 10 \
        --batch-size 2 \
        --lr 3e-5
fi

# ── STEP 5: 평가 ─────────────────────────
echo ""
echo "[5/5] 모델 평가 중..."

if [ "$VRAM_GB" -ge 12 ] 2>/dev/null; then
    MODEL_TYPE="qwen"
    LORA_PATH="outputs/checkpoints/qwen_lora/lora_adapter"
else
    MODEL_TYPE="donut"
    LORA_PATH=""
fi

python scripts/inference/evaluate.py \
    --model "$MODEL_TYPE" \
    --dataset-path "data/processed/ocr_dataset" \
    --doc-type "driver_license" \
    --max-samples 50 \
    ${LORA_PATH:+--lora-path "$LORA_PATH"}

python scripts/inference/evaluate.py \
    --model "$MODEL_TYPE" \
    --dataset-path "data/processed/ocr_dataset" \
    --doc-type "passport" \
    --max-samples 50 \
    ${LORA_PATH:+--lora-path "$LORA_PATH"}

echo ""
echo "========================================"
echo " 파이프라인 완료!"
echo " 결과: outputs/results/"
echo " TensorBoard: tensorboard --logdir outputs/checkpoints/"
echo "========================================"
