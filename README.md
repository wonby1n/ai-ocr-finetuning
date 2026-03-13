# 한국 신분증 OCR 파인튜닝 & 서버

운전면허증, 여권 이미지에서 구조화된 정보를 추출하는 AI OCR 파이프라인.
파인튜닝 + FastAPI 서버 배포까지 포함.

---

## 목차

1. [How to Use (팀원용)](#how-to-use-팀원용)
2. [모델 선택](#모델-선택)
3. [환경 설정](#환경-설정)
4. [파인튜닝 파이프라인](#파인튜닝-파이프라인)
5. [FastAPI 서버 배포](#fastapi-서버-배포)
6. [API 사용법](#api-사용법)
7. [추출 필드](#추출-필드)
8. [데이터셋](#데이터셋)
9. [프로젝트 구조](#프로젝트-구조)

---

## How to Use (팀원용)

파인튜닝된 모델은 HuggingFace Hub에 올라가 있어요.
별도 학습 없이 바로 불러와서 쓸 수 있습니다.

**모델 주소:** https://huggingface.co/wonby1n/korean-ocr-donut

### 방법 1: Python에서 직접 사용

```python
from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

# 모델 로드 (처음 실행 시 자동 다운로드)
model = VisionEncoderDecoderModel.from_pretrained("wonby1n/korean-ocr-donut")
processor = DonutProcessor.from_pretrained("wonby1n/korean-ocr-donut")

model.eval()
if torch.cuda.is_available():
    model = model.cuda()

# 이미지 추론
image = Image.open("path/to/license.jpg").convert("RGB")
pixel_values = processor(image, return_tensors="pt").pixel_values
if torch.cuda.is_available():
    pixel_values = pixel_values.cuda()

task_prompt = "<s_driver_license>"
decoder_input_ids = processor.tokenizer(
    task_prompt, add_special_tokens=False, return_tensors="pt"
).input_ids
if torch.cuda.is_available():
    decoder_input_ids = decoder_input_ids.cuda()

outputs = model.generate(
    pixel_values,
    decoder_input_ids=decoder_input_ids,
    max_length=model.decoder.config.max_position_embeddings,
    early_stopping=True,
    pad_token_id=processor.tokenizer.pad_token_id,
    eos_token_id=processor.tokenizer.eos_token_id,
    use_cache=True,
    num_beams=1,
    bad_words_ids=[[processor.tokenizer.unk_token_id]],
    return_dict_in_generate=True,
)

sequence = processor.batch_decode(outputs.sequences)[0]
sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(
    processor.tokenizer.pad_token, ""
)
result = processor.token2json(sequence)
print(result)
```

### 방법 2: FastAPI 서버로 사용 (권장)

```bash
# 패키지 설치
pip install torch transformers accelerate fastapi uvicorn[standard] python-multipart Pillow

# 서버 실행
OCR_MODEL=donut \
DONUT_PATH=wonby1n/korean-ocr-donut \
uvicorn server.main:app --host 0.0.0.0 --port 8000 --workers 1
```

서버 뜨면 `http://localhost:8000/docs` 에서 바로 테스트 가능

```bash
# 운전면허증 OCR
curl -X POST http://localhost:8000/ocr/driver-license \
    -F "file=@license.jpg"

# 여권 OCR
curl -X POST http://localhost:8000/ocr/passport \
    -F "file=@passport.jpg"
```

### 방법 3: Python requests로 서버 호출

```python
import requests

with open("license.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/ocr/driver-license",
        files={"file": ("license.jpg", f, "image/jpeg")},
    )

data = response.json()
print(data["data"]["name"])           # 성명
print(data["data"]["license_number"]) # 면허번호
```

---

## 모델 선택

| 모델 | VRAM | 파라미터 | 정확도 | 속도 | 추천 상황 |
|------|------|---------|--------|------|----------|
| **Qwen2.5-VL-2B + QLoRA** | ≥ 12GB | 2B | 높음 | 중간 | GPU 서버 운영 |
| **Donut** | ≥ 4GB | 200M | 중간 | 빠름 | 로컬 / 소형 GPU |

> 모르겠으면 **Donut 먼저** 돌려보고, GPU 여유 있으면 **Qwen2.5-VL**로 전환

---

## 환경 설정

### 요구사항

- Python 3.10+
- CUDA 12.1+ (GPU 사용 시)
- 한국어 폰트 (합성 데이터 생성 시 필요)

### 설치

```bash
# 1. 저장소 클론
git clone <repo-url>
cd ai-ocr2

# 2. 가상환경 생성 (권장)
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
# .venv\Scripts\activate       # Windows

# 3. 패키지 설치
pip install -r requirements.txt

# 4. 한국어 폰트 설치 (Ubuntu)
sudo apt-get install -y fonts-nanum
```

### GPU 확인

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 파인튜닝 파이프라인

### 전체 자동 실행 (권장)

```bash
bash run_pipeline.sh
```

GPU 메모리를 자동 감지해서 Qwen2.5-VL 또는 Donut 중 적합한 모델로 실행합니다.

---

### 단계별 수동 실행

#### Step 1. 합성 데이터 생성

실제 신분증 데이터는 개인정보보호법으로 공개 불가하므로 합성 이미지를 생성합니다.

```bash
# 운전면허증 합성 이미지 생성
python scripts/data_gen/generate_driver_license.py \
    --output data/synthetic/driver_license \
    --num 500

# 여권 합성 이미지 생성
python scripts/data_gen/generate_passport.py \
    --output data/synthetic/passport \
    --num 500
```

생성 결과:
```
data/synthetic/driver_license/
├── images/          # dl_00000.jpg ~ dl_00499.jpg
└── annotations.json # 각 이미지의 정답 레이블
```

#### Step 2. 공개 데이터셋 추가 (선택)

```bash
# 사용 가능한 데이터셋 목록 확인
python scripts/data_gen/download_public_datasets.py --list

# SynthDoG-ko 다운로드 (Naver CLOVA 한국어 문서 데이터)
python scripts/data_gen/download_public_datasets.py \
    --synthdog-ko \
    --num-samples 5000 \
    --output data/raw

# CORD-v2 (영수증 구조화 추출 - 패턴 학습용)
python scripts/data_gen/download_public_datasets.py \
    --cord \
    --output data/raw
```

> AIHUB (https://www.aihub.or.kr) 에서 "한국어 글자체 이미지", "공공행정문서 OCR" 신청하면 더 좋은 데이터 확보 가능

#### Step 3. HuggingFace 데이터셋 형식 변환

```bash
python scripts/data_gen/prepare_dataset.py \
    --dl-dir data/synthetic/driver_license \
    --pp-dir data/synthetic/passport \
    --output data/processed
```

train 80% / val 10% / test 10% 로 자동 분할됩니다.

#### Step 4. 파인튜닝

**Qwen2.5-VL-2B + QLoRA** (VRAM ≥ 12GB)

```bash
python scripts/train/train_qwen_lora.py \
    --model_name_or_path Qwen/Qwen2.5-VL-2B-Instruct \
    --dataset_path data/processed/ocr_dataset \
    --use_4bit true \
    --lora_r 16 \
    --lora_alpha 32 \
    --output_dir outputs/checkpoints/qwen_lora \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --bf16 true \
    --report_to tensorboard
```

**Donut** (VRAM < 12GB)

```bash
python scripts/train/train_donut.py \
    --dataset-path data/processed/ocr_dataset \
    --output-dir outputs/checkpoints/donut \
    --epochs 10 \
    --batch-size 2 \
    --lr 3e-5
```

학습 모니터링:
```bash
tensorboard --logdir outputs/checkpoints/
```

#### Step 5. 평가

```bash
# 운전면허증 평가
python scripts/inference/evaluate.py \
    --model qwen \
    --dataset-path data/processed/ocr_dataset \
    --doc-type driver_license \
    --max-samples 100 \
    --lora-path outputs/checkpoints/qwen_lora/lora_adapter

# 여권 평가
python scripts/inference/evaluate.py \
    --model qwen \
    --doc-type passport \
    --max-samples 100
```

#### Step 6. 단일 이미지 추론 테스트

```bash
# 운전면허증
python scripts/inference/predict.py \
    path/to/license.jpg \
    --model qwen \
    --doc-type driver_license \
    --lora-path outputs/checkpoints/qwen_lora/lora_adapter

# 여권
python scripts/inference/predict.py \
    path/to/passport.jpg \
    --model donut \
    --doc-type passport \
    --donut-path outputs/checkpoints/donut/final
```

---

## FastAPI 서버 배포

> 파인튜닝은 서버와 완전히 분리해서 진행합니다.
> 서버는 **추론만** 담당하며, HuggingFace Hub에서 모델을 받아서 올립니다.

```
[로컬 / 학습용 GPU]              [HuggingFace Hub]        [운영 서버]
  파인튜닝 완료
      │
      └─ upload_to_hub.py ──────► your-name/korean-ocr ──► FastAPI 로드
```

### Step 1. Hub에 업로드 (파인튜닝 완료 후 1회)

```bash
# HuggingFace 로그인
huggingface-cli login

# Qwen2.5-VL LoRA → 병합 → Hub 업로드
python scripts/upload_to_hub.py \
    --model qwen \
    --hub-repo your-username/korean-ocr-qwen \
    --lora-path outputs/checkpoints/qwen_lora/lora_adapter

# Donut Hub 업로드
python scripts/upload_to_hub.py \
    --model donut \
    --hub-repo your-username/korean-ocr-donut \
    --donut-path outputs/checkpoints/donut/final
```

업로드 완료 시 출력:
```
완료! 모델 주소: https://huggingface.co/your-username/korean-ocr-qwen
FastAPI 서버에서 사용하려면:
  FINETUNED_MODEL=your-username/korean-ocr-qwen uvicorn server.main:app ...
```

### Step 2. 서버 패키지 설치 (운영 서버에서)

```bash
# 서버에는 학습용 패키지(peft, trl 등) 불필요, 추론용만 설치
pip install torch transformers accelerate bitsandbytes qwen-vl-utils \
            fastapi uvicorn[standard] python-multipart Pillow
```

### Step 3. 서버 실행

```bash
# Hub에 올린 파인튜닝 모델 사용 (권장)
FINETUNED_MODEL=your-username/korean-ocr-qwen \
uvicorn server.main:app --host 0.0.0.0 --port 8000 --workers 1

# Donut 버전
OCR_MODEL=donut \
DONUT_PATH=your-username/korean-ocr-donut \
uvicorn server.main:app --host 0.0.0.0 --port 8000 --workers 1

# 베이스 모델 그대로 (파인튜닝 없이 테스트)
uvicorn server.main:app --host 0.0.0.0 --port 8000 --workers 1
```

> **주의:** GPU 모델은 반드시 `--workers 1`. 멀티 워커는 CUDA 메모리 충돌 발생

### 환경 변수

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `OCR_MODEL` | `qwen` | 사용할 모델 (`qwen` \| `donut`) |
| `FINETUNED_MODEL` | `""` | **파인튜닝 모델** Hub ID 또는 로컬 경로. 설정 시 이것만 사용 |
| `BASE_MODEL` | `Qwen/Qwen2.5-VL-2B-Instruct` | FINETUNED_MODEL 미설정 시 사용할 베이스 모델 |
| `DONUT_PATH` | `naver-clova-ix/donut-base` | Donut Hub ID 또는 로컬 경로 |
| `USE_4BIT` | `true` | 4-bit 양자화 (VRAM 절약) |

### Docker로 실행

```bash
# 이미지 빌드
docker build -f server/Dockerfile -t ocr-server .

# Hub 모델 사용 (볼륨 마운트 불필요)
docker run --gpus all \
    -p 8000:8000 \
    -e FINETUNED_MODEL=your-username/korean-ocr-qwen \
    ocr-server

# Donut
docker run --gpus all \
    -p 8000:8000 \
    -e OCR_MODEL=donut \
    -e DONUT_PATH=your-username/korean-ocr-donut \
    ocr-server
```

---

## API 사용법

서버가 뜨면 `http://localhost:8000/docs` 에서 Swagger UI로 바로 테스트 가능합니다.

### 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/health` | 서버 상태 확인 |
| `POST` | `/ocr` | 문서 자동 감지 후 추출 |
| `POST` | `/ocr/driver-license` | 운전면허증 전용 |
| `POST` | `/ocr/passport` | 여권 전용 |

### 예시: curl

```bash
# 서버 상태 확인
curl http://localhost:8000/health

# 운전면허증 OCR
curl -X POST http://localhost:8000/ocr/driver-license \
    -F "file=@path/to/license.jpg"

# 여권 OCR
curl -X POST http://localhost:8000/ocr/passport \
    -F "file=@path/to/passport.jpg"

# 자동 감지
curl -X POST http://localhost:8000/ocr \
    -F "file=@path/to/document.jpg" \
    -F "doc_type=auto"
```

### 예시: Python requests

```python
import requests

# 운전면허증
with open("license.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/ocr/driver-license",
        files={"file": ("license.jpg", f, "image/jpeg")},
    )

data = response.json()
print(data["data"]["name"])          # 성명
print(data["data"]["license_number"]) # 면허번호
print(f"추론 시간: {data['inference_time_ms']}ms")
```

### 응답 형식

```json
{
  "success": true,
  "doc_type": "driver_license",
  "data": {
    "document_type": "driver_license",
    "name": "홍길동",
    "resident_number": "900101-1234567",
    "license_number": "11-24-123456-78",
    "license_type": "1종보통",
    "issue_date": "2024.03.01",
    "expiry_date": "2034.03.01",
    "address": "서울특별시 강남구 테헤란로 123",
    "issuing_authority": "서울특별시경찰청"
  },
  "inference_time_ms": 1230.5,
  "model": "qwen:Qwen/Qwen2.5-VL-2B-Instruct"
}
```

---

## 추출 필드

### 운전면허증

| 필드 | 키 | 예시 |
|------|----|------|
| 성명 | `name` | `홍길동` |
| 주민등록번호 | `resident_number` | `900101-1234567` |
| 면허번호 | `license_number` | `11-24-123456-78` |
| 면허종류 | `license_type` | `1종보통` |
| 발급일 | `issue_date` | `2024.03.01` |
| 만료일 | `expiry_date` | `2034.03.01` |
| 주소 | `address` | `서울특별시 ...` |
| 발급기관 | `issuing_authority` | `서울특별시경찰청` |

### 여권

| 필드 | 키 | 예시 |
|------|----|------|
| 성(영문) | `surname` | `KIM` |
| 이름(영문) | `given_name` | `MINJUN` |
| 한글이름 | `name_korean` | `김민준` |
| 여권번호 | `passport_number` | `M12345678` |
| 국적 | `nationality` | `대한민국` |
| 생년월일 | `date_of_birth` | `1990년 01월 01일` |
| 성별 | `sex` | `M` |
| 발급일 | `issue_date` | `2024년 03월 01일` |
| 만료일 | `expiry_date` | `2034년 03월 01일` |
| MRZ 1줄 | `mrz_line1` | `P<KORKIM<<MINJUN...` |
| MRZ 2줄 | `mrz_line2` | `M123456780KOR...` |

---

## 데이터셋

실제 신분증 데이터는 **개인정보보호법**으로 공개 불가 → 합성 데이터 생성이 표준

| 소스 | 설명 | 접근 방법 |
|------|------|----------|
| 합성 생성 (이 프로젝트) | Faker + PIL, 레이아웃 자동 생성 | `generate_*.py` 실행 |
| `naver-clova-ix/synthdog-ko` | Naver CLOVA 한국어 문서 | HuggingFace 무료 |
| `naver-clova-ix/cord-v2` | 한국 영수증 구조화 추출 | HuggingFace 무료 |
| AIHUB 한국어 글자체 | 실제 한국어 OCR 데이터 | aihub.or.kr 신청 |
| AIHUB 공공행정문서 OCR | 공문서 텍스트 인식 | aihub.or.kr 신청 |

---

## 프로젝트 구조

```
ai-ocr2/
├── configs/
│   ├── driver_license.yaml         # 운전면허증 필드 정의
│   └── passport.yaml               # 여권 필드 정의
│
├── data/
│   ├── synthetic/
│   │   ├── driver_license/         # 합성 운전면허증 이미지 + 어노테이션
│   │   └── passport/               # 합성 여권 이미지 + 어노테이션
│   ├── raw/                        # 공개 데이터셋 (다운로드)
│   └── processed/
│       └── ocr_dataset/            # HF DatasetDict (train/val/test)
│
├── scripts/
│   ├── data_gen/
│   │   ├── generate_driver_license.py   # 운전면허증 합성 생성
│   │   ├── generate_passport.py         # 여권 합성 생성
│   │   ├── prepare_dataset.py           # HF Dataset 변환 + 분할
│   │   └── download_public_datasets.py  # 공개 데이터셋 다운로드
│   ├── train/
│   │   ├── train_qwen_lora.py      # Qwen2.5-VL QLoRA 파인튜닝
│   │   └── train_donut.py          # Donut 파인튜닝
│   └── inference/
│       ├── predict.py              # 단일 이미지 추론
│       └── evaluate.py             # 테스트셋 평가 (필드별 정확도)
│
├── server/
│   ├── main.py                     # FastAPI 서버
│   ├── requirements-server.txt     # 서버 전용 패키지
│   └── Dockerfile                  # Docker 배포용
│
├── notebooks/
│   └── 01_quick_start.ipynb        # 단계별 실행 노트북
│
├── outputs/
│   ├── checkpoints/
│   │   ├── qwen_lora/
│   │   │   ├── lora_adapter/       # LoRA 가중치
│   │   │   └── processor/          # 프로세서
│   │   └── donut/
│   │       └── final/              # Donut 최종 모델
│   └── results/                    # 평가 결과 JSON
│
├── requirements.txt                # 학습용 패키지
└── run_pipeline.sh                 # 전체 자동 실행 스크립트
```

---

## 문제 해결

**CUDA out of memory**
```bash
# 배치 크기 줄이기
--per_device_train_batch_size 1
--gradient_accumulation_steps 16

# 또는 Donut으로 전환
OCR_MODEL=donut
```

**한국어 폰트 없음 (합성 이미지 글자 깨짐)**
```bash
sudo apt-get install -y fonts-nanum
fc-cache -fv
```

**모델 다운로드 느림**
```bash
# HuggingFace 미러 사용
export HF_ENDPOINT=https://hf-mirror.com
```

**서버에서 추론이 너무 느림**
- `USE_4BIT=true` 확인 (4-bit 양자화)
- Donut 모델로 전환 (`OCR_MODEL=donut`)
- 배치 처리 고려 (이미지 여러 장 동시 처리)
