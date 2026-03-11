"""
FastAPI OCR 서버
운전면허증 / 여권 이미지를 받아 구조화된 JSON으로 반환
"""

import io
import os
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

# ── 환경 변수로 모델 설정 ──────────────────────────────────
# HuggingFace Hub ID 또는 로컬 경로 모두 지원
# 예) your-username/korean-ocr-qwen2vl  또는  outputs/checkpoints/qwen_lora
MODEL_TYPE = os.getenv("OCR_MODEL", "qwen")           # "qwen" | "donut"
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-VL-2B-Instruct")
# 파인튜닝 완료 후 Hub에 올린 경우: "your-username/korean-ocr-qwen2vl"
# 로컬 경로인 경우:                 "outputs/checkpoints/qwen_lora/lora_adapter"
# 베이스 모델 그대로 쓸 경우:       "" (비워두면 BASE_MODEL 사용)
FINETUNED_MODEL = os.getenv("FINETUNED_MODEL", "")
DONUT_PATH = os.getenv("DONUT_PATH", "naver-clova-ix/donut-base")  # Hub ID 기본값
USE_4BIT = os.getenv("USE_4BIT", "true").lower() == "true"

# 전역 predictor (서버 시작 시 1회만 로드)
predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작/종료 시 모델 로드/해제"""
    global predictor

    print(f"모델 로드 중... (type={MODEL_TYPE})")
    start = time.time()

    if MODEL_TYPE == "qwen":
        import sys
        sys.path.insert(0, "scripts/inference")
        from predict import QwenOCRPredictor

        if FINETUNED_MODEL:
            # Hub ID("your-username/korean-ocr-qwen2vl") 또는 로컬 경로 모두 동일하게 처리
            # merge_and_unload된 완성 모델이면 base_model로 바로 로드
            print(f"  파인튜닝 모델 사용: {FINETUNED_MODEL}")
            predictor = QwenOCRPredictor(base_model=FINETUNED_MODEL)
        else:
            print(f"  베이스 모델 사용: {BASE_MODEL}")
            predictor = QwenOCRPredictor(base_model=BASE_MODEL)

    elif MODEL_TYPE == "donut":
        import sys
        sys.path.insert(0, "scripts/inference")
        from predict import DonutOCRPredictor
        # Hub ID 또는 로컬 경로 모두 지원
        predictor = DonutOCRPredictor(model_path=DONUT_PATH)
    else:
        raise ValueError(f"알 수 없는 MODEL_TYPE: {MODEL_TYPE}")

    elapsed = time.time() - start
    print(f"모델 로드 완료 ({elapsed:.1f}초)")

    yield  # 서버 실행

    # 종료 시 메모리 해제
    del predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("모델 해제 완료")


app = FastAPI(
    title="한국 신분증 OCR API",
    description="운전면허증, 여권 이미지에서 구조화된 정보를 추출합니다.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 응답 스키마 ────────────────────────────────────────────
class DriverLicenseResult(BaseModel):
    document_type: str = "driver_license"
    name: Optional[str] = None
    resident_number: Optional[str] = None
    license_number: Optional[str] = None
    license_type: Optional[str] = None
    issue_date: Optional[str] = None
    expiry_date: Optional[str] = None
    address: Optional[str] = None
    issuing_authority: Optional[str] = None


class PassportResult(BaseModel):
    document_type: str = "passport"
    surname: Optional[str] = None
    given_name: Optional[str] = None
    name_korean: Optional[str] = None
    passport_number: Optional[str] = None
    nationality: Optional[str] = None
    date_of_birth: Optional[str] = None
    sex: Optional[str] = None
    issue_date: Optional[str] = None
    expiry_date: Optional[str] = None
    mrz_line1: Optional[str] = None
    mrz_line2: Optional[str] = None


class OCRResponse(BaseModel):
    success: bool
    doc_type: str
    data: dict
    inference_time_ms: float
    model: str


class HealthResponse(BaseModel):
    status: str
    model_type: str
    gpu_available: bool
    gpu_name: Optional[str]


# ── 엔드포인트 ─────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """서버 상태 및 모델 정보 확인"""
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    return {
        "status": "ok" if predictor is not None else "model_not_loaded",
        "model_type": MODEL_TYPE,
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
    }


@app.post("/ocr", response_model=OCRResponse, tags=["OCR"])
async def ocr_document(
    file: UploadFile = File(..., description="신분증 이미지 (jpg, png, webp)"),
    doc_type: Literal["driver_license", "passport", "auto"] = Form(
        default="auto",
        description="문서 유형. auto면 자동 감지"
    ),
):
    """
    신분증 이미지에서 정보 추출

    - **file**: 이미지 파일 (jpg/png/webp)
    - **doc_type**: `driver_license` | `passport` | `auto`
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="모델이 로드되지 않았습니다.")

    # 파일 유효성 검사
    if file.content_type not in ("image/jpeg", "image/png", "image/webp", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 파일 형식: {file.content_type}. jpg/png/webp만 가능합니다."
        )

    # 이미지 로드
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"이미지 파싱 실패: {e}")

    # 추론
    start = time.time()
    try:
        result = predictor.predict(image, doc_type=doc_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"추론 오류: {e}")
    elapsed_ms = (time.time() - start) * 1000

    # doc_type 자동 감지 결과 반영
    detected_type = result.get("document_type", doc_type)
    if detected_type == "auto":
        detected_type = doc_type

    return {
        "success": True,
        "doc_type": detected_type,
        "data": result,
        "inference_time_ms": round(elapsed_ms, 1),
        "model": f"{MODEL_TYPE}:{BASE_MODEL if MODEL_TYPE == 'qwen' else DONUT_PATH}",
    }


@app.post("/ocr/driver-license", response_model=OCRResponse, tags=["OCR"])
async def ocr_driver_license(
    file: UploadFile = File(..., description="운전면허증 이미지"),
):
    """운전면허증 전용 엔드포인트"""
    return await ocr_document(file=file, doc_type="driver_license")


@app.post("/ocr/passport", response_model=OCRResponse, tags=["OCR"])
async def ocr_passport(
    file: UploadFile = File(..., description="여권 이미지"),
):
    """여권 전용 엔드포인트"""
    return await ocr_document(file=file, doc_type="passport")
