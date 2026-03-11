"""
파인튜닝된 모델을 HuggingFace Hub에 업로드
파인튜닝 완료 후 한 번만 실행하면 됨
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoProcessor


def upload_qwen_lora(
    base_model: str,
    lora_path: str,
    hub_repo: str,
    private: bool = True,
) -> None:
    """Qwen2.5-VL LoRA → merge → Hub 업로드"""
    from peft import PeftModel
    from transformers import Qwen2VLForConditionalGeneration

    print(f"베이스 모델 로드: {base_model}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"LoRA 어댑터 로드: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)

    print("LoRA → 베이스 모델에 병합 중...")
    model = model.merge_and_unload()  # 단일 모델로 병합 (추론 속도 향상)

    print(f"Hub 업로드: {hub_repo}")
    model.push_to_hub(hub_repo, private=private)

    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    processor.push_to_hub(hub_repo, private=private)

    print(f"\n완료! 모델 주소: https://huggingface.co/{hub_repo}")
    print(f"\nFastAPI 서버에서 사용하려면:")
    print(f"  FINETUNED_MODEL={hub_repo} uvicorn server.main:app ...")


def upload_donut(donut_path: str, hub_repo: str, private: bool = True) -> None:
    """Donut 모델 Hub 업로드"""
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    print(f"Donut 모델 로드: {donut_path}")
    model = VisionEncoderDecoderModel.from_pretrained(donut_path)
    processor = DonutProcessor.from_pretrained(donut_path)

    print(f"Hub 업로드: {hub_repo}")
    model.push_to_hub(hub_repo, private=private)
    processor.push_to_hub(hub_repo, private=private)

    print(f"\n완료! 모델 주소: https://huggingface.co/{hub_repo}")
    print(f"\nFastAPI 서버에서 사용하려면:")
    print(f"  OCR_MODEL=donut DONUT_PATH={hub_repo} uvicorn server.main:app ...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="모델을 HuggingFace Hub에 업로드")
    parser.add_argument(
        "--model", choices=["qwen", "donut"], required=True, help="업로드할 모델 종류"
    )
    parser.add_argument(
        "--hub-repo",
        required=True,
        help="HF Hub 레포지토리 (예: your-username/korean-ocr)",
    )
    parser.add_argument(
        "--lora-path",
        default="outputs/checkpoints/qwen_lora/lora_adapter",
        help="Qwen LoRA 어댑터 경로",
    )
    parser.add_argument(
        "--donut-path",
        default="outputs/checkpoints/donut/final",
        help="Donut 모델 경로",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-VL-2B-Instruct",
        help="Qwen 베이스 모델",
    )
    parser.add_argument(
        "--public", action="store_true", help="공개 레포지토리로 업로드 (기본: private)"
    )
    args = parser.parse_args()

    # HF 로그인 확인
    try:
        from huggingface_hub import whoami
        user = whoami()
        print(f"HuggingFace 로그인: {user['name']}")
    except Exception:
        print("HuggingFace 로그인 필요: huggingface-cli login")
        raise SystemExit(1)

    private = not args.public

    if args.model == "qwen":
        upload_qwen_lora(args.base_model, args.lora_path, args.hub_repo, private)
    else:
        upload_donut(args.donut_path, args.hub_repo, private)
