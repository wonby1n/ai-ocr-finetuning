"""
Donut (naver-clova-ix/donut-base) 파인튜닝 스크립트
GPU 메모리가 적을 때 (≤8GB) 사용하는 경량 대안
"""

import json
import os
import re
from pathlib import Path
from typing import Optional

import torch
from datasets import DatasetDict, load_from_disk
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    DonutProcessor,
    Trainer,
    TrainingArguments,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
)

# 특수 토큰 정의
TASK_START_TOKEN = "<s_ocr>"
TASK_END_TOKEN = "</s_ocr>"


def build_donut_prompt(doc_type: str) -> str:
    """Donut용 태스크 프롬프트"""
    if doc_type == "driver_license":
        return "<s_driver_license>"
    return "<s_passport>"


SKIP_FIELDS = {"document_type"}  # 특수토큰 미등록 필드 제외

def json_to_token(data: dict, processor: DonutProcessor) -> str:
    """JSON 데이터를 Donut 토큰 형식으로 변환"""
    tokens = []
    for key, value in data.items():
        if isinstance(value, str) and key not in SKIP_FIELDS:
            tokens.append(f"<s_{key}>{value}</s_{key}>")
    return "".join(tokens)


def token_to_json(token_str: str) -> dict:
    """Donut 토큰 형식을 JSON으로 변환"""
    result = {}
    pattern = r"<s_(\w+)>(.*?)</s_\1>"
    matches = re.findall(pattern, token_str, re.DOTALL)
    for key, value in matches:
        result[key] = value.strip()
    return result


class DonutOCRDataset(Dataset):
    """Donut 파인튜닝용 데이터셋"""

    def __init__(
        self,
        hf_dataset,
        processor: DonutProcessor,
        max_length: int = 512,
        split: str = "train",
    ):
        self.dataset = hf_dataset
        self.processor = processor
        self.max_length = max_length
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        sample = self.dataset[idx]
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        doc_type = sample.get("doc_type", "driver_license")
        task_prompt = build_donut_prompt(doc_type)

        # 응답 JSON → 토큰 변환
        try:
            label_dict = json.loads(sample["response"])
        except json.JSONDecodeError:
            label_dict = {}

        target_sequence = (
            task_prompt
            + json_to_token(label_dict, self.processor)
            + self.processor.tokenizer.eos_token
        )

        # 이미지 전처리
        pixel_values = self.processor(
            image, return_tensors="pt"
        ).pixel_values.squeeze(0)

        # 텍스트 토크나이즈
        labels = self.processor.tokenizer(
            target_sequence,
            add_special_tokens=False,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        # padding 토큰 -100으로 마스킹
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        # decoder_input_ids는 넘기지 않음
        # VisionEncoderDecoderModel이 labels로부터 자동 생성 (shift right)
        return {
            "pixel_values": pixel_values,
            "labels": labels,
        }


def load_model_and_processor(
    model_name: str = "naver-clova-ix/donut-base",
    max_length: int = 512,
    image_size: list[int] = None,
):
    """Donut 모델 및 프로세서 로드"""
    if image_size is None:
        image_size = [1280, 960]

    print(f"Donut 모델 로드 중: {model_name}")

    processor = DonutProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)

    # 이미지 크기 설정
    processor.image_processor.size = {
        "height": image_size[1],
        "width": image_size[0],
    }

    # 새 특수 토큰 추가
    new_special_tokens = [
        "<s_driver_license>", "</s_driver_license>",
        "<s_passport>", "</s_passport>",
        # 운전면허증 필드
        "<s_name>", "</s_name>",
        "<s_resident_number>", "</s_resident_number>",
        "<s_license_number>", "</s_license_number>",
        "<s_license_type>", "</s_license_type>",
        "<s_issue_date>", "</s_issue_date>",
        "<s_expiry_date>", "</s_expiry_date>",
        "<s_address>", "</s_address>",
        "<s_issuing_authority>", "</s_issuing_authority>",
        # 여권 필드
        "<s_surname>", "</s_surname>",
        "<s_given_name>", "</s_given_name>",
        "<s_name_korean>", "</s_name_korean>",
        "<s_passport_number>", "</s_passport_number>",
        "<s_nationality>", "</s_nationality>",
        "<s_date_of_birth>", "</s_date_of_birth>",
        "<s_sex>", "</s_sex>",
        "<s_mrz_line1>", "</s_mrz_line1>",
        "<s_mrz_line2>", "</s_mrz_line2>",
    ]
    processor.tokenizer.add_special_tokens({"additional_special_tokens": new_special_tokens})
    model.decoder.resize_token_embeddings(len(processor.tokenizer))

    # 모델 설정
    model.config.encoder.image_size = image_size
    model.config.decoder.max_length = max_length
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids(["<s_driver_license>"])[0]

    return model, processor


def train(
    dataset_path: str = "data/processed/ocr_dataset",
    output_dir: str = "outputs/checkpoints/donut",
    model_name: str = "naver-clova-ix/donut-base",
    num_epochs: int = 10,
    batch_size: int = 2,
    learning_rate: float = 3e-5,
    max_length: int = 512,
    resume_from_checkpoint: Optional[str] = None,
) -> None:
    model, processor = load_model_and_processor(model_name, max_length)

    # 데이터셋 로드
    print(f"\n데이터셋 로드 중: {dataset_path}")
    dataset = load_from_disk(dataset_path)

    train_dataset = DonutOCRDataset(dataset["train"], processor, max_length, "train")
    eval_dataset = DonutOCRDataset(dataset["validation"], processor, max_length, "eval")

    print(f"train: {len(train_dataset)}, eval: {len(eval_dataset)}")

    # 학습 설정
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=100,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
        logging_steps=10,
        report_to="tensorboard",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    print("\n학습 시작...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # 저장
    output_path = Path(output_dir) / "final"
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    processor.save_pretrained(str(output_path))
    print(f"\nDonut 모델 저장 완료: {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Donut OCR 파인튜닝")
    parser.add_argument("--dataset-path", default="data/processed/ocr_dataset")
    parser.add_argument("--output-dir", default="outputs/checkpoints/donut")
    parser.add_argument("--model", default="naver-clova-ix/donut-base")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--resume-from", default=None, help="이어서 학습할 체크포인트 경로")
    args = parser.parse_args()

    train(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        resume_from_checkpoint=args.resume_from,
    )
