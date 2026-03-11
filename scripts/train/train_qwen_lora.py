"""
Qwen2.5-VL-2B LoRA/QLoRA 파인튜닝 스크립트
운전면허증 + 여권 OCR 구조화 추출
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from datasets import DatasetDict, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    HfArgumentParser,
    Qwen2VLForConditionalGeneration,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-VL-2B-Instruct",
        metadata={"help": "베이스 모델 경로 또는 HuggingFace ID"},
    )
    use_4bit: bool = field(default=True, metadata={"help": "QLoRA (4-bit 양자화) 사용 여부"})
    use_8bit: bool = field(default=False, metadata={"help": "8-bit 양자화 사용 여부"})
    lora_r: int = field(default=16, metadata={"help": "LoRA rank"})
    lora_alpha: int = field(default=32, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout"})


@dataclass
class DataArguments:
    dataset_path: str = field(
        default="data/processed/ocr_dataset",
        metadata={"help": "처리된 데이터셋 경로"},
    )
    max_seq_length: int = field(default=2048, metadata={"help": "최대 시퀀스 길이"})
    image_max_pixels: int = field(default=1048576, metadata={"help": "이미지 최대 픽셀 (1024*1024)"})


def load_model_and_processor(model_args: ModelArguments):
    """모델 및 프로세서 로드"""
    print(f"모델 로드 중: {model_args.model_name_or_path}")

    # 양자화 설정
    bnb_config = None
    if model_args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif model_args.use_8bit:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not bnb_config else None,
        trust_remote_code=True,
    )

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
    )

    return model, processor


def apply_lora(model, model_args: ModelArguments):
    """LoRA 어댑터 적용"""
    if model_args.use_4bit or model_args.use_8bit:
        model = prepare_model_for_kbit_training(model)

    # Qwen2-VL의 주요 레이어에 LoRA 적용
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def format_sample_for_training(sample: dict, processor) -> dict:
    """Qwen2.5-VL 채팅 형식으로 변환"""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image"]},
                {"type": "text", "text": sample["prompt"]},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": sample["response"]}],
        },
    ]

    # 채팅 템플릿 적용
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    # 이미지 처리
    from qwen_vl_utils import process_vision_info
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    inputs["labels"] = inputs["input_ids"].clone()
    # 프롬프트 부분은 loss 계산에서 제외 (assistant 응답만 학습)
    # 실제로는 assistant 토큰 이전까지 -100으로 마스킹 필요
    return inputs


class OCRDataCollator:
    """커스텀 데이터 콜레이터"""

    def __init__(self, processor, max_seq_length: int = 2048):
        self.processor = processor
        self.max_seq_length = max_seq_length

    def __call__(self, samples: list[dict]) -> dict:
        batch_texts = []
        batch_images = []

        for sample in samples:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": sample["image"]},
                        {"type": "text", "text": sample["prompt"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": sample["response"]}],
                },
            ]

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            batch_texts.append(text)
            batch_images.append(sample["image"])

        try:
            from qwen_vl_utils import process_vision_info
            all_messages = []
            for sample in samples:
                all_messages.extend([
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": sample["image"]},
                            {"type": "text", "text": sample["prompt"]},
                        ],
                    }
                ])
            image_inputs, _ = process_vision_info(all_messages)
        except Exception:
            image_inputs = batch_images

        inputs = self.processor(
            text=batch_texts,
            images=image_inputs,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )

        inputs["labels"] = inputs["input_ids"].clone()
        # padding 토큰 -100으로 마스킹
        inputs["labels"][inputs["labels"] == self.processor.tokenizer.pad_token_id] = -100

        return inputs


def train(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: SFTConfig,
) -> None:
    # 모델 로드
    model, processor = load_model_and_processor(model_args)
    model = apply_lora(model, model_args)

    # 데이터셋 로드
    print(f"\n데이터셋 로드 중: {data_args.dataset_path}")
    dataset = load_from_disk(data_args.dataset_path)
    print(dataset)

    train_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    # 데이터 콜레이터
    data_collator = OCRDataCollator(processor, data_args.max_seq_length)

    # SFT 트레이너
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor.tokenizer,
    )

    # 학습
    print("\n학습 시작...")
    trainer.train()

    # 저장
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(output_dir / "lora_adapter"))
    processor.save_pretrained(str(output_dir / "processor"))
    print(f"\n모델 저장 완료: {output_dir}")


if __name__ == "__main__":
    parser = HfArgumentParser((ModelArguments, DataArguments, SFTConfig))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    train(model_args, data_args, training_args)
