"""
OCR 추론 스크립트
파인튜닝된 Qwen2.5-VL 또는 Donut으로 운전면허증/여권 정보 추출
"""

import json
import re
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image


class QwenOCRPredictor:
    """Qwen2.5-VL 기반 OCR 추론"""

    def __init__(
        self,
        base_model: str = "Qwen/Qwen2.5-VL-2B-Instruct",
        lora_path: Optional[str] = None,
        device: str = "auto",
    ):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        from peft import PeftModel

        print(f"Qwen2.5-VL 로드 중: {base_model}")

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
        )

        if lora_path and Path(lora_path).exists():
            print(f"LoRA 어댑터 로드: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.model = self.model.merge_and_unload()  # 추론 속도 향상

        self.processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        self.model.eval()

    def predict(self, image: Union[str, Path, Image.Image], doc_type: str = "auto") -> dict:
        """
        이미지에서 문서 정보 추출

        Args:
            image: 이미지 경로 또는 PIL Image
            doc_type: "driver_license", "passport", "auto"

        Returns:
            추출된 필드 딕셔너리
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        prompt = self._get_prompt(doc_type)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # 입력 준비
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
        except Exception:
            image_inputs = [image]
            video_inputs = None

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        # 생성
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
            )

        # 디코딩
        generated_ids = [
            out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]

        return self._parse_output(output_text)

    def _get_prompt(self, doc_type: str) -> str:
        if doc_type == "driver_license":
            return """이 운전면허증 이미지에서 다음 정보를 JSON 형식으로 추출해주세요:
name, resident_number, license_number, license_type, issue_date, expiry_date, address, issuing_authority
반드시 JSON만 출력하세요."""

        elif doc_type == "passport":
            return """이 여권 이미지에서 다음 정보를 JSON 형식으로 추출해주세요:
surname, given_name, name_korean, passport_number, nationality, date_of_birth, sex, issue_date, expiry_date, mrz_line1, mrz_line2
반드시 JSON만 출력하세요."""

        else:  # auto
            return """이 문서 이미지에서 document_type을 먼저 파악하고 (driver_license 또는 passport),
모든 텍스트 필드를 JSON 형식으로 추출해주세요. 반드시 JSON만 출력하세요."""

    def _parse_output(self, text: str) -> dict:
        """출력 텍스트에서 JSON 파싱"""
        # ```json ... ``` 형식 제거
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*", "", text)
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # JSON 블록 찾기 시도
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            return {"raw_output": text, "error": "JSON 파싱 실패"}


class DonutOCRPredictor:
    """Donut 기반 OCR 추론 (경량)"""

    def __init__(
        self,
        model_path: str = "outputs/checkpoints/donut/final",
        processor_path: str = "naver-clova-ix/donut-base",
    ):
        from transformers import DonutProcessor, VisionEncoderDecoderModel

        resolved = str(Path(model_path).resolve()) if Path(model_path).exists() else model_path
        print(f"Donut 모델 로드 중: {resolved}")

        # final 폴더엔 프로세서 포함, checkpoint-XXX엔 없으므로 원본에서 로드
        proc_path = resolved if (Path(resolved) / "preprocessor_config.json").exists() else processor_path
        self.processor = DonutProcessor.from_pretrained(proc_path)
        self.model = VisionEncoderDecoderModel.from_pretrained(resolved)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Union[str, Path, Image.Image], doc_type: str = "driver_license") -> dict:
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        task_prompt = f"<s_{doc_type}>"

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.to(self.device)
        decoder_input_ids = self.processor.tokenizer(
            task_prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=getattr(self.model.config.decoder, "max_length", 512),
                early_stopping=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

        sequence = self.processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(self.processor.tokenizer.eos_token, "").replace(
            self.processor.tokenizer.pad_token, ""
        )

        # 태스크 프롬프트 제거
        sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()

        print(f"\n[DEBUG] 모델 raw 출력:\n{sequence}\n")
        return self._token_to_json(sequence)

    def _token_to_json(self, token_str: str) -> dict:
        result = {}
        pattern = r"<s_(\w+)>(.*?)</s_\1>"
        matches = re.findall(pattern, token_str, re.DOTALL)
        for key, value in matches:
            result[key] = value.strip()
        return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="OCR 추론")
    parser.add_argument("image", help="이미지 경로")
    parser.add_argument(
        "--model",
        choices=["qwen", "donut"],
        default="qwen",
        help="사용할 모델 (기본: qwen)",
    )
    parser.add_argument(
        "--doc-type",
        choices=["driver_license", "passport", "auto"],
        default="auto",
        help="문서 유형",
    )
    parser.add_argument("--lora-path", default=None, help="Qwen LoRA 어댑터 경로")
    parser.add_argument("--donut-path", default="outputs/checkpoints/donut/final")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-VL-2B-Instruct")
    args = parser.parse_args()

    if args.model == "qwen":
        predictor = QwenOCRPredictor(
            base_model=args.base_model,
            lora_path=args.lora_path,
        )
    else:
        predictor = DonutOCRPredictor(model_path=args.donut_path)

    result = predictor.predict(args.image, doc_type=args.doc_type)

    print("\n=== 추출 결과 ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
