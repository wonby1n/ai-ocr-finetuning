"""
HuggingFace datasets 형식으로 변환 + train/val/test 분할
Qwen2.5-VL 파인튜닝에 맞는 포맷 생성
"""

import json
import random
from pathlib import Path

from datasets import Dataset, DatasetDict, Image as HFImage
from PIL import Image


# Qwen2.5-VL 용 프롬프트 템플릿
DRIVER_LICENSE_PROMPT = """이 운전면허증 이미지에서 다음 정보를 JSON 형식으로 추출해주세요:
- name (성명)
- resident_number (주민등록번호)
- license_number (면허번호)
- license_type (면허종류)
- issue_date (발급일)
- expiry_date (만료일)
- address (주소)
- issuing_authority (발급기관)

반드시 JSON만 출력하세요."""

PASSPORT_PROMPT = """이 여권 이미지에서 다음 정보를 JSON 형식으로 추출해주세요:
- surname (성)
- given_name (이름/영문)
- name_korean (한글이름)
- passport_number (여권번호)
- nationality (국적)
- date_of_birth (생년월일)
- sex (성별)
- issue_date (발급일)
- expiry_date (만료일)
- mrz_line1 (MRZ 첫째줄)
- mrz_line2 (MRZ 둘째줄)

반드시 JSON만 출력하세요."""


def load_annotations(data_dir: str) -> list[dict]:
    """어노테이션 파일 로드"""
    data_path = Path(data_dir)
    annotation_file = data_path / "annotations.json"

    with open(annotation_file, encoding="utf-8") as f:
        annotations = json.load(f)

    # 이미지 경로를 절대 경로로 변환
    for ann in annotations:
        ann["image_path"] = str(data_path / "images" / ann["image"])

    return annotations


def prepare_qwen_format(annotations: list[dict], doc_type: str) -> list[dict]:
    """Qwen2.5-VL 파인튜닝 형식으로 변환"""
    prompt = DRIVER_LICENSE_PROMPT if doc_type == "driver_license" else PASSPORT_PROMPT
    samples = []

    for ann in annotations:
        # 이미지 로드 확인
        if not Path(ann["image_path"]).exists():
            continue

        samples.append({
            "image_path": ann["image_path"],
            "prompt": prompt,
            "response": json.dumps(ann["label"], ensure_ascii=False, indent=2),
            "doc_type": doc_type,
        })

    return samples


def split_dataset(samples: list[dict],
                  train_ratio: float = 0.8,
                  val_ratio: float = 0.1) -> tuple[list, list, list]:
    """train/val/test 분할"""
    random.shuffle(samples)
    n = len(samples)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return samples[:train_end], samples[train_end:val_end], samples[val_end:]


def build_hf_dataset(samples: list[dict]) -> Dataset:
    """HuggingFace Dataset 객체 생성"""
    data = {
        "image": [],
        "prompt": [],
        "response": [],
        "doc_type": [],
    }

    for s in samples:
        try:
            img = Image.open(s["image_path"]).convert("RGB")
            data["image"].append(img)
            data["prompt"].append(s["prompt"])
            data["response"].append(s["response"])
            data["doc_type"].append(s["doc_type"])
        except Exception as e:
            print(f"이미지 로드 실패: {s['image_path']}: {e}")

    return Dataset.from_dict(data).cast_column("image", HFImage())


def prepare_all_datasets(
    dl_dir: str = "data/synthetic/driver_license",
    pp_dir: str = "data/synthetic/passport",
    output_dir: str = "data/processed",
) -> None:
    """전체 데이터셋 준비"""
    all_samples = []

    # 운전면허증 데이터
    dl_path = Path(dl_dir)
    if dl_path.exists() and (dl_path / "annotations.json").exists():
        print("운전면허증 데이터 로드 중...")
        dl_anns = load_annotations(dl_dir)
        dl_samples = prepare_qwen_format(dl_anns, "driver_license")
        all_samples.extend(dl_samples)
        print(f"  {len(dl_samples)}개 로드됨")
    else:
        print(f"경고: {dl_dir}에 데이터 없음. generate_driver_license.py 먼저 실행하세요.")

    # 여권 데이터
    pp_path = Path(pp_dir)
    if pp_path.exists() and (pp_path / "annotations.json").exists():
        print("여권 데이터 로드 중...")
        pp_anns = load_annotations(pp_dir)
        pp_samples = prepare_qwen_format(pp_anns, "passport")
        all_samples.extend(pp_samples)
        print(f"  {len(pp_samples)}개 로드됨")
    else:
        print(f"경고: {pp_dir}에 데이터 없음. generate_passport.py 먼저 실행하세요.")

    if not all_samples:
        print("데이터가 없습니다!")
        return

    print(f"\n총 {len(all_samples)}개 샘플")

    # 분할
    train_data, val_data, test_data = split_dataset(all_samples)
    print(f"train: {len(train_data)}, val: {len(val_data)}, test: {len(test_data)}")

    # HF Dataset 생성
    print("\nHuggingFace Dataset 형식으로 변환 중...")
    dataset_dict = DatasetDict({
        "train": build_hf_dataset(train_data),
        "validation": build_hf_dataset(val_data),
        "test": build_hf_dataset(test_data),
    })

    # 저장
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(output_path / "ocr_dataset"))

    print(f"\n데이터셋 저장 완료: {output_path}/ocr_dataset")
    print(dataset_dict)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="데이터셋 준비")
    parser.add_argument("--dl-dir", default="data/synthetic/driver_license")
    parser.add_argument("--pp-dir", default="data/synthetic/passport")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()

    prepare_all_datasets(args.dl_dir, args.pp_dir, args.output)
