"""
합성 운전면허증 이미지 생성기
실제 데이터셋이 없으므로 faker + PIL로 합성 데이터 생성
"""

import json
import random
from pathlib import Path
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFont
from faker import Faker
import numpy as np

fake = Faker("ko_KR")

# 면허 종류
LICENSE_TYPES = ["1종보통", "1종대형", "2종보통", "2종소형", "원동기장치자전거"]

# 발급기관
ISSUING_OFFICES = [
    "서울특별시경찰청", "부산광역시경찰청", "인천광역시경찰청",
    "대구광역시경찰청", "광주광역시경찰청", "대전광역시경찰청",
    "울산광역시경찰청", "경기도경찰청", "강원도경찰청",
    "충청북도경찰청", "충청남도경찰청", "전라북도경찰청",
    "전라남도경찰청", "경상북도경찰청", "경상남도경찰청",
    "제주특별자치도경찰청",
]


def generate_resident_number() -> str:
    """가상의 주민등록번호 생성 (형식만, 실제 번호 아님)"""
    birth = fake.date_of_birth(minimum_age=18, maximum_age=70)
    front = birth.strftime("%y%m%d")
    gender = random.choice([1, 2, 3, 4])  # 1,2: 1900년대, 3,4: 2000년대
    back = f"{gender}{random.randint(100000, 999999)}"
    return f"{front}-{back}"


def generate_license_number() -> str:
    """가상 면허번호 생성"""
    area = random.randint(11, 47)
    year = random.choice(list(range(90, 100)) + list(range(0, 25)))  # 90~99, 00~24
    seq = random.randint(100000, 999999)
    check = random.randint(10, 99)
    return f"{area:02d}-{year:02d}-{seq:06d}-{check:02d}"


def generate_metadata() -> dict:
    """운전면허증 메타데이터 생성"""
    name = fake.name()
    issue_date = fake.date_between(start_date="-10y", end_date="today")
    expiry_date = issue_date + timedelta(days=365 * 10)

    return {
        "document_type": "driver_license",
        "name": name,
        "resident_number": generate_resident_number(),
        "license_number": generate_license_number(),
        "license_type": random.choice(LICENSE_TYPES),
        "issue_date": issue_date.strftime("%Y.%m.%d"),
        "expiry_date": expiry_date.strftime("%Y.%m.%d"),
        "address": fake.address().replace("\n", " "),
        "issuing_authority": random.choice(ISSUING_OFFICES),
    }


def create_driver_license_image(metadata: dict, width: int = 856, height: int = 540) -> Image.Image:
    """운전면허증 이미지 생성"""
    # 배경색 (연한 하늘색 계열)
    bg_color = (235, 245, 255)
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    # 폰트 설정 (시스템 폰트 사용, 없으면 기본폰트)
    try:
        font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
        font_large = ImageFont.truetype(font_path, 28)
        font_medium = ImageFont.truetype(font_path, 22)
        font_small = ImageFont.truetype(font_path, 18)
        font_title = ImageFont.truetype(font_path, 36)
    except Exception:
        font_large = ImageFont.load_default()
        font_medium = font_large
        font_small = font_large
        font_title = font_large

    # 테두리
    draw.rectangle([0, 0, width - 1, height - 1], outline=(0, 80, 160), width=4)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(0, 120, 200), width=2)

    # 상단 헤더 (파란색 바)
    draw.rectangle([0, 0, width, 80], fill=(0, 90, 170))
    draw.text((width // 2, 40), "대한민국 운전면허증", fill="white",
              font=font_title, anchor="mm")

    # 태극기 영역 (간략화된 사각형)
    draw.rectangle([20, 10, 70, 70], fill=(220, 30, 30), outline="white", width=2)
    draw.text((45, 40), "KOR", fill="white", font=font_small, anchor="mm")

    # 사진 영역
    photo_x, photo_y = 30, 100
    photo_w, photo_h = 130, 170
    draw.rectangle([photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
                   fill=(200, 200, 200), outline=(100, 100, 100), width=2)
    draw.text((photo_x + photo_w // 2, photo_y + photo_h // 2),
              "사진", fill=(100, 100, 100), font=font_medium, anchor="mm")

    # 정보 영역
    info_x = 200
    line_h = 45
    fields = [
        ("성   명", metadata["name"]),
        ("주민번호", metadata["resident_number"]),
        ("면허번호", metadata["license_number"]),
        ("면허종류", metadata["license_type"]),
        ("발 급 일", metadata["issue_date"]),
        ("만 료 일", metadata["expiry_date"]),
    ]

    for i, (label, value) in enumerate(fields):
        y = 105 + i * line_h
        # 라벨 배경
        draw.rectangle([info_x - 5, y - 5, info_x + 85, y + 30],
                       fill=(210, 230, 255))
        draw.text((info_x, y), label, fill=(0, 60, 140), font=font_medium)
        draw.text((info_x + 100, y), value, fill=(10, 10, 10), font=font_medium)

    # 주소
    addr_y = 105 + len(fields) * line_h
    draw.rectangle([info_x - 5, addr_y - 5, info_x + 85, addr_y + 30],
                   fill=(210, 230, 255))
    draw.text((info_x, addr_y), "주   소", fill=(0, 60, 140), font=font_medium)
    # 주소가 길면 잘라서 표시
    addr_text = metadata["address"][:30] + ("..." if len(metadata["address"]) > 30 else "")
    draw.text((info_x + 100, addr_y), addr_text, fill=(10, 10, 10), font=font_small)

    # 발급기관 (하단)
    draw.text((width // 2, height - 30),
              f"발급기관: {metadata['issuing_authority']}",
              fill=(50, 50, 50), font=font_small, anchor="mm")

    # 랜덤 노이즈 추가 (현실감)
    noise_level = random.uniform(0.01, 0.03)
    img_array = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, noise_level * 255, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)

    # 랜덤 회전 (약간)
    angle = random.uniform(-2, 2)
    img = img.rotate(angle, expand=False, fillcolor=bg_color)

    return img


def generate_dataset(output_dir: str, num_samples: int = 500) -> None:
    """데이터셋 생성"""
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    annotations = []

    print(f"운전면허증 합성 데이터 {num_samples}개 생성 중...")
    for i in range(num_samples):
        metadata = generate_metadata()
        img = create_driver_license_image(metadata)

        img_filename = f"dl_{i:05d}.jpg"
        img.save(images_dir / img_filename, quality=92)

        annotations.append({
            "image": img_filename,
            "label": metadata,
        })

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{num_samples} 완료")

    # 어노테이션 저장
    with open(output_path / "annotations.json", "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"\n완료! {output_path}에 {num_samples}개 저장됨")
    print(f"  - 이미지: {images_dir}")
    print(f"  - 어노테이션: {output_path}/annotations.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="운전면허증 합성 데이터 생성")
    parser.add_argument("--output", default="data/synthetic/driver_license",
                        help="출력 디렉토리")
    parser.add_argument("--num", type=int, default=500,
                        help="생성할 샘플 수 (기본: 500)")
    args = parser.parse_args()

    generate_dataset(args.output, args.num)
