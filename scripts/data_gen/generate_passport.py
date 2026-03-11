"""
합성 여권 이미지 생성기
ICAO 9303 표준 기반 여권 이미지 합성
"""

import json
import random
import string
from pathlib import Path
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFont
from faker import Faker
import numpy as np

fake = Faker("ko_KR")
fake_en = Faker("en_US")


def korean_to_roman(name: str) -> str:
    """간단한 한국어 → 영어 이름 변환 (여권 영문명 시뮬레이션)"""
    # 실제로는 국립국어원 로마자 표기법 사용, 여기서는 간략화
    sample_surnames = ["KIM", "LEE", "PARK", "CHOI", "JUNG", "KANG", "CHO", "YOON", "JANG", "LIM"]
    sample_given = ["MINJUN", "SOYEON", "JIWON", "HYUNWOO", "YUNA", "SEOJUN", "JIYEON", "MINSU"]
    return f"{random.choice(sample_surnames)}", f"{random.choice(sample_given)}"


def generate_passport_number() -> str:
    """여권번호 생성 (M + 8자리 영숫자)"""
    chars = string.ascii_uppercase + string.digits
    return "M" + "".join(random.choices(chars, k=8))


def generate_mrz(surname: str, given_name: str, passport_num: str,
                 nationality: str, dob: str, sex: str,
                 expiry: str, personal_num: str = "") -> tuple[str, str]:
    """MRZ (Machine Readable Zone) 2줄 생성 (ICAO 9303 TD3)"""
    # MRZ Line 1: P<NATIONALITY + NAME (44 chars)
    name_field = f"{surname}<<{given_name}".replace(" ", "<")
    line1 = f"P<KOR{name_field:<39}"[:44]

    # MRZ Line 2: PASSPORT_NUM + CHECK + NATIONALITY + DOB + CHECK + SEX + EXPIRY + CHECK + PERSONAL + CHECK + COMPOSITE
    pn = passport_num.ljust(9, "<")[:9]
    nat = nationality.ljust(3, "<")[:3]
    line2 = f"{pn}0{nat}{dob}0{sex}{expiry}0{personal_num.ljust(14, '<')[:14]}0"
    line2 = line2[:44]

    return line1, line2


def generate_metadata() -> dict:
    """여권 메타데이터 생성"""
    surname_en, given_name_en = korean_to_roman(fake.name())
    name_kr = fake.name()
    dob = fake.date_of_birth(minimum_age=5, maximum_age=80)
    issue_date = fake.date_between(start_date="-5y", end_date="today")
    expiry_date = issue_date + timedelta(days=365 * 10)
    sex = random.choice(["M", "F"])
    passport_num = generate_passport_number()

    dob_mrz = dob.strftime("%y%m%d")
    expiry_mrz = expiry_date.strftime("%y%m%d")

    mrz1, mrz2 = generate_mrz(
        surname=surname_en,
        given_name=given_name_en,
        passport_num=passport_num,
        nationality="KOR",
        dob=dob_mrz,
        sex=sex,
        expiry=expiry_mrz,
    )

    return {
        "document_type": "passport",
        "surname": surname_en,
        "given_name": given_name_en,
        "name_korean": name_kr,
        "passport_number": passport_num,
        "nationality": "대한민국",
        "nationality_code": "KOR",
        "date_of_birth": dob.strftime("%Y년 %m월 %d일"),
        "date_of_birth_mrz": dob_mrz,
        "sex": sex,
        "issue_date": issue_date.strftime("%Y년 %m월 %d일"),
        "expiry_date": expiry_date.strftime("%Y년 %m월 %d일"),
        "mrz_line1": mrz1,
        "mrz_line2": mrz2,
    }


def create_passport_image(metadata: dict, width: int = 1050, height: int = 740) -> Image.Image:
    """여권 이미지 생성 (한국 여권 디자인 기반)"""
    # 배경 (연두색 계열 - 한국 여권 색상)
    bg_color = (245, 248, 235)
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    try:
        font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
        font_kr_large = ImageFont.truetype(font_path, 30)
        font_kr_medium = ImageFont.truetype(font_path, 22)
        font_kr_small = ImageFont.truetype(font_path, 16)
    except Exception:
        font_kr_large = ImageFont.load_default()
        font_kr_medium = font_kr_large
        font_kr_small = font_kr_large

    try:
        font_path_en = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font_en_large = ImageFont.truetype(font_path_en, 28)
        font_en_medium = ImageFont.truetype(font_path_en, 20)
        font_en_mono = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 20
        )
    except Exception:
        font_en_large = font_kr_large
        font_en_medium = font_kr_medium
        font_en_mono = font_kr_medium

    # 테두리
    draw.rectangle([0, 0, width - 1, height - 1], outline=(30, 100, 30), width=5)

    # 상단 헤더
    draw.rectangle([0, 0, width, 90], fill=(40, 110, 40))
    draw.text((width // 2, 30), "REPUBLIC OF KOREA", fill="white",
              font=font_en_large, anchor="mm")
    draw.text((width // 2, 65), "대 한 민 국", fill=(220, 255, 220),
              font=font_kr_large, anchor="mm")

    # PASSPORT 텍스트
    draw.text((width // 2, 115), "PASSPORT / 여권", fill=(30, 100, 30),
              font=font_en_large, anchor="mm")

    # 사진 영역
    photo_x, photo_y = 50, 145
    photo_w, photo_h = 200, 260
    draw.rectangle([photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
                   fill=(200, 210, 200), outline=(80, 120, 80), width=2)
    draw.text((photo_x + photo_w // 2, photo_y + photo_h // 2),
              "사진\nPHOTO", fill=(80, 100, 80), font=font_kr_medium, anchor="mm")

    # 정보 필드
    info_x = 290
    label_color = (30, 80, 30)
    value_color = (10, 10, 10)

    def draw_field(y: int, label_kr: str, label_en: str, value: str) -> None:
        draw.text((info_x, y), f"{label_kr} / {label_en}", fill=label_color,
                  font=font_kr_small)
        draw.text((info_x, y + 20), value, fill=value_color, font=font_kr_medium)
        draw.line([(info_x, y + 48), (width - 30, y + 48)],
                  fill=(180, 210, 180), width=1)

    draw_field(150, "성명", "Surname", metadata["surname"])
    draw_field(210, "이름", "Given names", metadata["given_name"])
    draw_field(270, "국적", "Nationality", metadata["nationality"])
    draw_field(330, "생년월일", "Date of birth", metadata["date_of_birth"])
    draw_field(390, "성별", "Sex", metadata["sex"])
    draw_field(450, "여권번호", "Passport No.", metadata["passport_number"])
    draw_field(510, "발급일", "Date of issue", metadata["issue_date"])
    draw_field(570, "만료일", "Date of expiry", metadata["expiry_date"])

    # MRZ 영역 (하단)
    mrz_y = height - 100
    draw.rectangle([0, mrz_y - 10, width, height], fill=(240, 245, 240))
    draw.text((30, mrz_y), metadata["mrz_line1"],
              fill=(20, 20, 20), font=font_en_mono)
    draw.text((30, mrz_y + 35), metadata["mrz_line2"],
              fill=(20, 20, 20), font=font_en_mono)

    # MRZ 라벨
    draw.text((width - 20, mrz_y - 20), "MRZ", fill=(100, 130, 100),
              font=font_kr_small, anchor="rm")

    # 랜덤 노이즈
    noise_level = random.uniform(0.005, 0.02)
    img_array = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, noise_level * 255, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)

    # 약간의 회전
    angle = random.uniform(-1.5, 1.5)
    img = img.rotate(angle, expand=False, fillcolor=bg_color)

    return img


def generate_dataset(output_dir: str, num_samples: int = 500) -> None:
    """데이터셋 생성"""
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    annotations = []

    print(f"여권 합성 데이터 {num_samples}개 생성 중...")
    for i in range(num_samples):
        metadata = generate_metadata()
        img = create_passport_image(metadata)

        img_filename = f"pp_{i:05d}.jpg"
        img.save(images_dir / img_filename, quality=92)

        annotations.append({
            "image": img_filename,
            "label": metadata,
        })

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{num_samples} 완료")

    with open(output_path / "annotations.json", "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"\n완료! {output_path}에 {num_samples}개 저장됨")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="여권 합성 데이터 생성")
    parser.add_argument("--output", default="data/synthetic/passport",
                        help="출력 디렉토리")
    parser.add_argument("--num", type=int, default=500,
                        help="생성할 샘플 수 (기본: 500)")
    args = parser.parse_args()

    generate_dataset(args.output, args.num)
