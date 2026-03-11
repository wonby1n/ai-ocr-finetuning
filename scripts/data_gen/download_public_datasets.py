"""
공개 HuggingFace 데이터셋 다운로드
(합성 데이터 보완용)

사용 가능한 한국어 OCR 관련 데이터셋:
1. naver-clova-ix/synthdog-ko  - Donut 사전학습용 한국어 문서 이미지
2. team-lucid/trocr-small-korean 학습에 사용된 데이터 (직접 접근 불가)
3. AIHUB (요청 필요): https://www.aihub.or.kr/
"""

import argparse
from pathlib import Path


def download_synthdog_ko(output_dir: str, num_samples: int = 1000) -> None:
    """
    SynthDoG-ko 다운로드 (Donut 한국어 사전학습 데이터)
    일반 문서 이미지 + 텍스트, 신분증은 아니지만 한국어 OCR 기반 학습에 유용
    """
    from datasets import load_dataset

    print("SynthDoG-ko 다운로드 중...")
    print("(Naver CLOVA가 만든 합성 한국어 문서 데이터셋)")

    dataset = load_dataset(
        "naver-clova-ix/synthdog-ko",
        split=f"train[:{num_samples}]",
        trust_remote_code=True,
    )

    output_path = Path(output_dir) / "synthdog_ko"
    output_path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path))

    print(f"완료: {len(dataset)}개 저장 → {output_path}")
    print(f"컬럼: {dataset.column_names}")


def download_cord(output_dir: str) -> None:
    """
    CORD 데이터셋 (Donut 파인튜닝 예제에서 사용하는 영수증 OCR 데이터셋)
    구조화된 문서 추출 파인튜닝 참조용
    """
    from datasets import load_dataset

    print("CORD 데이터셋 다운로드 중...")
    print("(영수증 구조화 추출 - Donut 파인튜닝 패턴 학습용)")

    dataset = load_dataset("naver-clova-ix/cord-v2", trust_remote_code=True)

    output_path = Path(output_dir) / "cord_v2"
    output_path.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path))

    print(f"완료: 저장 → {output_path}")
    print(f"split: {dataset}")


def list_korean_ocr_resources() -> None:
    """사용 가능한 한국어 OCR 리소스 목록"""
    print("\n" + "="*60)
    print("한국어 OCR 데이터셋 리소스")
    print("="*60)

    print("""
[HuggingFace 공개 데이터셋]
1. naver-clova-ix/synthdog-ko
   - 한국어 합성 문서 이미지
   - Donut 사전학습에 사용
   - 명령어: python download_public_datasets.py --synthdog-ko

2. naver-clova-ix/cord-v2
   - 한국 영수증 구조화 추출
   - Donut 파인튜닝 패턴 학습에 유용
   - 명령어: python download_public_datasets.py --cord

3. team-lucid/trocr-small-korean (모델, 데이터셋 없음)
   - 6M 합성 한국어 이미지로 학습된 TrOCR

[AIHUB 신청 필요 데이터셋]
4. 한국어 글자체 이미지
   - https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=realm&dataSetSn=81
   - 운전면허증, 신분증 유사 문서 포함

5. 공공행정문서 OCR
   - https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=realm&dataSetSn=88

[신분증 데이터 없는 이유]
  개인정보보호법으로 실제 신분증 데이터셋 공개 불가
  → 합성 데이터 생성이 표준 접근법
  → generate_driver_license.py, generate_passport.py 사용
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="공개 데이터셋 다운로드")
    parser.add_argument("--output", default="data/raw", help="저장 경로")
    parser.add_argument("--synthdog-ko", action="store_true", help="SynthDoG-ko 다운로드")
    parser.add_argument("--cord", action="store_true", help="CORD 데이터셋 다운로드")
    parser.add_argument("--list", action="store_true", help="사용 가능한 리소스 목록")
    parser.add_argument("--num-samples", type=int, default=1000)
    args = parser.parse_args()

    if args.list or not (args.synthdog_ko or args.cord):
        list_korean_ocr_resources()

    if args.synthdog_ko:
        download_synthdog_ko(args.output, args.num_samples)

    if args.cord:
        download_cord(args.output)
