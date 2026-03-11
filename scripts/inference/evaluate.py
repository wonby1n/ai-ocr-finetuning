"""
OCR 모델 평가 스크립트
필드별 정확도 측정
"""

import json
from pathlib import Path

from datasets import load_from_disk
from tqdm import tqdm


def field_accuracy(pred: dict, gt: dict) -> dict:
    """필드별 정확도 계산"""
    results = {}
    all_fields = set(gt.keys()) | set(pred.keys())

    for field in all_fields:
        if field == "document_type":
            continue
        gt_val = str(gt.get(field, "")).strip()
        pred_val = str(pred.get(field, "")).strip()
        results[field] = gt_val == pred_val

    return results


def evaluate_model(predictor, dataset, doc_type: str = "driver_license", max_samples: int = 100) -> dict:
    """모델 평가"""
    field_correct = {}
    field_total = {}
    total = 0
    perfect = 0

    samples = dataset.select(range(min(max_samples, len(dataset))))

    for sample in tqdm(samples, desc="평가 중"):
        try:
            pred = predictor.predict(sample["image"], doc_type=doc_type)
            gt = json.loads(sample["response"])
        except Exception as e:
            print(f"오류: {e}")
            continue

        accuracies = field_accuracy(pred, gt)
        total += 1

        all_correct = True
        for field, correct in accuracies.items():
            field_correct[field] = field_correct.get(field, 0) + (1 if correct else 0)
            field_total[field] = field_total.get(field, 0) + 1
            if not correct:
                all_correct = False

        if all_correct:
            perfect += 1

    # 결과 집계
    results = {
        "total_samples": total,
        "perfect_accuracy": perfect / total if total > 0 else 0,
        "field_accuracy": {},
    }

    for field in field_total:
        results["field_accuracy"][field] = field_correct.get(field, 0) / field_total[field]

    return results


def print_results(results: dict) -> None:
    print("\n=== 평가 결과 ===")
    print(f"총 샘플: {results['total_samples']}")
    print(f"완벽 정확도: {results['perfect_accuracy']:.2%}")
    print("\n필드별 정확도:")
    for field, acc in sorted(results["field_accuracy"].items(), key=lambda x: -x[1]):
        bar = "█" * int(acc * 20)
        print(f"  {field:<25} {acc:.2%} {bar}")


if __name__ == "__main__":
    import argparse
    from predict import QwenOCRPredictor, DonutOCRPredictor

    parser = argparse.ArgumentParser(description="OCR 모델 평가")
    parser.add_argument("--model", choices=["qwen", "donut"], default="qwen")
    parser.add_argument("--dataset-path", default="data/processed/ocr_dataset")
    parser.add_argument("--doc-type", choices=["driver_license", "passport"], default="driver_license")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--donut-path", default="outputs/checkpoints/donut/final")
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset_path)
    test_data = dataset["test"]
    # doc_type 필터
    test_data = test_data.filter(lambda x: x["doc_type"] == args.doc_type)

    if args.model == "qwen":
        predictor = QwenOCRPredictor(lora_path=args.lora_path)
    else:
        predictor = DonutOCRPredictor(model_path=args.donut_path)

    results = evaluate_model(predictor, test_data, args.doc_type, args.max_samples)
    print_results(results)

    # JSON 저장
    out_file = f"outputs/results/eval_{args.model}_{args.doc_type}.json"
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {out_file}")
