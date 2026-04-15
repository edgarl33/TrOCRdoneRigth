# evaluate.py
# Final evaluation on the held-out test set.
# Run this ONCE after training is complete — this gives you the honest CER
# to report in your thesis.
#
# Usage:
#   python evaluate.py
#   python evaluate.py --model_path ./trocr-nahuatl-final   # explicit path

import argparse
from pathlib import Path

from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from config import TEST_DIR, BEST_MODEL_DIR, EVAL_BATCH_SIZE, # evaluate.py
# Final evaluation on the held-out test set.
# Run this ONCE after training is complete — this gives you the honest CER
# to report in your thesis.
#
# Usage:
#   python evaluate.py
#   python evaluate.py --model_path ./trocr-nahuatl-final   # explicit path

import argparse
from pathlib import Path

from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from config import TEST_DIR, BEST_MODEL_DIR, EVAL_BATCH_SIZE, FP16
from dataset import HTRDataset
from model   import load_model
from metrics import make_compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned TrOCR on the test set.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(BEST_MODEL_DIR),
        help="Path to the fine-tuned model directory (default: BEST_MODEL_DIR in config.py).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 1. Load fine-tuned model
    # ------------------------------------------------------------------
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run train.py first, or pass --model_path to a valid checkpoint."
        )

    processor, model = load_model(model_path=str(model_path))

    # ------------------------------------------------------------------
    # 2. Load test dataset
    # ------------------------------------------------------------------
    test_dataset = HTRDataset(TEST_DIR, processor)
    print(f"[INFO] Test samples: {len(test_dataset)}\n")

    # ------------------------------------------------------------------
    # 3. Minimal Trainer just for evaluation
    # ------------------------------------------------------------------
    eval_args = Seq2SeqTrainingArguments(
        output_dir            = "./eval_tmp",   # required but unused
        predict_with_generate = True,
        per_device_eval_batch_size = EVAL_BATCH_SIZE,
        fp16                  = FP16,
    )

    trainer = Seq2SeqTrainer(
        model           = model,
        args            = eval_args,
        compute_metrics = make_compute_metrics(processor),
    )

    # ------------------------------------------------------------------
    # 4. Run evaluation
    # ------------------------------------------------------------------
    print("[INFO] Running evaluation on test set...\n")
    metrics = trainer.evaluate(eval_dataset=test_dataset)

    cer = metrics.get("eval_cer", None)

    print("\n" + "=" * 40)
    print(f"  Test CER : {cer:.4f}  ({cer * 100:.2f}%)")
    print("=" * 40)

    # ------------------------------------------------------------------
    # 5. Print per-sample predictions (optional, useful for error analysis)
    # ------------------------------------------------------------------
    print("\n[INFO] Sample predictions (first 10):")
    print(f"{'FILE':<30} {'PREDICTION':<50} {'GROUND TRUTH'}")
    print("-" * 110)

    for img_path, txt_path in test_dataset.samples[:10]:
        from PIL import Image
        import torch

        image        = Image.open(img_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values
        generated    = model.generate(pixel_values)
        prediction   = processor.batch_decode(generated, skip_special_tokens=True)[0]
        ground_truth = txt_path.read_text(encoding="utf-8").strip()

        print(f"{img_path.name:<30} {prediction:<50} {ground_truth}")


if __name__ == "__main__":
    main()FP16
from dataset import HTRDataset
from model   import load_model
from metrics import make_compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned TrOCR on the test set.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(BEST_MODEL_DIR),
        help="Path to the fine-tuned model directory (default: BEST_MODEL_DIR in config.py).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 1. Load fine-tuned model
    # ------------------------------------------------------------------
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run train.py first, or pass --model_path to a valid checkpoint."
        )

    processor, model = load_model(model_path=str(model_path))

    # ------------------------------------------------------------------
    # 2. Load test dataset
    # ------------------------------------------------------------------
    test_dataset = HTRDataset(TEST_DIR, processor)
    print(f"[INFO] Test samples: {len(test_dataset)}\n")

    # ------------------------------------------------------------------
    # 3. Minimal Trainer just for evaluation
    # ------------------------------------------------------------------
    eval_args = Seq2SeqTrainingArguments(
        output_dir            = "./eval_tmp",   # required but unused
        predict_with_generate = True,
        per_device_eval_batch_size = EVAL_BATCH_SIZE,
        fp16                  = FP16,
    )

    trainer = Seq2SeqTrainer(
        model           = model,
        args            = eval_args,
        compute_metrics = make_compute_metrics(processor),
    )

    # ------------------------------------------------------------------
    # 4. Run evaluation
    # ------------------------------------------------------------------
    print("[INFO] Running evaluation on test set...\n")
    metrics = trainer.evaluate(eval_dataset=test_dataset)

    cer = metrics.get("eval_cer", None)

    print("\n" + "=" * 40)
    print(f"  Test CER : {cer:.4f}  ({cer * 100:.2f}%)")
    print("=" * 40)

    # ------------------------------------------------------------------
    # 5. Print per-sample predictions (optional, useful for error analysis)
    # ------------------------------------------------------------------
    print("\n[INFO] Sample predictions (first 10):")
    print(f"{'FILE':<30} {'PREDICTION':<50} {'GROUND TRUTH'}")
    print("-" * 110)

    for img_path, txt_path in test_dataset.samples[:10]:
        from PIL import Image
        import torch

        image        = Image.open(img_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values
        generated    = model.generate(pixel_values)
        prediction   = processor.batch_decode(generated, skip_special_tokens=True)[0]
        ground_truth = txt_path.read_text(encoding="utf-8").strip()

        print(f"{img_path.name:<30} {prediction:<50} {ground_truth}")


if __name__ == "__main__":
    main()