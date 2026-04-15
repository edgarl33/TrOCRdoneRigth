# train.py
# Entry point for fine-tuning TrOCR on your Nahuatl manuscript dataset.
#
# Usage:
#   python train.py

from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from config import (
    TRAIN_DIR, EVAL_DIR, OUTPUT_DIR, BEST_MODEL_DIR,
    NUM_EPOCHS, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE,
    LEARNING_RATE, WARMUP_STEPS, FP16,
    EVAL_STEPS, SAVE_STEPS, LOGGING_STEPS, SAVE_TOTAL_LIMIT,
)
from dataset import HTRDataset
from model   import load_model
from metrics import make_compute_metrics


def main():
    # ------------------------------------------------------------------
    # 1. Load processor and model
    # ------------------------------------------------------------------
    processor, model = load_model()   # loads BASE_MODEL from config.py

    # ------------------------------------------------------------------
    # 2. Build datasets from your folder structure
    # ------------------------------------------------------------------
    train_dataset = HTRDataset(TRAIN_DIR, processor)
    val_dataset   = HTRDataset(EVAL_DIR,  processor)

    print(f"\n[INFO] Train samples : {len(train_dataset)}")
    print(f"[INFO] Val   samples : {len(val_dataset)}\n")

    # ------------------------------------------------------------------
    # 3. Training arguments
    # ------------------------------------------------------------------
    training_args = Seq2SeqTrainingArguments(
    output_dir            = str(OUTPUT_DIR),
    predict_with_generate = True,

    eval_strategy         = "epoch",   # ← was evaluation_strategy
    save_strategy         = "epoch",
    logging_strategy      = "epoch",
    save_total_limit      = 3,

    num_train_epochs      = NUM_EPOCHS,
    per_device_train_batch_size = TRAIN_BATCH_SIZE,
    per_device_eval_batch_size  = EVAL_BATCH_SIZE,
    learning_rate         = LEARNING_RATE,
    warmup_steps          = WARMUP_STEPS,
    fp16                  = FP16,

    load_best_model_at_end = True,
    metric_for_best_model  = "cer",
    greater_is_better      = False,
                                )

    # ------------------------------------------------------------------
    # 4. Trainer
    # ------------------------------------------------------------------
    trainer = Seq2SeqTrainer(
        model           = model,
        args            = training_args,
        train_dataset   = train_dataset,
        eval_dataset    = val_dataset,
        compute_metrics = make_compute_metrics(processor),
    )

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    print("[INFO] Starting training...\n")
    trainer.train()

    # ------------------------------------------------------------------
    # 6. Save best model
    # ------------------------------------------------------------------
    print(f"\n[INFO] Saving best model to {BEST_MODEL_DIR}")
    model.save_pretrained(str(BEST_MODEL_DIR))
    processor.save_pretrained(str(BEST_MODEL_DIR))
    print("[INFO] Done.")


if __name__ == "__main__":
    main()