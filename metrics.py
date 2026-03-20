# metrics.py
# Character Error Rate (CER) metric for HTR evaluation.
# compute_metrics() is passed directly to Seq2SeqTrainer.

import numpy as np
from evaluate import load

# Load once at import time — avoids reloading on every evaluation step
_cer_metric = load("cer")


def compute_metrics(pred, processor) -> dict:
    """
    Compute CER between model predictions and ground-truth labels.

    Args:
        pred:      EvalPrediction object from Seq2SeqTrainer.
        processor: TrOCRProcessor used to decode token ids back to strings.

    Returns:
        Dictionary with a single key "cer" (float, lower is better).
    """
    pred_ids   = pred.predictions
    labels_ids = pred.label_ids.copy()   # avoid mutating the original array

    # Decode predictions to strings
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)

    # Replace -100 (ignored padding) with pad_token_id before decoding
    pad_id               = processor.tokenizer.pad_token_id
    labels_ids[labels_ids == -100] = pad_id
    label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

    cer = _cer_metric.compute(predictions=pred_str, references=label_str)

    return {"cer": cer}


def make_compute_metrics(processor):
    """
    Returns a compute_metrics function with processor bound in its closure.
    Use this when passing to Seq2SeqTrainer, which only accepts (pred,) signature.

    Example:
        trainer = Seq2SeqTrainer(
            ...
            compute_metrics=make_compute_metrics(processor),
        )
    """
    def _compute(pred):
        return compute_metrics(pred, processor)
    return _compute