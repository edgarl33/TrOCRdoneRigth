config.py   ← Editarlo para cambiar lo necesario sobre el entrenamiento (paths, lr, batch size, etc.)
    ↓
dataset.py  ← Lee las carpetas train/ evaluation/ test/ 
model.py    ← Carga y configura TrOcr
metrics.py  ← CER 
    ↓
train.py    ← Entrenamiento y gauarda los mejores modelos. 
evaluate.py ← Carga los modelos guardados, pruebas en test, puntaje CER

Here's a full high-depth walkthrough of every file and every decision made.

---

## `config.py`

The entire purpose of this file is to have **one single place where you change things**. Without it, if you want to change the batch size you'd have to hunt through multiple files. With it, you change one line and every other file picks it up automatically because they all import from here.

**`DATASET_ROOT` and split paths** are defined as `Path` objects instead of plain strings because `pathlib.Path` lets you do `TRAIN_DIR / "subdir"` cleanly, handles OS path separators automatically (Windows vs Linux), and has methods like `.exists()` and `.glob()` built in. This matters for your pipeline since it runs on whatever machine your university cluster uses.

**`OUTPUT_DIR` vs `BEST_MODEL_DIR`** are intentionally separate. `OUTPUT_DIR` is where the Trainer dumps every checkpoint during training — it gets noisy and large. `BEST_MODEL_DIR` is where you explicitly save only the single best model after training finishes. This keeps your final deliverable clean and separate from intermediate checkpoints.

**`BASE_MODEL = "microsoft/trocr-base-handwritten"`** — the choice of `base` over `large` is deliberate. `large` gives better accuracy but requires significantly more VRAM and longer training time. For a thesis experiment where you're iterating frequently, `base` is the right starting point. You switch to `large` only for your final reported results.

**`MAX_TARGET_LENGTH = 128`** — this caps how many tokens a transcription can be. Colonial Nahuatl manuscript lines are typically short (a few words), so 128 is generous. Setting it too high wastes memory on padding; too low truncates long lines and corrupts your labels silently. 128 is a safe default.

**`NUM_BEAMS = 4`** — beam search keeps 4 candidate sequences at each decoding step and picks the best one at the end. Greedy decoding (`num_beams=1`) is faster but consistently produces worse transcriptions. 4 is the standard sweet spot for HTR tasks — going higher (8, 16) gives diminishing returns and slows inference.

**`WARMUP_STEPS = 200`** — the learning rate starts near zero and ramps up to `LEARNING_RATE` over the first 200 steps, then decays. Without warmup, the large pretrained weights get destabilized in the first few batches before the optimizer has stable gradient estimates. This is especially important when fine-tuning a pretrained model.

**`FP16 = True`** — mixed-precision training halves VRAM usage and speeds up training on any modern NVIDIA GPU. The flag is in config so you can flip it to `False` in one place if you're running on CPU or an older GPU that doesn't support it.

**`SAVE_TOTAL_LIMIT = 2`** — only the 2 best checkpoints are kept on disk. Without this, the Trainer saves every checkpoint and you can easily fill up 50–100GB of storage over a long training run.

---

## `dataset.py`

**`IMAGE_EXTENSIONS` loop in `__init__`** — instead of hardcoding `.png`, the class tries all common image extensions. This means your dataset works whether your crops are `.png`, `.jpg`, or `.tif` (common in document imaging workflows) without changing any code.

**The pairing logic (`img_path.with_suffix(".txt")`)** — this is the key design decision. By requiring that every image has a `.txt` file with the exact same stem (`line_001.png` ↔ `line_001.txt`), the pairing is unambiguous and requires no CSV or manifest file. If a `.txt` is missing, it prints a warning and skips rather than crashing, which is important when your dataset has occasional annotation gaps.

**`image.convert("RGB")`** — manuscript scans sometimes come as grayscale (mode `L`) or RGBA (mode `RGBA` if there's a transparency channel from processing). TrOCR's ViT encoder expects 3-channel RGB tensors. Converting unconditionally is safer than checking the mode.

**`.squeeze()` on `pixel_values`** — the processor returns shape `(1, 3, H, W)` because it's designed for batches. Since `__getitem__` returns a single sample, you squeeze the batch dimension to `(3, H, W)`. The DataLoader re-adds the batch dimension when it collates samples together.

**The `-100` replacement for padding** — this is a PyTorch/HuggingFace convention. During loss computation, the cross-entropy function ignores positions where the label is `-100`. Without this, the model would be penalized for not predicting padding tokens, which would corrupt the gradients and produce a model that actively tries to generate padding — a subtle and hard-to-debug failure.

**`dtype=torch.long`** on the labels tensor — token IDs must be integers (`long` = int64). If you omit this, PyTorch sometimes infers `int32` depending on the platform, which causes a shape or type mismatch inside the Trainer.

---

## `model.py`

**`load_model(model_path=None)`** — the function accepts an optional path so it serves two purposes: loading the base pretrained model for training, and loading your fine-tuned model for evaluation. Both `train.py` and `evaluate.py` call the same function, which guarantees the configuration is applied identically in both cases. If you had separate loading logic in each file, they could silently diverge.

**`_configure_model()` as a private function** — the underscore prefix signals that this is an internal implementation detail, not part of the public API of the module. It's separated from `load_model()` for clarity: loading is one concern, configuring is another.

**`decoder_start_token_id = cls_token_id`** — `VisionEncoderDecoderModel` is a generic seq2seq wrapper. It doesn't know that TrOCR uses a BERT-style tokenizer where generation should start with `[CLS]`. You have to tell it explicitly. Without this, generation either crashes or produces garbage because the decoder starts from the wrong token.

**`pad_token_id`** — required so the model knows which token to ignore during generation. Missing this causes warnings and sometimes incorrect beam search behavior.

**`vocab_size = model.config.decoder.vocab_size`** — the encoder and decoder have separate configs. The top-level `model.config.vocab_size` needs to match the decoder's vocabulary size for the output projection layer to have the right dimensions. Without this, you may get size mismatch errors during the forward pass.

**`eos_token_id = sep_token_id`** — in BERT-style tokenizers, `[SEP]` marks the end of a sequence, which is the functional equivalent of an end-of-sequence token. This tells the beam search when to stop generating. Without it, generation runs until `max_length` every time, which is slow and often produces repeated or padded output.

**`no_repeat_ngram_size = 3`** — prevents the decoder from repeating the same 3-gram within a single line. In practice this avoids a known failure mode where the model gets stuck in a loop repeating the same word or character sequence, which happens more often with short fine-tuning datasets.

**`length_penalty = 2.0`** — penalizes shorter sequences during beam search, encouraging the model to produce complete transcriptions rather than stopping early. Values above 1.0 favor longer outputs; below 1.0 favor shorter ones.

---

## `metrics.py`

**`_cer_metric = load("cer")` at module level** — loading the metric once at import time rather than inside `compute_metrics()` means it isn't reloaded on every evaluation step. The Trainer calls `compute_metrics` after every `eval_steps` steps, so this avoids repeated disk I/O and import overhead during training.

**CER over WER** — Character Error Rate is the standard metric for HTR (not Word Error Rate, which is standard for ASR). The reason is that HTR errors are often at the character level — a single misread glyph in a word — and WER would penalize that as a full word error, making results look worse than they are and obscuring where the model actually struggles.

**`labels_ids.copy()`** — NumPy arrays passed by the Trainer are sometimes read-only views. The in-place replacement `labels_ids[labels_ids == -100] = pad_id` would raise an error on a read-only array. The `.copy()` ensures you own the array before modifying it.

**`make_compute_metrics(processor)`** — the Trainer's `compute_metrics` argument must have the signature `(pred) -> dict`. But `compute_metrics` needs the processor to decode token IDs back to strings. The closure factory solves this: it returns a function with the correct single-argument signature while keeping `processor` bound in scope. This is cleaner than using a global variable or a class.

---

## `train.py`

**Imports only from your own modules** — `train.py` doesn't import from `transformers` directly except for `Seq2SeqTrainer` and `Seq2SeqTrainingArguments`. All model and data logic lives in their respective modules. This means `train.py` reads almost like a configuration script rather than implementation code, which makes it easy to audit and explain to your advisor.

**`predict_with_generate=True`** — this is required for seq2seq evaluation. Without it, the Trainer uses teacher-forced logits to compute metrics, which gives artificially optimistic CER scores because the decoder sees the ground truth at every step. With it, the model generates autoregressively as it would at inference time, giving you honest evaluation numbers.

**`evaluation_strategy="steps"` instead of `"epoch"`** — with a small dataset, one epoch may be only a few hundred steps. Evaluating by epoch means you'd evaluate very infrequently and have poor visibility into training dynamics. Evaluating every 500 steps gives you a fine-grained loss curve useful for diagnosing overfitting early.

**`load_best_model_at_end=True`** — without this, training ends with the weights from the last step, which is rarely the best model. This flag restores the checkpoint with the lowest validation CER automatically, so the model saved to `BEST_MODEL_DIR` is genuinely the best one seen during training.

**`greater_is_better=False`** — tells the Trainer that lower CER is better. This is necessary because by default it assumes higher metric values are better (as with accuracy or F1).

**Saving processor alongside the model** — `processor.save_pretrained()` saves the tokenizer and feature extractor configuration next to the model weights. If you only save the model, you'd have to remember which processor configuration you used when loading later. Saving both together makes the checkpoint self-contained and portable.

---

## `evaluate.py`

**Separated from `train.py` entirely** — this is the most important structural decision. In ML research, the test set must only be touched once: when you report final numbers. If evaluation were inside `train.py`, there would be a temptation (or accident) to run it repeatedly during development and inadvertently overfit decisions to the test set. The separation enforces the correct experimental protocol, which matters for your thesis validity.

**`--model_path` argument** — makes the script flexible. You can evaluate any checkpoint, not just the final one, without editing code. Useful if you want to compare an intermediate checkpoint against the final one, or evaluate a model trained with different hyperparameters.

**Reusing `Seq2SeqTrainer` for evaluation** — rather than writing a manual evaluation loop, the script instantiates a minimal Trainer with no training arguments set. This reuses the same batched, GPU-accelerated evaluation logic as training, keeping results consistent. A manual loop would risk subtle differences in how batches are processed.

**The per-sample prediction printout** — the last block prints the first 10 predictions side by side with ground truth. This is not just a debugging aid — it's directly useful for your thesis error analysis section. You can see at a glance whether errors are systematic (specific characters, word boundaries, diacritics) or random noise. For Nahuatl specifically, you'd want to check whether the saltillo and vowel length markers are being handled correctly.

**`output_dir="./eval_tmp"`** — the Trainer requires an `output_dir` even when you're only evaluating. Setting it to a throwaway name makes clear it's not meant to persist anything meaningful.