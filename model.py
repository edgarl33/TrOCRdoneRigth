# model.py
# Loads the TrOCR processor and model, and applies all required config settings.
# Import load_model() in train.py and evaluate.py.

from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from config import BASE_MODEL, MAX_TARGET_LENGTH, NUM_BEAMS


def load_model(model_path: str | None = None) -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    """
    Load processor and model.

    Args:
        model_path: Path to a fine-tuned model directory. If None, loads the
                    base pretrained model defined in config.BASE_MODEL.

    Returns:
        (processor, model) tuple ready for training or inference.
    """
    source = model_path if model_path else BASE_MODEL
    print(f"[INFO] Loading model from: {source}")

    processor = TrOCRProcessor.from_pretrained(source)
    model     = VisionEncoderDecoderModel.from_pretrained(source)

    _configure_model(model, processor)
    return processor, model


def _configure_model(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
) -> None:
    """Apply token ID and generation settings required by VisionEncoderDecoderModel."""

    # Token IDs — required for seq2seq to work correctly
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id           = processor.tokenizer.pad_token_id
    model.config.vocab_size             = model.config.decoder.vocab_size
    model.config.eos_token_id           = processor.tokenizer.sep_token_id

    # Generation settings
    model.config.max_length             = MAX_TARGET_LENGTH
    model.config.num_beams              = NUM_BEAMS
    model.config.early_stopping         = True
    model.config.no_repeat_ngram_size   = 3
    model.config.length_penalty         = 2.0