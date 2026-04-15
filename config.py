# config.py


from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATASET_ROOT = Path("/home/edgar_lee/algoritmoXMlNahuatl/transcripcion")

TRAIN_DIR      = DATASET_ROOT / "train"
EVAL_DIR       = DATASET_ROOT / "evaluacion"
TEST_DIR       = DATASET_ROOT / "test"

OUTPUT_DIR     = Path("./trocr-nahuatl")          # checkpoints saved here
BEST_MODEL_DIR = Path("./trocr-nahuatl-final")    # best model saved here after training

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
BASE_MODEL = "microsoft/trocr-base-handwritten"
# Other options:
#   "microsoft/trocr-large-handwritten"  — higher accuracy, more VRAM
#   "microsoft/trocr-base-printed"       — if your manuscript is printed

# ---------------------------------------------------------------------------
# Tokenizer / generation
# ---------------------------------------------------------------------------
MAX_TARGET_LENGTH = 128   # max tokens per transcription line
NUM_BEAMS         = 4     # beam search width during generation

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
NUM_EPOCHS              = 10
TRAIN_BATCH_SIZE        = 8    # reduce to 4 if you run out of GPU memory
EVAL_BATCH_SIZE         = 8
LEARNING_RATE           = 5e-5
WARMUP_STEPS            = 200
FP16                    = False  # set False if training on CPU

EVAL_STEPS              = 500
SAVE_STEPS              = 500
LOGGING_STEPS           = 100
SAVE_TOTAL_LIMIT        = 2     # keep only the 2 best checkpoints

# ---------------------------------------------------------------------------
# Image extensions to look for in dataset folders
# ---------------------------------------------------------------------------
IMAGE_EXTENSIONS = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]