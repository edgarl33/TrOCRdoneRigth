
from pathlib import Path
 

DATASET = Path('dataset_representativo-20260318T195311Z-1-001/dataset_representativo/transcripcion')
 
TRAIN_DIR      = DATASET / "train"
EVAL_DIR       = DATASET / "evaluation"
TEST_DIR       = DATASET / "test"
 
OUTPUT_DIR     = Path("./trocr-nahuatl")          # checkpoints
BEST_MODEL_DIR = Path("./trocr-nahuatl-final")    # Guarda el mejor modelo
 

# Modelo
BASE_MODEL = "microsoft/trocr-base-handwritten"
# Probar:
#   "microsoft/trocr-large-handwritten"  
 

# Tokenizer / generation
MAX_TARGET_LENGTH = 128   # max tokens per transcription line
NUM_BEAMS         = 4     # beam search width during generation
 

# Hiperparametros del entrenamiento
NUM_EPOCHS              = 10
TRAIN_BATCH_SIZE        = 8    
EVAL_BATCH_SIZE         = 8
LEARNING_RATE           = 5e-5
WARMUP_STEPS            = 200
FP16                    = True  # Solo False si es con CPU
 
EVAL_STEPS              = 500
SAVE_STEPS              = 500
LOGGING_STEPS           = 100
SAVE_TOTAL_LIMIT        = 2     # keep only the 2 best checkpoints
 
IMAGE_EXTENSIONS = ["*.jpg"]