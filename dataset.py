# dataset.py
# HTRDataset — loads image/transcription pairs from a folder.
#
# Expected folder structure:
#   <split>/
#       line_001.png
#       line_001.txt   ← transcription for line_001.png
#       line_002.png
#       line_002.txt
#       ...
#
# The .txt file must contain the transcription as plain UTF-8 text.

from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

from config import MAX_TARGET_LENGTH, IMAGE_EXTENSIONS


class HTRDataset(Dataset):
    def __init__(self, folder: str | Path, processor, max_target_length: int = MAX_TARGET_LENGTH):
        """
        Args:
            folder:            Path to train / evaluation / test directory.
            processor:         TrOCRProcessor instance.
            max_target_length: Maximum number of tokens for the transcription.
        """
        self.processor         = processor
        self.max_target_length = max_target_length

        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"Dataset folder no encontrado: {folder}")

        # Buscando todos los pares de imagenes con su transcripcion en .txt 
        self.samples: list[tuple[Path, Path]] = []
        for ext in IMAGE_EXTENSIONS:
            for img_path in sorted(folder.glob(ext)):
                txt_path = img_path.with_suffix(".txt")
                if txt_path.exists():
                    self.samples.append((img_path, txt_path))
                else:
                    print(f"[WARNING] No se encuentra transcripcion para la imagen {img_path.name}, pasando al siguiente.")

        if len(self.samples) == 0:
            raise ValueError(f"No hay par de imagen/transcripcion en {folder}")

        print(f"[INFO] Cargando {len(self.samples)} ejemplos de {folder}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, txt_path = self.samples[idx]

        # --- Imagen ---
        image        = Image.open(img_path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze()

        # --- Transcripcion ---
        text   = txt_path.read_text(encoding="utf-8").strip()
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids

        # Replace padding token id with -100 so the loss ignores it
        pad_id = self.processor.tokenizer.pad_token_id
        labels = [tok if tok != pad_id else -100 for tok in labels]

        return {
            "pixel_values": pixel_values,
            "labels":       torch.tensor(labels, dtype=torch.long),
        }