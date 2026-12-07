from __future__ import annotations

import os
from pathlib import Path
from typing import Union

import numpy as np
import requests
import torch
from PIL import Image, ImageOps

from .fen import complete_fen, is_legal_fen, pieces_to_placement
from .model import CLASSES, IMAGE_SIZE, SQUARE_SIZE, SquareClassifier

MODEL_URL = "https://github.com/theloverofhyprland/image2fen/releases/download/model-latest/image2fen.pt"
ImageInput = Union[str, os.PathLike[str], Image.Image]


def default_model_path() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "image2fen" / "image2fen.pt"


def download_model(path: Path | None = None) -> Path:
    destination = path or default_model_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with requests.get(MODEL_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
    temporary.replace(destination)
    return destination


def load_model(path: str | os.PathLike[str] | None = None, device: str = "cpu") -> SquareClassifier:
    model_path = Path(path) if path else default_model_path()
    if not model_path.exists():
        download_model(model_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if checkpoint.get("classes") != CLASSES:
        raise RuntimeError("model class map is incompatible with this image2fen version")
    model = SquareClassifier()
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model


def _open_image(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def _image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32).copy()
    return torch.from_numpy(array).permute(2, 0, 1) / 255.0


def _squares(image: Image.Image) -> torch.Tensor:
    board = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.LANCZOS)
    samples = []
    for rank in range(8):
        for file in range(8):
            crop = board.crop(
                (
                    file * SQUARE_SIZE,
                    rank * SQUARE_SIZE,
                    (file + 1) * SQUARE_SIZE,
                    (rank + 1) * SQUARE_SIZE,
                )
            )
            samples.append(_image_tensor(crop))
    return torch.stack(samples)


def _decode_with_kings(logits: torch.Tensor) -> list[str]:
    probabilities = logits.softmax(dim=1)
    white_king = CLASSES.index("K")
    black_king = CLASSES.index("k")
    without_kings = probabilities.clone()
    without_kings[:, [white_king, black_king]] = -1
    predictions = without_kings.argmax(dim=1)

    white_square = int(probabilities[:, white_king].argmax())
    black_scores = probabilities[:, black_king].clone()
    black_scores[white_square] = -1
    black_square = int(black_scores.argmax())
    predictions[white_square] = white_king
    predictions[black_square] = black_king
    return [CLASSES[index] for index in predictions.tolist()]


def predict(
    image: ImageInput,
    model_path: str | os.PathLike[str] | None = None,
    side_to_move: str = "w",
    device: str = "cpu",
    strict: bool = False,
) -> str:
    """Predict FEN from an already cropped, top-down 8x8 chessboard image.

    An image cannot reveal move counters, en-passant or castling history, so these
    fields are emitted as ``- - 0 1``. The orientation must be White at the bottom.
    """
    model = load_model(model_path, device)
    with torch.inference_mode():
        logits = model(_squares(_open_image(image)).to(device))
    fen = complete_fen(pieces_to_placement(_decode_with_kings(logits)), side_to_move)
    if strict and not is_legal_fen(fen):
        raise ValueError(f"the predicted position is not legally valid: {fen}")
    return fen
