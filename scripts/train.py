from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from image2fen.model import CLASSES, SQUARE_SIZE, SquareClassifier


class Squares(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, str]]) -> None:
        self.root = root
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows) * 64

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index // 64]
        square = index % 64
        rank, file = divmod(square, 8)
        image = Image.open(self.root / row["image"]).convert("RGB")
        crop = image.crop((file * SQUARE_SIZE, rank * SQUARE_SIZE, (file + 1) * SQUARE_SIZE, (rank + 1) * SQUARE_SIZE))
        tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(crop.tobytes()))
        tensor = tensor.view(SQUARE_SIZE, SQUARE_SIZE, 3).permute(2, 0, 1).float() / 255.0
        placement = chess_squares(row["fen"].split()[0])
        return tensor, CLASSES.index(placement[square])


def chess_squares(placement: str) -> list[str]:
    squares: list[str] = []
    for rank in placement.split("/"):
        for value in rank:
            squares.extend(["."] * int(value) if value.isdigit() else [value])
    if len(squares) != 64:
        raise ValueError(f"bad placement: {placement}")
    return squares


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    correct = total = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu()
            correct += int((predictions == labels).sum())
            total += labels.numel()
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = Path(args.data)
    with (root / "labels.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    random.shuffle(rows)
    cut = max(1, int(len(rows) * 0.9))
    train_rows, validation_rows = rows[:cut], rows[cut:]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = DataLoader(Squares(root, train_rows), batch_size=args.batch_size, shuffle=True, num_workers=2)
    validation_loader = DataLoader(Squares(root, validation_rows), batch_size=args.batch_size, num_workers=2)
    model = SquareClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss)
        accuracy = evaluate(model, validation_loader, device)
        print(f"epoch={epoch + 1} loss={running_loss / max(len(train_loader), 1):.4f} validation_square_accuracy={accuracy:.4f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "classes": CLASSES,
            "image_size": 256,
            "model_state": model.cpu().state_dict(),
            "validation_square_accuracy": evaluate(model, validation_loader, "cpu"),
            "training_positions": len(train_rows),
        },
        output,
    )


if __name__ == "__main__":
    main()
