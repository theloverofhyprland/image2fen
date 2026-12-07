from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cairosvg
import chess
import chess.svg
from PIL import Image, ImageEnhance, ImageFilter

COLOURS = [
    ("#f0d9b5", "#b58863"),
    ("#eeeed2", "#769656"),
    ("#dee3e6", "#8ca2ad"),
    ("#f3f3f3", "#777777"),
]


def render(fen: str, output: Path, seed: int) -> None:
    rng = random.Random(seed)
    light, dark = rng.choice(COLOURS)
    svg = chess.svg.board(
        board=chess.Board(fen),
        size=256,
        coordinates=False,
        colors={"square light": light, "square dark": dark},
    )
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=256, output_height=256)
    output.write_bytes(png)

    image = Image.open(output).convert("RGB")
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.12))
    if rng.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 0.7)))
    image.save(output, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fens", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.output)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    fens = [line.strip() for line in Path(args.fens).read_text().splitlines() if line.strip()]

    with (root / "labels.csv").open("w", newline="") as labels:
        writer = csv.writer(labels)
        writer.writerow(["image", "fen"])
        for index, fen in enumerate(fens):
            name = f"{index:07d}.png"
            render(fen, images / name, args.seed + index)
            writer.writerow([f"images/{name}", fen])


if __name__ == "__main__":
    main()
