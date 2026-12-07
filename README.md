# image2fen

Python library and CLI that convert a **cropped, top-down 8×8 chessboard image** into FEN using a CNN trained by GitHub Actions.

## Install

```bash
pip install git+https://github.com/theloverofhyprland/image2fen.git
```

The first prediction downloads `image2fen.pt` from the repository's `model-latest` GitHub Release and caches it in `~/.cache/image2fen/`.

## Python API

```python
from image2fen import predict

fen = predict("board.png")
print(fen)
```

## CLI

```bash
image2fen board.png
image2fen board.png --turn b --strict
image2fen board.png --model ./image2fen.pt --device cuda
```

## Input contract and FEN limits

- Input must contain only the board, viewed square-on, with **White at the bottom**.
- The image is resized to 256×256 and split into 64 squares.
- A still image does not contain move history. Therefore castling, en-passant and counters cannot be recovered reliably. Output uses `- - 0 1`; `--turn` controls the active colour.
- The decoder forces exactly one white and one black king. `--strict` additionally rejects predictions that `python-chess` considers illegal.
- The CI model is trained on synthetic boards. Accuracy on photos, unusual piece sets, board coordinates, perspective distortion and occlusion will be lower. Real labelled images are needed for production quality.

## Training pipeline

`.github/workflows/train-and-release.yml` performs the complete process:

1. Downloads `fen-generator-linux-x86_64.tar.gz` from the latest `FEN-Generator` Release.
2. Uses that binary to generate legal random FEN positions.
3. Runs the same binary's `validate-file` command on every label.
4. Renders synthetic 256×256 board images with random board colours and light image augmentation.
5. Trains the 13-class square CNN: empty plus 12 chess pieces.
6. Smoke-tests inference.
7. Publishes `image2fen.pt` in the rolling `model-latest` GitHub Release.

Training runs on pushes to `main` that affect the model/pipeline, monthly, or manually. Manual runs can set the position count and epoch count. The default is 3,000 positions and 4 epochs to stay practical on a free CPU runner.

## Local training

```bash
pip install -e '.[train,test]'

# Download/extract the FEN-Generator release first, then:
./fen-generator --count 3000 --output fens.txt
./fen-generator validate-file fens.txt
python scripts/render_dataset.py --fens fens.txt --output dataset
python scripts/train.py --data dataset --epochs 4 --output dist/image2fen.pt
pytest -q
```
