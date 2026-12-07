from __future__ import annotations

import argparse

from .inference import predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a cropped chessboard image to FEN")
    parser.add_argument("image", help="path to a square, top-down chessboard image")
    parser.add_argument("--model", help="path to image2fen.pt; downloads the release model if omitted")
    parser.add_argument("--turn", choices=("w", "b"), default="w", help="side to move")
    parser.add_argument("--device", default="cpu", help="PyTorch device, for example cpu or cuda")
    parser.add_argument("--strict", action="store_true", help="fail if python-chess rejects the prediction")
    args = parser.parse_args()
    print(predict(args.image, args.model, args.turn, args.device, args.strict))


if __name__ == "__main__":
    main()
