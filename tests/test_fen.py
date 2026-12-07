import torch

from image2fen.fen import complete_fen, is_legal_fen, pieces_to_placement
from image2fen.model import CLASSES, SquareClassifier


def test_starting_position_conversion():
    pieces = list("rnbqkbnrpppppppp" + "." * 32 + "PPPPPPPP" + "RNBQKBNR")
    placement = pieces_to_placement(pieces)
    assert placement == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    assert is_legal_fen(complete_fen(placement))


def test_model_shape():
    output = SquareClassifier()(torch.zeros(4, 3, 32, 32))
    assert output.shape == (4, len(CLASSES))
