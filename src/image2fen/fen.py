from __future__ import annotations

import chess


def pieces_to_placement(pieces: list[str]) -> str:
    if len(pieces) != 64:
        raise ValueError("exactly 64 squares are required")
    ranks: list[str] = []
    for start in range(0, 64, 8):
        rank = ""
        empty = 0
        for piece in pieces[start : start + 8]:
            if piece == ".":
                empty += 1
            else:
                if piece not in "PNBRQKpnbrqk":
                    raise ValueError(f"invalid piece: {piece}")
                if empty:
                    rank += str(empty)
                    empty = 0
                rank += piece
        if empty:
            rank += str(empty)
        ranks.append(rank)
    return "/".join(ranks)


def complete_fen(placement: str, side_to_move: str = "w") -> str:
    if side_to_move not in {"w", "b"}:
        raise ValueError("side_to_move must be 'w' or 'b'")
    return f"{placement} {side_to_move} - - 0 1"


def is_legal_fen(fen: str) -> bool:
    try:
        return chess.Board(fen).is_valid()
    except ValueError:
        return False
