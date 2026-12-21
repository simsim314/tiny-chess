import chess
import numpy as np
import torch

from chess_tiny.data import encode_board
from chess_tiny.model import TinyChess, move_loss
from chess_tiny.predict import rank_legal_moves


torch.set_num_threads(1)


def board_batch(board, size=1):
    return {key: torch.as_tensor(np.asarray(value)).unsqueeze(0).repeat((size,) + (1,) * np.asarray(value).ndim)
            for key, value in encode_board(board).items()}


def test_exact_arithmetic_mean_and_clock_scaling():
    model = TinyChess()
    with torch.no_grad():
        for embedding in (model.piece_square_turn, model.turn_embedding, model.ep_embedding):
            embedding.weight.fill_(1)
            if embedding.padding_idx is not None:
                embedding.weight[0].zero_()
        model.castling_vectors.fill_(1)
        model.halfmove_vector.fill_(1)
        model.fullmove_vector.fill_(1)
    board = chess.Board()
    board.halfmove_clock = 25
    board.fullmove_number = 200
    # 32 pieces + turn + 4 castling + halfmove + fullmove = 39 active terms.
    expected = torch.full((1, 12), (32 + 1 + 4 + 0.5 + 2) / 39)
    torch.testing.assert_close(model.position_embedding(board_batch(board)), expected)
    board = chess.Board("7k/8/8/1pP5/8/8/8/7K w - b6 0 41")
    # Four pieces, turn, EP, and the two counters.
    expected = torch.full((1, 12), (4 + 1 + 1 + 0 + 0.41) / 8)
    torch.testing.assert_close(model.position_embedding(board_batch(board)), expected)


def test_piece_token_includes_both_piece_color_and_side_to_move():
    model = TinyChess()
    boards = [chess.Board(), chess.Board()]
    boards[1].turn = chess.BLACK
    inputs = [board_batch(board) for board in boards]
    assert not torch.allclose(model.position_embedding(inputs[0]), model.position_embedding(inputs[1]))
    assert model.piece_square_turn.num_embeddings == 1537
    assert model.ep_embedding.num_embeddings == 17
    assert len(model.trunk) == 30 and len(model.destination_trunk) == 2


def test_destination_depends_on_source_and_loss_reaches_embeddings():
    torch.manual_seed(314)
    model = TinyChess()
    batch = board_batch(chess.Board(), 2)
    batch["from_square"] = torch.tensor([chess.E2, chess.G1])
    batch["to_square"] = torch.tensor([chess.E4, chess.F3])
    logits = model(batch, batch["from_square"])
    assert all(value.shape == (2, 8) for value in logits.values())
    torch.testing.assert_close(logits["from_file"][0], logits["from_file"][1])
    assert not torch.allclose(logits["to_file"][0], logits["to_file"][1])
    loss = move_loss(logits, batch)
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in (model.piece_square_turn.weight, model.source_file_embedding.weight,
                      model.source_rank_embedding.weight, model.trunk[0].down.weight,
                      model.destination_trunk[0].down.weight):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    assert model.piece_square_turn.weight.grad[0].count_nonzero() == 0


def test_training_can_overfit_a_recorded_move():
    torch.manual_seed(314)
    model = TinyChess()
    batch = board_batch(chess.Board())
    batch["from_square"] = torch.tensor([chess.E2])
    batch["to_square"] = torch.tensor([chess.E4])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    initial = move_loss(model(batch, batch["from_square"]), batch).item()
    for _ in range(60):
        optimizer.zero_grad()
        loss = move_loss(model(batch, batch["from_square"]), batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert loss.item() < initial * 0.1
    predicted = model(batch)
    assert predicted["from_file"].argmax().item() == 4
    assert predicted["from_rank"].argmax().item() == 1
    assert predicted["to_file"].argmax().item() == 4
    assert predicted["to_rank"].argmax().item() == 3


def test_prediction_is_legal_and_promotions_are_queen_only():
    model = TinyChess().eval()
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    ranked = rank_legal_moves(model, board, top_k=100)
    moves = [chess.Move.from_uci(row["uci"]) for row in ranked]
    assert all(move in board.legal_moves for move in moves)
    assert chess.Move.from_uci("a7a8q") in moves
    assert all(move.promotion in (None, chess.QUEEN) for move in moves)
    assert abs(sum(row["probability_among_legal_moves"] for row in ranked) - 1) < 1e-6
    mate = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    assert rank_legal_moves(model, mate) == []
