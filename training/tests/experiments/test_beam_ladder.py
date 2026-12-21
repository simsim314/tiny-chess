import pytest

from chess_tiny.experiments.beam_ladder import depth_summary, next_depth, wilson


def games(depth, scores):
    return [{"depth": depth, "score": s, "engine_moves": 1, "mean_think": 0.5} for s in scores]


def test_wilson_interval():
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = wilson(5, 5)
    assert low > 0.5 and high == 1.0  # Five straight: significantly above half.
    low, high = wilson(4, 5)
    assert low < 0.5 < high  # Four of five: not yet.
    low, high = wilson(50, 100)
    assert low == pytest.approx(0.404, abs=0.002) and high == pytest.approx(0.596, abs=0.002)


def test_climbs_on_every_win_or_draw_until_the_first_loss():
    results, depth, climbing = [], 1, True
    for score in (1, 0.5, 1):
        results += games(depth, [score])
        depth, climbing = next_depth(depth, results, climbing)
    assert (depth, climbing) == (4, True)
    results += games(4, [0])
    depth, climbing = next_depth(4, results, climbing)
    assert (depth, climbing) == (4, False)  # The first loss: stay and test.


def test_testing_moves_only_on_a_significant_tally():
    results = games(4, [0])
    for score in (1, 0.5, 1, 1, 1):  # 5 of 6 not lost: low end 0.44, still undecided.
        results += games(4, [score])
        assert next_depth(4, results, False) == (4, False)
    results += games(4, [1, 1])  # 7 of 8: low end 0.53.
    assert next_depth(4, results, False) == (5, False)
    # Much worse: back one depth.
    worse = games(6, [0] * 6)
    assert depth_summary(6, worse)["verdict"] == "worse" and next_depth(6, worse, False) == (5, False)
    # Never below depth 1 or above the cap.
    assert next_depth(1, games(1, [0] * 6), False) == (1, False)
    assert next_depth(20, games(20, [1] * 6), False, max_depth=20) == (20, False)


def test_depth_summary_counts_draws_as_not_lost():
    summary = depth_summary(3, games(3, [1, 0.5, 0.5, 0]))
    assert (summary["wins"], summary["draws"], summary["losses"]) == (1, 2, 1)
    assert summary["not_lost"] == 0.75 and summary["verdict"] == "undecided"


def test_stockfish_resigns_only_when_hopeless():
    import chess
    import chess.engine
    from chess_tiny.experiments.beam_ladder import hopeless

    white = chess.WHITE
    assert hopeless(chess.engine.PovScore(chess.engine.Cp(-2000), white), white, 2000)
    assert not hopeless(chess.engine.PovScore(chess.engine.Cp(-1999), white), white, 2000)
    assert not hopeless(chess.engine.PovScore(chess.engine.Cp(-2500), chess.BLACK), white, 2000)  # Black's view: White is fine.
    assert hopeless(chess.engine.PovScore(chess.engine.Mate(-3), white), white, 2000)  # Mated in 3.
    assert hopeless(chess.engine.PovScore(chess.engine.MateGiven, chess.BLACK), white, 2000)  # Already mated.
    assert not hopeless(chess.engine.PovScore(chess.engine.Mate(4), white), white, 2000)  # Stockfish mates.
    assert not hopeless(None, white, 2000) and not hopeless(chess.engine.PovScore(chess.engine.Cp(-9000), white), white, 0)


def test_fixed_depth_never_moves():
    results = games(6, [1] * 8)
    assert next_depth(6, results, False, fixed=6) == (6, False)
    assert next_depth(6, games(6, [0] * 8), True, fixed=6) == (6, False)


def test_noisy_choice_keeps_to_the_top_five_within_the_margin():
    from random import Random
    import chess
    import chess.engine
    from chess_tiny.experiments.beam_ladder import noisy_choice, win_probability

    scored = [("a", 0.600), ("b", 0.596), ("c", 0.5926), ("d", 0.592), ("e", 0.599), ("f", 0.598), ("g", 0.40)]
    picks = {noisy_choice(scored, Random(seed)) for seed in range(300)}
    # The top five are a, e, f, b, c; c is 0.74 pp below a, so all five qualify. d and g are not in the top five.
    assert picks == {"a", "e", "f", "b", "c"}
    assert "d" not in picks and "g" not in picks
    assert {noisy_choice([("only", 0.3)], Random(0))} == {"only"}
    assert win_probability(chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE), chess.WHITE) == 0.5
    assert win_probability(chess.engine.PovScore(chess.engine.Cp(100), chess.WHITE), chess.BLACK) < 0.5
    assert win_probability(chess.engine.PovScore(chess.engine.Mate(2), chess.BLACK), chess.BLACK) == 1.0
