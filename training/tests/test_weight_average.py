import pytest

torch = pytest.importorskip("torch")

from chess_tiny.weight_average import (
    CumulativeWeightAverage, FixedPolicyLegalityTest, RecentTrainingPositions, pull_toward_average,
)


def test_inverse_loss_average_survives_reports_and_checkpoint_resume():
    live = torch.nn.Linear(2, 1)
    evaluation = torch.nn.Linear(2, 1)
    average = CumulativeWeightAverage(live)
    @torch.no_grad()
    def collect(averager, value, loss, updates):
        for _ in range(updates):
            for parameter in live.parameters():
                parameter.fill_(value)
            averager.add(torch.tensor(loss))

    collect(average, 1, 1, 10)
    with pytest.raises(ValueError, match="No complete"):
        average.copy_to(evaluation)
    collect(average, 3, 3, 10)
    collect(average, 8, 1, 10)
    average.copy_to(evaluation)
    for parameter in evaluation.parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, 2))

    restored = CumulativeWeightAverage(live)
    restored.load_state_dict(average.state_dict())
    collect(restored, 8, 1, 10)
    restored.copy_to(evaluation)
    assert (average.groups, average.pending) == (1, 10)
    assert (restored.groups, restored.pending) == (2, 0)
    assert restored.weight_sum.item() == pytest.approx(1.5)
    for parameter in evaluation.parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, 6))
    for parameter in live.parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, 8))


def test_pull_toward_average_changes_only_updated_live_weights():
    live = torch.nn.Parameter(torch.tensor(2.0))
    live.grad = torch.tensor(1.0)
    frozen = torch.nn.Parameter(torch.tensor(3.0), requires_grad=False)
    reference = (torch.tensor(8.0), torch.tensor(9.0))

    pull_toward_average((live, frozen), reference, 0.001)

    torch.testing.assert_close(live, torch.tensor(2.006))
    torch.testing.assert_close(frozen, torch.tensor(3.0))
    torch.testing.assert_close(reference, (torch.tensor(8.0), torch.tensor(9.0)))


def test_recent_training_positions_take_only_the_latest_rows():
    recent = RecentTrainingPositions(4)
    for first, last in ((0, 3), (3, 6), (6, 9)):
        rows = torch.arange(first, last)
        recent.append((rows, rows + 10))
    rows, labels = recent.inputs()
    torch.testing.assert_close(rows, torch.arange(5, 9))
    torch.testing.assert_close(labels, rows + 10)


def test_fixed_holdout_counts_source_and_destination_errors_separately():
    class Policy:
        def own_squares(self, tokens, turn):
            return tokens == 1

        def board_input(self, tokens, turn):
            return tokens.float()

        def source_features(self, board):
            return board, board

        def source_logits(self, hidden, board):
            return torch.arange(64).float().expand_as(board)

        def destination_features(self, hidden, board, choice):
            return board, board

        def destination_head(self, features):
            scores = torch.zeros_like(features)
            scores[:, 2] = 1
            return scores

        def targets(self, masks, source):
            return ((masks.gather(1, source[:, None]) >> torch.arange(64)) & 1).bool()

    model = Policy()
    tokens = torch.zeros(3, 64, dtype=torch.uint8)
    tokens[:, :2] = 1
    masks = torch.zeros(3, 64, dtype=torch.int64)
    masks[0, 0], masks[1, 1], masks[2, 1] = 1 << 2, 1 << 3, 1 << 2
    test = FixedPolicyLegalityTest(model, (tokens, torch.zeros(3), masks), "cpu", 314)
    result = test.evaluate(model, batch_size=1)
    assert result == test.evaluate(model, batch_size=2)
    assert result["positions"] == 3
    assert result["source_errors"] == result["destination_errors"] == 1
    assert result["illegal_choices"] == 2
