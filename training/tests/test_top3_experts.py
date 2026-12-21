import json
from types import SimpleNamespace

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")

from chess_tiny.expert_value import (TOP3_ARCHITECTURE, TopResidualExpertBins, pair_loss, table_counts)
from chess_tiny.train_expert_value import train_expert_value
from test_expert_value import ROWS, table


def boards(count, seed=0):
    generator = torch.Generator().manual_seed(seed)
    positions = torch.zeros(count, 65, dtype=torch.uint8)
    positions[:, 4], positions[:, 60] = 6, 12
    for square in (9, 18, 27, 36, 45, 50):
        positions[:, square] = torch.randint(0, 13, (count,), generator=generator, dtype=torch.uint8)
    positions[:, 4], positions[:, 60] = 6, 12
    positions[:, 64] = torch.randint(0, 2, (count,), generator=generator, dtype=torch.uint8)
    return positions


def naive(model, positions):
    """Bin logits computed board by board, expert by expert."""
    counts = table_counts(model.tokens(positions), model.base_token, model.square_offsets)
    code = model.norm(counts @ model.embeddings)
    logits = []
    for row in code:
        scores = model.gate(row)
        p = scores.softmax(dim=0)
        chosen = (scores + model.route_bias).topk(model.active)[1]
        top, rank = p[chosen].sort(descending=True)
        chosen = chosen[rank]
        weights, slots = top / top.sum(), []
        for expert in chosen.tolist():
            h = row @ model.input_weight[expert] + model.input_bias[expert, 0]
            for layer in range(model.layers):
                h = h + (h @ model.layer_weight[layer, expert] + model.layer_bias[layer, expert, 0]).relu()
            slots.append(h)
        logits.append(model.head((weights[:, None] * torch.stack(slots)).reshape(-1)))
    return torch.stack(logits)


def test_the_design_sizes():
    model = TopResidualExpertBins()
    assert (model.experts, model.layers, model.active, model.width, model.embedding) == (80, 10, 3, 32, 128)
    assert sum(p.numel() for p in model.parameters()) == 1_319_792
    assert model.head.in_features == 96 and model.wake_rate == pytest.approx(1 / 250) and model.wake_share == 0.25


def test_only_the_top_three_run_and_match_a_plain_loop():
    torch.manual_seed(1)
    model = TopResidualExpertBins(experts=12, embedding=16, width=8, layers=3, bins=8).eval()
    positions = boards(40)
    with torch.no_grad():
        weights, logits = model.mixture(positions)
        assert torch.allclose(logits, naive(model, positions), atol=1e-5)
    assert ((weights > 0).sum(dim=1) == 3).all() and torch.allclose(weights.sum(dim=1), torch.ones(40))
    # Changing an expert no board uses changes nothing.
    unused = sorted(set(range(12)) - set(weights.nonzero()[:, 1].tolist()))
    if unused:
        with torch.no_grad():
            model.layer_weight[:, unused[0]] += 1.0
            assert torch.equal(model.mixture(positions)[1], logits)
    values = model.values(positions)
    assert ((values >= 0) & (values <= 1)).all()


def test_the_route_bias_chooses_without_weighting_and_evens_the_load():
    torch.manual_seed(5)
    model = TopResidualExpertBins(experts=12, embedding=16, width=8, layers=2, bins=8).eval()
    positions = boards(40)
    with torch.no_grad():
        model.route_bias.copy_(torch.randn(12) * 2)
        weights, logits = model.mixture(positions)
        assert torch.allclose(logits, naive(model, positions), atol=1e-5)  # The bias only picks.
    p = model.gate(model.norm(table_counts(model.tokens(positions), model.base_token, model.square_offsets)
                              @ model.embeddings)).softmax(dim=1)
    picked = weights > 0
    assert torch.allclose(weights[picked], (p * picked / (p * picked).sum(dim=1, keepdim=True))[picked], atol=1e-6)
    assert "route_bias" in model.state_dict() and sum(x.numel() for x in model.parameters()) == sum(
        x.numel() for name, x in model.state_dict().items() if name != "route_bias")
    # A collapsed gate: experts 0-2 take every board until the bias pulls the load even.
    with torch.no_grad():
        model.route_bias.zero_()
        model.gate.bias.copy_(torch.tensor([6.0, 5.9, 5.8] + [0.0] * 9))
    model.train()
    model.wake_rate, model.bias_rate = 0.0, 0.05
    many = boards(2048, seed=6)
    first = (model.mixture(many)[0] > 0).float().mean(dim=0)
    assert first[:3].min() > 0.9
    with torch.no_grad():
        for _ in range(300):
            load = (model.mixture(many)[0] > 0).float().mean(dim=0) / 3
    assert load.max() < 2.5 / 12 and (load > 0).all()
    assert model.route_bias[:3].max() < model.route_bias[3:].min()
    model.eval()
    bias = model.route_bias.clone()
    model.mixture(many)
    assert torch.equal(model.route_bias, bias)  # Play never moves it.


def test_wake_ups_mix_a_fourth_expert_into_every_slot_in_training_only():
    torch.manual_seed(2)
    model = TopResidualExpertBins(experts=10, embedding=16, width=8, layers=2, bins=8)
    model.bias_rate, model.load_momentum = 0.0, 0.0
    with torch.no_grad():  # Expert 0 busy, experts 1-9 starving: every board has weak experts outside its top 3.
        model.load_average.copy_(torch.tensor([1.0] + [0.0] * 9))
    positions = boards(64)
    model.eval()
    plain = model.mixture(positions)[1]
    model.train()
    model.wake_rate = 0.0
    assert torch.allclose(model.mixture(positions)[1], plain, atol=1e-6)
    model.wake_rate, model.wake_share = 1.0, 0.0  # Woken with no share: the same output.
    assert torch.allclose(model.mixture(positions)[1], plain, atol=1e-6)
    model.wake_share = 0.25
    woken = model.mixture(positions)[1]
    assert ((woken - plain).abs().amax(dim=1) > 0).all()
    model.eval()
    assert torch.equal(model.mixture(positions)[1], plain)  # Play never wakes.
    # A collapsed gate: experts 0-2 take every board, yet wake-ups train all the others.
    with torch.no_grad():
        model.gate.weight.zero_()
        model.gate.bias.copy_(torch.tensor([50.0, 49.0, 48.0] + [0.0] * 7))
    model.train()
    model.zero_grad()
    model.mixture(positions)[1].square().sum().backward()
    assert (model.layer_weight.grad.abs().sum(dim=(0, 2, 3)) > 0).all()
    model.wake_rate = 0.0
    model.zero_grad()
    model.mixture(positions)[1].square().sum().backward()
    assert (model.layer_weight.grad.abs().sum(dim=(0, 2, 3))[3:] == 0).all()  # Asleep without wake-ups.
    model.wake_rate = 1 / 250
    many = positions.repeat(160, 1)
    model.eval()
    plain = model.mixture(many)[1]
    model.train()
    changed = int(((model.mixture(many)[1] - plain).abs().amax(dim=1) > 1e-7).sum())
    assert 15 <= changed <= 80  # Of 10240 boards; 41 expected.


def test_the_load_term_is_one_when_even_and_grows_when_collapsed():
    torch.manual_seed(3)
    model = TopResidualExpertBins(experts=8, embedding=16, width=8, layers=2, bins=8).train()
    model.wake_rate = model.bias_rate = 0.0
    positions = boards(512)
    with torch.no_grad():
        model.gate.weight.zero_()
        model.gate.bias.zero_()
        model.gate.bias[:3] = 5.0
    weights, _ = model.mixture(positions)
    assert model.balance(weights).item() == pytest.approx(8 / 3, rel=2e-2)  # 3 of 8 experts carry everything.
    probability = torch.rand(512)
    loss = pair_loss(model, positions, probability, score_weight=0.5, pair_weight=10, balance_weight=0.01)[0]
    loss.backward()
    assert model.gate.weight.grad.abs().sum() > 0 and torch.isfinite(loss)
    # An even load: every expert in 3 of 8 slots of the boards, with even mean probabilities.
    even = torch.zeros(8, 8)
    for board in range(8):
        even[board, [board, (board + 1) % 8, (board + 2) % 8]] = 1 / 3
    model.probabilities = torch.full((8, 8), 1 / 8)
    assert model.balance(even).item() == pytest.approx(1.0)


def test_the_top3_model_trains_and_resumes(tmp_path):
    from chess_tiny.expert_value import ExpertCheckpoint

    data = tmp_path / "data"
    data.mkdir()
    for index in range(3):
        pq.write_table(table([ROWS[0], ROWS[1]] * 24), data / f"{index:04d}.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"} for i in range(3)]}))
    output = tmp_path / "run"
    arguments = dict(data=data, output=output, batch_size=8, lr=0.001, terminal_lr=0.0001, score_weight=0.5,
                     device="cpu", seed=314, eval_seconds=1e9, reference=None, reference_rules=None,
                     pair_weight=1000.0, balance_weight=0.01, wake_rate=None, wake_share=None)
    assert train_expert_value(SimpleNamespace(**arguments, model="residual-top3", positions=24, resume=False)) == "completed"
    assert train_expert_value(SimpleNamespace(**arguments, model="residual-bins", positions=40, resume=True)) == "completed"
    config = json.loads((output / "config.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    assert config["architecture"] == TOP3_ARCHITECTURE and config["active"] == 3 and config["layers"] == 10
    assert config["wake_rate"] == pytest.approx(1 / 250) and config["wake_share"] == 0.25
    assert config["parameters"] == 1_319_792 and progress["positions_trained"] == 40
    assert np.isfinite(progress["bin_cross_entropy"]) and progress["experts_per_board"] <= 3.0 + 1e-6
    checkpoint = ExpertCheckpoint(output)
    checkpoint.reload()
    assert checkpoint.model.architecture == TOP3_ARCHITECTURE and not checkpoint.model.training


def test_free_routing_only_lifts_weak_experts_and_fades_the_rest():
    torch.manual_seed(7)
    model = TopResidualExpertBins(experts=12, embedding=16, width=8, layers=2, bins=8).train()
    model.wake_rate, model.load_momentum = 0.0, 0.0
    with torch.no_grad():
        model.route_bias.copy_(torch.linspace(-1, 1, 12))
        # Busiest 0.2; weak means below 0.5% of it (0.001): experts 9-11 here.
        model.load_average.copy_(torch.tensor([0.2, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.05, 0.0495, 0.0009, 0.0005, 0.0]))
    assert model.weak().tolist() == [False] * 9 + [True] * 3
    model.bias_free, model.bias_decay, model.bias_rate = True, 0.1, 0.05
    before = model.route_bias.clone()
    with torch.no_grad():
        model.mixture(boards(256, seed=8))
    assert torch.allclose(model.route_bias, 0.9 * before + 0.05 * model.weak())
    # No fade and nobody weak: the bias stays put, the gate alone decides.
    model.bias_decay = 0.0
    with torch.no_grad():
        model.load_average.fill_(1 / 12)
    held = model.route_bias.clone()
    with torch.no_grad():
        model.mixture(boards(256, seed=8))
    assert torch.equal(model.route_bias, held)
    # A faint balancing push on top: every bias steps towards an even load, by the small rate.
    model.free_balance = 0.0005
    with torch.no_grad():
        model.load_average.fill_(1 / 12)
        chosen = model.mixture(boards(256, seed=8), taps=True)[2]  # Chosen before this batch's update.
    load = torch.bincount(chosen.reshape(-1), minlength=12) / chosen.numel()
    assert torch.allclose(model.route_bias, held + 0.0005 * torch.sign(1 / 12 - load))


def test_the_warm_up_switches_to_free_routing_and_fades_linearly(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for index in range(3):
        pq.write_table(table([ROWS[0], ROWS[1]] * 24), data / f"{index:04d}.parquet")
    (data / "download-manifest.json").write_text(json.dumps({"shards": [{"name": f"{i:04d}.parquet"} for i in range(3)]}))
    output = tmp_path / "run"
    arguments = dict(data=data, output=output, batch_size=8, lr=0.001, terminal_lr=0.0001, score_weight=0.5,
                     device="cpu", seed=314, eval_seconds=1e9, reference=None, reference_rules=None,
                     pair_weight=1000.0, balance_weight=0.01, wake_rate=None, wake_share=None, model="residual-top3")
    assert train_expert_value(SimpleNamespace(**arguments, positions=16, resume=False, bias_until=None,
                                              weak_ratio=None, bias_fade=None)) == "completed"
    assert json.loads((output / "progress.json").read_text())["route_free"] is False
    # Resumed with the switch: free from 16 positions, faded to zero by 48 (nobody counts as weak here).
    assert train_expert_value(SimpleNamespace(**arguments, positions=48, resume=True, bias_until=16,
                                              weak_ratio=0.0, bias_fade=32)) == "completed"
    config = json.loads((output / "config.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    assert (config["bias_until"], config["weak_ratio"], config["bias_fade"]) == (16, 0.0, 32)
    assert progress["route_free"] is True and progress["route_bias_max"] == pytest.approx(0.0, abs=1e-6)
    assert progress["route_bias_spread"] == pytest.approx(0.0, abs=1e-6)


def test_only_starving_experts_are_woken():
    torch.manual_seed(9)
    model = TopResidualExpertBins(experts=10, embedding=16, width=8, layers=2, bins=8).train()
    model.bias_rate, model.wake_rate, model.load_momentum = 0.0, 1.0, 0.0
    with torch.no_grad():
        model.gate.weight.zero_()
        model.gate.bias.copy_(torch.tensor([6.0, 5.9, 5.8] + [0.0] * 7))
        # Busiest 0.3: experts 3-6 get few boards but are fine; 7-9 are below 0.5% of it and starve.
        model.load_average.copy_(torch.tensor([0.3, 0.3, 0.3, 0.03, 0.02, 0.02, 0.0016, 0.0014, 0.0005, 0.0]))
    model.zero_grad()
    model.mixture(boards(512))[1].square().sum().backward()
    learned = model.layer_weight.grad.abs().sum(dim=(0, 2, 3)) > 0
    assert learned.tolist() == [True] * 3 + [False] * 4 + [True] * 3
    # Nobody weak: nobody is woken, whatever the rate.
    with torch.no_grad():
        model.load_average.fill_(0.1)
    model.eval()
    plain = model.mixture(boards(512))[1]
    model.train()
    assert torch.allclose(model.mixture(boards(512))[1], plain, atol=1e-6)
    # The running load follows the chosen slots in training only.
    model.load_momentum = 1.0
    model.mixture(boards(64))
    assert torch.allclose(model.load_average[:3], torch.full((3,), 1 / 3)) and model.load_average[3:].sum() == 0
    model.eval()
    model.load_average.fill_(0.1)
    model.mixture(boards(64))
    assert torch.equal(model.load_average, torch.full((10,), 0.1))
