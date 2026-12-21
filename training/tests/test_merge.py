import pytest

from chess_tiny.merge import lichess_game_id, merge_pgns, pgn_records


@pytest.mark.parametrize("site", [
    "https://lichess.org/game/abcdefgh", "https://lichess.org/abcdefgh",
    "http://lichess.org/abcdefgh", "https://lichess.org/abcdefghWXYZ/white",
])
def test_lichess_url_shapes(site):
    assert lichess_game_id({"Site": site}) == "abcdefgh"


def test_merge_keeps_richest_record_and_unique_games(tmp_path):
    plain = '''[Event "A"]
[Site "https://lichess.org/game/abcdefgh"]
[Date "2026.11.18"]

1. e4 e5 *
'''
    rich = plain.replace("/game/", "/").replace("e4", "e4 { [%clk 0:03:00] }")
    newer = plain.replace("abcdefgh", "ijklmnop").replace("2026.11.18", "2026.11.19")
    first, second, output = [tmp_path / name for name in ("one.pgn", "two.pgn", "all.pgn")]
    first.write_text(plain + "\n" + newer)
    second.write_text(rich)
    report = merge_pgns([first, second], output)
    assert report["unique_games"] == 2
    assert report["duplicates_removed"] == 1
    assert report["latest_date"] == "2026.11.19"
    records = list(pgn_records(output))
    assert len(records) == 2
    assert "[%clk 0:03:00]" in records[0]
    assert first.read_text() == plain + "\n" + newer
    assert merge_pgns([first, second, output], output)["unique_games"] == 2
