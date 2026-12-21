"""Merge exports by game identity, preserving the richest original PGN record."""

from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def lichess_game_id(headers):
    explicit = headers.get("GameId", "")
    if re.fullmatch(r"[A-Za-z0-9]{8}", explicit):
        return explicit
    url = urlsplit(headers.get("Site", ""))
    if url.hostname not in ("lichess.org", "www.lichess.org"):
        return None
    parts = url.path.strip("/").split("/")
    candidate = parts[1] if len(parts) > 1 and parts[0] == "game" else parts[0]
    # Player-specific URLs have four extra characters after the game ID.
    if re.fullmatch(r"[A-Za-z0-9]{8}(?:[A-Za-z0-9]{4})?", candidate):
        return candidate[:8]
    return None


def pgn_records(path):
    """Read standard Event-delimited exports without changing their annotations."""
    lines = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.startswith('[Event "'):
                if lines:
                    yield "".join(lines).strip()
                lines = [line]
            elif lines:
                lines.append(line)
    if lines:
        yield "".join(lines).strip()


def merge_pgns(paths, output):
    records = {}
    files = []
    total = 0
    for path in dict.fromkeys(Path(path).resolve() for path in paths):
        count = 0
        for record in pgn_records(path):
            # Restrict tag extraction to the header section, never movetext.
            header = record.split("\n\n", 1)[0]
            headers = dict(re.findall(r'^\[(\w+) "(.*)"\]\s*$', header, re.MULTILINE))
            game_id = lichess_game_id(headers)
            key = "lichess:" + game_id if game_id else "record:" + sha256(record.encode()).hexdigest()
            date = headers.get("UTCDate", headers.get("Date", "?"))
            time = headers.get("UTCTime", "00:00:00")
            current = records.get(key)
            if current is None or len(record) > len(current[2]):
                records[key] = (date, time, record)
            count += 1
        if not count:
            raise ValueError(f"No Event-delimited games found in {path}.")
        files.append({"path": str(path), "games": count})
        total += count
    if not records:
        raise ValueError("No input games provided.")
    ordered = sorted(records.values(), key=lambda row: (row[0], row[1]))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for _, _, record in ordered:
            handle.write(record + "\n\n")
    temporary.replace(output)
    known_dates = [date for date, _, _ in ordered if re.fullmatch(r"\d{4}\.\d{2}\.\d{2}", date)]
    report = {"output": str(output.resolve()), "games_read": total,
              "unique_games": len(records), "duplicates_removed": total - len(records),
              "earliest_date": min(known_dates, default=None),
              "latest_date": max(known_dates, default=None), "files": files}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report
