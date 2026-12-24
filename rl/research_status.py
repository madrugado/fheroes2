"""Show the latest research events and saved confirmation progress."""
import argparse
import json
from pathlib import Path
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing registry.jsonl")
    args = parser.parse_args()
    registry = args.root / "registry.jsonl"
    if not registry.exists():
        parser.error("registry not found")
    events = []
    with registry.open() as stream:
        for line in stream:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # The writer may still be appending the last line.
    for event in events[-8:]:
        fields = ("utc", "event", "round", "stage", "variant", "examined", "total",
                  "accepted", "percent", "elapsed_seconds", "eta_seconds", "promote", "error")
        print(json.dumps({key: event[key] for key in fields if key in event}, ensure_ascii=False))
    for path in sorted(args.root.rglob("confirmed.sqlite")):
        try:
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
                examined, accepted = db.execute("SELECT count(*), count(result) FROM results").fetchone()
            print(f"{path}: examined={examined}, accepted={accepted}")
        except sqlite3.Error as error:
            print(f"{path}: {error}")


if __name__ == "__main__":
    main()
