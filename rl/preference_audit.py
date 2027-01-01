"""Audit strategic argmax changes and replay H16 labels to day 90."""
from collections import Counter
import json
from pathlib import Path
import sys
import os
import time

import torch

from distill_loop import record
from preference_round import pairs
from research_confirm import verify
from strategy_net import query_options
from train_strategy_net import option_log_probs, split_by_seed
from transformer_model import load_checkpoint


@torch.no_grad()
def actions(path, rows):
    model = load_checkpoint(str(path), "cpu").eval()
    result = []
    for i in range(0, len(rows), 4):
        probs = option_log_probs(model, rows[i:i+4], model.config["obj_vocab"])
        result.extend(probs.argmax(1).tolist())
    return result


def key(row):
    return row["map"], row["seed"], row["event"]["p"], row["n"]


def main():
    root, sweep, parent, *sources = map(Path, sys.argv[1:])
    root.mkdir(exist_ok=True)
    os.environ.update(FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1")
    torch.set_num_threads(2)

    def log(event, **fields):
        record(root, event, **fields)

    rows = pairs(sources)
    originals = {}
    for path in sources:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                originals.setdefault(key(row), row)
    _, val = split_by_seed(rows, .15)
    held = {key(r) for r in val}
    log("audit_started", parent=str(parent), pairs=len(rows), validation=len(held))
    for label, path in [("parent", parent)] + [(v, sweep/v/"candidate.pt") for v in ("H16b","H16c","H16d")]:
        picks = actions(path, rows)
        counts = Counter()
        for row, pick in zip(rows, picks):
            options = query_options(row["kind"], row["event"], "student")
            row.setdefault("actions", {})[label] = options[pick]
            if label == "parent":
                row["baseline"] = pick
            elif pick != row["baseline"]:
                counts[row["kind"]] += 1
        log("actions", model=label, changed=dict(counts),
            preferred=sum(p == r["chosen"] for r,p in zip(rows,picks)),
            other=sum(p not in (r["chosen"],r["rejected"]) for r,p in zip(rows,picks)))
    with (root/"decisions.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(dict(key=key(row), kind=row["kind"], validation=key(row) in held,
                                  actions=row["actions"])), file=out)
    counts = Counter()
    start = time.monotonic()
    with (root/"day90.jsonl").open("w") as out:
        for i, row in enumerate(rows, 1):
            original = originals[key(row)]
            result = verify(original, parent, (90,), row["map"], keep_all=True)
            gain = result["confirmation"]["gains"][0]
            counts["better" if gain > 0 else "worse" if gain < 0 else "equal"] += 1
            print(json.dumps(dict(key=key(row), gains=original["confirmation"]["gains"]+[gain])), file=out, flush=True)
            log("day90", completed=i, counts=dict(counts),
                eta_seconds=round((time.monotonic()-start)*(len(rows)-i)/i))
    log("audit_completed", counts=dict(counts))


if __name__ == "__main__":
    main()
