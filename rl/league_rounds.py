"""Two H21 generations with a paired draw-reward comparison on shared trajectories."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

from selfplay_league import collect, benchmark, battle, run_step, record
from strategy_bench import sign_test_p


def main():
    args = sys.argv[1:]
    reuse = None
    if args[0] == "--higher-lr":
        reuse = Path( args[1] )
        args = args[2:]
    lr = 1e-5 if reuse else 2.5e-6
    root = Path( args[0] )
    root.mkdir( exist_ok=True )
    parent, setups, *archive = args[1:]
    if len( archive ) != 3:
        raise ValueError( "expected parent, setups and three archive checkpoints" )
    maps = ["2kings.mp2", "Painless.mp2"]
    os.environ.update( FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2" )
    inputs = [parent, setups, *archive, "fheroes2", *["maps/" + m for m in maps]]
    settings = dict( files=[[p, Path(p).stat().st_mtime_ns] for p in inputs], days=90, games=256, rounds=2 )
    if reuse:
        if json.loads( (reuse / "inputs.json").read_text() ) != settings:
            raise ValueError( "incompatible reference league" )
        source = reuse / "1" / "groups.jsonl"
        with source.open() as stream:
            if sum( len(json.loads(line)["games"]) for line in stream ) != settings["games"]:
                raise ValueError( "incomplete reference games" )
        settings.update( rounds=1, lr=lr, source=str(source), modified=source.stat().st_mtime_ns )
    manifest = root / "inputs.json"
    if manifest.exists() and json.loads( manifest.read_text() ) != settings:
        raise ValueError( "league inputs changed" )
    manifest.write_text( json.dumps( settings ) )
    penalty = 0.
    for n in range(1, settings["rounds"] + 1):
        folder = root / str(n)
        folder.mkdir( exist_ok=True )
        report = folder / "result.json"
        if report.exists():
            saved = json.loads( report.read_text() )
            parent, penalty, archive = saved["parent"], saved["penalty"], saved["archive"]
            continue
        started = time.monotonic()
        completed = len( list( folder.glob( "[0-9]*-*.json" ) ) )
        fresh = 0

        def log( event, **fields ):
            nonlocal fresh
            if event == "game":
                fresh += 1
                remaining = 256 - completed - fresh
                fields.update( completed=256-remaining, eta_seconds=round((time.monotonic()-started)*remaining/fresh) )
            record( root, event, generation=n, **fields )

        try:
            log( "started", parent=parent, archive=archive, maps=maps, **settings )
            start = 940001 + n * 1000
            if reuse:
                shutil.copyfile( source, folder / "groups.jsonl" )
            else:
                collect( folder, parent, [parent, *archive], log, maps, 90, 16, start )
            reference = battle( parent, setups, 20, start+100 )
            log( "battle", model=parent, **reference )
            choices = []
            for reward in ( (0., -.1) if n == 1 else (penalty,) ):
                dest = folder / ("neutral" if reward == 0 else "penalty")
                dest.mkdir( exist_ok=True )
                if shutil.disk_usage( root ).free < 2 * 1024**3:
                    raise RuntimeError( "less than 2 GiB free" )
                data = folder / "groups.jsonl"
                if reward:
                    with data.open() as src, (dest / "groups.jsonl").open("w") as out:
                        for line in src:
                            group = json.loads(line)
                            for game in group["games"]:
                                if game["outcome"] == 0:
                                    game["reward"] = reward
                            out.write(json.dumps(group) + "\n")
                    data = dest / "groups.jsonl"
                model = str(dest / "candidate.pt")
                log( "training", model=model, draw=reward )
                run_step( dest, "train", ["rl/train_strategy_net.py", "sft", "--model", parent,
                          "--data", "rl/data/castle_ablation/sft.jsonl", "--sft-every", 0, "--val-max", 32,
                          "--game-grpo", data, "--game-grpo-batch", 4, "--game-grpo-temperature", 1.2,
                          "--epoch-by", "jolt", "--jolt-epoch-steps", 120, "--epochs", 1, "--threads", 2,
                          "--training-seed", 7, "--lr", lr, "--out", model] )
                gate = battle( model, setups, 20, start+100 )
                log( "battle", model=model, **gate )
                results = []
                for i, name in enumerate(maps):
                    seeds = range(start+200+i*8, start+208+i*8)
                    result = benchmark( dest/name, parent, model, seeds, 90, log, name )
                    log( "match", model=model, map=name, **result )
                    results.append(result)
                totals = {k:sum(r[k] for r in results) for k in ("wins","losses","better_pairs","worse_pairs")}
                p = sign_test_p(totals["better_pairs"], totals["worse_pairs"])
                score = totals["wins"] - totals["losses"]
                eligible = score > 0 and totals["better_pairs"] > totals["worse_pairs"] and p < .05 and gate["wins"] >= reference["wins"]
                log( "evaluation", model=model, draw=reward, eligible=eligible, p=p, **totals )
                choices.append((eligible, score, reward, model))
            promoted, _, penalty, winner = max(choices)
            if promoted:
                archive = [parent, *archive[:2]]
                parent = winner
            decision = dict(parent=parent, penalty=penalty, promoted=promoted, archive=archive)
            log("decision", **decision)
            report.write_text(json.dumps(decision))
        except BaseException as exc:
            log("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
