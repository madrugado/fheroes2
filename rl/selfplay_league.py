"""One reproducible league round with outcome-only strategic GRPO."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil

from distill_loop import record, battle
from strategy_distill import run_step
from strategy_game_grpo import SampleBranch, group_records
from strategy_net import NetStrategyPolicy
from unified_duel import COLORS, play, benchmark


class Player( SampleBranch ):
    @property
    def model( self ):
        return self.policy.model

    def reset( self ):
        self.policy.reset()

    def history( self, color ):
        return self.policy.history( color )


def collect( root, parent, rivals, log, maps=("2kings.mp2",), days=60, groups=4, start=910001 ):
    policy = NetStrategyPolicy( str( parent ), view="student" )
    paths = []
    useful = 0
    for i, opponent in enumerate( rivals ):
        rival = NetStrategyPolicy( str( opponent ), view="student" )
        for j in range( groups ):
            name = maps[(j // 2) % len(maps)]
            seed = start + i * groups + j
            color, other = COLORS[::1 if j % 2 == 0 else -1]
            games = []
            for k in range( 4 ):
                path = root / f"{seed}-{k}.json"
                if not path.exists():
                    branch = Player( policy, color, 1.2, random.Random( 4 * seed + k ) )
                    stats = play( {color: branch, other: rival}, seed, days, name )
                    outcome = stats[color]["outcome"]
                    game = dict( k=k, outcome=outcome, reward=outcome, castles=stats[color]["k"],
                                 days=branch.our_days, answers=branch.answers, greedy=branch.greedy_matches )
                    tmp = path.with_suffix( ".tmp" )
                    tmp.write_text( json.dumps( game ) )
                    tmp.replace( path )
                    log( "game", map=name, seed=seed, color=color, opponent=str( opponent ), k=k, stats=stats )
                games.append( json.loads( path.read_text() ) )
            group = dict( seed=seed, map=name, color=color, games=games, view="student", opponent=str( opponent ) )
            if seed % 10 and group_records( group ):
                useful += 1
            path = root / f"group-{seed}.json"
            path.write_text( json.dumps( group ) )
            paths.append( path )
            log( "group", seed=seed, useful=useful, rewards=[g["reward"] for g in games] )
    if not useful:
        raise RuntimeError( "no training groups with different outcomes" )
    with ( root / "groups.jsonl" ).open( "w" ) as out:
        for path in paths:
            out.write( path.read_text() + "\n" )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument( "--parent", required=True )
    parser.add_argument( "--archive", nargs="+", required=True )
    parser.add_argument( "--setups", required=True )
    parser.add_argument( "--out", type=Path, required=True )
    args = parser.parse_args()
    os.environ.update( FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2" )
    root = args.out
    root.mkdir( parents=True, exist_ok=True )
    rivals = [args.parent, *args.archive]
    manifest = root / "inputs.json"
    inputs = {str( p ): Path( p ).stat().st_mtime_ns for p in [*rivals, args.setups, "fheroes2"]}
    settings = dict( inputs=inputs, rivals=rivals, days=60, games=16*len( rivals ), temperature=1.2, steps=120 )
    if manifest.exists() and json.loads( manifest.read_text() ) != settings:
        parser.error( "changed inputs" )
    manifest.write_text( json.dumps( settings ) )

    def log( event, **fields ):
        record( root, event, **fields )

    log( "H21_started", **settings )
    try:
        collect( root, args.parent, rivals, log )
        candidate = root / "candidate.pt"
        if shutil.disk_usage( root ).free < 3 * 1024**3:
            raise RuntimeError( "less than 3 GiB free" )
        log( "training" )
        run_step( root, "train", ["rl/train_strategy_net.py", "sft", "--model", args.parent,
                  "--data", "rl/data/castle_ablation/sft.jsonl", "--sft-every", 0, "--val-max", 32,
                  "--game-grpo", root / "groups.jsonl", "--game-grpo-batch", 4, "--game-grpo-temperature", 1.2,
                  "--epoch-by", "jolt", "--jolt-epoch-steps", 120, "--epochs", 1, "--threads", 2,
                  "--training-seed", 7, "--lr", 2.5e-6, "--out", candidate] )
        for model in ( args.parent, candidate ):
            log( "battle_check", model=str( model ), **battle( model, args.setups, 20, 920001 ) )
        for i, opponent in enumerate( rivals ):
            seeds = list( range( 920101, 920117 if i == 0 else 920105 ) )
            for label, model in ( ("candidate", candidate), ("parent", args.parent) ):
                if i == 0 and label == "parent":
                    continue
                result = benchmark( root / f"{label}-{i}", opponent, model, seeds, 60, log )
                log( "match", player=label, opponent=opponent, **result )
        log( "H21_completed" )
    except BaseException as error:
        log( "failed", error=repr( error ) )
        raise


if __name__ == "__main__":
    main()
