"""Refresh a strategic critic on independent rollouts of the current champion."""
from collections import Counter
import json
import math
import statistics

from strategy_distill import run_step


def split_labels( folder, expected ):
    counts = Counter()
    held = []
    with ( folder / "labels.jsonl" ).open() as data, ( folder / "train.jsonl" ).open( "w" ) as out:
        for line in data:
            row = json.loads( line )
            seed = row["seed"]
            name, color, test = expected[seed]
            if ( row["map"], row["color"], row["view"] ) != ( name, color, "student" ) or not row["days"] or not math.isfinite( row["hero"] ):
                raise ValueError( f"invalid critic trajectory for {seed}" )
            counts[seed] += 1
            if test:
                row["final"] = max( -1., min( 1., row["hero"] / 10 ) )
                held.append( row )
            else:
                out.write( line )
    if counts != Counter( {seed: 2 for seed in expected} ) or not held:
        raise ValueError( "incomplete critic rollouts" )
    return held


def error( path, held ):
    import torch
    import strategy_value
    from transformer_model import load_checkpoint

    torch.set_num_threads( 2 )
    model = load_checkpoint( str( path ), "cpu" )
    model.eval()
    errors = []
    with torch.no_grad():
        for row in held:
            states = strategy_value.states_of( row )
            predictions = []
            for i in range( 0, len( states ), 4 ):
                predictions.extend( strategy_value.values( model, states[i:i+4], model.config.get( "obj_vocab", [] ) ).tolist() )
            errors.append( statistics.fmean( ( p - row["final"] ) ** 2 for p in predictions ) )
    mse = statistics.fmean( errors )
    if not math.isfinite( mse ):
        raise ValueError( "non-finite critic error" )
    return mse


def refresh( cfg, folder, actor, parent, start, colors, log ):
    folder.mkdir( exist_ok=True )
    expected, groups = {}, []
    for i, name in enumerate( cfg["maps"] ):
        seeds = list( range( start + 6*i, start + 6*i + 6 ) )
        if seeds[-1] >= start + 40:
            raise ValueError( "critic seeds cross round boundary" )
        for j, seed in enumerate( seeds ):
            expected[seed] = ( name, colors[name][j % len( colors[name] )], j >= 4 )
        group = folder / f"groups-{i}.jsonl"
        groups.append( group )
        step = f"collect-{i}"
        log( "critic_collect", map=name, train=seeds[:4], held=seeds[4:], actor=actor, games_per_seed=2 )
        if not ( folder / ( step + ".done" ) ).exists():
            group.write_text( "" )  # collector appends, restart just the incomplete map
        run_step( folder, step, ["rl/strategy_game_grpo.py", "collect", "--model", actor, "--view", "student",
                                "--map", name, "--days", cfg["days"], "--colors", ",".join( colors[name] ),
                                "--seeds", f"{seeds[0]}-{seeds[-1]}", "--group", 2, "--rng-seed", seeds[0],
                                "--threads", 2, "--plan", cfg.get( "plan", "" ), "--no-rng-streams", "--out", group] )
    run_step( folder, "labels", ["rl/strategy_game_grpo.py", "value-data", "--data", *groups,
                                 "--reward-castles", cfg.get( "reward_castles", 1 ), "--out", folder / "labels.jsonl"] )
    held = split_labels( folder, expected )
    candidate = folder / "critic.pt"
    log( "critic_train", parent=parent, candidate=candidate, lr=5e-6, epochs=1, batch=4, held_games=len( held ) )
    run_step( folder, "fit", ["rl/train_strategy_net.py", "sft", "--model", parent, "--data", *cfg["sft"],
                              "--value-data", folder / "train.jsonl", "--value-label", "hero", "--value-scale", 10,
                              "--epoch-by", "value", "--sft-every", 0, "--threads", 2, "--batch", 4,
                              "--epochs", 1, "--training-seed", 7, "--lr", 5e-6, "--val-max", 32, "--out", candidate] )
    old, new = error( parent, held ), error( candidate, held )
    selected = candidate if new < old else parent
    log( "critic_checked", parent_mse=old, candidate_mse=new, selected=selected )
    return selected
