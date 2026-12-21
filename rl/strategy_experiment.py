"""Sequential, matched strategic experiments. See rl/README.md for the JSON configuration."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from harvest_battles import parse_seeds
from strategy_bench import bootstrap_ci

STAGES = ( "base", "legacy", "daily", "defense", "spatial", "search" )
METRICS = ( "outcome", "k", "str", "g", "wins", "gains", "losses" )


def measures( pair ):
    result = {key: pair[key] for key in ( "outcome", "k", "str", "g" )}
    result["wins"] = int( pair["won"] == 1 ) - int( pair["control_won"] == 1 )
    for key in ( "gains", "losses" ):
        result[key] = pair["castles_agent"][key] - pair["castles_control"][key]
    return result


def compare_pairs( current, previous=None ):
    """Match colors before averaging. A seed is the unit of resampling within one map."""
    def keyed( rows ):
        table = {( p["seed"], p["color"] ): p for p in rows}
        if not table or len( table ) != len( rows ):
            raise ValueError( "empty or duplicate seed/color pairs" )
        return table

    this = keyed( current )
    other = keyed( previous ) if previous is not None else None
    if other is not None and this.keys() != other.keys():
        raise ValueError( "different seed/color pairs" )
    groups = defaultdict( list )
    for key, row in this.items():
        delta = measures( row )
        if other is not None:
            if any( row.get( field ) != other[key].get( field ) for field in ( "control_won", "castles_control", "control_stats" ) ):
                raise ValueError( f"control mismatch for {key}" )
            baseline = measures( other[key] )
            delta = {k: v - baseline[k] for k, v in delta.items()}
        groups[key[0]].append( delta )
    result = {"seeds": len( groups ), "pairs": len( this )}
    for name in METRICS:
        values = [statistics.fmean( row[name] for row in group ) for group in groups.values()]
        result[name] = {"mean": statistics.fmean( values ), "ci95": bootstrap_ci( values ) if len( values ) > 1 else None}
    return result


def stage_commands( config, root, stage ):
    folder = root / stage
    actor = folder / "actor.pt"
    critic = folder / "critic.pt"
    if stage == "base":
        actor = config["model"]
    elif stage == "search":
        actor = root / "spatial" / "actor.pt"
        critic = root / "spatial" / "critic.pt"
    else:
        labels, values = folder / "labels.jsonl", folder / "values.jsonl"
        weight = 0 if stage == "legacy" else 1
        groups = config["groups"]
        train = ["rl/train_strategy_net.py", "sft", "--model", config["model"], "--data", *config["sft"],
                 "--threads", 2, "--training-seed", config.get( "training_seed", 7 ), "--batch", config.get( "batch", 8 ),
                 "--epochs", config.get( "epochs", 1 ), "--lr", config.get( "lr", 1e-5 ),
                 "--sft-max", config.get( "sft_max", 0 ), "--val-max", config.get( "val_max", 256 )]
        yield "labels", ["rl/strategy_game_grpo.py", "value-data", "--data", *groups, "--reward-castles", weight, "--out", labels]
        yield "critic", [*train, "--value-data", labels, "--value-label", "hero", "--value-scale", 10, "--epoch-by", "value",
                         "--sft-every", 0, "--out", critic]
        yield "values", ["rl/strategy_game_grpo.py", "values", "--data", *groups, "--model", critic, "--threads", 2,
                         "--batch", config.get( "batch", 8 ), "--scale", 10, "--reward-castles", weight, "--out", values]
        yield "actor", [*train, "--game-grpo", *groups, "--game-grpo-values", values, "--game-grpo-reward-castles", 1,
                        "--game-grpo-batch", config.get( "batch", 8 ), "--game-grpo-lambda", config.get( "lambda", 0.8 ),
                        *( ["--game-grpo-castle-critic"] if weight else [] ), "--out", actor]
    for name in config["maps"]:
        colors = config.get( "colors", "" )
        if isinstance( colors, dict ):
            colors = colors[name]
        search = ["--search-critic", critic, "--search-days", config.get( "search_days", 2 ),
                  "--search-width", config.get( "search_width", 3 ), "--search-limit", config.get( "search_limit", 1 )]
        yield "eval_" + Path( name ).stem, ["rl/play_vs_builtin.py", "--strategy", "net", "--strategy-view", "student",
                                            "--strategy-model", actor, "--battle", "planner", "--map", name,
                                            "--days", config["days"], "--seeds", config["seeds"], "--colors", colors,
                                            "--plan", config.get( "plan", "" ), "--castle-trace", "--out", folder,
                                            *( search if stage == "search" else [] )]


def read_pairs( folder, name ):
    path = folder / f"vs_builtin_{Path( name ).stem}_net_planner.json"
    return json.loads( path.read_text() )["pairs"]


def markdown_report( results, config ):
    """Short, readable companion to the full paired statistics."""
    lines = ["# Strategic experiments", "", f"Starting model `{config['model']}` · {config['days']} days · seeds `{config['seeds']}`",
             "", "Each difference is the stage result minus the reference. Win rates are in percentage points.",
             "Outcome scores are +1 for a win, 0 at the day limit and −1 for a loss. Brackets give 95% bootstrap intervals by seed.",
             "A single seed is a smoke test and has no confidence interval.", ""]
    for name in config["maps"]:
        lines += [f"## {name}", "", "| Stage | Reference | Seeds | Pairs | Δ wins (pp) | Δ outcome | Δ castles | Δ army | Δ gains | Δ losses |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for stage, maps in results.items():
            entry = maps[name]
            for comparison, stats in entry.items():
                if not comparison.startswith( "vs_" ):
                    continue
                cells = [stage, comparison[3:], str( stats["seeds"] ), str( stats["pairs"] )]
                for metric in ( "wins", "outcome", "k", "str", "gains", "losses" ):
                    scale = 100 if metric == "wins" else 1
                    mean, ci = stats[metric]["mean"], stats[metric]["ci95"]
                    cell = f"{mean * scale:+.3f}"
                    if ci:
                        cell += f" [{ci[0] * scale:+.3f}, {ci[1] * scale:+.3f}]"
                    cells.append( cell )
                lines.append( "| " + " | ".join( cells ) + " |" )
        lines.append( "" )
        if "search" in results:
            search = results["search"][name]
            lines.extend( [f"Lookahead changed {search['overrides']} of {search['searches']} searched decisions.", ""] )
    return "\n".join( lines )


def report( root, config ):
    results = {}
    for stage in STAGES:
        if not ( root / stage / "complete" ).exists():
            continue
        previous = STAGES[STAGES.index( stage ) - 1] if stage != "base" else None
        results[stage] = {}
        for name in config["maps"]:
            rows = read_pairs( root / stage, name )
            entry = {"vs_builtin": compare_pairs( rows )}
            for kind in ( "target", "hire", "build", "army" ):
                counts = [row["decisions"][kind] for row in rows if kind in row.get( "decisions", {} )]
                if counts:
                    entry[kind] = {k: sum( r[k] for r in counts ) for k in counts[0]}
            if previous in results:
                entry["vs_" + previous] = compare_pairs( rows, read_pairs( root / previous, name ) )
            if stage == "search":
                searches = [s for row in rows for s in row["searches"]]
                entry.update( searches=len( searches ), overrides=sum( s["pick"] != s["greedy"] for s in searches ) )
            results[stage][name] = entry
            d = entry["vs_builtin"]
            print( f"{stage} {name} ({d['pairs']} pairs) outcome {d['outcome']['mean']:+.3f}, castles {d['k']['mean']:+.3f}, "
                   f"army {d['str']['mean']:+.0f}" )
    ( root / "report.md" ).write_text( markdown_report( results, config ) )
    ( root / "report.json" ).write_text( json.dumps( results, indent=2 ) + "\n" )


def prepare( config, root, dry_run ):
    """Generate the two fixed training datasets sequentially, without appending to existing files."""
    seeds = config["train_seeds"]
    training = parse_seeds( seeds )
    if len( set( training ) ) < 2 or set( training ).intersection( parse_seeds( config["seeds"] ) ):
        raise ValueError( "expected at least two training seeds, disjoint from evaluation" )
    if len( config["sft"] ) != 1 or len( config["groups"] ) != 1:
        raise ValueError( "prepare writes one SFT file and one groups file" )
    common = ["--map", config["train_map"], "--seeds", seeds, "--days", str( config["days"] )]
    commands = {
        "sft": ["rl/strategy_net.py", "sft", *common, "--jobs", "1"],
        "groups": ["rl/strategy_game_grpo.py", "collect", *common, "--view", "student", "--model", config["model"],
                   "--plan", config.get( "plan", "" ), "--colors", config["train_colors"], "--group", str( config.get( "group", 4 ) ),
                   "--no-rng-streams"],
    }
    env = dict( os.environ, FHEROES2_CASTLE_FEATURES="0", FHEROES2_SPATIAL_FEATURES="0", OMP_NUM_THREADS="2" )
    for kind, args in commands.items():
        dest = Path( config[kind][0] )
        if dest.parent != root:
            raise ValueError( "prepare requires data paths directly inside out" )
        tmp = dest.with_suffix( dest.suffix + ".partial" )
        cmd = [sys.executable, *args, "--out", str( tmp )]
        print( *cmd, flush=True )
        if dry_run:
            continue
        if not Path( config["model"] ).is_file():
            raise FileNotFoundError( config["model"] )
        root.mkdir( parents=True, exist_ok=True )
        if dest.exists() or tmp.exists():
            raise FileExistsError( f"refusing to overwrite {dest} or its partial file" )
        subprocess.run( cmd, env=env, check=True )
        if not tmp.stat().st_size:
            raise ValueError( f"empty training data: {tmp}" )
        tmp.rename( dest )


def validate( config ):
    from strategy_game_grpo import game_reward

    seeds = parse_seeds( config["seeds"] )
    if not seeds or len( set( seeds ) ) != len( seeds ) or not config["maps"]:
        raise ValueError( "expected unique evaluation seeds and at least one map" )
    if len( {Path( name ).stem for name in config["maps"]} ) != len( config["maps"] ):
        raise ValueError( "map names must have distinct stems" )
    if not 0 <= config.get( "lambda", 0.8 ) <= 1 or config.get( "epochs", 1 ) < 1:
        raise ValueError( "expected lambda in [0,1] and at least one epoch" )
    for path in config["sft"]:
        with open( path ) as source:
            for line in source:
                if line.strip() and json.loads( line ).get( "seed" ) in seeds:
                    raise ValueError( f"SFT and evaluation seeds overlap in {path}" )
    seen = set()
    eligible = False
    for path in config["groups"]:
        with open( path ) as source:
            for line in source:
                if not line.strip():
                    continue
                group = json.loads( line )
                key = group["map"], group["seed"], group["color"]
                if key in seen or group["seed"] in seeds or group.get( "view" ) != "student":
                    raise ValueError( f"duplicate group, evaluation seed overlap or non-student view: {key}" )
                seen.add( key )
                games = group["games"]
                if group["seed"] % 10 and len( {game_reward( g, 1 ) for g in games} ) > 1 and any( g["answers"] for g in games ):
                    eligible = True
    if not eligible or len( {k[:2] for k in seen} ) < 2:
        raise ValueError( "need at least two training seeds and a non-flat GRPO training group" )


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( "config", type=Path )
    parser.add_argument( "stage", choices=[*STAGES, "prepare", "all", "report"] )
    parser.add_argument( "--dry-run", action="store_true" )
    args = parser.parse_args()
    config = json.loads( args.config.read_text() )
    root = Path( config["out"] )
    if args.stage == "prepare":
        prepare( config, root, args.dry_run )
        return
    if not args.dry_run and args.stage != "report":
        inputs = ["./fheroes2", config["model"], *config["sft"], *config["groups"]]
        manifest = {"config": config, "inputs": {f: [os.stat( f ).st_size, os.stat( f ).st_mtime_ns] for f in inputs}}
        root.mkdir( parents=True, exist_ok=True )
        path = root / "manifest.json"
        if path.exists() and json.loads( path.read_text() ) != manifest:
            raise ValueError( "configuration or inputs changed, use a new output directory" )
        if not path.exists():
            validate( config )
            path.write_text( json.dumps( manifest, indent=2 ) + "\n" )
    if args.stage == "report":
        report( root, json.loads( ( root / "manifest.json" ).read_text() )["config"] )
        return
    for stage in STAGES if args.stage == "all" else [args.stage]:
        folder = root / stage
        env = dict( os.environ, FHEROES2_CASTLE_FEATURES=str( int( stage in ( "defense", "spatial", "search" ) ) ),
                    FHEROES2_SPATIAL_FEATURES=str( int( stage in ( "spatial", "search" ) ) ), OMP_NUM_THREADS="2" )
        if not args.dry_run:
            if stage == "search" and not ( root / "spatial" / "complete" ).exists():
                raise ValueError( "run spatial before search" )
            folder.mkdir( exist_ok=True )
        for step, command in stage_commands( config, root, stage ):
            done = folder / ( step + ".done" )
            if done.exists() and not args.dry_run:
                continue
            cmd = [sys.executable, *map( str, command )]
            print( stage, step, *cmd, flush=True )
            if not args.dry_run:
                with ( folder / ( step + ".log" ) ).open( "w" ) as log:
                    subprocess.run( cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True )
                done.touch()
        if not args.dry_run:
            ( folder / "complete" ).touch()
            report( root, config )


if __name__ == "__main__":
    main()
