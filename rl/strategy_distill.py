"""Distill strategic search into the shared policy and compare matched games."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from harvest_battles import parse_seeds
from strategy_experiment import compare_pairs, markdown_report, read_pairs, stage_commands


def run_step( folder, name, args ):
    folder.mkdir( parents=True, exist_ok=True )
    marker = folder / ( name + ".done" )
    if marker.exists():
        return
    print( time.asctime(), folder, name, flush=True )
    with ( folder / ( name + ".log" ) ).open( "w" ) as log:
        subprocess.run( [sys.executable, *map( str, args )], stdout=log, stderr=subprocess.STDOUT, check=True )
    marker.touch()


def game( cfg, folder, name, seed, student=None, color=None ):
    root = Path( cfg["out"] )
    options = dict( cfg, maps=[name], seeds=str( seed ), search_limit=10, search_width=3, search_days=cfg.get( "teacher_days", 2 ) )
    if color:
        options["colors"] = color
    if student:
        options["model"] = str( student )
    step, cmd = next( stage_commands( options, root, "base" if student else "search" ) )
    cmd[cmd.index( "--out" ) + 1] = folder
    if not student:
        cmd.extend( ["--search-build-limit", 5, "--search-hire-limit", 5] )
    if color:
        labels = folder / "labels.jsonl"
        if not ( folder / ( step + ".done" ) ).exists():
            folder.mkdir( parents=True, exist_ok=True )
            labels.write_text( "" )  # restart only the interrupted seed
        cmd.extend( ["--search-labels", labels] )
    run_step( folder, step, cmd )
    rows = read_pairs( folder, name )
    if not rows or any( row["seed"] != seed or ( color and row["color"] != color ) for row in rows ):
        raise ValueError( f"wrong game in {folder}" )
    return rows


def chosen_label( row ):
    """Use a unique best searched action. Flat searches provide no preference."""
    scores = row["search"]["scores"]
    target = row["target"]
    best = max( scores.values() )
    if row["view"] != "student" or scores[str( target )] != best or target != row["search"]["pick"]:
        raise ValueError( "inconsistent teacher label" )
    return sum( x == best for x in scores.values() ) == 1


def collect( cfg, dest, seeds ):
    schedule = cfg.get( "teacher_schedule" ) or [( cfg["train_map"], c ) for c in cfg["train_colors"].split( "," )]
    counts, overrides = Counter(), Counter()
    with ( dest / "teacher.jsonl" ).open( "w" ) as dataset:
        for i, seed in enumerate( seeds ):
            folder = dest / "collect" / str( seed )
            name, color = schedule[i % len( schedule )]
            rows = game( cfg, folder, name, seed, color=color )
            lines = ( folder / "labels.jsonl" ).read_text().splitlines()
            if len( lines ) != len( rows[0]["searches"] ):
                raise ValueError( f"incomplete labels for seed {seed}" )
            for line in lines:
                row = json.loads( line )
                if row["seed"] != seed or row["event"]["p"] != color or row["map"] != name:
                    raise ValueError( "teacher game mismatch" )
                if cfg.get( "losses_only" ) and rows[0]["won"] != -1:
                    continue
                if chosen_label( row ) and ( not cfg.get( "overrides_only" ) or row["target"] != row["search"]["greedy"] ):
                    counts[row["kind"]] += 1
                    overrides[row["kind"]] += int( row["target"] != row["search"]["greedy"] )
                    dataset.write( line + "\n" )
            dataset.flush()
            print( "labels", dict( counts ), "overrides", dict( overrides ), flush=True )
    if not all( counts[kind] for kind in ( "target", "build", "hire" ) ):
        raise ValueError( "missing decision type in teacher data" )


def evaluate( cfg, dest, actor, reference ):
    root = Path( cfg["out"] )
    results = {}
    for stage in ( "student", "economic-search" ):
        results[stage] = {}
        for name in cfg["maps"]:
            rows = []
            for seed in parse_seeds( cfg["seeds"] ):
                rows.extend( game( cfg, dest / stage / str( seed ), name, seed, student=actor if stage == "student" else None ) )
            entry = {"vs_builtin": compare_pairs( rows ), "vs_spatial": compare_pairs( rows, read_pairs( root / "spatial", name ) ),
                     "vs_search-10": compare_pairs( rows, read_pairs( reference, name ) )}
            if stage == "economic-search":
                entry["vs_student"] = compare_pairs( rows, read_pairs( dest / "student", name ) )
            for kind in ( "target", "build", "hire" ):
                choices = [s for row in rows for s in row.get( "searches", [] ) if s["kind"] == kind]
                counts = [row["decisions"][kind] for row in rows if kind in row["decisions"]]
                entry[kind] = {"searched": len( choices ), "overrides": sum( s["pick"] != s["greedy"] for s in choices ),
                               "decisions": sum( c["n"] for c in counts ), "skips": sum( c["skips"] for c in counts )}
            results[stage][name] = entry
            path = dest / stage / f"vs_builtin_{Path( name ).stem}_net_planner.json"
            path.write_text( json.dumps( {"pairs": rows} ) )
            ( dest / "report.json" ).write_text( json.dumps( results, indent=2 ) )
        ( dest / "report.md" ).write_text( markdown_report( results, dict( cfg, model=str( root / "spatial/actor.pt" ) ) ) )


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( "config", type=Path )
    parser.add_argument( "--out", type=Path, required=True )
    parser.add_argument( "--reference", type=Path, default=Path( "search_budget/search-10" ) )
    parser.add_argument( "--seeds", default="82101-82148" )
    args = parser.parse_args()
    cfg = json.loads( args.config.read_text() )
    seeds = parse_seeds( args.seeds )
    if len( seeds ) < 2 or len( set( seeds ) ) != len( seeds ) or set( seeds ).intersection( parse_seeds( cfg["seeds"] + "," + cfg["train_seeds"] ) ):
        parser.error( "use distinct new teacher seeds" )
    os.environ.update( FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2" )
    root, dest = Path( cfg["out"] ), args.out
    for name in cfg["maps"]:
        compare_pairs( read_pairs( args.reference, name ), read_pairs( root / "spatial", name ) )
    dest.mkdir( parents=True, exist_ok=True )
    source, critic = root / "spatial/actor.pt", root / "spatial/critic.pt"
    metadata = {"config": cfg, "seeds": seeds, "reference": str( args.reference ),
                "inputs": {str( p ): p.stat().st_mtime_ns for p in ( source, critic, Path( "./fheroes2" ) )}}
    manifest = dest / "manifest.json"
    if manifest.exists() and json.loads( manifest.read_text() ) != metadata:
        parser.error( "changed inputs, use a fresh output directory" )
    manifest.write_text( json.dumps( metadata, indent=2 ) )
    collect( cfg, dest, seeds )
    actor = dest / "student.pt"
    run_step( dest, "distill", ["rl/train_strategy_net.py", "sft", "--data", dest / "teacher.jsonl", "--model", source,
                                "--batch", 4, "--epochs", 1, "--training-seed", 7, "--threads", 2, "--lr", 5e-6, "--out", actor] )
    evaluate( cfg, dest, actor, args.reference )
    ( dest / "complete" ).touch()


if __name__ == "__main__":
    main()
