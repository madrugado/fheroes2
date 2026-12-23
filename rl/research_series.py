"""Run independent research variants sequentially from one frozen champion."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from distill_loop import cycle, record
from research_games import run
from strategy_experiment import read_pairs
from research_variants import choose, continuations, variants


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( "config", type=Path )
    parser.add_argument( "--parent", required=True )
    parser.add_argument( "--critic", required=True )
    parser.add_argument( "--archive", nargs="+", required=True, help="previous teacher JSONL files" )
    parser.add_argument( "--opponents", nargs="+", required=True )
    parser.add_argument( "--setups", required=True )
    parser.add_argument( "--out", type=Path, required=True )
    parser.add_argument( "--round", type=int, default=20, help="unused seed block for this series" )
    args = parser.parse_args()
    os.environ.update( FHEROES2_CASTLE_FEATURES="1", FHEROES2_SPATIAL_FEATURES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2" )
    cfg = json.loads( args.config.read_text() )
    cfg.update( parent_critic=args.critic, duels=True )
    cfg["critic_colors"] = {m: sorted( {r["color"] for r in read_pairs( Path(cfg["out"]) / "spatial", m )} )
                            for m in cfg["maps"] }
    args.out.mkdir( parents=True, exist_ok=True )
    with ( args.out / "lock" ).open( "a" ) as lock:
        fcntl.flock( lock, fcntl.LOCK_EX | fcntl.LOCK_NB )
        registry = args.out / "registry.jsonl"
        events = [json.loads( l ) for l in registry.read_text().splitlines()] if registry.exists() else []
        settings = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
        if events and events[0].get( "settings" ) != settings:
            parser.error( "changed inputs, use a fresh output directory" )
        if not events:
            record( args.out, "series_started", settings=settings, config=cfg )
        def log( event, **fields ):
            record( args.out, event, **fields )
        try:
            seeds = list( range( 500000 + 100 * args.round, 500000 + 100 * args.round + 16 ) )
            teacher = run( args.parent, [args.parent], args.critic, seeds, 60, 2, args.out / "H12", log )
            log( "H12_result", results=teacher )
            archive = run( args.parent, args.opponents, args.critic, seeds, 60, 0, args.out / "H13", log )
            log( "H13_result", results=archive )
            configs = variants( cfg, args.archive )
            configs["H8"] = dict( cfg, confirm=True )
            configs["H9"] = dict( cfg, confirm=True, overrides_only=True, losses_only=True )
            configs["H13"] = dict( cfg, archive_opponents=args.opponents )
            for c in continuations():
                configs["H15-" + str(c["training_seed"])] = dict( cfg, **c )
            results = []
            for name, options in configs.items():
                folder = args.out / name
                folder.mkdir( exist_ok=True )
                report = folder / f"round-{args.round:05d}/report.json"
                if not report.exists():
                    log( "variant_started", variant=name, config=options )
                    cycle( options, folder, args.round, Path(args.parent), args.setups )
                    report = folder / f"round-{args.round:05d}/report.json"
                result = json.loads( report.read_text() )
                results.append( dict( variant=name, delta=result["delta"], ci95=result["ci95"], promote=result["promote"] ) )
                log( "variant_result", **results[-1] )
            log( "series_completed", ranked=results, preferred=choose(results)["variant"] )
        except BaseException as exc:
            log( "series_failed", error=repr(exc) )
            raise


if __name__ == "__main__":
    main()
