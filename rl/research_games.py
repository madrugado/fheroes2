"""Mirrored strategic teacher and archive diagnostics with built-in battles."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from strategy_env import StrategyEnv
from strategy_net import NetStrategyPolicy
from strategy_policies import PerColor
from strategy_bench import player_stats
from unified_duel import COLORS, summarize_duels


def search_args( model, critic, map_name, days, depth=2 ):
    return SimpleNamespace( strategy_model=str( model ), search_critic=str( critic ), map=map_name, days=days,
                            search_days=depth, search_width=3, search_limit=10, search_build_limit=5,
                            search_hire_limit=5, strategy_view="student", threads=2, strategy_margin=0.,
                            binary="./fheroes2", plan="", search_labels=True )


def match( candidate, opponent, critic, seed, color, days, depth=0 ):
    from strategy_search import SearchPolicy

    if depth:
        args = search_args( candidate, critic, "2kings.mp2", days, depth )
        args.opponent_model = str( opponent )
        policy = SearchPolicy( args, seed, color )
    else:
        policy = NetStrategyPolicy( str( candidate ), view="student" )
    rival = NetStrategyPolicy( str( opponent ), view="student" )
    other = next( c for c in COLORS if c != color )
    env = StrategyEnv( map_name="2kings.mp2", seed=seed, days=days )
    try:
        games = env.run( PerColor( {color: policy, other: rival} ) )
    finally:
        env.close()
    if len( games ) != 1:
        raise RuntimeError( "incomplete game" )
    stats = player_stats( games[0] )
    a, b = stats[color]["outcome"], stats[other]["outcome"]
    return dict( result=( a > b ) - ( a < b ), stats=stats,
                 errors=getattr( policy, "labels", [] ) if a < b else [] )


def run( candidate, opponents, critic, seeds, days, depth, folder, log ):
    folder.mkdir( parents=True, exist_ok=True )
    reports = []
    for index, opponent in enumerate( opponents ):
        outcomes = []
        for seed in seeds:
            for color in COLORS:
                path = folder / f"{index}-{seed}-{color}.json"
                settings = dict( candidate=str( candidate ), opponent=str( opponent ), critic=str( critic ),
                                 seed=seed, color=color, days=days, depth=depth )
                if path.exists():
                    row = json.loads( path.read_text() )
                    if row["settings"] != settings:
                        raise ValueError( "diagnostic inputs changed" )
                else:
                    row = dict( settings=settings, **match( candidate, opponent, critic, seed, color, days, depth ) )
                    tmp = path.with_suffix( ".tmp" )
                    tmp.write_text( json.dumps( row ) )
                    tmp.replace( path )
                    log( "research_game", settings=settings, result=row["result"], errors=len( row["errors"] ) )
                outcomes.append( row["result"] )
        reports.append( dict( opponent=str( opponent ), **summarize_duels( outcomes ) ) )
    return reports


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( "--candidate", required=True )
    parser.add_argument( "--opponents", nargs="+", required=True )
    parser.add_argument( "--critic", required=True )
    parser.add_argument( "--start", type=int, required=True )
    parser.add_argument( "--pairs", type=int, default=16 )
    parser.add_argument( "--days", type=int, default=60 )
    parser.add_argument( "--depth", type=int, default=0 )
    parser.add_argument( "--out", type=Path, required=True )
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error( "pairs must be positive" )
    from distill_loop import record
    args.out.mkdir( parents=True, exist_ok=True )
    def log( event, **fields ):
        record( args.out, event, **{k: str(v) if isinstance(v, Path) else v for k, v in fields.items()} )
    log( "research_started", config=vars( args ), seeds=list( range( args.start, args.start + args.pairs ) ) )
    try:
        results = run( args.candidate, args.opponents, args.critic, range( args.start, args.start + args.pairs ),
                       args.days, args.depth, args.out, log )
        log( "research_completed", results=results )
    except BaseException as exc:
        log( "research_failed", error=repr( exc ) )
        raise


if __name__ == "__main__":
    main()
