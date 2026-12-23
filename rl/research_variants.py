"""Dataset and selection utilities for the next strategic distillation experiments."""
import argparse
import json
import math
from pathlib import Path
import random


def records( paths ):
    for path in paths:
        with Path( path ).open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads( line )


def margin( row ):
    search = row["search"]
    scores = {int( k ): float( v ) for k, v in search["scores"].items()}
    if not scores or not all( math.isfinite( v ) for v in scores.values() ):
        raise ValueError( "invalid search scores" )
    return scores.get( int( search["pick"] ), -math.inf ) - scores.get( int( search["greedy"] ), math.inf )


def prepare( current, archive, out, min_margin=0., replay_fraction=.25, seed=7 ):
    """Keep verified search overrides and mix a bounded sample of older examples."""
    if min_margin < 0 or not 0 <= replay_fraction <= 1:
        raise ValueError( "invalid filtering parameters" )
    rng = random.Random( seed )
    fresh = [r for r in records( current ) if margin( r ) > min_margin]
    old = [r for r in records( archive ) if margin( r ) > min_margin]
    count = min( len( old ), round( len( fresh ) * replay_fraction ) )
    selected = fresh + rng.sample( old, count )
    if not selected:
        raise ValueError( "no useful overrides" )
    rng.shuffle( selected )
    with Path( out ).open( "w" ) as stream:
        for row in selected:
            stream.write( json.dumps( row, separators=(",", ":") ) + "\n" )
    return dict( fresh=len( fresh ), replay=count, total=len( selected ) )


def choose( candidates ):
    """Rank independently evaluated continuations by lower confidence bound."""
    if not candidates:
        raise ValueError( "no evaluated candidates" )
    return max( candidates, key=lambda x: ( x["ci95"][0], x["delta"] ) )


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( "--current", nargs="+", required=True )
    parser.add_argument( "--archive", nargs="*", default=[] )
    parser.add_argument( "--out", required=True )
    parser.add_argument( "--margin", type=float, default=0. )
    parser.add_argument( "--replay-fraction", type=float, default=.25 )
    parser.add_argument( "--seed", type=int, default=7 )
    args = parser.parse_args()
    print( json.dumps( prepare( args.current, args.archive, args.out, args.margin, args.replay_fraction, args.seed ) ) )


if __name__ == "__main__":
    main()


def variants( base, archive=() ):
    """Independent configurations for controlled experiments."""
    return {
        "H8": dict( base, overrides_only=True ),
        "H10": dict( base, joint_value=True, joint_weight=.1 ),
        "H11": dict( base, reward_castles=2 ),
        "H14": dict( base, replay_paths=list( archive ), replay_fraction=.25 ),
    }


def continuations():
    """Independent seeds and learning rates for H15."""
    return [dict( training_seed=seed, lr=lr ) for seed, lr in
            ((7, 5e-6), (19, 2.5e-6), (31, 1e-5))]
