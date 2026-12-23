"""Verify searched overrides by replaying the exact prefix to longer horizons."""
from copy import deepcopy
import json
from pathlib import Path

from strategy_bench import player_stats
from strategy_env import StrategyEnv
from strategy_net import NetStrategyPolicy
from strategy_policies import ForColor


class ForcedPolicy( NetStrategyPolicy ):
    def __init__( self, model, prefix, event, answer ):
        super().__init__( str( model ), view="student" )
        self.expected = list( prefix ) + [( event, answer )]
        self.cursor = 0

    def decide( self, kind, event ):
        if self.cursor < len( self.expected ):
            expected, answer = self.expected[self.cursor]
            if expected != event:
                raise ValueError( f"replay diverged at {self.cursor}" )
            self.cursor += 1
            return answer
        return super().decide( kind, event )


def utility( stats ):
    return 100 * stats["outcome"] + 2 * stats["k"] + min( stats["str"], 100000 ) / 100000


def verify( row, model, horizons=(30, 60), map_name="2kings.mp2", plan="" ):
    search = row["search"]
    pick, greedy = search["pick"], search["greedy"]
    if pick == greedy or "prefix" not in row:
        return None
    color = row["event"]["p"]
    if any( day <= row["event"]["t"] for day in horizons ):
        return None
    results = []
    for day in horizons:
        values = []
        for answer in ( greedy, pick ):
            policy = ForcedPolicy( model, row["prefix"], row["event"], answer )
            env = StrategyEnv( map_name=map_name, seed=row["seed"], days=day, plan=f"color={color},{plan}" if plan else None )
            try:
                games = env.run( ForColor( policy, color ) )
            finally:
                env.close()
            if len( games ) != 1 or policy.cursor != len( policy.expected ):
                raise ValueError( "incomplete counterfactual replay" )
            values.append( utility( player_stats( games[0] )[color] ) )
        results.append( values[1] - values[0] )
    if not all( gain > 0 for gain in results ):
        return None
    result = deepcopy( row )
    result["confirmation"] = dict( horizons=list( horizons ), gains=results, map=map_name )
    return result


def confirm_file( source, destination, model, log, horizons=(30, 60), plan="" ):
    destination = Path( destination )
    tmp = destination.with_suffix( ".partial" )
    count = accepted = 0
    with Path( source ).open() as data, tmp.open( "w" ) as out:
        for line in data:
            row = json.loads( line )
            count += 1
            result = verify( row, model, horizons, row["map"], plan )
            if result:
                out.write( json.dumps( result, separators=(",", ":") ) + "\n" )
                accepted += 1
    tmp.replace( destination )
    log( "confirmation_completed", examined=count, accepted=accepted, horizons=horizons )
    return accepted
