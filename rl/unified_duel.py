"""Mirrored whole games on 2kings. Each checkpoint plays both strategy and battles."""
from collections import Counter
import json
from pathlib import Path

from battle_agent import COLOR_VALUES
from game_agent import GameAgent
from strategy_bench import player_stats, sign_test_p
from strategy_net import NetStrategyPolicy
from strategy_policies import PerColor

COLORS = ( "Blue", "Green" )


class DuelAgent( GameAgent ):
    def __init__( self, players, seed, days, map_name="2kings.mp2" ):
        self.players = {COLOR_VALUES[c]: p.model for c, p in players.items()}
        self.moves = Counter()
        self.delegated = Counter()
        self.rejections = 0
        super().__init__( strategy_policy=PerColor( players ), binary="./fheroes2", map_name=map_name,
                          days=days, playthroughs=1, policy="policy", model=players["Blue"].model, seed=seed,
                          extra_env={"FHEROES2_AUTO_PLAYTEST_SEED": str( seed )} )

    def _handle_event( self, ev ):
        if ev.get( "ev" ) == "battle_fallback":
            self.rejections += 1
        return super()._handle_event( ev )

    def decide( self, state ):
        color = self._mover_color( state )
        if color == 0:
            return self._builtin_move( state )
        if color not in self.players:
            raise ValueError( f"unexpected mover color {color}" )
        self.model = self.players[color]
        action = super().decide( state )
        counts = self.delegated if action is None else self.moves
        counts[color] += 1
        return action


def play( players, seed, days, map_name="2kings.mp2" ):
    for policy in players.values():
        policy.reset()
    agent = DuelAgent( players, seed, days, map_name )
    try:
        games = agent.run()
    finally:
        agent.close()
    if len( games ) != 1 or agent.rejections:
        raise RuntimeError( f"incomplete duel or rejected actions: {agent.rejections}" )
    stats = player_stats( games[0] )
    if set( stats ) != set( COLORS ):
        raise ValueError( "expected Blue and Green" )
    for color, policy in players.items():
        stats[color].update( actions=agent.moves[COLOR_VALUES[color]], delegated=agent.delegated[COLOR_VALUES[color]],
                             decisions=len( policy.history( color )["decisions"] ) )
    return stats


def summarize_duels( results ):
    if not results or len( results ) % 2 or any( x not in ( -1, 0, 1 ) for x in results ):
        raise ValueError( "expected complete mirrored games" )
    pairs = [a + b for a, b in zip( results[::2], results[1::2] )]
    better = sum( p > 0 for p in pairs )
    worse = sum( p < 0 for p in pairs )
    return dict( games=len( results ), wins=results.count( 1 ), losses=results.count( -1 ), ties=results.count( 0 ),
                 better_pairs=better, worse_pairs=worse, sign_p=sign_test_p( better, worse ) )


def benchmark( folder, parent, candidate, seeds, days, log, map_name=None ):
    import torch

    if len( set( seeds ) ) != len( seeds ):
        raise ValueError( "duplicate duel seed" )
    folder.mkdir( parents=True, exist_ok=True )
    models = [NetStrategyPolicy( str( path ), view="student" ) for path in ( candidate, parent )]
    results = []
    with torch.no_grad():
        for seed in seeds:
            for colors in ( COLORS, COLORS[::-1] ):
                path = folder / f"{seed}-{colors[0]}.json"
                settings = dict( seed=seed, days=days, candidate=str( candidate ), parent=str( parent ), color=colors[0] )
                if map_name:
                    settings["map"] = map_name
                if path.exists():
                    row = json.loads( path.read_text() )
                    if row["settings"] != settings:
                        raise ValueError( "duel inputs changed" )
                else:
                    stats = play( dict( zip( colors, models ) ), seed, days, **( {"map_name": map_name} if map_name else {} ) )
                    a, b = [stats[c]["outcome"] for c in colors]
                    row = dict( settings=settings, stats=stats, result=( a > b ) - ( a < b ) )
                    tmp = path.with_suffix( ".tmp" )
                    tmp.write_text( json.dumps( row ) )
                    tmp.replace( path )
                    log( "duel_game", **row )
                results.append( row["result"] )
    return summarize_duels( results )
