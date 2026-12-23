"""Collect on-policy trajectories against archived opponents for joint training."""
import json
from pathlib import Path

from research_games import COLORS, PerColor, StrategyEnv, NetStrategyPolicy, player_stats


class RecordingPolicy( NetStrategyPolicy ):
    def __init__( self, model ):
        super().__init__( str( model ), view="student" )
        self.examples = []

    def record( self, kind, event, index ):
        if index is not None:
            history = self.history( event["p"] )
            self.examples.append( dict( kind=kind, event=event, context=self._contexts.get( event["p"] ),
                                       target=index, view="student", history={k: list(v) for k,v in history.items()} ) )
        super().record( kind, event, index )


def collect( parent, opponents, seeds, days, folder, log ):
    folder.mkdir( parents=True, exist_ok=True )
    labels, values = folder / "archive-policy.jsonl", folder / "archive-value.jsonl"
    # Individual game files permit safe restart without duplicating examples.
    games_dir = folder / "games"
    games_dir.mkdir( exist_ok=True )
    for i, seed in enumerate( seeds ):
        opponent = opponents[i % len( opponents )]
        for color in COLORS:
            path = games_dir / f"{seed}-{color}.json"
            settings = dict( parent=str(parent), opponent=str(opponent), seed=seed, color=color, days=days )
            if path.exists():
                if json.loads( path.read_text() )["settings"] != settings:
                    raise ValueError( "archive inputs changed" )
                continue
            policy = RecordingPolicy( parent )
            rival = NetStrategyPolicy( str( opponent ), view="student" )
            other = next( c for c in COLORS if c != color )
            env = StrategyEnv( map_name="2kings.mp2", seed=seed, days=days )
            try:
                games = env.run( PerColor( {color: policy, other: rival} ) )
            finally:
                env.close()
            if len( games ) != 1:
                raise RuntimeError( "incomplete archive game" )
            outcome = player_stats( games[0] )[color]["outcome"]
            history = policy.history( color )
            contexts = history["days"] + ([policy._contexts[color]] if color in policy._contexts else [])
            days_index = {c["t"]: i for i,c in enumerate( contexts )}
            decisions = [dict( kind=d["kind"], event=d["event"], answer=d["answer"], ctx=days_index[d["event"]["t"]] )
                         for d in history["decisions"]]
            trajectory = dict( color=color, view="student", days=contexts, decisions=decisions,
                               hero=10 * outcome, seed=seed, map="2kings.mp2" )
            row = dict( settings=settings, outcome=outcome, value=trajectory,
                        policy=policy.examples if outcome == 1 else [] )
            tmp = path.with_suffix( ".tmp" )
            tmp.write_text( json.dumps( row ) )
            tmp.replace( path )
            log( "archive_game", **settings, outcome=outcome )
    counts = dict( games=0, policy=0 )
    with labels.open( "w" ) as p, values.open( "w" ) as v:
        for path in sorted( games_dir.glob( "*.json" ) ):
            row = json.loads( path.read_text() )
            counts["games"] += 1
            v.write( json.dumps( row["value"] ) + "\n" )
            for example in row["policy"]:
                p.write( json.dumps( example ) + "\n" )
                counts["policy"] += 1
    log( "archive_completed", **counts )
    return labels, values
