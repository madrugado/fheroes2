"""Verify searched overrides by replaying the exact prefix to longer horizons."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import time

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


def verify( row, model, horizons=(30, 60), map_name="2kings.mp2", plan="", keep_all=False ):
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
    if not keep_all and not all( gain > 0 for gain in results ):
        return None
    result = deepcopy( row )
    result["confirmation"] = dict( horizons=list( horizons ), gains=results, map=map_name )
    return result


def confirm_file( source, destination, model, log, horizons=(30, 60), plan="" ):
    destination = Path( destination )
    tmp = destination.with_suffix( ".partial" )
    digest = hashlib.sha256()
    total = 0
    with Path( source ).open( "rb" ) as data:
        for line in data:
            digest.update( line )
            total += 1
    model_stat = Path( model ).stat()
    settings = json.dumps( dict( source=digest.hexdigest(), model=str( Path( model ).resolve() ),
                                 size=model_stat.st_size, modified=model_stat.st_mtime_ns,
                                 horizons=list( horizons ), plan=plan ), sort_keys=True )
    checkpoint = destination.with_suffix( ".sqlite" )
    db = sqlite3.connect( checkpoint )
    try:
        db.execute( "CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, settings TEXT NOT NULL)" )
        db.execute( "CREATE TABLE IF NOT EXISTS results (number INTEGER PRIMARY KEY, result TEXT)" )
        previous = db.execute( "SELECT settings FROM metadata WHERE id=1" ).fetchone()
        if previous and previous[0] != settings:
            raise ValueError( f"confirmation inputs changed, use a new destination: {checkpoint}" )
        if not previous:
            db.execute( "INSERT INTO metadata VALUES (1, ?)", ( settings, ) )
            db.commit()
        count, accepted = db.execute( "SELECT count(*), count(result) FROM results" ).fetchone()
        resumed = count
        started = last_log = time.monotonic()
        log( "confirmation_started", examined=count, accepted=accepted, total=total,
             checkpoint=str( checkpoint ), horizons=list( horizons ) )
        with Path( source ).open() as data:
            for number, line in enumerate( data ):
                if number < resumed:
                    continue
                row = json.loads( line )
                result = verify( row, model, horizons, row["map"], plan )
                encoded = json.dumps( result, separators=(",", ":") ) if result else None
                db.execute( "INSERT INTO results VALUES (?, ?)", ( number, encoded ) )
                db.commit()
                count += 1
                accepted += int( result is not None )
                now = time.monotonic()
                if count == total or now - last_log >= 60 or count % 10 == 0:
                    elapsed = now - started
                    rate = ( count - resumed ) / elapsed if elapsed else 0
                    log( "confirmation_progress", examined=count, total=total, accepted=accepted,
                         percent=round( 100 * count / total, 1 ) if total else 100,
                         elapsed_seconds=round( elapsed ),
                         eta_seconds=round( ( total - count ) / rate ) if rate else None )
                    last_log = now
        with tmp.open( "w" ) as out:
            for ( encoded, ) in db.execute( "SELECT result FROM results WHERE result IS NOT NULL ORDER BY number" ):
                out.write( encoded + "\n" )
    finally:
        db.close()
    tmp.replace( destination )
    log( "confirmation_completed", examined=count, accepted=accepted, horizons=horizons )
    return accepted
