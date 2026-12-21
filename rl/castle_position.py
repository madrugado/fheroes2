"""Castle geometry from the player's observations, shared by evaluation and position encoding."""
import math


def castle_positions( context: dict ) -> dict:
    width = context.get( "w" ) or 0
    positions = {}
    for castle in context.get( "castles" ) or []:
        tile = castle.get( "i" )
        if tile is None:
            continue

        def nearest( units ):
            if not width:
                return None
            return min( ( max( abs( tile % width - u["i"] % width ), abs( tile // width - u["i"] // width ) )
                          for u in units or [] if u.get( "i" ) is not None ), default=None )

        army = castle.get( "army" ) or []
        strength = sum( s[1] * s[2] for s in army ) if all( len( s ) >= 3 for s in army ) else None
        positions[tile] = {"garrison": strength, "ally": nearest( context.get( "heroes" ) ),
                           "enemy": nearest( context.get( "rivals" ) )}
    return positions


def position_features( context: dict ) -> list[float]:
    """Visible geometry only. Distances are tile estimates, without terrain or movement costs."""
    rows = list( castle_positions( context ).values() )
    if not rows:
        return [0.0] * 8
    allies = [r["ally"] for r in rows if r["ally"] is not None]
    enemies = [r["enemy"] for r in rows if r["enemy"] is not None]
    strengths = [r["garrison"] for r in rows if r["garrison"] is not None]
    exposed = [r for r in rows if r["enemy"] is not None and ( r["ally"] is None or r["enemy"] < r["ally"] )]
    return [float( bool( allies ) ), max( allies, default=0 ) / 50.0, float( bool( enemies ) ), min( enemies, default=0 ) / 50.0,
            math.log1p( sum( strengths ) ), math.log1p( min( strengths, default=0 ) ),
            len( exposed ) / len( rows ), sum( r["garrison"] == 0 for r in exposed ) / len( rows )]


class CastleTrace:
    """Track observed ownership changes. An unobserved capture and recapture can cancel out."""

    def __init__( self ):
        self.previous = {}
        self.since = {}
        self.events = []
        self.daily = []

    def observe( self, context ):
        if "castles" not in context:
            return
        day = context["t"]
        current = castle_positions( context )
        for tile in sorted( self.previous.keys() - current.keys() ):
            start = self.since.pop( tile )
            self.events.append( {"day": day, "tile": tile, "change": "loss", "previous": self.previous[tile],
                                  "held_days": day - start if start is not None else None} )
        for tile in sorted( current.keys() - self.previous.keys() ):
            self.since[tile] = day if self.daily else None
            if self.daily:
                self.events.append( {"day": day, "tile": tile, "change": "gain"} )
        if not self.daily or self.daily[-1]["day"] != day:
            income = ( context.get( "income" ) or [None] )[-1]
            self.daily.append( {"day": day, "count": len( current ), "gold": ( context.get( "res" ) or [None] )[-1],
                                 "gold_income": income} )
        self.previous = current

    def summary( self, final_count ):
        gains = [e["day"] for e in self.events if e["change"] == "gain"]
        return {"gains": len( gains ), "losses": len( self.events ) - len( gains ), "first_gain": min( gains, default=None ),
                "unobserved_net": final_count - len( self.previous ) if self.daily else None,
                "daily": self.daily, "events": self.events}


def sector_features( context: dict ) -> list[float]:
    """Normalized visibility and recurring income. Missing fields on old trajectories give zeros."""
    width = context.get( "w" ) or 0
    visible = context.get( "visible" )
    income = context.get( "income" )
    sectors = [count * 16.0 / ( width * width ) for count in visible] if width and visible else [0.0] * 16
    return sectors + [math.asinh( x / scale ) for x, scale in zip( income or [0] * 7, [1] * 6 + [1000] )] + [
        float( visible is not None ), float( income is not None )]


def route_features( event: dict, option: dict, context: dict ) -> list[float]:
    """Target's relations to visible objectives and other heroes. Only the candidate's own cost uses pathfinding."""
    width = context.get( "w" )
    tile = option.get( "i" )
    if not width or tile is None:
        return [0.0] * 10

    def distance( a, b ):
        return max( abs( a % width - b % width ), abs( a // width - b // width ) )

    heroes = context.get( "heroes" ) or []
    hero = next( ( h for h in heroes if h.get( "id" ) == event.get( "h" ) ), {} )
    start = event.get( "from", hero.get( "i" ) )
    if start is None:
        return [0.0] * 10
    current = hero.get( "mp", 0 )
    daily = hero.get( "mmp" ) or 1000
    cost = option.get( "d", 0 )
    features = [float( cost <= current + day * daily ) for day in range( 3 )]
    others = [h["i"] for h in heroes if h.get( "id" ) != event.get( "h" ) and h.get( "i" ) is not None]
    features.append( min( ( distance( tile, i ) for i in others ), default=width ) / width )
    for key in ( "castles", "rcastles", "rivals" ):
        tiles = [unit["i"] for unit in context.get( key ) or [] if unit.get( "i" ) is not None]
        before = min( ( distance( start, i ) for i in tiles ), default=0 )
        after = min( ( distance( tile, i ) for i in tiles ), default=0 )
        features.extend( [float( tile in tiles ), ( before - after ) / width] )
    return features
